package com.talha.speakwiseai.ui.conversation;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;
import androidx.lifecycle.ViewModel;

import com.talha.speakwiseai.data.audio.WavAudioHelper;
import com.talha.speakwiseai.data.model.ConversationMessage;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.StartedSessionResult;
import com.talha.speakwiseai.data.model.TranscriptionResult;
import com.talha.speakwiseai.data.repository.AuthRepository;
import com.talha.speakwiseai.data.repository.ConversationRepository;

import java.io.File;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.UUID;

/**
 * ViewModel holding the active backend-created conversation session, messages,
 * audio recording state, and WAV upload / speech-to-text transcription state.
 * Stage 2B.3 scope: WAV recording and `/api/v1/stt/transcribe` only (no Gemini turn or TTS yet).
 */
public class ConversationViewModel extends ViewModel {

    public enum DockMode {
        IDLE,
        RECORDING,
        UPLOADING
    }

    public static final class DockError {
        @NonNull
        private final String message;
        private final boolean canRetryUpload;
        private final boolean requiresAppSettings;

        public DockError(
                @NonNull String message,
                boolean canRetryUpload,
                boolean requiresAppSettings
        ) {
            this.message = message;
            this.canRetryUpload = canRetryUpload;
            this.requiresAppSettings = requiresAppSettings;
        }

        @NonNull
        public String getMessage() {
            return message;
        }

        public boolean canRetryUpload() {
            return canRetryUpload;
        }

        public boolean requiresAppSettings() {
            return requiresAppSettings;
        }
    }

    private final AuthRepository authRepository;
    private final ConversationRepository conversationRepository;

    private final MutableLiveData<ConversationSession> sessionState = new MutableLiveData<>();
    private final MutableLiveData<List<ConversationMessage>> messagesState =
            new MutableLiveData<>(Collections.emptyList());
    private final MutableLiveData<DockMode> dockModeState = new MutableLiveData<>(DockMode.IDLE);
    private final MutableLiveData<Long> elapsedRecordingMsState = new MutableLiveData<>(0L);
    private final MutableLiveData<DockError> dockErrorState = new MutableLiveData<>();
    private final MutableLiveData<Boolean> hasTranscribedOnceState = new MutableLiveData<>(false);

    @Nullable
    private File pendingWavFile;
    private boolean uploadInFlight = false;
    private boolean cleared = false;

    public ConversationViewModel() {
        this(new AuthRepository(), new ConversationRepository());
    }

    public ConversationViewModel(
            @NonNull AuthRepository authRepository,
            @NonNull ConversationRepository conversationRepository
    ) {
        this.authRepository = authRepository;
        this.conversationRepository = conversationRepository;
    }

    public boolean isUserSignedIn() {
        return authRepository.isUserSignedIn();
    }

    public boolean isInitialized() {
        return sessionState.getValue() != null;
    }

    /**
     * Idempotent: ignored once a session is loaded so configuration changes keep state.
     */
    public void initializeFromStartedSession(@NonNull StartedSessionResult result) {
        if (isInitialized()) {
            return;
        }
        List<ConversationMessage> initial = new ArrayList<>();
        initial.add(result.getOpeningMessage());
        sessionState.setValue(result.getSession());
        messagesState.setValue(Collections.unmodifiableList(initial));
    }

    public LiveData<ConversationSession> getSessionState() {
        return sessionState;
    }

    public LiveData<List<ConversationMessage>> getMessagesState() {
        return messagesState;
    }

    public LiveData<DockMode> getDockModeState() {
        return dockModeState;
    }

    public LiveData<Long> getElapsedRecordingMsState() {
        return elapsedRecordingMsState;
    }

    public LiveData<DockError> getDockErrorState() {
        return dockErrorState;
    }

    public LiveData<Boolean> getHasTranscribedOnceState() {
        return hasTranscribedOnceState;
    }

    public boolean isBusy() {
        DockMode mode = dockModeState.getValue();
        return mode == DockMode.RECORDING || mode == DockMode.UPLOADING;
    }

    public void onRecordingStarted() {
        // Safe to delete any older failed-retry WAV once the user starts a fresh recording
        if (!uploadInFlight) {
            deletePendingWavFile();
        }
        dockErrorState.setValue(null);
        elapsedRecordingMsState.setValue(0L);
        dockModeState.setValue(DockMode.RECORDING);
    }

    public void onElapsedTimeChanged(long elapsedMs) {
        elapsedRecordingMsState.setValue(Math.max(0L, elapsedMs));
    }

    public void onRecordingCancelled() {
        elapsedRecordingMsState.setValue(0L);
        dockModeState.setValue(DockMode.IDLE);
    }

    public void onRecordingFailed(@NonNull String errorMessage) {
        elapsedRecordingMsState.setValue(0L);
        dockModeState.setValue(DockMode.IDLE);
        dockErrorState.setValue(new DockError(errorMessage, false, false));
    }

    public void onPermissionDenied(@NonNull String message, boolean permanentlyDenied) {
        dockModeState.setValue(DockMode.IDLE);
        dockErrorState.setValue(new DockError(message, false, permanentlyDenied));
    }

    /**
     * Uploads a validated WAV file to `POST /api/v1/stt/transcribe`.
     * Keeps {@code wavFile} on disk while the upload (and any 401 auth retry) is in flight,
     * and cleans it up once transcription succeeds or when the user dismisses/re-records.
     */
    public void uploadRecordedAudio(@NonNull File wavFile) {
        if (uploadInFlight) {
            WavAudioHelper.deleteQuietly(wavFile);
            return;
        }
        ConversationSession session = sessionState.getValue();
        if (session == null) {
            WavAudioHelper.deleteQuietly(wavFile);
            onRecordingFailed("Active session is unavailable. Please reopen the topic.");
            return;
        }

        if (pendingWavFile != null && !pendingWavFile.equals(wavFile)) {
            WavAudioHelper.deleteQuietly(pendingWavFile);
        }
        pendingWavFile = wavFile;
        executeTranscriptionUpload(session.getSessionId(), wavFile);
    }

    public void retryPendingUpload() {
        if (uploadInFlight) {
            return;
        }
        ConversationSession session = sessionState.getValue();
        if (session == null || pendingWavFile == null || !pendingWavFile.exists()) {
            dockErrorState.setValue(new DockError(
                    "The previous recording is no longer available. Please record again.",
                    false,
                    false
            ));
            return;
        }
        executeTranscriptionUpload(session.getSessionId(), pendingWavFile);
    }

    public void dismissErrorAndCleanup() {
        dockErrorState.setValue(null);
        if (!uploadInFlight) {
            deletePendingWavFile();
        }
    }

    private void executeTranscriptionUpload(@NonNull String sessionId, @NonNull File wavFile) {
        uploadInFlight = true;
        dockErrorState.setValue(null);
        elapsedRecordingMsState.setValue(0L);
        dockModeState.setValue(DockMode.UPLOADING);

        conversationRepository.transcribeAudio(
                sessionId,
                wavFile,
                new ConversationRepository.TranscribeCallback() {
                    @Override
                    public void onSuccess(@NonNull TranscriptionResult result) {
                        uploadInFlight = false;
                        // Upload finished; safe to delete temporary WAV file now
                        WavAudioHelper.deleteQuietly(wavFile);
                        if (wavFile.equals(pendingWavFile)) {
                            pendingWavFile = null;
                        }
                        if (cleared) {
                            return;
                        }
                        appendTranscribedUserMessage(result);
                        hasTranscribedOnceState.postValue(true);
                        dockModeState.postValue(DockMode.IDLE);
                    }

                    @Override
                    public void onError(@NonNull String errorMessage) {
                        uploadInFlight = false;
                        if (cleared) {
                            WavAudioHelper.deleteQuietly(wavFile);
                            if (wavFile.equals(pendingWavFile)) {
                                pendingWavFile = null;
                            }
                            return;
                        }
                        boolean retryableFileExists = wavFile.exists() && wavFile.length() > 0;
                        dockModeState.postValue(DockMode.IDLE);
                        dockErrorState.postValue(new DockError(
                                errorMessage,
                                retryableFileExists,
                                false
                        ));
                    }
                }
        );
    }

    private void appendTranscribedUserMessage(@NonNull TranscriptionResult result) {
        List<ConversationMessage> current = messagesState.getValue();
        List<ConversationMessage> updated = current != null
                ? new ArrayList<>(current)
                : new ArrayList<>();

        int nextSequence = updated.size();
        ConversationMessage userBubble = new ConversationMessage(
                "stt_" + UUID.randomUUID(),
                0,
                nextSequence,
                ConversationMessage.ROLE_USER,
                result.getTranscript(),
                result.getDurationSec(),
                System.currentTimeMillis()
        );
        updated.add(userBubble);
        messagesState.postValue(Collections.unmodifiableList(updated));
    }

    private void deletePendingWavFile() {
        if (pendingWavFile != null) {
            WavAudioHelper.deleteQuietly(pendingWavFile);
            pendingWavFile = null;
        }
    }

    @Override
    protected void onCleared() {
        super.onCleared();
        cleared = true;
        // Never delete while an upload or 401 auth retry is still reading the file;
        // the callback will delete it as soon as it completes.
        if (!uploadInFlight) {
            deletePendingWavFile();
        }
    }
}
