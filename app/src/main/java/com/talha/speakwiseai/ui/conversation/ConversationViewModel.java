package com.talha.speakwiseai.ui.conversation;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;
import androidx.lifecycle.ViewModel;

import com.talha.speakwiseai.data.audio.WavAudioHelper;
import com.talha.speakwiseai.data.local.PendingTurnStore;
import com.talha.speakwiseai.data.model.ConversationMessage;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.ConversationTurnResult;
import com.talha.speakwiseai.data.model.PendingTurn;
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
 * ViewModel coordinating the active conversation session, messages, WAV audio recording,
 * `/api/v1/stt/transcribe` upload, idempotent `/api/v1/conversation/turn` submission,
 * process-death {@link PendingTurn} recovery, and one-shot native TTS speech events.
 */
public class ConversationViewModel extends ViewModel {

    public static final long IN_FLIGHT_409_COOLDOWN_MS = 3_000L;

    public enum DockMode {
        IDLE,
        RECORDING,
        UPLOADING,
        WAITING_FOR_AI
    }

    public enum DockErrorAction {
        NONE,
        OPEN_SETTINGS,
        RETRY_UPLOAD,
        RETRY_TURN,
        CHECK_IN_FLIGHT_TURN
    }

    public static final class DockError {
        @NonNull
        private final String message;
        @NonNull
        private final DockErrorAction action;
        private final long cooldownMs;

        public DockError(
                @NonNull String message,
                @NonNull DockErrorAction action,
                long cooldownMs
        ) {
            this.message = message;
            this.action = action;
            this.cooldownMs = Math.max(0L, cooldownMs);
        }

        @NonNull
        public String getMessage() {
            return message;
        }

        @NonNull
        public DockErrorAction getAction() {
            return action;
        }

        public long getCooldownMs() {
            return cooldownMs;
        }
    }

    public static final class TtsSpeechEvent {
        @NonNull
        private final String messageId;
        @NonNull
        private final String text;

        public TtsSpeechEvent(@NonNull String messageId, @NonNull String text) {
            this.messageId = messageId;
            this.text = text;
        }

        @NonNull
        public String getMessageId() {
            return messageId;
        }

        @NonNull
        public String getText() {
            return text;
        }
    }

    private final AuthRepository authRepository;
    private final ConversationRepository conversationRepository;

    @Nullable
    private PendingTurnStore pendingTurnStore;

    private final MutableLiveData<ConversationSession> sessionState = new MutableLiveData<>();
    private final MutableLiveData<List<ConversationMessage>> messagesState =
            new MutableLiveData<>(Collections.emptyList());
    private final MutableLiveData<DockMode> dockModeState = new MutableLiveData<>(DockMode.IDLE);
    private final MutableLiveData<Long> elapsedRecordingMsState = new MutableLiveData<>(0L);
    private final MutableLiveData<DockError> dockErrorState = new MutableLiveData<>();
    private final MutableLiveData<TtsSpeechEvent> ttsSpeechEvent = new MutableLiveData<>();

    @Nullable
    private File pendingWavFile;
    @Nullable
    private PendingTurn pendingTurn;
    private boolean uploadInFlight = false;
    private boolean turnInFlight = false;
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

    public void attachPendingTurnStore(@NonNull PendingTurnStore store) {
        if (this.pendingTurnStore == null) {
            this.pendingTurnStore = store;
        }
    }

    public boolean isUserSignedIn() {
        return authRepository.isUserSignedIn();
    }

    public boolean isInitialized() {
        return sessionState.getValue() != null;
    }

    /**
     * Idempotent initialization: loads opening question, triggers one-shot TTS for it,
     * and restores any persisted {@link PendingTurn} surviving process death for this session.
     */
    public void initializeFromStartedSession(
            @NonNull StartedSessionResult result,
            @NonNull String pendingRecoveryMessage
    ) {
        if (isInitialized()) {
            return;
        }
        ConversationSession session = result.getSession();
        ConversationMessage opening = result.getOpeningMessage();

        List<ConversationMessage> initial = new ArrayList<>();
        initial.add(opening);

        PendingTurn recovered = pendingTurnStore != null
                ? pendingTurnStore.load(session.getSessionId())
                : null;
        if (recovered != null) {
            this.pendingTurn = recovered;
            initial = upsertMessage(initial, buildOptimisticUserMessage(recovered, initial.size()));
            dockErrorState.setValue(new DockError(
                    pendingRecoveryMessage,
                    DockErrorAction.RETRY_TURN,
                    0L
            ));
        }

        sessionState.setValue(session);
        messagesState.setValue(Collections.unmodifiableList(initial));
        ttsSpeechEvent.setValue(new TtsSpeechEvent(opening.getMessageId(), opening.getText()));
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

    public LiveData<TtsSpeechEvent> getTtsSpeechEvent() {
        return ttsSpeechEvent;
    }

    public void consumeTtsSpeechEvent() {
        ttsSpeechEvent.setValue(null);
    }

    public boolean isBusy() {
        DockMode mode = dockModeState.getValue();
        return uploadInFlight
                || turnInFlight
                || mode == DockMode.RECORDING
                || mode == DockMode.UPLOADING
                || mode == DockMode.WAITING_FOR_AI;
    }

    public void onRecordingStarted() {
        if (!uploadInFlight) {
            deletePendingWavFile();
        }
        if (!turnInFlight) {
            clearPendingTurn();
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
        dockErrorState.setValue(new DockError(errorMessage, DockErrorAction.NONE, 0L));
    }

    public void onPermissionDenied(@NonNull String message, boolean permanentlyDenied) {
        dockModeState.setValue(DockMode.IDLE);
        dockErrorState.setValue(new DockError(
                message,
                permanentlyDenied ? DockErrorAction.OPEN_SETTINGS : DockErrorAction.NONE,
                0L
        ));
    }

    /**
     * Uploads a validated WAV file to `/api/v1/stt/transcribe`, then chains directly into
     * idempotent `/api/v1/conversation/turn` submission.
     */
    public void uploadRecordedAudio(@NonNull File wavFile) {
        if (uploadInFlight || turnInFlight) {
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
        if (uploadInFlight || turnInFlight) {
            return;
        }
        ConversationSession session = sessionState.getValue();
        if (session == null || pendingWavFile == null || !pendingWavFile.exists()) {
            dockErrorState.setValue(new DockError(
                    "The previous recording is no longer available. Please record again.",
                    DockErrorAction.NONE,
                    0L
            ));
            return;
        }
        executeTranscriptionUpload(session.getSessionId(), pendingWavFile);
    }

    public void retryPendingTurn() {
        if (uploadInFlight || turnInFlight) {
            return;
        }
        if (pendingTurn == null) {
            dockErrorState.setValue(new DockError(
                    "No pending response to retry. Please record a new response.",
                    DockErrorAction.NONE,
                    0L
            ));
            return;
        }
        executeTurnSubmission(pendingTurn);
    }

    public void dismissErrorAndCleanup() {
        dockErrorState.setValue(null);
        if (!uploadInFlight) {
            deletePendingWavFile();
        }
        if (!turnInFlight) {
            clearPendingTurn();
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
                        beginTurnAfterTranscription(sessionId, result);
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
                                retryableFileExists ? DockErrorAction.RETRY_UPLOAD : DockErrorAction.NONE,
                                0L
                        ));
                    }
                }
        );
    }

    private void beginTurnAfterTranscription(
            @NonNull String sessionId,
            @NonNull TranscriptionResult sttResult
    ) {
        String clientTurnId = "turn_" + UUID.randomUUID();
        PendingTurn turn = new PendingTurn(
                sessionId,
                clientTurnId,
                sttResult.getTranscript(),
                sttResult.getDurationSec(),
                System.currentTimeMillis()
        );
        this.pendingTurn = turn;
        if (pendingTurnStore != null) {
            pendingTurnStore.save(turn);
        }

        List<ConversationMessage> current = messagesState.getValue();
        int nextSeq = current != null ? current.size() : 0;
        List<ConversationMessage> updated = upsertMessage(
                current,
                buildOptimisticUserMessage(turn, nextSeq)
        );
        messagesState.postValue(updated);

        executeTurnSubmission(turn);
    }

    private void executeTurnSubmission(@NonNull PendingTurn turn) {
        if (turnInFlight) {
            return;
        }
        turnInFlight = true;
        dockErrorState.postValue(null);
        dockModeState.postValue(DockMode.WAITING_FOR_AI);

        conversationRepository.submitConversationTurn(
                turn.getSessionId(),
                turn.getClientTurnId(),
                turn.getUserTranscript(),
                turn.getDurationSec(),
                new ConversationRepository.TurnCallback() {
                    @Override
                    public void onSuccess(@NonNull ConversationTurnResult result) {
                        turnInFlight = false;
                        clearPendingTurn();
                        if (cleared) {
                            return;
                        }

                        List<ConversationMessage> updated = upsertMessage(
                                messagesState.getValue(),
                                result.getUserMessage()
                        );
                        updated = upsertMessage(updated, result.getAiMessage());
                        messagesState.postValue(updated);

                        updateSessionTurnCount(result.getTurnCount(), result.getAiMessage().getText());
                        dockModeState.postValue(DockMode.IDLE);
                        ttsSpeechEvent.postValue(new TtsSpeechEvent(
                                result.getAiMessage().getMessageId(),
                                result.getAiMessage().getText()
                        ));
                    }

                    @Override
                    public void onError(
                            @NonNull ConversationRepository.TurnErrorType errorType,
                            @NonNull String errorMessage
                    ) {
                        turnInFlight = false;
                        if (cleared) {
                            return;
                        }
                        dockModeState.postValue(DockMode.IDLE);

                        if (errorType == ConversationRepository.TurnErrorType.IN_FLIGHT_409) {
                            // Preserve pendingTurn without auto-retrying in a tight loop
                            dockErrorState.postValue(new DockError(
                                    "Your response is still being processed by SpeakWise AI. Wait a few seconds, then tap Check Reply.",
                                    DockErrorAction.CHECK_IN_FLIGHT_TURN,
                                    IN_FLIGHT_409_COOLDOWN_MS
                            ));
                        } else if (errorType == ConversationRepository.TurnErrorType.SESSION_CLOSED_409
                                || errorType == ConversationRepository.TurnErrorType.NON_RETRYABLE) {
                            clearPendingTurn();
                            dockErrorState.postValue(new DockError(
                                    errorMessage,
                                    DockErrorAction.NONE,
                                    0L
                            ));
                        } else {
                            // Preserve pendingTurn + clientTurnId for safe idempotent retry
                            dockErrorState.postValue(new DockError(
                                    errorMessage,
                                    DockErrorAction.RETRY_TURN,
                                    0L
                            ));
                        }
                    }
                }
        );
    }

    private void updateSessionTurnCount(int newTurnCount, @NonNull String lastAiReply) {
        ConversationSession current = sessionState.getValue();
        if (current == null) {
            return;
        }
        String preview = lastAiReply.length() > 120 ? lastAiReply.substring(0, 120) : lastAiReply;
        ConversationSession updated = new ConversationSession(
                current.getSessionId(),
                current.getTopicId(),
                current.getTopicTitle(),
                current.getTopicCategory(),
                current.getLearningTier(),
                current.getStatus(),
                Math.max(current.getTurnCount(), newTurnCount),
                preview,
                current.getStartedAt(),
                System.currentTimeMillis(),
                current.getEndedAt()
        );
        sessionState.postValue(updated);
    }

    @NonNull
    public static ConversationMessage buildOptimisticUserMessage(
            @NonNull PendingTurn turn,
            int sequenceIndex
    ) {
        return new ConversationMessage(
                turn.getUserMessageId(),
                0,
                sequenceIndex,
                ConversationMessage.ROLE_USER,
                turn.getUserTranscript(),
                turn.getDurationSec(),
                turn.getCreatedAtMs()
        );
    }

    /**
     * Pure helper that replaces an existing message with the same {@code messageId} in-place,
     * or appends it if absent. Guarantees retries and optimistic-to-server reconciliation never
     * create duplicate user or AI bubbles.
     */
    @NonNull
    public static List<ConversationMessage> upsertMessage(
            @Nullable List<ConversationMessage> existing,
            @NonNull ConversationMessage incoming
    ) {
        List<ConversationMessage> updated = existing != null
                ? new ArrayList<>(existing)
                : new ArrayList<>();
        for (int i = 0; i < updated.size(); i++) {
            if (incoming.getMessageId().equals(updated.get(i).getMessageId())) {
                updated.set(i, incoming);
                return Collections.unmodifiableList(updated);
            }
        }
        updated.add(incoming);
        return Collections.unmodifiableList(updated);
    }

    private void deletePendingWavFile() {
        if (pendingWavFile != null) {
            WavAudioHelper.deleteQuietly(pendingWavFile);
            pendingWavFile = null;
        }
    }

    private void clearPendingTurn() {
        if (pendingTurn != null) {
            if (pendingTurnStore != null) {
                pendingTurnStore.clear(pendingTurn.getSessionId());
            }
            pendingTurn = null;
        }
    }

    @Override
    protected void onCleared() {
        super.onCleared();
        cleared = true;
        // Never delete WAV while upload/401-retry is still reading it
        if (!uploadInFlight) {
            deletePendingWavFile();
        }
        // Keep pendingTurn persisted in PendingTurnStore so process-death recovery works!
    }
}
