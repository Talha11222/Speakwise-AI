package com.talha.speakwiseai.ui.conversation;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;
import androidx.lifecycle.ViewModel;

import com.talha.speakwiseai.data.audio.WavAudioHelper;
import com.talha.speakwiseai.data.audio.WavAudioRecorder;
import com.talha.speakwiseai.data.local.PendingTurnStore;
import com.talha.speakwiseai.data.model.ConversationMessage;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.ConversationTurnResult;
import com.talha.speakwiseai.data.model.LoadedSessionResult;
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
 * process-death {@link PendingTurn} recovery, one-shot native TTS speech events,
 * and confirmed server-side session completion (`/api/v1/conversation/session/{id}/end`).
 */
public class ConversationViewModel extends ViewModel {

    public static final long IN_FLIGHT_409_COOLDOWN_MS = 3_000L;

    public enum DockMode {
        IDLE,
        RECORDING,
        UPLOADING,
        WAITING_FOR_AI,
        ENDING_SESSION,
        COMPLETED
    }

    public enum DockErrorAction {
        NONE,
        OPEN_SETTINGS,
        RETRY_UPLOAD,
        RETRY_TURN,
        CHECK_IN_FLIGHT_TURN,
        RETRY_END_SESSION
    }

    public enum EndSessionDecision {
        ALLOW,
        BLOCK_ALREADY_COMPLETED,
        BLOCK_END_IN_FLIGHT,
        BLOCK_BUSY,
        BLOCK_PENDING_TURN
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
    private String pendingUploadClientTurnId;
    @Nullable
    private PendingTurn pendingTurn;
    private boolean uploadInFlight = false;
    private boolean turnInFlight = false;
    private boolean endInFlight = false;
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

    public boolean isSessionCompleted() {
        ConversationSession session = sessionState.getValue();
        return (session != null && !session.isActive())
                || dockModeState.getValue() == DockMode.COMPLETED;
    }

    public boolean hasPendingTurn() {
        return pendingTurn != null;
    }

    @Nullable
    public PendingTurn getPendingTurn() {
        return pendingTurn;
    }

    @Nullable
    public String getPendingUploadClientTurnId() {
        return pendingUploadClientTurnId;
    }

    @NonNull
    public static String generateClientTurnId() {
        return "turn_" + UUID.randomUUID();
    }

    /**
     * Pure policy guard determining whether a new recording / turn submission is allowed.
     */
    public static boolean canStartNewTurn(
            boolean sessionCompleted,
            boolean busy,
            boolean endInFlight
    ) {
        return !sessionCompleted && !busy && !endInFlight;
    }

    /**
     * Pure policy guard determining whether an end-session request may proceed.
     * Protects against duplicate end requests, active recording/upload/AI turn,
     * and silently discarding an unresolved {@link PendingTurn}.
     */
    @NonNull
    public static EndSessionDecision evaluateEndSessionRequest(
            boolean sessionCompleted,
            boolean endInFlight,
            boolean busyWithTurnOrAudio,
            boolean hasPendingTurn
    ) {
        if (sessionCompleted) {
            return EndSessionDecision.BLOCK_ALREADY_COMPLETED;
        }
        if (endInFlight) {
            return EndSessionDecision.BLOCK_END_IN_FLIGHT;
        }
        if (busyWithTurnOrAudio) {
            return EndSessionDecision.BLOCK_BUSY;
        }
        if (hasPendingTurn) {
            return EndSessionDecision.BLOCK_PENDING_TURN;
        }
        return EndSessionDecision.ALLOW;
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

        if (session.isActive()) {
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
            dockModeState.setValue(DockMode.IDLE);
            ttsSpeechEvent.setValue(new TtsSpeechEvent(opening.getMessageId(), opening.getText()));
        } else {
            dockModeState.setValue(DockMode.COMPLETED);
        }

        sessionState.setValue(session);
        messagesState.setValue(Collections.unmodifiableList(initial));
    }

    /**
     * Pure-Java reconciliation result for opening an existing session from Firestore.
     */
    public static final class ResumeReconciliation {
        @NonNull
        private final List<ConversationMessage> messages;
        @Nullable
        private final PendingTurn pendingTurn;
        private final boolean inFlightOnServer;
        private final boolean shouldClearLocalStore;
        private final boolean shouldSaveToLocalStore;

        public ResumeReconciliation(
                @NonNull List<ConversationMessage> messages,
                @Nullable PendingTurn pendingTurn,
                boolean inFlightOnServer,
                boolean shouldClearLocalStore,
                boolean shouldSaveToLocalStore
        ) {
            this.messages = Collections.unmodifiableList(new ArrayList<>(messages));
            this.pendingTurn = pendingTurn;
            this.inFlightOnServer = inFlightOnServer;
            this.shouldClearLocalStore = shouldClearLocalStore;
            this.shouldSaveToLocalStore = shouldSaveToLocalStore;
        }

        @NonNull
        public List<ConversationMessage> getMessages() {
            return messages;
        }

        @Nullable
        public PendingTurn getPendingTurn() {
            return pendingTurn;
        }

        public boolean isInFlightOnServer() {
            return inFlightOnServer;
        }

        public boolean shouldClearLocalStore() {
            return shouldClearLocalStore;
        }

        public boolean shouldSaveToLocalStore() {
            return shouldSaveToLocalStore;
        }
    }

    /**
     * Pure-Java helper reconciling Firestore-loaded messages/turns with any locally persisted
     * {@link PendingTurn} from {@link PendingTurnStore}. Guarantees:
     * - Completed sessions never expose a retryable pending turn.
     * - Local pending turns already completed on the server are cleared cleanly.
     * - Unfinished local or Firestore turns preserve their exact {@code clientTurnId} without
     *   duplicating user messages and without automatic retries.
     */
    @NonNull
    public static ResumeReconciliation reconcilePendingTurnOnResume(
            @NonNull LoadedSessionResult loaded,
            @Nullable PendingTurn localPending
    ) {
        List<ConversationMessage> messages = new ArrayList<>(loaded.getMessages());
        if (!loaded.getSession().isActive()) {
            return new ResumeReconciliation(
                    messages,
                    null,
                    false,
                    localPending != null,
                    false
            );
        }

        PendingTurn effectiveLocal = localPending;
        boolean clearStaleLocal = false;
        if (effectiveLocal != null) {
            String expectedAiId = effectiveLocal.getClientTurnId() + "_ai";
            for (ConversationMessage m : messages) {
                if (expectedAiId.equals(m.getMessageId())) {
                    // Backend already completed this turn before process death
                    effectiveLocal = null;
                    clearStaleLocal = true;
                    break;
                }
            }
        }

        PendingTurn firestorePending = loaded.getRecoverableFirestoreTurn();
        if (effectiveLocal != null) {
            List<ConversationMessage> merged = upsertMessage(
                    messages,
                    buildOptimisticUserMessage(effectiveLocal, messages.size())
            );
            boolean sameTurnInFlight = firestorePending != null
                    && effectiveLocal.getClientTurnId().equals(firestorePending.getClientTurnId())
                    && loaded.isRecoverableTurnInFlight();
            return new ResumeReconciliation(
                    merged,
                    effectiveLocal,
                    sameTurnInFlight,
                    false,
                    false
            );
        }

        if (firestorePending != null) {
            List<ConversationMessage> merged = upsertMessage(
                    messages,
                    buildOptimisticUserMessage(firestorePending, messages.size())
            );
            return new ResumeReconciliation(
                    merged,
                    firestorePending,
                    loaded.isRecoverableTurnInFlight(),
                    false,
                    true
            );
        }

        return new ResumeReconciliation(
                messages,
                null,
                false,
                clearStaleLocal,
                false
        );
    }

    /**
     * Idempotent initialization for an existing ACTIVE or COMPLETED session opened from
     * Session History. Never auto-speaks old opening or prior AI messages; preserves normal
     * TTS auto-speech for newly received AI replies in active sessions and manual Listen replay.
     */
    public void initializeFromExistingSession(
            @NonNull LoadedSessionResult loaded,
            @NonNull String pendingRecoveryMessage,
            @NonNull String inFlightWaitingMessage
    ) {
        if (isInitialized()) {
            return;
        }
        ConversationSession session = loaded.getSession();
        PendingTurn localPending = pendingTurnStore != null
                ? pendingTurnStore.load(session.getSessionId())
                : null;

        ResumeReconciliation reconciled = reconcilePendingTurnOnResume(loaded, localPending);
        if (reconciled.shouldClearLocalStore() && pendingTurnStore != null) {
            pendingTurnStore.clear(session.getSessionId());
        }
        if (reconciled.shouldSaveToLocalStore()
                && reconciled.getPendingTurn() != null
                && pendingTurnStore != null) {
            pendingTurnStore.save(reconciled.getPendingTurn());
        }

        this.pendingTurn = reconciled.getPendingTurn();
        if (!session.isActive()) {
            dockModeState.setValue(DockMode.COMPLETED);
            dockErrorState.setValue(null);
        } else {
            dockModeState.setValue(DockMode.IDLE);
            if (reconciled.getPendingTurn() != null) {
                if (reconciled.isInFlightOnServer()) {
                    dockErrorState.setValue(new DockError(
                            inFlightWaitingMessage,
                            DockErrorAction.CHECK_IN_FLIGHT_TURN,
                            IN_FLIGHT_409_COOLDOWN_MS
                    ));
                } else {
                    dockErrorState.setValue(new DockError(
                            pendingRecoveryMessage,
                            DockErrorAction.RETRY_TURN,
                            0L
                    ));
                }
            }
        }

        sessionState.setValue(session);
        messagesState.setValue(reconciled.getMessages());
        // Intentionally do NOT emit ttsSpeechEvent when opening an existing session.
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

    public boolean isBusyWithTurnOrAudio() {
        DockMode mode = dockModeState.getValue();
        return uploadInFlight
                || turnInFlight
                || mode == DockMode.RECORDING
                || mode == DockMode.UPLOADING
                || mode == DockMode.WAITING_FOR_AI;
    }

    public boolean isBusy() {
        return isBusyWithTurnOrAudio()
                || endInFlight
                || dockModeState.getValue() == DockMode.ENDING_SESSION;
    }

    public boolean canStartRecording() {
        return canStartNewTurn(isSessionCompleted(), isBusyWithTurnOrAudio(), endInFlight);
    }

    public void onRecordingStarted() {
        if (!canStartRecording()) {
            return;
        }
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
        if (!isSessionCompleted() && !endInFlight) {
            dockModeState.setValue(DockMode.IDLE);
        }
    }

    public void onRecordingFailed(@NonNull String errorMessage) {
        elapsedRecordingMsState.setValue(0L);
        if (!isSessionCompleted() && !endInFlight) {
            dockModeState.setValue(DockMode.IDLE);
        }
        dockErrorState.setValue(new DockError(errorMessage, DockErrorAction.NONE, 0L));
    }

    public void onPermissionDenied(@NonNull String message, boolean permanentlyDenied) {
        if (!isSessionCompleted() && !endInFlight) {
            dockModeState.setValue(DockMode.IDLE);
        }
        dockErrorState.setValue(new DockError(
                message,
                permanentlyDenied ? DockErrorAction.OPEN_SETTINGS : DockErrorAction.NONE,
                0L
        ));
    }

    /**
     * Generates a stable {@code clientTurnId} before uploading a validated WAV file to
     * `/api/v1/stt/transcribe`, then chains directly into idempotent `/api/v1/conversation/turn`
     * submission using the exact same {@code clientTurnId}.
     */
    public void uploadRecordedAudio(@NonNull File wavFile) {
        if (isSessionCompleted() || uploadInFlight || turnInFlight || endInFlight) {
            WavAudioRecorder.unmarkFileInUse(wavFile);
            WavAudioHelper.deleteQuietly(wavFile);
            return;
        }
        ConversationSession session = sessionState.getValue();
        if (session == null || !session.isActive()) {
            WavAudioRecorder.unmarkFileInUse(wavFile);
            WavAudioHelper.deleteQuietly(wavFile);
            onRecordingFailed("Active session is unavailable. Please reopen the topic.");
            return;
        }

        if (pendingWavFile != null && !pendingWavFile.equals(wavFile)) {
            WavAudioRecorder.unmarkFileInUse(pendingWavFile);
            WavAudioHelper.deleteQuietly(pendingWavFile);
        }
        pendingWavFile = wavFile;
        WavAudioRecorder.markFileInUse(wavFile);
        pendingUploadClientTurnId = generateClientTurnId();
        executeTranscriptionUpload(session.getSessionId(), pendingUploadClientTurnId, wavFile);
    }

    public void retryPendingUpload() {
        if (isSessionCompleted() || uploadInFlight || turnInFlight || endInFlight) {
            return;
        }
        ConversationSession session = sessionState.getValue();
        if (session == null || !session.isActive() || pendingWavFile == null || !pendingWavFile.exists()) {
            pendingUploadClientTurnId = null;
            dockErrorState.setValue(new DockError(
                    "The previous recording is no longer available. Please record again.",
                    DockErrorAction.NONE,
                    0L
            ));
            return;
        }
        if (pendingUploadClientTurnId == null || pendingUploadClientTurnId.trim().isEmpty()) {
            pendingUploadClientTurnId = generateClientTurnId();
        }
        executeTranscriptionUpload(session.getSessionId(), pendingUploadClientTurnId, pendingWavFile);
    }

    public void retryPendingTurn() {
        if (isSessionCompleted() || uploadInFlight || turnInFlight || endInFlight) {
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

    /**
     * Evaluates safety guards and, if allowed, sends `POST /api/v1/conversation/session/{id}/end`.
     * Never discards an unfinished {@link PendingTurn}; never marks the session completed locally
     * before the backend confirms success.
     */
    @NonNull
    public EndSessionDecision requestEndSession() {
        EndSessionDecision decision = evaluateEndSessionRequest(
                isSessionCompleted(),
                endInFlight,
                isBusyWithTurnOrAudio(),
                hasPendingTurn()
        );
        if (decision == EndSessionDecision.BLOCK_PENDING_TURN) {
            dockErrorState.setValue(new DockError(
                    "You have an unfinished response waiting for SpeakWise AI. Please retry or dismiss it before ending this session.",
                    DockErrorAction.RETRY_TURN,
                    0L
            ));
            return decision;
        }
        if (decision != EndSessionDecision.ALLOW) {
            return decision;
        }

        ConversationSession current = sessionState.getValue();
        if (current == null) {
            return EndSessionDecision.BLOCK_ALREADY_COMPLETED;
        }

        endInFlight = true;
        dockErrorState.setValue(null);
        dockModeState.setValue(DockMode.ENDING_SESSION);

        conversationRepository.endSession(
                current.getSessionId(),
                new ConversationRepository.EndSessionCallback() {
                    @Override
                    public void onSuccess(@NonNull ConversationSession endedSession) {
                        endInFlight = false;
                        // Safe to clear store now: pendingTurn was verified null and backend confirmed COMPLETED
                        if (pendingTurnStore != null) {
                            pendingTurnStore.clear(endedSession.getSessionId());
                        }
                        if (!uploadInFlight) {
                            deletePendingWavFile();
                        }
                        if (cleared) {
                            return;
                        }
                        sessionState.postValue(endedSession);
                        dockModeState.postValue(DockMode.COMPLETED);
                    }

                    @Override
                    public void onError(@NonNull String errorMessage) {
                        endInFlight = false;
                        if (cleared) {
                            return;
                        }
                        // Preserve ACTIVE session state; never mark completed locally on error
                        dockModeState.postValue(DockMode.IDLE);
                        dockErrorState.postValue(new DockError(
                                errorMessage,
                                DockErrorAction.RETRY_END_SESSION,
                                0L
                        ));
                    }
                }
        );
        return EndSessionDecision.ALLOW;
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

    private void executeTranscriptionUpload(
            @NonNull String sessionId,
            @NonNull String clientTurnId,
            @NonNull File wavFile
    ) {
        uploadInFlight = true;
        dockErrorState.setValue(null);
        elapsedRecordingMsState.setValue(0L);
        dockModeState.setValue(DockMode.UPLOADING);

        conversationRepository.transcribeAudio(
                sessionId,
                clientTurnId,
                wavFile,
                new ConversationRepository.TranscribeCallback() {
                    @Override
                    public void onSuccess(@NonNull TranscriptionResult result) {
                        uploadInFlight = false;
                        // Upload finished; safe to delete temporary WAV file now
                        WavAudioRecorder.unmarkFileInUse(wavFile);
                        WavAudioHelper.deleteQuietly(wavFile);
                        if (wavFile.equals(pendingWavFile)) {
                            pendingWavFile = null;
                            pendingUploadClientTurnId = null;
                        }
                        if (cleared || isSessionCompleted()) {
                            return;
                        }
                        beginTurnAfterTranscription(sessionId, clientTurnId, result);
                    }

                    @Override
                    public void onError(@NonNull String errorMessage) {
                        uploadInFlight = false;
                        if (cleared) {
                            WavAudioRecorder.unmarkFileInUse(wavFile);
                            WavAudioHelper.deleteQuietly(wavFile);
                            if (wavFile.equals(pendingWavFile)) {
                                pendingWavFile = null;
                                pendingUploadClientTurnId = null;
                            }
                            return;
                        }
                        boolean retryableFileExists = wavFile.exists() && wavFile.length() > 0;
                        if (!retryableFileExists) {
                            pendingUploadClientTurnId = null;
                        }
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
            @NonNull String clientTurnId,
            @NonNull TranscriptionResult sttResult
    ) {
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
        if (turnInFlight || isSessionCompleted() || endInFlight) {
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

                        if (errorType == ConversationRepository.TurnErrorType.IN_FLIGHT_409) {
                            dockModeState.postValue(DockMode.IDLE);
                            dockErrorState.postValue(new DockError(
                                    "Your response is still being processed by SpeakWise AI. Wait a few seconds, then tap Check Reply.",
                                    DockErrorAction.CHECK_IN_FLIGHT_TURN,
                                    IN_FLIGHT_409_COOLDOWN_MS
                            ));
                        } else if (errorType == ConversationRepository.TurnErrorType.SESSION_CLOSED_409) {
                            clearPendingTurn();
                            markSessionCompletedFromServerClosedConflict();
                            dockModeState.postValue(DockMode.COMPLETED);
                            dockErrorState.postValue(new DockError(
                                    errorMessage,
                                    DockErrorAction.NONE,
                                    0L
                            ));
                        } else if (errorType == ConversationRepository.TurnErrorType.NON_RETRYABLE) {
                            clearPendingTurn();
                            dockModeState.postValue(DockMode.IDLE);
                            dockErrorState.postValue(new DockError(
                                    errorMessage,
                                    DockErrorAction.NONE,
                                    0L
                            ));
                        } else {
                            dockModeState.postValue(DockMode.IDLE);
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

    private void markSessionCompletedFromServerClosedConflict() {
        ConversationSession current = sessionState.getValue();
        if (current == null || !current.isActive()) {
            return;
        }
        long now = System.currentTimeMillis();
        sessionState.postValue(new ConversationSession(
                current.getSessionId(),
                current.getTopicId(),
                current.getTopicTitle(),
                current.getTopicCategory(),
                current.getLearningTier(),
                "COMPLETED",
                current.getTurnCount(),
                current.getLastMessagePreview(),
                current.getStartedAt(),
                now,
                current.getEndedAt() > 0 ? current.getEndedAt() : now
        ));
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
     * or appends it if absent.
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
            WavAudioRecorder.unmarkFileInUse(pendingWavFile);
            WavAudioHelper.deleteQuietly(pendingWavFile);
            pendingWavFile = null;
        }
        pendingUploadClientTurnId = null;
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
        if (!uploadInFlight) {
            deletePendingWavFile();
        }
    }
}
