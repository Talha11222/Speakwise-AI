package com.talha.speakwiseai.ui.assessment;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;
import androidx.lifecycle.ViewModel;

import com.talha.speakwiseai.data.remote.api.dto.AssessmentReportResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.AssessmentStatusResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.AssessmentTriggerResponseDto;
import com.talha.speakwiseai.data.repository.AssessmentRepository;
import com.talha.speakwiseai.data.repository.AssessmentRepository.AssessmentErrorKind;
import com.talha.speakwiseai.data.repository.AssessmentRepository.AssessmentResult;
import com.talha.speakwiseai.data.repository.AssessmentRepository.RequestHandle;

import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;

/**
 * ViewModel managing speaking-assessment lifecycle state, explicit user-triggered generation,
 * bounded lifecycle-aware status polling, completed report retrieval, and process-death reload.
 *
 * Holds zero Activity/Context references. Uses a single cancellable {@link PollingScheduler}
 * (backed by a single-thread daemon {@link ScheduledExecutorService} by default) so polling
 * runs every ~3 seconds while active, stops immediately when inactive or cleared, and never
 * polls indefinitely.
 */
public class AssessmentReportViewModel extends ViewModel {

    public static final long DEFAULT_POLL_INTERVAL_MS = 3_000L;
    public static final int DEFAULT_MAX_POLL_ATTEMPTS = 20;
    public static final int DEFAULT_MAX_BACKEND_ATTEMPTS = 3;

    public enum State {
        IDLE,
        LOADING,
        PENDING,
        PROCESSING,
        COMPLETED,
        FAILED,
        ERROR
    }

    public interface CancellableTask {
        void cancel();
    }

    public interface PollingScheduler {
        @NonNull
        CancellableTask schedule(long delayMs, @NonNull Runnable task);

        void shutdown();
    }

    private static final class ExecutorPollingScheduler implements PollingScheduler {
        private final ScheduledExecutorService executor =
                Executors.newSingleThreadScheduledExecutor(r -> {
                    Thread t = new Thread(r, "speakwise-assessment-poll");
                    t.setDaemon(true);
                    return t;
                });

        @NonNull
        @Override
        public CancellableTask schedule(long delayMs, @NonNull Runnable task) {
            if (executor.isShutdown()) {
                return () -> {};
            }
            ScheduledFuture<?> future = executor.schedule(task, delayMs, TimeUnit.MILLISECONDS);
            return () -> future.cancel(false);
        }

        @Override
        public void shutdown() {
            executor.shutdownNow();
        }
    }

    /**
     * Immutable UI state snapshot for the assessment report flow.
     */
    public static final class UiState {
        @NonNull
        private final State state;
        @Nullable
        private final String sessionId;
        @Nullable
        private final String progressStage;
        private final int attemptCount;
        @Nullable
        private final AssessmentReportResponseDto report;
        @Nullable
        private final String errorMessage;
        @Nullable
        private final String lastErrorCode;
        private final int httpStatusCode;
        private final boolean canGenerate;
        private final boolean canRetry;
        private final boolean pollingExhausted;
        private final boolean triggerInFlight;

        public UiState(
                @NonNull State state,
                @Nullable String sessionId,
                @Nullable String progressStage,
                int attemptCount,
                @Nullable AssessmentReportResponseDto report,
                @Nullable String errorMessage,
                @Nullable String lastErrorCode,
                int httpStatusCode,
                boolean canGenerate,
                boolean canRetry,
                boolean pollingExhausted,
                boolean triggerInFlight
        ) {
            this.state = state;
            this.sessionId = sessionId;
            this.progressStage = progressStage;
            this.attemptCount = attemptCount;
            this.report = report;
            this.errorMessage = errorMessage;
            this.lastErrorCode = lastErrorCode;
            this.httpStatusCode = httpStatusCode;
            this.canGenerate = canGenerate;
            this.canRetry = canRetry;
            this.pollingExhausted = pollingExhausted;
            this.triggerInFlight = triggerInFlight;
        }

        @NonNull
        public static UiState initial() {
            return new UiState(
                    State.IDLE, null, null, 0, null, null, null, 0,
                    false, false, false, false
            );
        }

        @NonNull
        public State getState() {
            return state;
        }

        @Nullable
        public String getSessionId() {
            return sessionId;
        }

        @Nullable
        public String getProgressStage() {
            return progressStage;
        }

        public int getAttemptCount() {
            return attemptCount;
        }

        @Nullable
        public AssessmentReportResponseDto getReport() {
            return report;
        }

        @Nullable
        public String getErrorMessage() {
            return errorMessage;
        }

        @Nullable
        public String getLastErrorCode() {
            return lastErrorCode;
        }

        public int getHttpStatusCode() {
            return httpStatusCode;
        }

        public boolean isCanGenerate() {
            return canGenerate;
        }

        public boolean isCanRetry() {
            return canRetry;
        }

        public boolean isPollingExhausted() {
            return pollingExhausted;
        }

        public boolean isTriggerInFlight() {
            return triggerInFlight;
        }
    }

    private final AssessmentRepository repository;
    private final PollingScheduler scheduler;
    private final long pollIntervalMs;
    private final int maxPollAttempts;

    private final MutableLiveData<UiState> uiStateLiveData = new MutableLiveData<>();
    private final Object stateLock = new Object();

    private volatile UiState currentState = UiState.initial();
    @Nullable
    private String activeSessionId;
    private boolean screenActive = false;
    private boolean triggerInFlight = false;
    private boolean requestInFlight = false;
    private int pollAttemptCount = 0;

    @Nullable
    private CancellableTask scheduledPollTask;
    @Nullable
    private RequestHandle activeRequestHandle;

    public AssessmentReportViewModel() {
        this(
                new AssessmentRepository(),
                new ExecutorPollingScheduler(),
                DEFAULT_POLL_INTERVAL_MS,
                DEFAULT_MAX_POLL_ATTEMPTS
        );
    }

    public AssessmentReportViewModel(
            @NonNull AssessmentRepository repository,
            @NonNull PollingScheduler scheduler,
            long pollIntervalMs,
            int maxPollAttempts
    ) {
        this.repository = repository;
        this.scheduler = scheduler;
        this.pollIntervalMs = Math.max(50L, pollIntervalMs);
        this.maxPollAttempts = Math.max(1, maxPollAttempts);
        publishState(UiState.initial());
    }

    @NonNull
    public LiveData<UiState> getUiState() {
        return uiStateLiveData;
    }

    @NonNull
    public UiState getCurrentState() {
        return currentState;
    }

    /**
     * Binds or restores the assessment session by ID (including after process death)
     * and queries its current status from the backend without auto-triggering generation.
     */
    public void bindSession(@NonNull String sessionId) {
        String cleanId = sessionId.trim();
        if (cleanId.isEmpty()) {
            publishState(new UiState(
                    State.ERROR, null, null, 0, null,
                    "Session ID is missing.", null, 0,
                    false, false, false, false
            ));
            return;
        }

        synchronized (stateLock) {
            if (cleanId.equals(activeSessionId)
                    && currentState.getState() == State.COMPLETED
                    && currentState.getReport() != null) {
                return;
            }
            cancelPendingWorkLocked();
            activeSessionId = cleanId;
            pollAttemptCount = 0;
            triggerInFlight = false;
            requestInFlight = false;
        }
        refreshStatus();
    }

    /**
     * Called when the observing screen becomes active (e.g., Activity onStart/onResume).
     */
    public void onScreenActive() {
        synchronized (stateLock) {
            screenActive = true;
            State st = currentState.getState();
            if ((st == State.PENDING || st == State.PROCESSING)
                    && !currentState.isPollingExhausted()
                    && scheduledPollTask == null
                    && !requestInFlight) {
                scheduleNextPollLocked();
            }
        }
    }

    /**
     * Called when the observing screen becomes inactive (e.g., Activity onStop).
     * Immediately cancels any scheduled automatic poll.
     */
    public void onScreenInactive() {
        synchronized (stateLock) {
            screenActive = false;
            cancelScheduledPollLocked();
        }
    }

    /**
     * Explicitly triggers assessment generation (or retry after FAILED) for the bound session.
     * Prevents duplicate triggers while a POST request is already in flight.
     */
    public void triggerAssessment() {
        final String sessionId;
        synchronized (stateLock) {
            if (activeSessionId == null || activeSessionId.isEmpty()) {
                return;
            }
            if (triggerInFlight) {
                return;
            }
            cancelPendingWorkLocked();
            sessionId = activeSessionId;
            triggerInFlight = true;
            requestInFlight = true;
            pollAttemptCount = 0;
        }

        publishState(new UiState(
                State.LOADING, sessionId, "QUEUED", currentState.getAttemptCount(),
                null, null, null, 0,
                false, false, false, true
        ));

        RequestHandle handle = repository.requestSessionAssessment(
                sessionId,
                result -> handleTriggerResult(sessionId, result)
        );
        synchronized (stateLock) {
            if (sessionId.equals(activeSessionId)) {
                activeRequestHandle = handle;
            } else {
                handle.cancel();
            }
        }
    }

    /**
     * Manually refreshes assessment status (also resets automatic polling exhaustion).
     */
    public void refreshStatus() {
        final String sessionId;
        synchronized (stateLock) {
            if (activeSessionId == null || activeSessionId.isEmpty()) {
                return;
            }
            if (triggerInFlight) {
                return;
            }
            cancelPendingWorkLocked();
            sessionId = activeSessionId;
            pollAttemptCount = 0;
            requestInFlight = true;
        }

        publishState(new UiState(
                State.LOADING, sessionId, currentState.getProgressStage(),
                currentState.getAttemptCount(), currentState.getReport(),
                null, null, 0,
                false, false, false, false
        ));

        fetchStatusInternal(sessionId, false);
    }

    private void fetchStatusInternal(@NonNull String sessionId, boolean isPollTick) {
        RequestHandle handle = repository.getAssessmentStatus(
                sessionId,
                result -> handleStatusResult(sessionId, result, isPollTick)
        );
        synchronized (stateLock) {
            if (sessionId.equals(activeSessionId)) {
                activeRequestHandle = handle;
            } else {
                handle.cancel();
            }
        }
    }

    private void handleTriggerResult(
            @NonNull String sessionId,
            @NonNull AssessmentResult<AssessmentTriggerResponseDto> result
    ) {
        synchronized (stateLock) {
            if (!sessionId.equals(activeSessionId)) {
                return;
            }
            triggerInFlight = false;
            requestInFlight = false;
            activeRequestHandle = null;
        }

        if (!result.isSuccess() || result.getData() == null) {
            handleErrorResult(sessionId, result);
            return;
        }

        AssessmentTriggerResponseDto dto = result.getData();
        String status = dto.getStatus() != null ? dto.getStatus() : "";
        String stage = dto.getProgressStage();
        int attempts = dto.getAttemptCount();

        if ("COMPLETED".equals(status)) {
            fetchCompletedReport(sessionId, attempts);
            return;
        }
        if ("FAILED".equals(status)) {
            boolean retryable = attempts < DEFAULT_MAX_BACKEND_ATTEMPTS;
            publishState(new UiState(
                    State.FAILED, sessionId, stage, attempts, null,
                    "Assessment failed. Please try again.", null, result.getHttpStatusCode(),
                    false, retryable, false, false
            ));
            return;
        }

        State nextState = "PROCESSING".equals(status) ? State.PROCESSING : State.PENDING;
        publishState(new UiState(
                nextState, sessionId, stage, attempts, null,
                null, null, result.getHttpStatusCode(),
                false, false, false, false
        ));
        synchronized (stateLock) {
            if (screenActive && sessionId.equals(activeSessionId)) {
                scheduleNextPollLocked();
            }
        }
    }

    private void handleStatusResult(
            @NonNull String sessionId,
            @NonNull AssessmentResult<AssessmentStatusResponseDto> result,
            boolean isPollTick
    ) {
        synchronized (stateLock) {
            if (!sessionId.equals(activeSessionId)) {
                return;
            }
            requestInFlight = false;
            activeRequestHandle = null;
        }

        if (!result.isSuccess() || result.getData() == null) {
            if (result.getErrorKind() == AssessmentErrorKind.NOT_FOUND_404) {
                // Assessment does not exist yet: expose explicit Generate action (never auto-POST).
                publishState(new UiState(
                        State.IDLE, sessionId, null, 0, null,
                        null, null, 404,
                        true, false, false, false
                ));
                return;
            }
            handleErrorResult(sessionId, result);
            return;
        }

        AssessmentStatusResponseDto dto = result.getData();
        String status = dto.getStatus() != null ? dto.getStatus() : "";
        String stage = dto.getProgressStage();
        int attempts = dto.getAttemptCount();

        if ("COMPLETED".equals(status)) {
            fetchCompletedReport(sessionId, attempts);
            return;
        }
        if ("FAILED".equals(status)) {
            String errCode = dto.getLastErrorCode();
            boolean retryable = attempts < DEFAULT_MAX_BACKEND_ATTEMPTS
                    && !"MAX_ATTEMPTS_EXCEEDED".equals(errCode);
            String msg = retryable
                    ? "Assessment did not complete. Tap Retry to try again."
                    : "Assessment failed and reached the maximum number of attempts.";
            publishState(new UiState(
                    State.FAILED, sessionId, stage, attempts, null,
                    msg, errCode, result.getHttpStatusCode(),
                    false, retryable, false, false
            ));
            return;
        }

        State nextState = "PROCESSING".equals(status) ? State.PROCESSING : State.PENDING;
        boolean exhausted;
        synchronized (stateLock) {
            if (isPollTick) {
                pollAttemptCount++;
            }
            exhausted = pollAttemptCount >= maxPollAttempts;
            publishState(new UiState(
                    nextState, sessionId, stage, attempts, null,
                    null, null, result.getHttpStatusCode(),
                    false, false, exhausted, false
            ));
            if (!exhausted && screenActive && sessionId.equals(activeSessionId)) {
                scheduleNextPollLocked();
            }
        }
    }

    private void fetchCompletedReport(@NonNull String sessionId, int attempts) {
        synchronized (stateLock) {
            if (!sessionId.equals(activeSessionId)) {
                return;
            }
            cancelScheduledPollLocked();
            requestInFlight = true;
        }

        publishState(new UiState(
                State.LOADING, sessionId, "DONE", attempts, null,
                null, null, 0,
                false, false, false, false
        ));

        RequestHandle handle = repository.getAssessmentReport(
                sessionId,
                result -> handleReportResult(sessionId, attempts, result)
        );
        synchronized (stateLock) {
            if (sessionId.equals(activeSessionId)) {
                activeRequestHandle = handle;
            } else {
                handle.cancel();
            }
        }
    }

    private void handleReportResult(
            @NonNull String sessionId,
            int attempts,
            @NonNull AssessmentResult<AssessmentReportResponseDto> result
    ) {
        synchronized (stateLock) {
            if (!sessionId.equals(activeSessionId)) {
                return;
            }
            requestInFlight = false;
            activeRequestHandle = null;
        }

        if (!result.isSuccess() || result.getData() == null) {
            if (result.getErrorKind() == AssessmentErrorKind.CONFLICT_NOT_READY_409) {
                // Report not ready yet; fall back cleanly to status check
                refreshStatus();
                return;
            }
            handleErrorResult(sessionId, result);
            return;
        }

        publishState(new UiState(
                State.COMPLETED, sessionId, "DONE", attempts, result.getData(),
                null, null, result.getHttpStatusCode(),
                false, false, false, false
        ));
    }

    private void handleErrorResult(
            @NonNull String sessionId,
            @NonNull AssessmentResult<?> result
    ) {
        AssessmentErrorKind kind = result.getErrorKind();
        String message = result.getMessage() != null
                ? result.getMessage()
                : "Unable to load assessment right now.";

        if (kind == AssessmentErrorKind.CONFLICT_MAX_ATTEMPTS_409) {
            publishState(new UiState(
                    State.FAILED, sessionId, "FAILED", DEFAULT_MAX_BACKEND_ATTEMPTS, null,
                    message, "MAX_ATTEMPTS_EXCEEDED", result.getHttpStatusCode(),
                    false, false, false, false
            ));
            return;
        }
        if (kind == AssessmentErrorKind.CONFLICT_FAILED_409) {
            publishState(new UiState(
                    State.FAILED, sessionId, "FAILED", currentState.getAttemptCount(), null,
                    message, null, result.getHttpStatusCode(),
                    false, true, false, false
            ));
            return;
        }

        boolean canRetry = kind != AssessmentErrorKind.UNAUTHORIZED_401
                && kind != AssessmentErrorKind.FORBIDDEN_403
                && kind != AssessmentErrorKind.UNPROCESSABLE_422;

        publishState(new UiState(
                State.ERROR, sessionId, currentState.getProgressStage(),
                currentState.getAttemptCount(), null,
                message, null, result.getHttpStatusCode(),
                false, canRetry, false, false
        ));
    }

    private void scheduleNextPollLocked() {
        if (scheduledPollTask != null || !screenActive || activeSessionId == null) {
            return;
        }
        final String targetSessionId = activeSessionId;
        scheduledPollTask = scheduler.schedule(pollIntervalMs, () -> {
            synchronized (stateLock) {
                scheduledPollTask = null;
                if (!screenActive
                        || !targetSessionId.equals(activeSessionId)
                        || requestInFlight
                        || triggerInFlight) {
                    return;
                }
                requestInFlight = true;
            }
            fetchStatusInternal(targetSessionId, true);
        });
    }

    private void cancelScheduledPollLocked() {
        if (scheduledPollTask != null) {
            scheduledPollTask.cancel();
            scheduledPollTask = null;
        }
    }

    private void cancelPendingWorkLocked() {
        cancelScheduledPollLocked();
        if (activeRequestHandle != null) {
            activeRequestHandle.cancel();
            activeRequestHandle = null;
        }
    }

    private void publishState(@NonNull UiState next) {
        currentState = next;
        try {
            uiStateLiveData.postValue(next);
        } catch (RuntimeException ignored) {
            // In plain JVM unit tests without Android main Looper mocks, postValue may throw.
        }
    }

    @Override
    protected void onCleared() {
        synchronized (stateLock) {
            screenActive = false;
            cancelPendingWorkLocked();
        }
        scheduler.shutdown();
        super.onCleared();
    }
}
