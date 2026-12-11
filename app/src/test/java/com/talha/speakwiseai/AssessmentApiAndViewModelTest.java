package com.talha.speakwiseai;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import androidx.annotation.NonNull;

import com.talha.speakwiseai.data.remote.api.ApiClient;
import com.talha.speakwiseai.data.remote.api.FirebaseAuthInterceptor;
import com.talha.speakwiseai.data.remote.api.SpeakWiseApiService;
import com.talha.speakwiseai.data.remote.api.dto.AssessmentReportResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.DimensionResultDto;
import com.talha.speakwiseai.data.repository.AssessmentRepository;
import com.talha.speakwiseai.ui.assessment.AssessmentReportViewModel;
import com.talha.speakwiseai.ui.assessment.AssessmentReportViewModel.CancellableTask;
import com.talha.speakwiseai.ui.assessment.AssessmentReportViewModel.PollingScheduler;
import com.talha.speakwiseai.ui.assessment.AssessmentReportViewModel.State;
import com.talha.speakwiseai.ui.assessment.AssessmentReportViewModel.UiState;

import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;

import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.RecordedRequest;
import okhttp3.mockwebserver.SocketPolicy;

/**
 * Mission 3.5.3 JVM unit tests covering Assessment DTOs, Retrofit endpoints,
 * {@link AssessmentRepository}, and {@link AssessmentReportViewModel} state machine,
 * bounded polling, cancellation, error handling, and process-death reload.
 */
public class AssessmentApiAndViewModelTest {

    private static final String TRIGGER_PENDING_JSON = "{"
            + "\"assessment_id\":\"sess_100\","
            + "\"session_id\":\"sess_100\","
            + "\"status\":\"PENDING\","
            + "\"progress_stage\":\"QUEUED\","
            + "\"attempt_count\":0,"
            + "\"idempotent_replay\":false,"
            + "\"requested_at\":1765000000000,"
            + "\"updated_at\":1765000000000"
            + "}";

    private static final String STATUS_PENDING_JSON = "{"
            + "\"assessment_id\":\"sess_100\","
            + "\"session_id\":\"sess_100\","
            + "\"status\":\"PENDING\","
            + "\"progress_stage\":\"QUEUED\","
            + "\"attempt_count\":0,"
            + "\"requested_at\":1765000000000,"
            + "\"started_at\":0,"
            + "\"completed_at\":0,"
            + "\"updated_at\":1765000001000,"
            + "\"last_error_code\":null,"
            + "\"last_error_at\":0"
            + "}";

    private static final String STATUS_PROCESSING_JSON = "{"
            + "\"assessment_id\":\"sess_100\","
            + "\"session_id\":\"sess_100\","
            + "\"status\":\"PROCESSING\","
            + "\"progress_stage\":\"EVALUATING\","
            + "\"attempt_count\":1,"
            + "\"requested_at\":1765000000000,"
            + "\"started_at\":1765000002000,"
            + "\"completed_at\":0,"
            + "\"updated_at\":1765000003000,"
            + "\"last_error_code\":null,"
            + "\"last_error_at\":0"
            + "}";

    private static final String STATUS_COMPLETED_JSON = "{"
            + "\"assessment_id\":\"sess_100\","
            + "\"session_id\":\"sess_100\","
            + "\"status\":\"COMPLETED\","
            + "\"progress_stage\":\"DONE\","
            + "\"attempt_count\":1,"
            + "\"requested_at\":1765000000000,"
            + "\"started_at\":1765000002000,"
            + "\"completed_at\":1765000010000,"
            + "\"updated_at\":1765000010000,"
            + "\"last_error_code\":null,"
            + "\"last_error_at\":0"
            + "}";

    private static final String STATUS_FAILED_RETRYABLE_JSON = "{"
            + "\"assessment_id\":\"sess_100\","
            + "\"session_id\":\"sess_100\","
            + "\"status\":\"FAILED\","
            + "\"progress_stage\":\"FAILED\","
            + "\"attempt_count\":1,"
            + "\"requested_at\":1765000000000,"
            + "\"started_at\":1765000002000,"
            + "\"completed_at\":0,"
            + "\"updated_at\":1765000005000,"
            + "\"last_error_code\":\"RUNNER_RUNTIMEERROR\","
            + "\"last_error_at\":1765000005000"
            + "}";

    private static final String REPORT_COMPLETED_JSON = "{"
            + "\"assessment_id\":\"sess_100\","
            + "\"session_id\":\"sess_100\","
            + "\"status\":\"COMPLETED\","
            + "\"schema_version\":\"1.0\","
            + "\"rubric_version\":\"rubric-v1.0\","
            + "\"pipeline_version\":\"assessment-v0.1\","
            + "\"evaluated_turn_count\":3,"
            + "\"overall_score\":null,"
            + "\"overall_confidence\":null,"
            + "\"learning_tier_recommendation\":null,"
            + "\"dimension_results\":{"
            + "  \"fluency\":{"
            + "    \"score\":78.5,"
            + "    \"confidence\":0.52,"
            + "    \"status\":\"LOW_CONFIDENCE\","
            + "    \"evidence_summary\":\"Evaluated 1 usable spoken turn.\","
            + "    \"strengths\":[\"Steady speaking pace\"],"
            + "    \"areas_to_improve\":[\"Reduce long pauses\"],"
            + "    \"evaluator_version\":\"fluency-v1.0\""
            + "  },"
            + "  \"grammar\":{"
            + "    \"score\":null,"
            + "    \"confidence\":null,"
            + "    \"status\":\"UNAVAILABLE\","
            + "    \"evidence_summary\":\"Grammar provider is not enabled.\","
            + "    \"strengths\":[],"
            + "    \"areas_to_improve\":[],"
            + "    \"evaluator_version\":\"grammar-v1.0\""
            + "  }"
            + "},"
            + "\"strengths\":[],"
            + "\"areas_to_improve\":[],"
            + "\"model_versions\":{\"fluency\":\"fluency-v1.0\",\"grammar\":\"grammar-v1.0\"},"
            + "\"requested_at\":1765000000000,"
            + "\"started_at\":1765000002000,"
            + "\"completed_at\":1765000010000,"
            + "\"updated_at\":1765000010000"
            + "}";

    private static final class FakePollingScheduler implements PollingScheduler {
        static final class ScheduledEntry {
            final long delayMs;
            final Runnable task;
            boolean cancelled = false;
            boolean executed = false;

            ScheduledEntry(long delayMs, Runnable task) {
                this.delayMs = delayMs;
                this.task = task;
            }
        }

        final List<ScheduledEntry> entries = new ArrayList<>();
        boolean shutdownCalled = false;

        @NonNull
        @Override
        public synchronized CancellableTask schedule(long delayMs, @NonNull Runnable task) {
            ScheduledEntry entry = new ScheduledEntry(delayMs, task);
            entries.add(entry);
            return () -> entry.cancelled = true;
        }

        synchronized int activeScheduledCount() {
            int count = 0;
            for (ScheduledEntry e : entries) {
                if (!e.cancelled && !e.executed) {
                    count++;
                }
            }
            return count;
        }

        void runNextPending() {
            ScheduledEntry target = null;
            synchronized (this) {
                for (ScheduledEntry e : entries) {
                    if (!e.cancelled && !e.executed) {
                        target = e;
                        e.executed = true;
                        break;
                    }
                }
            }
            assertNotNull("Expected a scheduled poll task to run", target);
            target.task.run();
        }

        @Override
        public void shutdown() {
            shutdownCalled = true;
        }
    }

    private MockWebServer server;
    private FakePollingScheduler scheduler;

    @Before
    public void setUp() throws IOException {
        server = new MockWebServer();
        server.start();
        scheduler = new FakePollingScheduler();
    }

    @After
    public void tearDown() throws IOException {
        if (server != null) {
            server.shutdown();
        }
    }

    private AssessmentReportViewModel newViewModel(int maxPolls) {
        SpeakWiseApiService api = ApiClient.createService(
                server.url("/").toString(),
                new FirebaseAuthInterceptor(forceRefresh -> "test-firebase-token"),
                false
        );
        return new AssessmentReportViewModel(
                new AssessmentRepository(api),
                scheduler,
                3_000L,
                maxPolls
        );
    }

    private UiState waitForState(AssessmentReportViewModel vm, State expected) throws Exception {
        long deadline = System.currentTimeMillis() + 3_000L;
        while (System.currentTimeMillis() < deadline) {
            UiState st = vm.getCurrentState();
            if (st.getState() == expected) {
                return st;
            }
            Thread.sleep(15L);
        }
        throw new AssertionError(
                "Timed out waiting for state=" + expected + ", actual=" + vm.getCurrentState().getState()
        );
    }

    @Test
    public void test404ExposesGenerateActionWithoutAutoTriggeringPost() throws Exception {
        server.enqueue(new MockResponse().setResponseCode(404)
                .setBody("{\"detail\":\"Assessment not found.\"}"));

        AssessmentReportViewModel vm = newViewModel(5);
        vm.onScreenActive();
        vm.bindSession("sess_100");

        UiState st = waitForState(vm, State.IDLE);
        assertTrue(st.isCanGenerate());
        assertEquals(404, st.getHttpStatusCode());
        assertEquals(1, server.getRequestCount());

        RecordedRequest req = server.takeRequest(1, TimeUnit.SECONDS);
        assertEquals("GET", req.getMethod());
        assertEquals("/api/v1/assessment/session/sess_100/status", req.getPath());
        assertEquals("Bearer test-firebase-token", req.getHeader("Authorization"));
    }

    @Test
    public void testSuccessfulTriggerAndDuplicateTriggerPrevention() throws Exception {
        server.enqueue(new MockResponse().setResponseCode(404)
                .setBody("{\"detail\":\"Assessment not found.\"}"));
        server.enqueue(new MockResponse().setResponseCode(202)
                .setBodyDelay(120, TimeUnit.MILLISECONDS)
                .setBody(TRIGGER_PENDING_JSON));

        AssessmentReportViewModel vm = newViewModel(5);
        vm.onScreenActive();
        vm.bindSession("sess_100");
        waitForState(vm, State.IDLE);

        // Trigger twice back-to-back: second call MUST be ignored while first POST is in flight
        vm.triggerAssessment();
        vm.triggerAssessment();

        UiState st = waitForState(vm, State.PENDING);
        assertEquals("QUEUED", st.getProgressStage());
        assertEquals(2, server.getRequestCount()); // 1 GET status + 1 POST trigger only!

        server.takeRequest(1, TimeUnit.SECONDS); // GET
        RecordedRequest postReq = server.takeRequest(1, TimeUnit.SECONDS);
        assertEquals("POST", postReq.getMethod());
        assertEquals("/api/v1/assessment/session/sess_100", postReq.getPath());
    }

    @Test
    public void testPendingToProcessingToCompletedFetchesReportWithLowConfidenceAndUnavailableDimensions()
            throws Exception {
        server.enqueue(new MockResponse().setResponseCode(200).setBody(STATUS_PENDING_JSON));
        server.enqueue(new MockResponse().setResponseCode(200).setBody(STATUS_PROCESSING_JSON));
        server.enqueue(new MockResponse().setResponseCode(200).setBody(STATUS_COMPLETED_JSON));
        server.enqueue(new MockResponse().setResponseCode(200).setBody(REPORT_COMPLETED_JSON));

        AssessmentReportViewModel vm = newViewModel(5);
        vm.onScreenActive();
        vm.bindSession("sess_100");

        UiState pending = waitForState(vm, State.PENDING);
        assertEquals("QUEUED", pending.getProgressStage());
        assertEquals(1, scheduler.activeScheduledCount());

        // Poll tick 1 -> PROCESSING
        scheduler.runNextPending();
        UiState processing = waitForState(vm, State.PROCESSING);
        assertEquals("EVALUATING", processing.getProgressStage());
        assertEquals(1, processing.getAttemptCount());

        // Poll tick 2 -> COMPLETED -> automatically fetches report
        scheduler.runNextPending();
        UiState completed = waitForState(vm, State.COMPLETED);
        AssessmentReportResponseDto report = completed.getReport();
        assertNotNull(report);
        assertNull(report.getOverallScore());
        assertNull(report.getOverallConfidence());
        assertNull(report.getLearningTierRecommendation());

        // LOW_CONFIDENCE dimension preserved accurately
        DimensionResultDto fluency = report.getDimension("fluency");
        assertNotNull(fluency);
        assertEquals("LOW_CONFIDENCE", fluency.getStatus());
        assertEquals(Double.valueOf(78.5), fluency.getScore());
        assertEquals(Double.valueOf(0.52), fluency.getConfidence());
        assertEquals(1, fluency.getStrengths().size());

        // UNAVAILABLE dimension keeps null score & null confidence (never 0.0)
        DimensionResultDto grammar = report.getDimension("grammar");
        assertNotNull(grammar);
        assertEquals("UNAVAILABLE", grammar.getStatus());
        assertNull(grammar.getScore());
        assertNull(grammar.getConfidence());
    }

    @Test
    public void testFailedStatusAllowsRetryAnd409MaxAttemptsDisablesRetry() throws Exception {
        server.enqueue(new MockResponse().setResponseCode(200).setBody(STATUS_FAILED_RETRYABLE_JSON));
        server.enqueue(new MockResponse().setResponseCode(409)
                .setBody("{\"detail\":\"Maximum assessment attempts exceeded for this session.\"}"));

        AssessmentReportViewModel vm = newViewModel(5);
        vm.onScreenActive();
        vm.bindSession("sess_100");

        UiState failed = waitForState(vm, State.FAILED);
        assertTrue(failed.isCanRetry());
        assertEquals("RUNNER_RUNTIMEERROR", failed.getLastErrorCode());

        // User taps Retry -> backend responds 409 max attempts -> retry disabled
        vm.triggerAssessment();
        long deadline = System.currentTimeMillis() + 3_000L;
        while (System.currentTimeMillis() < deadline && vm.getCurrentState().getHttpStatusCode() != 409) {
            Thread.sleep(15L);
        }
        UiState exhausted = vm.getCurrentState();
        assertEquals(State.FAILED, exhausted.getState());
        assertFalse(exhausted.isCanRetry());
        assertEquals(409, exhausted.getHttpStatusCode());
        assertEquals("MAX_ATTEMPTS_EXCEEDED", exhausted.getLastErrorCode());
    }

    @Test
    public void testAuthAndPermissionErrorsAndNetworkFailure() throws Exception {
        server.enqueue(new MockResponse().setResponseCode(403)
                .setBody("{\"detail\":\"You do not own this session.\"}"));

        AssessmentReportViewModel vm = newViewModel(5);
        vm.bindSession("sess_100");

        UiState forbidden = waitForState(vm, State.ERROR);
        assertEquals(403, forbidden.getHttpStatusCode());
        assertFalse(forbidden.isCanRetry());

        // Network failure -> retryable ERROR
        server.enqueue(new MockResponse().setSocketPolicy(SocketPolicy.DISCONNECT_AT_START));
        vm.refreshStatus();

        long deadline = System.currentTimeMillis() + 3_000L;
        while (System.currentTimeMillis() < deadline && vm.getCurrentState().getHttpStatusCode() != 0) {
            Thread.sleep(15L);
        }
        UiState netErr = waitForState(vm, State.ERROR);
        assertTrue(netErr.isCanRetry());
        assertEquals(0, netErr.getHttpStatusCode());
    }

    @Test
    public void testPollingStopsAtLimitAndCancelsWhenScreenBecomesInactive() throws Exception {
        server.enqueue(new MockResponse().setResponseCode(200).setBody(STATUS_PENDING_JSON));
        server.enqueue(new MockResponse().setResponseCode(200).setBody(STATUS_PENDING_JSON));
        server.enqueue(new MockResponse().setResponseCode(200).setBody(STATUS_PENDING_JSON));

        // maxPollAttempts = 2
        AssessmentReportViewModel vm = newViewModel(2);
        vm.onScreenActive();
        vm.bindSession("sess_100");
        waitForState(vm, State.PENDING);
        assertEquals(1, scheduler.activeScheduledCount());

        // Screen goes inactive -> scheduled poll MUST be cancelled immediately
        vm.onScreenInactive();
        assertEquals(0, scheduler.activeScheduledCount());

        // Screen becomes active again -> resumes bounded polling
        vm.onScreenActive();
        assertEquals(1, scheduler.activeScheduledCount());

        // Tick 1 (pollAttemptCount = 1 < 2) -> schedules next poll
        scheduler.runNextPending();
        long d1 = System.currentTimeMillis() + 3_000L;
        while (System.currentTimeMillis() < d1 && scheduler.activeScheduledCount() == 0) {
            Thread.sleep(15L);
        }
        assertFalse(vm.getCurrentState().isPollingExhausted());

        // Tick 2 (pollAttemptCount = 2 == maxPollAttempts) -> stops polling & sets pollingExhausted
        scheduler.runNextPending();
        long d2 = System.currentTimeMillis() + 3_000L;
        while (System.currentTimeMillis() < d2 && !vm.getCurrentState().isPollingExhausted()) {
            Thread.sleep(15L);
        }
        assertTrue(vm.getCurrentState().isPollingExhausted());
        assertEquals(0, scheduler.activeScheduledCount());
    }

    @Test
    public void testProcessDeathReloadRestoresCompletedReportBySessionId() throws Exception {
        server.enqueue(new MockResponse().setResponseCode(200).setBody(STATUS_COMPLETED_JSON));
        server.enqueue(new MockResponse().setResponseCode(200).setBody(REPORT_COMPLETED_JSON));

        // Fresh ViewModel instance simulating process death recreation with only sessionId
        AssessmentReportViewModel recreatedVm = newViewModel(5);
        recreatedVm.bindSession("sess_100");

        UiState restored = waitForState(recreatedVm, State.COMPLETED);
        assertEquals("sess_100", restored.getSessionId());
        assertNotNull(restored.getReport());
        assertEquals(3, restored.getReport().getEvaluatedTurnCount());
    }
}
