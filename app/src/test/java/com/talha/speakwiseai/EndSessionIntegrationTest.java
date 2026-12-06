package com.talha.speakwiseai;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import android.speech.tts.TextToSpeech;

import com.talha.speakwiseai.data.audio.SpeakWiseTtsManager;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.data.remote.api.ApiClient;
import com.talha.speakwiseai.data.remote.api.FirebaseAuthInterceptor;
import com.talha.speakwiseai.data.remote.api.SpeakWiseApiService;
import com.talha.speakwiseai.data.repository.ConversationRepository;
import com.talha.speakwiseai.ui.conversation.ConversationViewModel;

import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.IOException;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.RecordedRequest;

/**
 * Stage 2B.5.1 unit tests for `POST /api/v1/conversation/session/{session_id}/end`,
 * idempotent completion, auth/ownership/network errors, duplicate-request & pending-turn guards,
 * completed-state turn locking, and post-completion TTS replay availability.
 */
public class EndSessionIntegrationTest {

    private static final String COMPLETED_SESSION_JSON = "{"
            + "\"session\":{"
            + "  \"session_id\":\"sess_end_123\","
            + "  \"topic_id\":\"daily_routines\","
            + "  \"topic_title\":\"Daily Routines & Habits\","
            + "  \"topic_category\":\"Everyday Life\","
            + "  \"learning_tier\":\"DEVELOPING\","
            + "  \"status\":\"COMPLETED\","
            + "  \"turn_count\":2,"
            + "  \"last_message_preview\":\"Great job practicing today!\","
            + "  \"started_at\":1765000000000,"
            + "  \"updated_at\":1765000300000,"
            + "  \"ended_at\":1765000300000}"
            + "}";

    private MockWebServer mockWebServer;

    @Before
    public void setUp() throws IOException {
        mockWebServer = new MockWebServer();
        mockWebServer.start();
    }

    @After
    public void tearDown() throws IOException {
        if (mockWebServer != null) {
            mockWebServer.shutdown();
        }
    }

    private ConversationRepository newRepo(FirebaseAuthInterceptor.TokenProvider provider) {
        SpeakWiseApiService service = ApiClient.createService(
                mockWebServer.url("/").toString(),
                new FirebaseAuthInterceptor(provider),
                false
        );
        return new ConversationRepository(service);
    }

    private static final class Outcome {
        final AtomicReference<ConversationSession> success = new AtomicReference<>();
        final AtomicReference<String> error = new AtomicReference<>();
        final CountDownLatch latch = new CountDownLatch(1);

        ConversationRepository.EndSessionCallback callback() {
            return new ConversationRepository.EndSessionCallback() {
                @Override
                public void onSuccess(ConversationSession endedSession) {
                    success.set(endedSession);
                    latch.countDown();
                }

                @Override
                public void onError(String errorMessage) {
                    error.set(errorMessage);
                    latch.countDown();
                }
            };
        }

        void await() throws InterruptedException {
            assertTrue("EndSession callback not invoked in time", latch.await(5, TimeUnit.SECONDS));
        }
    }

    @Test
    public void endSession_200Ok_mapsCompletedSessionAndSendsBearerAuth() throws Exception {
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(COMPLETED_SESSION_JSON));

        Outcome outcome = new Outcome();
        newRepo(force -> "jwt-end-ok").endSession("sess_end_123", outcome.callback());
        outcome.await();

        assertNull(outcome.error.get());
        ConversationSession session = outcome.success.get();
        assertNotNull(session);
        assertEquals("sess_end_123", session.getSessionId());
        assertEquals("COMPLETED", session.getStatus());
        assertFalse(session.isActive());
        assertEquals(2, session.getTurnCount());
        assertEquals(LearningTier.DEVELOPING, session.getLearningTier());
        assertEquals(1765000300000L, session.getEndedAt());

        RecordedRequest req = mockWebServer.takeRequest(2, TimeUnit.SECONDS);
        assertNotNull(req);
        assertEquals("POST", req.getMethod());
        assertEquals("/api/v1/conversation/session/sess_end_123/end", req.getPath());
        assertEquals("Bearer jwt-end-ok", req.getHeader("Authorization"));
    }

    @Test
    public void endSession_idempotentSecondCall_returnsCompletedCleanly() throws Exception {
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(COMPLETED_SESSION_JSON));
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(COMPLETED_SESSION_JSON));

        ConversationRepository repo = newRepo(force -> "jwt-idem");

        Outcome first = new Outcome();
        repo.endSession("sess_end_123", first.callback());
        first.await();

        Outcome second = new Outcome();
        repo.endSession("sess_end_123", second.callback());
        second.await();

        assertNotNull(first.success.get());
        assertNotNull(second.success.get());
        assertFalse(second.success.get().isActive());
        assertEquals(first.success.get().getEndedAt(), second.success.get().getEndedAt());
    }

    @Test
    public void endSession_auth401RefreshAndOwnership403And404HandledCleanly() throws Exception {
        // 1. 401 followed by single forced token refresh succeeds
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(401)
                .addHeader("Content-Type", "application/json")
                .setBody("{\"detail\":\"Authentication token has expired.\"}"));
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(COMPLETED_SESSION_JSON));

        Outcome authRetry = new Outcome();
        newRepo(force -> force ? "fresh-jwt" : "stale-jwt")
                .endSession("sess_end_123", authRetry.callback());
        authRetry.await();
        assertNotNull(authRetry.success.get());
        assertFalse(authRetry.success.get().isActive());

        // 2. 403 ownership error
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(403)
                .addHeader("Content-Type", "application/json")
                .setBody("{\"detail\":\"You do not have permission to modify this conversation session.\"}"));
        Outcome forbidden = new Outcome();
        newRepo(force -> "secret-token").endSession("sess_other", forbidden.callback());
        forbidden.await();
        assertNull(forbidden.success.get());
        assertEquals(
                "You do not have permission to modify this conversation session.",
                forbidden.error.get()
        );
        assertFalse(forbidden.error.get().contains("secret-token"));

        // 3. 404 session not found
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(404)
                .addHeader("Content-Type", "application/json")
                .setBody("{\"detail\":\"Conversation session not found.\"}"));
        Outcome notFound = new Outcome();
        newRepo(force -> "valid-jwt").endSession("sess_missing", notFound.callback());
        notFound.await();
        assertNull(notFound.success.get());
        assertEquals("Conversation session not found.", notFound.error.get());
    }

    @Test
    public void endSession_networkFailureThenRetry_succeedsAfterReconnect() throws Exception {
        String baseUrl = mockWebServer.url("/").toString();
        mockWebServer.shutdown();
        mockWebServer = null;

        SpeakWiseApiService downService = ApiClient.createService(
                baseUrl,
                new FirebaseAuthInterceptor(force -> "jwt-net"),
                false
        );
        Outcome failed = new Outcome();
        new ConversationRepository(downService).endSession("sess_end_123", failed.callback());
        failed.await();
        assertNull(failed.success.get());
        assertNotNull(failed.error.get());
        assertTrue(failed.error.get().contains("Retry"));

        // Reconnect new server and retry
        mockWebServer = new MockWebServer();
        mockWebServer.start();
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(COMPLETED_SESSION_JSON));

        Outcome recovered = new Outcome();
        newRepo(force -> "jwt-net").endSession("sess_end_123", recovered.callback());
        recovered.await();
        assertNotNull(recovered.success.get());
        assertFalse(recovered.success.get().isActive());
    }

    @Test
    public void endSessionGuards_preventDuplicatesPendingTurnLossAndPostCompletionRecording() {
        // Duplicate end-session request blocked
        assertEquals(
                ConversationViewModel.EndSessionDecision.BLOCK_END_IN_FLIGHT,
                ConversationViewModel.evaluateEndSessionRequest(false, true, false, false)
        );

        // Pending turn protection: never silently discard an unresolved transcript
        assertEquals(
                ConversationViewModel.EndSessionDecision.BLOCK_PENDING_TURN,
                ConversationViewModel.evaluateEndSessionRequest(false, false, false, true)
        );

        // Active recording/upload/AI turn blocks end-session
        assertEquals(
                ConversationViewModel.EndSessionDecision.BLOCK_BUSY,
                ConversationViewModel.evaluateEndSessionRequest(false, false, true, false)
        );

        // Already completed session blocks another end request
        assertEquals(
                ConversationViewModel.EndSessionDecision.BLOCK_ALREADY_COMPLETED,
                ConversationViewModel.evaluateEndSessionRequest(true, false, false, false)
        );

        // Clean idle active session allows ending
        assertEquals(
                ConversationViewModel.EndSessionDecision.ALLOW,
                ConversationViewModel.evaluateEndSessionRequest(false, false, false, false)
        );

        // Completed state disables recording and new turn submissions
        assertFalse(ConversationViewModel.canStartNewTurn(true, false, false));
        assertFalse(ConversationViewModel.canStartNewTurn(false, true, false));
        assertFalse(ConversationViewModel.canStartNewTurn(false, false, true));
        assertTrue(ConversationViewModel.canStartNewTurn(false, false, false));
    }

    @Test
    public void ttsReplay_remainsAvailableAfterStoppingForSessionCompletion() {
        AtomicInteger speakCalls = new AtomicInteger(0);
        AtomicInteger stopCalls = new AtomicInteger(0);

        SpeakWiseTtsManager manager = new SpeakWiseTtsManager(
                new SpeakWiseTtsManager.TtsEngine() {
                    @Override
                    public int setLanguage(Locale locale) {
                        return TextToSpeech.LANG_AVAILABLE;
                    }

                    @Override
                    public int speak(String text, int queueMode, String utteranceId) {
                        speakCalls.incrementAndGet();
                        return TextToSpeech.SUCCESS;
                    }

                    @Override
                    public void stop() {
                        stopCalls.incrementAndGet();
                    }

                    @Override
                    public void shutdown() {
                        // No-op
                    }
                },
                Runnable::run,
                null
        );

        manager.onActivityStarted();
        manager.onEngineInitialized(TextToSpeech.SUCCESS);

        // TTS stops when user confirms End Session
        manager.speak("turn_1_ai", "Great job practicing today!");
        manager.stop();
        assertFalse(manager.isSpeaking());
        assertTrue(stopCalls.get() >= 1);

        // After session is COMPLETED, user taps Listen on an AI message -> replay still works!
        manager.speak("turn_1_ai", "Great job practicing today!");
        assertTrue(manager.isSpeaking());
        assertEquals(2, speakCalls.get());
        assertEquals("turn_1_ai", manager.getActiveMessageId());
    }
}
