package com.talha.speakwiseai;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.talha.speakwiseai.data.model.ConversationMessage;
import com.talha.speakwiseai.data.model.ConversationTurnResult;
import com.talha.speakwiseai.data.model.PendingTurn;
import com.talha.speakwiseai.data.remote.api.ApiClient;
import com.talha.speakwiseai.data.remote.api.FirebaseAuthInterceptor;
import com.talha.speakwiseai.data.remote.api.SpeakWiseApiService;
import com.talha.speakwiseai.data.repository.ConversationRepository;
import com.talha.speakwiseai.ui.conversation.ConversationViewModel;

import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.IOException;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.RecordedRequest;

/**
 * Stage 2B.4 unit tests for `POST /api/v1/conversation/turn`:
 * request shape, response mapping, idempotent retry after 502, HTTP 409 classification
 * (in-flight vs. closed session), and 401 single token refresh.
 */
public class ConversationTurnAndIdempotencyTest {

    private static final String VALID_TURN_RESPONSE = "{"
            + "\"session_id\":\"sess_abc123\","
            + "\"turn_id\":\"turn_client_001\","
            + "\"turn_number\":1,"
            + "\"turn_count\":1,"
            + "\"idempotent_replay\":false,"
            + "\"user_message\":{"
            + "  \"message_id\":\"turn_client_001_user\","
            + "  \"turn_number\":1,\"sequence_index\":1,\"role\":\"user\","
            + "  \"text\":\"I usually wake up at seven and drink tea.\","
            + "  \"audio_duration_sec\":3.8,\"created_at\":1765000001000},"
            + "\"ai_message\":{"
            + "  \"message_id\":\"turn_client_001_ai\","
            + "  \"turn_number\":1,\"sequence_index\":2,\"role\":\"assistant\","
            + "  \"text\":\"That sounds like a calm start! What do you usually do right after tea?\","
            + "  \"audio_duration_sec\":0.0,\"created_at\":1765000002500}"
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

    private ConversationRepository newRepo(String token) {
        SpeakWiseApiService service = ApiClient.createService(
                mockWebServer.url("/").toString(),
                new FirebaseAuthInterceptor(forceRefresh -> token),
                false
        );
        return new ConversationRepository(service);
    }

    private static final class Outcome {
        final AtomicReference<ConversationTurnResult> success = new AtomicReference<>();
        final AtomicReference<ConversationRepository.TurnErrorType> errorType = new AtomicReference<>();
        final AtomicReference<String> errorMsg = new AtomicReference<>();
        final CountDownLatch latch = new CountDownLatch(1);

        ConversationRepository.TurnCallback callback() {
            return new ConversationRepository.TurnCallback() {
                @Override
                public void onSuccess(ConversationTurnResult result) {
                    success.set(result);
                    latch.countDown();
                }

                @Override
                public void onError(ConversationRepository.TurnErrorType type, String msg) {
                    errorType.set(type);
                    errorMsg.set(msg);
                    latch.countDown();
                }
            };
        }

        void await() throws InterruptedException {
            assertTrue("Turn callback not invoked in time", latch.await(5, TimeUnit.SECONDS));
        }
    }

    @Test
    public void submitTurn_sendsExactContractWithoutClientUidAndMapsResponse() throws Exception {
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(VALID_TURN_RESPONSE));

        Outcome outcome = new Outcome();
        newRepo("jwt-turn-123").submitConversationTurn(
                "sess_abc123",
                "turn_client_001",
                "I usually wake up at seven and drink tea.",
                3.8,
                outcome.callback()
        );
        outcome.await();

        assertNull(outcome.errorMsg.get());
        ConversationTurnResult result = outcome.success.get();
        assertNotNull(result);
        assertEquals("sess_abc123", result.getSessionId());
        assertEquals("turn_client_001", result.getTurnId());
        assertEquals(1, result.getTurnNumber());
        assertEquals(1, result.getTurnCount());
        assertFalse(result.isIdempotentReplay());
        assertEquals("turn_client_001_user", result.getUserMessage().getMessageId());
        assertEquals("turn_client_001_ai", result.getAiMessage().getMessageId());
        assertTrue(result.getAiMessage().isAssistant());
        assertFalse(result.getAiMessage().isOpeningQuestion());

        RecordedRequest recorded = mockWebServer.takeRequest(2, TimeUnit.SECONDS);
        assertNotNull(recorded);
        assertEquals("POST", recorded.getMethod());
        assertEquals("/api/v1/conversation/turn", recorded.getPath());
        assertEquals("Bearer jwt-turn-123", recorded.getHeader("Authorization"));

        JsonObject body = JsonParser.parseString(recorded.getBody().readUtf8()).getAsJsonObject();
        assertEquals("sess_abc123", body.get("session_id").getAsString());
        assertEquals("turn_client_001", body.get("client_turn_id").getAsString());
        assertEquals("I usually wake up at seven and drink tea.", body.get("user_transcript").getAsString());
        assertEquals(3.8, body.get("duration_sec").getAsDouble(), 0.001);
        assertFalse(body.has("uid"));
        assertFalse(body.has("user_id"));
    }

    @Test
    public void submitTurn_after502GeminiFailure_retryWithSameClientTurnIdSucceeds() throws Exception {
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(502)
                .addHeader("Content-Type", "application/json")
                .setBody("{\"detail\":\"AI conversation service is temporarily unavailable.\","
                        + "\"turn_id\":\"turn_client_001\",\"turn_number\":1,\"transcript_saved\":true}"));
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(VALID_TURN_RESPONSE));

        ConversationRepository repo = newRepo("jwt-turn-retry");

        Outcome first = new Outcome();
        repo.submitConversationTurn(
                "sess_abc123", "turn_client_001", "I usually wake up at seven and drink tea.", 3.8,
                first.callback()
        );
        first.await();
        assertNull(first.success.get());
        assertEquals(ConversationRepository.TurnErrorType.RETRYABLE, first.errorType.get());
        assertTrue(first.errorMsg.get().contains("temporarily unavailable"));

        Outcome retry = new Outcome();
        repo.submitConversationTurn(
                "sess_abc123", "turn_client_001", "I usually wake up at seven and drink tea.", 3.8,
                retry.callback()
        );
        retry.await();
        assertNotNull(retry.success.get());
        assertEquals("turn_client_001", retry.success.get().getTurnId());

        RecordedRequest req1 = mockWebServer.takeRequest(2, TimeUnit.SECONDS);
        RecordedRequest req2 = mockWebServer.takeRequest(2, TimeUnit.SECONDS);
        JsonObject b1 = JsonParser.parseString(req1.getBody().readUtf8()).getAsJsonObject();
        JsonObject b2 = JsonParser.parseString(req2.getBody().readUtf8()).getAsJsonObject();
        assertEquals(b1.get("client_turn_id").getAsString(), b2.get("client_turn_id").getAsString());
    }

    @Test
    public void submitTurn_http409InFlight_doesNotAutoRetryAndManualRetryReplaysCompleted() throws Exception {
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(409)
                .addHeader("Content-Type", "application/json")
                .setBody("{\"detail\":\"This speaking turn is currently being processed.\"}"));
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(VALID_TURN_RESPONSE.replace("\"idempotent_replay\":false", "\"idempotent_replay\":true")));

        ConversationRepository repo = newRepo("jwt-409");

        Outcome conflict = new Outcome();
        repo.submitConversationTurn(
                "sess_abc123", "turn_client_001", "I usually wake up at seven and drink tea.", 3.8,
                conflict.callback()
        );
        conflict.await();

        assertNull(conflict.success.get());
        assertEquals(ConversationRepository.TurnErrorType.IN_FLIGHT_409, conflict.errorType.get());
        // Verify NO automatic retry loop occurred
        assertEquals(1, mockWebServer.getRequestCount());

        // Subsequent manual retry receives idempotent replay
        Outcome replay = new Outcome();
        repo.submitConversationTurn(
                "sess_abc123", "turn_client_001", "I usually wake up at seven and drink tea.", 3.8,
                replay.callback()
        );
        replay.await();
        assertNotNull(replay.success.get());
        assertTrue(replay.success.get().isIdempotentReplay());
        assertEquals(2, mockWebServer.getRequestCount());
    }

    @Test
    public void submitTurn_http409SessionEnded_classifiedAsSessionClosed() throws Exception {
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(409)
                .addHeader("Content-Type", "application/json")
                .setBody("{\"detail\":\"Conversation session has already ended.\"}"));

        Outcome outcome = new Outcome();
        newRepo("jwt-closed").submitConversationTurn(
                "sess_abc123", "turn_client_001", "Hello", 1.5, outcome.callback()
        );
        outcome.await();

        assertNull(outcome.success.get());
        assertEquals(ConversationRepository.TurnErrorType.SESSION_CLOSED_409, outcome.errorType.get());
    }

    @Test
    public void submitTurn_blankInputsFailWithoutNetworkCall() throws Exception {
        Outcome outcome = new Outcome();
        newRepo("jwt-unused").submitConversationTurn("sess_abc123", "turn_1", "   ", 1.0, outcome.callback());
        outcome.await();

        assertNull(outcome.success.get());
        assertEquals(ConversationRepository.TurnErrorType.NON_RETRYABLE, outcome.errorType.get());
        assertEquals(0, mockWebServer.getRequestCount());
    }

    @Test
    public void upsertMessage_replacesOptimisticUserBubbleInPlaceWithoutDuplicates() {
        ConversationMessage opening = new ConversationMessage(
                "opening_ai", 0, 0, ConversationMessage.ROLE_ASSISTANT,
                "How do you start your mornings?", 0.0, 1000L
        );
        PendingTurn pending = new PendingTurn(
                "sess_abc123", "turn_client_001", "I drink tea.", 2.4, 2000L
        );

        // 1. Optimistic user bubble added immediately after STT
        List<ConversationMessage> list = Collections.singletonList(opening);
        list = ConversationViewModel.upsertMessage(
                list, ConversationViewModel.buildOptimisticUserMessage(pending, 1)
        );
        assertEquals(2, list.size());
        assertEquals("turn_client_001_user", list.get(1).getMessageId());
        assertEquals(0, list.get(1).getTurnNumber());

        // 2. Authoritative backend response arrives with same messageId -> replaces in-place (no duplicate!)
        ConversationMessage serverUser = new ConversationMessage(
                "turn_client_001_user", 1, 1, ConversationMessage.ROLE_USER,
                "I drink tea.", 2.4, 2100L
        );
        ConversationMessage serverAi = new ConversationMessage(
                "turn_client_001_ai", 1, 2, ConversationMessage.ROLE_ASSISTANT,
                "What kind of tea do you prefer?", 0.0, 2500L
        );
        list = ConversationViewModel.upsertMessage(list, serverUser);
        list = ConversationViewModel.upsertMessage(list, serverAi);

        assertEquals(3, list.size());
        assertEquals("opening_ai", list.get(0).getMessageId());
        assertEquals("turn_client_001_user", list.get(1).getMessageId());
        assertEquals(1, list.get(1).getTurnNumber());
        assertEquals("turn_client_001_ai", list.get(2).getMessageId());

        // 3. Idempotent replay of the exact same turn still leaves exactly 3 messages
        list = ConversationViewModel.upsertMessage(list, serverUser);
        list = ConversationViewModel.upsertMessage(list, serverAi);
        assertEquals(3, list.size());
    }
}
