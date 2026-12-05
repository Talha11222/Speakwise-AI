package com.talha.speakwiseai;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import com.google.gson.Gson;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.talha.speakwiseai.data.model.ConversationMessage;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.ConversationTopic;
import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.data.model.StartedSessionResult;
import com.talha.speakwiseai.data.remote.api.ApiClient;
import com.talha.speakwiseai.data.remote.api.FirebaseAuthInterceptor;
import com.talha.speakwiseai.data.remote.api.SpeakWiseApiService;
import com.talha.speakwiseai.data.remote.api.dto.StartSessionResponseDto;
import com.talha.speakwiseai.data.repository.ConversationRepository;

import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.RecordedRequest;

/**
 * Checkpoint 2B.2 unit tests: `POST /api/v1/conversation/session/start` request shape,
 * DTO-to-domain mapping, incomplete payload rejection, and API error handling.
 */
public class SessionCreationAndMappingTest {

    private static final String VALID_RESPONSE = "{"
            + "\"session\":{"
            + "  \"session_id\":\"sess_abc123\",\"topic_id\":\"tech_in_daily_life\","
            + "  \"topic_title\":\"Technology & AI in Everyday Life\","
            + "  \"topic_category\":\"Technology & Society\",\"learning_tier\":\"COMPETENT\","
            + "  \"status\":\"ACTIVE\",\"turn_count\":0,"
            + "  \"last_message_preview\":\"What AI tool do you use most?\","
            + "  \"started_at\":1764938000000,\"updated_at\":1764938000000,\"ended_at\":0},"
            + "\"opening_message\":{"
            + "  \"message_id\":\"opening_ai\",\"turn_number\":0,\"sequence_index\":0,"
            + "  \"role\":\"assistant\",\"text\":\"What AI tool do you use most, and why?\","
            + "  \"audio_duration_sec\":0.0,\"created_at\":1764938000000}"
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

    private ConversationRepository newRepository() {
        SpeakWiseApiService service = ApiClient.createService(
                mockWebServer.url("/").toString(),
                new FirebaseAuthInterceptor(forceRefresh -> "test-firebase-jwt-xyz"),
                false
        );
        return new ConversationRepository(service);
    }

    private static final class Outcome {
        final AtomicReference<StartedSessionResult> success = new AtomicReference<>();
        final AtomicReference<String> error = new AtomicReference<>();
        final CountDownLatch latch = new CountDownLatch(1);

        ConversationRepository.StartSessionCallback callback() {
            return new ConversationRepository.StartSessionCallback() {
                @Override
                public void onSuccess(StartedSessionResult result) {
                    success.set(result);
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
            assertTrue("callback not invoked in time", latch.await(5, TimeUnit.SECONDS));
        }
    }

    private void enqueueJson(int code, String body) {
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(code)
                .addHeader("Content-Type", "application/json")
                .setBody(body));
    }

    @Test
    public void startSession_created201_mapsSessionAndOpeningQuestion() throws Exception {
        enqueueJson(201, VALID_RESPONSE);

        Outcome outcome = new Outcome();
        newRepository().startSession("tech_in_daily_life", null, outcome.callback());
        outcome.await();

        assertNull(outcome.error.get());
        StartedSessionResult result = outcome.success.get();
        assertNotNull(result);

        ConversationSession session = result.getSession();
        assertEquals("sess_abc123", session.getSessionId());
        assertEquals("tech_in_daily_life", session.getTopicId());
        assertEquals("Technology & AI in Everyday Life", session.getTopicTitle());
        assertEquals("Technology & Society", session.getTopicCategory());
        assertEquals(LearningTier.COMPETENT, session.getLearningTier());
        assertTrue(session.isActive());
        assertEquals(0, session.getTurnCount());
        assertEquals(1764938000000L, session.getStartedAt());

        ConversationMessage opening = result.getOpeningMessage();
        assertEquals("opening_ai", opening.getMessageId());
        assertEquals(0, opening.getTurnNumber());
        assertEquals(0, opening.getSequenceIndex());
        assertTrue(opening.isAssistant());
        assertTrue(opening.isOpeningQuestion());
        assertEquals("What AI tool do you use most, and why?", opening.getText());
        assertEquals(1764938000000L, opening.getCreatedAt());
    }

    @Test
    public void startSession_sendsTopicIdWithBearerTokenAndNoClientUid() throws Exception {
        enqueueJson(201, VALID_RESPONSE);

        Outcome outcome = new Outcome();
        newRepository().startSession("  tech_in_daily_life  ", null, outcome.callback());
        outcome.await();

        RecordedRequest recorded = mockWebServer.takeRequest(2, TimeUnit.SECONDS);
        assertNotNull(recorded);
        assertEquals("POST", recorded.getMethod());
        assertEquals("/api/v1/conversation/session/start", recorded.getPath());
        assertEquals("Bearer test-firebase-jwt-xyz", recorded.getHeader("Authorization"));

        JsonObject body = JsonParser.parseString(recorded.getBody().readUtf8()).getAsJsonObject();
        assertEquals("tech_in_daily_life", body.get("topic_id").getAsString());
        assertFalse(body.has("uid"));
        assertFalse(body.has("user_id"));
        // Gson omits nulls by default: no custom_topic when not provided.
        assertFalse(body.has("custom_topic"));
    }

    @Test
    public void startSession_surpriseMeSendsSurpriseTopicId() throws Exception {
        enqueueJson(201, VALID_RESPONSE);

        Outcome outcome = new Outcome();
        newRepository().startSession(
                ConversationTopic.createSurpriseTopic().getTopicId(), null, outcome.callback());
        outcome.await();

        RecordedRequest recorded = mockWebServer.takeRequest(2, TimeUnit.SECONDS);
        assertNotNull(recorded);
        JsonObject body = JsonParser.parseString(recorded.getBody().readUtf8()).getAsJsonObject();
        assertEquals("surprise_ai", body.get("topic_id").getAsString());
        assertNotNull(outcome.success.get());
    }

    @Test
    public void startSession_blankTopicIdFailsWithoutNetworkCall() throws Exception {
        Outcome outcome = new Outcome();
        newRepository().startSession("   ", null, outcome.callback());
        outcome.await();

        assertNull(outcome.success.get());
        assertNotNull(outcome.error.get());
        assertEquals(0, mockWebServer.getRequestCount());
    }

    @Test
    public void startSession_missingOpeningTextIsRejectedSafely() throws Exception {
        String incomplete = VALID_RESPONSE.replace(
                "\"text\":\"What AI tool do you use most, and why?\",", "\"text\":\"   \",");
        enqueueJson(201, incomplete);

        Outcome outcome = new Outcome();
        newRepository().startSession("tech_in_daily_life", null, outcome.callback());
        outcome.await();

        assertNull(outcome.success.get());
        assertTrue(outcome.error.get().contains("incomplete session response"));
    }

    @Test
    public void startSession_missingOpeningMessageObjectIsRejectedSafely() throws Exception {
        String noOpening = "{\"session\":{\"session_id\":\"sess_abc123\","
                + "\"topic_id\":\"daily_routines\",\"topic_title\":\"Daily Routines\","
                + "\"topic_category\":\"Everyday Life\",\"learning_tier\":\"FOUNDATION\","
                + "\"status\":\"ACTIVE\",\"turn_count\":0,\"started_at\":1,\"updated_at\":1}}";
        enqueueJson(201, noOpening);

        Outcome outcome = new Outcome();
        newRepository().startSession("daily_routines", null, outcome.callback());
        outcome.await();

        assertNull(outcome.success.get());
        assertNotNull(outcome.error.get());
    }

    @Test
    public void startSession_geminiUnavailable502ShowsServerDetail() throws Exception {
        enqueueJson(502, "{\"detail\":\"AI conversation service is temporarily unavailable.\"}");

        Outcome outcome = new Outcome();
        newRepository().startSession("daily_routines", null, outcome.callback());
        outcome.await();

        assertNull(outcome.success.get());
        assertEquals("AI conversation service is temporarily unavailable.", outcome.error.get());
    }

    @Test
    public void startSession_rateLimited429WithoutDetailUsesFriendlyMessage() throws Exception {
        mockWebServer.enqueue(new MockResponse().setResponseCode(429));

        Outcome outcome = new Outcome();
        newRepository().startSession("daily_routines", null, outcome.callback());
        outcome.await();

        assertNull(outcome.success.get());
        assertTrue(outcome.error.get().startsWith("Rate limit reached"));
    }

    @Test
    public void startSession_persistent401ReportsRecoverableAuthError() throws Exception {
        // Interceptor retries once with a forced token refresh; both attempts rejected.
        enqueueJson(401, "{\"detail\":\"Invalid or expired Firebase ID token.\"}");
        enqueueJson(401, "{\"detail\":\"Invalid or expired Firebase ID token.\"}");

        Outcome outcome = new Outcome();
        newRepository().startSession("daily_routines", null, outcome.callback());
        outcome.await();

        assertNull(outcome.success.get());
        assertTrue(outcome.error.get().contains("401"));
        assertFalse(outcome.error.get().contains("test-firebase-jwt-xyz"));
    }

    @Test
    public void startSession_networkFailureReportsRetryableMessage() throws Exception {
        String baseUrl = mockWebServer.url("/").toString();
        mockWebServer.shutdown();
        mockWebServer = null;

        SpeakWiseApiService service = ApiClient.createService(
                baseUrl,
                new FirebaseAuthInterceptor(forceRefresh -> "test-firebase-jwt-xyz"),
                false
        );
        Outcome outcome = new Outcome();
        new ConversationRepository(service).startSession("daily_routines", null, outcome.callback());
        outcome.await();

        assertNull(outcome.success.get());
        assertTrue(outcome.error.get().contains("Retry"));
    }

    @Test
    public void mapper_fallsBackSafelyForOptionalFieldsAndUnknownTier() {
        String json = "{\"session\":{\"session_id\":\"sess_1\",\"topic_title\":\"Travel\","
                + "\"learning_tier\":\"UNKNOWN_TIER\",\"turn_count\":-3},"
                + "\"opening_message\":{\"text\":\"Where would you travel next?\"}}";
        StartSessionResponseDto dto = new Gson().fromJson(json, StartSessionResponseDto.class);

        StartedSessionResult result = ConversationRepository.mapStartedSessionResponse(dto);
        assertNotNull(result);
        assertEquals("", result.getSession().getTopicId());
        assertEquals("ACTIVE", result.getSession().getStatus());
        assertEquals(0, result.getSession().getTurnCount());
        assertNotNull(result.getSession().getLearningTier());
        assertEquals("opening_ai", result.getOpeningMessage().getMessageId());
        assertTrue(result.getOpeningMessage().isAssistant());
        assertNull(ConversationRepository.mapStartedSessionResponse(null));
    }

    @Test
    public void startedSessionResult_survivesSerializationForIntentExtras() throws Exception {
        StartSessionResponseDto dto = new Gson().fromJson(VALID_RESPONSE, StartSessionResponseDto.class);
        StartedSessionResult original = ConversationRepository.mapStartedSessionResponse(dto);
        assertNotNull(original);

        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        try (ObjectOutputStream out = new ObjectOutputStream(bytes)) {
            out.writeObject(original);
        }
        StartedSessionResult copy;
        try (ObjectInputStream in = new ObjectInputStream(
                new ByteArrayInputStream(bytes.toByteArray()))) {
            copy = (StartedSessionResult) in.readObject();
        }

        assertEquals(original.getSession().getSessionId(), copy.getSession().getSessionId());
        assertEquals(LearningTier.COMPETENT, copy.getSession().getLearningTier());
        assertEquals(original.getOpeningMessage().getText(), copy.getOpeningMessage().getText());
    }
}
