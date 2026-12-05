package com.talha.speakwiseai;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import com.talha.speakwiseai.data.model.ConversationTopic;
import com.talha.speakwiseai.data.remote.api.ApiClient;
import com.talha.speakwiseai.data.remote.api.FirebaseAuthInterceptor;
import com.talha.speakwiseai.data.remote.api.SpeakWiseApiService;
import com.talha.speakwiseai.data.repository.ConversationRepository;

import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.IOException;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.RecordedRequest;

/**
 * Automated unit tests for Checkpoint 2B.1: backend health probe, Firebase Bearer token injection,
 * 1-shot 401 token refresh recovery, FastAPI topic mapping, and recoverable error parsing.
 */
public class ApiConnectivityAndTopicsTest {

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

    @Test
    public void healthEndpoint_omitsBearerTokenAndDetectsOnlineServer() throws Exception {
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody("{\"status\":\"ok\",\"service\":\"speakwise-ai-backend\",\"version\":\"0.2.0\"}"));

        AtomicInteger tokenCalls = new AtomicInteger(0);
        SpeakWiseApiService service = ApiClient.createService(
                mockWebServer.url("/").toString(),
                new FirebaseAuthInterceptor(forceRefresh -> {
                    tokenCalls.incrementAndGet();
                    return "unused-token";
                }),
                false
        );
        ConversationRepository repo = new ConversationRepository(service);

        CountDownLatch latch = new CountDownLatch(1);
        AtomicBoolean onlineResult = new AtomicBoolean(false);
        repo.checkBackendHealth((isOnline, msg) -> {
            onlineResult.set(isOnline);
            latch.countDown();
        });

        assertTrue(latch.await(5, TimeUnit.SECONDS));
        assertTrue(onlineResult.get());
        assertEquals(0, tokenCalls.get());

        RecordedRequest recorded = mockWebServer.takeRequest(2, TimeUnit.SECONDS);
        assertNotNull(recorded);
        assertEquals("/api/v1/health", recorded.getPath());
        assertNull(recorded.getHeader("Authorization"));
    }

    @Test
    public void topicsEndpoint_injectsBearerTokenAndPrependsSurpriseTopic() throws Exception {
        String topicsJson = "{"
                + "\"supports_surprise_topic\": true,"
                + "\"topics\": ["
                + "  {\"topic_id\":\"daily_routines\",\"title\":\"Daily Routines & Habits\","
                + "   \"category\":\"Everyday Life\",\"description\":\"Talk about morning habits.\","
                + "   \"recommended_tiers\":[\"FOUNDATION\",\"DEVELOPING\"]},"
                + "  {\"topic_id\":\"tech_in_daily_life\",\"title\":\"Technology & AI in Everyday Life\","
                + "   \"category\":\"Technology & Society\",\"description\":\"Explore AI tools.\","
                + "   \"recommended_tiers\":[\"DEVELOPING\",\"COMPETENT\",\"ADVANCED\"]}"
                + "]}";

        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(topicsJson));

        SpeakWiseApiService service = ApiClient.createService(
                mockWebServer.url("/").toString(),
                new FirebaseAuthInterceptor(forceRefresh -> "test-firebase-jwt-123"),
                false
        );
        ConversationRepository repo = new ConversationRepository(service);

        CountDownLatch latch = new CountDownLatch(1);
        AtomicReference<List<ConversationTopic>> loadedTopics = new AtomicReference<>();
        AtomicReference<String> errorRef = new AtomicReference<>();

        repo.getConversationTopics(new ConversationRepository.TopicsCallback() {
            @Override
            public void onSuccess(List<ConversationTopic> topics) {
                loadedTopics.set(topics);
                latch.countDown();
            }

            @Override
            public void onError(String errorMessage) {
                errorRef.set(errorMessage);
                latch.countDown();
            }
        });

        assertTrue(latch.await(5, TimeUnit.SECONDS));
        assertNull(errorRef.get());
        assertNotNull(loadedTopics.get());
        assertEquals(3, loadedTopics.get().size());

        ConversationTopic first = loadedTopics.get().get(0);
        assertTrue(first.isSurpriseTopic());
        assertEquals(ConversationTopic.SURPRISE_TOPIC_ID, first.getTopicId());

        ConversationTopic second = loadedTopics.get().get(1);
        assertFalse(second.isSurpriseTopic());
        assertEquals("daily_routines", second.getTopicId());
        assertEquals(2, second.getRecommendedTiers().size());

        RecordedRequest recorded = mockWebServer.takeRequest(2, TimeUnit.SECONDS);
        assertNotNull(recorded);
        assertEquals("/api/v1/topics", recorded.getPath());
        assertEquals("Bearer test-firebase-jwt-123", recorded.getHeader("Authorization"));
    }

    @Test
    public void authInterceptor_on401_forcesSingleTokenRefreshAndSucceedsOnRetry() throws Exception {
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(401)
                .addHeader("Content-Type", "application/json")
                .setBody("{\"detail\":\"Authentication token has expired.\"}"));
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody("{\"supports_surprise_topic\":true,\"topics\":[]}"));

        SpeakWiseApiService service = ApiClient.createService(
                mockWebServer.url("/").toString(),
                new FirebaseAuthInterceptor(
                        forceRefresh -> forceRefresh ? "fresh-jwt-token" : "stale-jwt-token"
                ),
                false
        );
        ConversationRepository repo = new ConversationRepository(service);

        CountDownLatch latch = new CountDownLatch(1);
        AtomicReference<List<ConversationTopic>> loadedTopics = new AtomicReference<>();

        repo.getConversationTopics(new ConversationRepository.TopicsCallback() {
            @Override
            public void onSuccess(List<ConversationTopic> topics) {
                loadedTopics.set(topics);
                latch.countDown();
            }

            @Override
            public void onError(String errorMessage) {
                latch.countDown();
            }
        });

        assertTrue(latch.await(5, TimeUnit.SECONDS));
        assertNotNull(loadedTopics.get());
        assertEquals(1, loadedTopics.get().size());

        RecordedRequest firstReq = mockWebServer.takeRequest(2, TimeUnit.SECONDS);
        RecordedRequest secondReq = mockWebServer.takeRequest(2, TimeUnit.SECONDS);
        assertNotNull(firstReq);
        assertNotNull(secondReq);
        assertEquals("Bearer stale-jwt-token", firstReq.getHeader("Authorization"));
        assertEquals("Bearer fresh-jwt-token", secondReq.getHeader("Authorization"));
    }

    @Test
    public void tokenFetchTimeout_andServer503_surfaceRecoverableMessages() throws Exception {
        // 1. Token refresh timeout surfaces retry hint without crashing
        SpeakWiseApiService failingTokenService = ApiClient.createService(
                mockWebServer.url("/").toString(),
                new FirebaseAuthInterceptor(forceRefresh -> {
                    throw new TimeoutException("Token fetch timeout");
                }),
                false
        );
        ConversationRepository repo1 = new ConversationRepository(failingTokenService);

        CountDownLatch latch1 = new CountDownLatch(1);
        AtomicReference<String> tokenErr = new AtomicReference<>();
        repo1.getConversationTopics(new ConversationRepository.TopicsCallback() {
            @Override
            public void onSuccess(List<ConversationTopic> topics) {
                latch1.countDown();
            }

            @Override
            public void onError(String errorMessage) {
                tokenErr.set(errorMessage);
                latch1.countDown();
            }
        });
        assertTrue(latch1.await(5, TimeUnit.SECONDS));
        assertNotNull(tokenErr.get());
        assertTrue(tokenErr.get().contains("Timed out"));

        // 2. FastAPI 503 JSON detail message parsed safely
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(503)
                .addHeader("Content-Type", "application/json")
                .setBody("{\"detail\":\"Authentication service is not configured on the server.\"}"));

        SpeakWiseApiService serverErrService = ApiClient.createService(
                mockWebServer.url("/").toString(),
                new FirebaseAuthInterceptor(forceRefresh -> "valid-jwt"),
                false
        );
        ConversationRepository repo2 = new ConversationRepository(serverErrService);

        CountDownLatch latch2 = new CountDownLatch(1);
        AtomicReference<String> httpErr = new AtomicReference<>();
        repo2.getConversationTopics(new ConversationRepository.TopicsCallback() {
            @Override
            public void onSuccess(List<ConversationTopic> topics) {
                latch2.countDown();
            }

            @Override
            public void onError(String errorMessage) {
                httpErr.set(errorMessage);
                latch2.countDown();
            }
        });
        assertTrue(latch2.await(5, TimeUnit.SECONDS));
        assertEquals(
                "Authentication service is not configured on the server.",
                httpErr.get()
        );
    }
}
