package com.talha.speakwiseai;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import com.talha.speakwiseai.data.audio.WavAudioHelper;
import com.talha.speakwiseai.data.model.TranscriptionResult;
import com.talha.speakwiseai.data.remote.api.ApiClient;
import com.talha.speakwiseai.data.remote.api.FirebaseAuthInterceptor;
import com.talha.speakwiseai.data.remote.api.SpeakWiseApiService;
import com.talha.speakwiseai.data.repository.ConversationRepository;

import org.junit.After;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.RecordedRequest;

/**
 * Stage 2B.3 unit tests for `POST /api/v1/stt/transcribe` multipart/form-data construction,
 * Firebase Bearer authentication (including 401 retry re-reading the WAV file),
 * response mapping, and error handling.
 */
public class SttUploadAndMappingTest {

    private static final String VALID_STT_JSON = "{"
            + "\"session_id\":\"sess_12345\","
            + "\"transcript\":\"I usually start my morning with a cup of coffee.\","
            + "\"duration_sec\":3.25,"
            + "\"words\":["
            + "  {\"word\":\"I\",\"start_sec\":0.10,\"end_sec\":0.20},"
            + "  {\"word\":\"usually\",\"start_sec\":0.22,\"end_sec\":0.65}"
            + "]}";

    @Rule
    public TemporaryFolder tempFolder = new TemporaryFolder();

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

    private File createValidWav(String name, long pcmBytes) throws Exception {
        File file = tempFolder.newFile(name);
        try (RandomAccessFile raf = new RandomAccessFile(file, "rw")) {
            WavAudioHelper.writeWavHeader(raf, pcmBytes);
            raf.setLength(WavAudioHelper.WAV_HEADER_SIZE + pcmBytes);
        }
        return file;
    }

    private static final class Outcome {
        final AtomicReference<TranscriptionResult> success = new AtomicReference<>();
        final AtomicReference<String> error = new AtomicReference<>();
        final CountDownLatch latch = new CountDownLatch(1);

        ConversationRepository.TranscribeCallback callback() {
            return new ConversationRepository.TranscribeCallback() {
                @Override
                public void onSuccess(TranscriptionResult result) {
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
            assertTrue("STT callback not invoked in time", latch.await(5, TimeUnit.SECONDS));
        }
    }

    @Test
    public void transcribeAudio_uploadsMultipartFormDataWithBearerAuthAndMapsResponse() throws Exception {
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(VALID_STT_JSON));

        SpeakWiseApiService service = ApiClient.createService(
                mockWebServer.url("/").toString(),
                new FirebaseAuthInterceptor(forceRefresh -> "test-stt-jwt-token"),
                false
        );
        ConversationRepository repo = new ConversationRepository(service);
        File wavFile = createValidWav("turn_1.wav", 32_000L);

        Outcome outcome = new Outcome();
        repo.transcribeAudio("sess_12345", wavFile, outcome.callback());
        outcome.await();

        assertNull(outcome.error.get());
        TranscriptionResult result = outcome.success.get();
        assertNotNull(result);
        assertEquals("sess_12345", result.getSessionId());
        assertEquals("I usually start my morning with a cup of coffee.", result.getTranscript());
        assertEquals(3.25, result.getDurationSec(), 0.001);
        assertEquals(2, result.getWords().size());
        assertEquals("usually", result.getWords().get(1).getWord());

        RecordedRequest recorded = mockWebServer.takeRequest(2, TimeUnit.SECONDS);
        assertNotNull(recorded);
        assertEquals("POST", recorded.getMethod());
        assertEquals("/api/v1/stt/transcribe", recorded.getPath());
        assertEquals("Bearer test-stt-jwt-token", recorded.getHeader("Authorization"));

        String contentType = recorded.getHeader("Content-Type");
        assertNotNull(contentType);
        assertTrue(contentType.startsWith("multipart/form-data; boundary="));

        String rawBody = recorded.getBody().readUtf8();
        assertTrue(rawBody.contains("name=\"session_id\""));
        assertTrue(rawBody.contains("sess_12345"));
        assertFalse(rawBody.contains("name=\"client_turn_id\""));
        assertTrue(rawBody.contains("name=\"audio_file\"; filename=\"utterance.wav\""));
        assertTrue(rawBody.contains("Content-Type: audio/wav"));
        assertTrue(rawBody.contains("RIFF"));
        assertTrue(rawBody.contains("WAVE"));
    }

    @Test
    public void transcribeAudio_includesClientTurnIdPartWhenSupplied() throws Exception {
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(VALID_STT_JSON));

        SpeakWiseApiService service = ApiClient.createService(
                mockWebServer.url("/").toString(),
                new FirebaseAuthInterceptor(forceRefresh -> "test-stt-jwt-token"),
                false
        );
        ConversationRepository repo = new ConversationRepository(service);
        File wavFile = createValidWav("turn_with_id.wav", 32_000L);

        Outcome outcome = new Outcome();
        repo.transcribeAudio("sess_12345", "turn_stable_xyz", wavFile, outcome.callback());
        outcome.await();

        assertNull(outcome.error.get());
        assertNotNull(outcome.success.get());

        RecordedRequest recorded = mockWebServer.takeRequest(2, TimeUnit.SECONDS);
        assertNotNull(recorded);
        String rawBody = recorded.getBody().readUtf8();
        assertTrue(rawBody.contains("name=\"session_id\""));
        assertTrue(rawBody.contains("sess_12345"));
        assertTrue(rawBody.contains("name=\"client_turn_id\""));
        assertTrue(rawBody.contains("turn_stable_xyz"));
        assertTrue(rawBody.contains("name=\"audio_file\"; filename=\"utterance.wav\""));
    }

    @Test
    public void transcribeAudio_retriesOnceOn401ReReadingSameWavFile() throws Exception {
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(401)
                .addHeader("Content-Type", "application/json")
                .setBody("{\"detail\":\"Authentication token has expired.\"}"));
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(VALID_STT_JSON));

        SpeakWiseApiService service = ApiClient.createService(
                mockWebServer.url("/").toString(),
                new FirebaseAuthInterceptor(
                        forceRefresh -> forceRefresh ? "fresh-stt-jwt" : "stale-stt-jwt"
                ),
                false
        );
        ConversationRepository repo = new ConversationRepository(service);
        File wavFile = createValidWav("turn_retry.wav", 32_000L);

        Outcome outcome = new Outcome();
        repo.transcribeAudio("sess_12345", wavFile, outcome.callback());
        outcome.await();

        assertNull(outcome.error.get());
        assertNotNull(outcome.success.get());
        assertEquals(2, mockWebServer.getRequestCount());

        RecordedRequest req1 = mockWebServer.takeRequest(2, TimeUnit.SECONDS);
        RecordedRequest req2 = mockWebServer.takeRequest(2, TimeUnit.SECONDS);
        assertEquals("Bearer stale-stt-jwt", req1.getHeader("Authorization"));
        assertEquals("Bearer fresh-stt-jwt", req2.getHeader("Authorization"));
        assertTrue(req2.getBodySize() > 32_000L);
    }

    @Test
    public void transcribeAudio_rejectsTooShortWavBeforeNetworkCall() throws Exception {
        SpeakWiseApiService service = ApiClient.createService(
                mockWebServer.url("/").toString(),
                new FirebaseAuthInterceptor(forceRefresh -> "test-jwt"),
                false
        );
        ConversationRepository repo = new ConversationRepository(service);
        File tooShort = createValidWav("short.wav", 8_000L); // 0.25s < 0.5s

        Outcome outcome = new Outcome();
        repo.transcribeAudio("sess_12345", tooShort, outcome.callback());
        outcome.await();

        assertNull(outcome.success.get());
        assertNotNull(outcome.error.get());
        assertTrue(outcome.error.get().contains("0.5 seconds"));
        assertEquals(0, mockWebServer.getRequestCount());
    }

    @Test
    public void transcribeAudio_rejectsBlankTranscriptIn200Response() throws Exception {
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody("{\"session_id\":\"sess_12345\",\"transcript\":\"   \",\"duration_sec\":1.0,\"words\":[]}"));

        SpeakWiseApiService service = ApiClient.createService(
                mockWebServer.url("/").toString(),
                new FirebaseAuthInterceptor(forceRefresh -> "test-jwt"),
                false
        );
        ConversationRepository repo = new ConversationRepository(service);
        File wavFile = createValidWav("blank_resp.wav", 32_000L);

        Outcome outcome = new Outcome();
        repo.transcribeAudio("sess_12345", wavFile, outcome.callback());
        outcome.await();

        assertNull(outcome.success.get());
        assertNotNull(outcome.error.get());
    }

    @Test
    public void transcribeAudio_surfacesBackend422And502ErrorDetails() throws Exception {
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(422)
                .addHeader("Content-Type", "application/json")
                .setBody("{\"detail\":\"No clear speech was detected. Please speak clearly and try again.\"}"));
        mockWebServer.enqueue(new MockResponse()
                .setResponseCode(502)
                .addHeader("Content-Type", "application/json")
                .setBody("{\"detail\":\"Speech recognition service is temporarily unavailable.\"}"));

        SpeakWiseApiService service = ApiClient.createService(
                mockWebServer.url("/").toString(),
                new FirebaseAuthInterceptor(forceRefresh -> "secret-token-never-shown"),
                false
        );
        ConversationRepository repo = new ConversationRepository(service);
        File wavFile = createValidWav("err_test.wav", 32_000L);

        Outcome out422 = new Outcome();
        repo.transcribeAudio("sess_12345", wavFile, out422.callback());
        out422.await();
        assertNull(out422.success.get());
        assertEquals(
                "No clear speech was detected. Please speak clearly and try again.",
                out422.error.get()
        );
        assertFalse(out422.error.get().contains("secret-token-never-shown"));

        Outcome out502 = new Outcome();
        repo.transcribeAudio("sess_12345", wavFile, out502.callback());
        out502.await();
        assertNull(out502.success.get());
        assertEquals(
                "Speech recognition service is temporarily unavailable.",
                out502.error.get()
        );
    }
}
