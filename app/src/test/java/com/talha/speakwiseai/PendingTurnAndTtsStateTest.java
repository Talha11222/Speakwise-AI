package com.talha.speakwiseai;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import android.speech.tts.TextToSpeech;

import com.talha.speakwiseai.data.audio.SpeakWiseTtsManager;
import com.talha.speakwiseai.data.local.PendingTurnStore;
import com.talha.speakwiseai.data.model.PendingTurn;

import org.junit.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Unit tests for Stage 2B.4 PendingTurn persistence/expiry and SpeakWiseTtsManager
 * async initialization / stop / shutdown lifecycle safety.
 */
public class PendingTurnAndTtsStateTest {

    private static final class FakeTtsEngine implements SpeakWiseTtsManager.TtsEngine {
        int usResult = TextToSpeech.LANG_AVAILABLE;
        int enResult = TextToSpeech.LANG_AVAILABLE;
        int speakCalls = 0;
        int stopCalls = 0;
        int shutdownCalls = 0;
        String lastSpokenText;
        String lastUtteranceId;
        int lastQueueMode = -1;
        final List<Locale> requestedLocales = new ArrayList<>();

        @Override
        public int setLanguage(Locale locale) {
            requestedLocales.add(locale);
            if (Locale.US.equals(locale)) {
                return usResult;
            }
            return enResult;
        }

        @Override
        public int speak(String text, int queueMode, String utteranceId) {
            speakCalls++;
            lastSpokenText = text;
            lastQueueMode = queueMode;
            lastUtteranceId = utteranceId;
            return TextToSpeech.SUCCESS;
        }

        @Override
        public void stop() {
            stopCalls++;
        }

        @Override
        public void shutdown() {
            shutdownCalls++;
        }
    }

    @Test
    public void pendingTurnJson_roundTripsCleanlyAndRejectsMismatchOrExpiry() {
        long now = 1_765_000_000_000L;
        PendingTurn original = new PendingTurn(
                "sess_123",
                "turn_abc-999",
                "I enjoy practicing English every morning.",
                4.2,
                now
        );

        String json = PendingTurnStore.toJson(original);
        assertFalse(json.contains("Bearer"));
        assertFalse(json.contains("token"));

        PendingTurn restored = PendingTurnStore.fromJsonIfValid(
                json, "sess_123", now + 60_000L, PendingTurnStore.DEFAULT_MAX_AGE_MS
        );
        assertNotNull(restored);
        assertEquals("sess_123", restored.getSessionId());
        assertEquals("turn_abc-999", restored.getClientTurnId());
        assertEquals("turn_abc-999_user", restored.getUserMessageId());
        assertEquals("I enjoy practicing English every morning.", restored.getUserTranscript());
        assertEquals(4.2, restored.getDurationSec(), 0.001);

        // Wrong session ID rejected
        assertNull(PendingTurnStore.fromJsonIfValid(
                json, "sess_other", now + 60_000L, PendingTurnStore.DEFAULT_MAX_AGE_MS
        ));

        // Expired (> 24h) rejected
        assertNull(PendingTurnStore.fromJsonIfValid(
                json, "sess_123", now + PendingTurnStore.DEFAULT_MAX_AGE_MS + 1000L,
                PendingTurnStore.DEFAULT_MAX_AGE_MS
        ));

        // Corrupt JSON rejected safely
        assertNull(PendingTurnStore.fromJsonIfValid(
                "{not-json", "sess_123", now, PendingTurnStore.DEFAULT_MAX_AGE_MS
        ));
    }

    @Test
    public void ttsManager_queuesSpeakBeforeInitAndSpeaksWhenActiveOnInitSuccess() {
        FakeTtsEngine fake = new FakeTtsEngine();
        AtomicBoolean speakingFlag = new AtomicBoolean(false);
        AtomicReference<String> activeId = new AtomicReference<>();

        SpeakWiseTtsManager manager = new SpeakWiseTtsManager(
                fake,
                Runnable::run,
                new SpeakWiseTtsManager.TtsListener() {
                    @Override
                    public void onSpeakingStateChanged(boolean isSpeaking, String activeMessageId) {
                        speakingFlag.set(isSpeaking);
                        activeId.set(activeMessageId);
                    }

                    @Override
                    public void onTtsUnavailable(String reasonMessage) {
                        // Not expected
                    }
                }
        );

        manager.onActivityStarted();
        manager.speak("opening_ai", "Welcome! What topic would you like to discuss?");
        assertEquals(0, fake.speakCalls);

        manager.onEngineInitialized(TextToSpeech.SUCCESS);
        assertEquals(1, fake.speakCalls);
        assertEquals("opening_ai", fake.lastUtteranceId);
        assertEquals(TextToSpeech.QUEUE_FLUSH, fake.lastQueueMode);
        assertTrue(manager.isSpeaking());
        assertTrue(speakingFlag.get());
        assertEquals("opening_ai", activeId.get());

        manager.onUtteranceFinished("opening_ai");
        assertFalse(manager.isSpeaking());
        assertFalse(speakingFlag.get());
        assertNull(activeId.get());
    }

    @Test
    public void ttsManager_doesNotSpeakIfActivityStoppedBeforeAsyncOnInit() {
        FakeTtsEngine fake = new FakeTtsEngine();
        SpeakWiseTtsManager manager = new SpeakWiseTtsManager(fake, Runnable::run, null);

        manager.onActivityStarted();
        manager.speak("opening_ai", "This should never play after leaving the screen.");

        // User backgrounds or leaves ConversationActivity before async onInit fires
        manager.onActivityStopped();
        manager.onEngineInitialized(TextToSpeech.SUCCESS);

        assertEquals(0, fake.speakCalls);
        assertFalse(manager.isSpeaking());
        assertTrue(manager.isAvailable());
    }

    @Test
    public void ttsManager_doesNotSpeakIfShutdownCalledBeforeAsyncOnInit() {
        FakeTtsEngine fake = new FakeTtsEngine();
        SpeakWiseTtsManager manager = new SpeakWiseTtsManager(fake, Runnable::run, null);

        manager.onActivityStarted();
        manager.speak("opening_ai", "Must not speak after destroy.");
        manager.shutdown();

        // Late async callback arrives after onDestroy()
        manager.onEngineInitialized(TextToSpeech.SUCCESS);

        assertEquals(0, fake.speakCalls);
        assertEquals(1, fake.shutdownCalls);
        assertFalse(manager.isSpeaking());
    }

    @Test
    public void ttsManager_fallsBackToLocaleEnglishWhenUsUnavailable() {
        FakeTtsEngine fake = new FakeTtsEngine();
        fake.usResult = TextToSpeech.LANG_MISSING_DATA;
        fake.enResult = TextToSpeech.LANG_AVAILABLE;

        SpeakWiseTtsManager manager = new SpeakWiseTtsManager(fake, Runnable::run, null);
        manager.onActivityStarted();
        manager.onEngineInitialized(TextToSpeech.SUCCESS);

        assertTrue(manager.isAvailable());
        assertEquals(2, fake.requestedLocales.size());
        assertEquals(Locale.US, fake.requestedLocales.get(0));
        assertEquals(Locale.ENGLISH, fake.requestedLocales.get(1));

        manager.speak("turn_1_ai", "Great answer!");
        assertEquals(1, fake.speakCalls);
    }

    @Test
    public void ttsManager_reportsUnavailableGracefullyWhenNoEnglishVoice() {
        FakeTtsEngine fake = new FakeTtsEngine();
        fake.usResult = TextToSpeech.LANG_NOT_SUPPORTED;
        fake.enResult = TextToSpeech.LANG_MISSING_DATA;

        AtomicReference<String> unavailableReason = new AtomicReference<>();
        SpeakWiseTtsManager manager = new SpeakWiseTtsManager(
                fake,
                Runnable::run,
                new SpeakWiseTtsManager.TtsListener() {
                    @Override
                    public void onSpeakingStateChanged(boolean isSpeaking, String activeMessageId) {
                        // Not expected
                    }

                    @Override
                    public void onTtsUnavailable(String reasonMessage) {
                        unavailableReason.set(reasonMessage);
                    }
                }
        );

        manager.onActivityStarted();
        manager.onEngineInitialized(TextToSpeech.SUCCESS);

        assertFalse(manager.isAvailable());
        assertNotNull(unavailableReason.get());

        manager.speak("turn_1_ai", "Should not crash");
        assertEquals(0, fake.speakCalls);
    }

    @Test
    public void ttsManager_stopClearsSpeakingStateImmediately() {
        FakeTtsEngine fake = new FakeTtsEngine();
        AtomicBoolean speakingFlag = new AtomicBoolean(false);
        SpeakWiseTtsManager manager = new SpeakWiseTtsManager(
                fake,
                Runnable::run,
                new SpeakWiseTtsManager.TtsListener() {
                    @Override
                    public void onSpeakingStateChanged(boolean isSpeaking, String activeMessageId) {
                        speakingFlag.set(isSpeaking);
                    }

                    @Override
                    public void onTtsUnavailable(String reasonMessage) {
                        // Not expected
                    }
                }
        );

        manager.onActivityStarted();
        manager.onEngineInitialized(TextToSpeech.SUCCESS);
        manager.speak("turn_1_ai", "Hello there");
        assertTrue(speakingFlag.get());

        manager.stop();
        assertFalse(manager.isSpeaking());
        assertFalse(speakingFlag.get());
        assertTrue(fake.stopCalls >= 1);
    }
}
