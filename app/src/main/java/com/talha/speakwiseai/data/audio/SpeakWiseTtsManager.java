package com.talha.speakwiseai.data.audio;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import java.util.Locale;

/**
 * Lifecycle-safe wrapper around Android's native {@link TextToSpeech}.
 * Guarantees that an asynchronous {@code onInit} callback can never start speech
 * after the hosting Activity has stopped or been destroyed.
 */
public class SpeakWiseTtsManager {

    public interface TtsListener {
        void onSpeakingStateChanged(boolean isSpeaking, @Nullable String activeMessageId);

        void onTtsUnavailable(@NonNull String reasonMessage);
    }

    /**
     * Minimal engine abstraction enabling pure-JVM unit tests for async init / stop / shutdown races.
     */
    public interface TtsEngine {
        int setLanguage(@NonNull Locale locale);

        int speak(@NonNull String text, int queueMode, @NonNull String utteranceId);

        void stop();

        void shutdown();
    }

    /**
     * Callback dispatcher abstraction (Android main Handler in production, direct in JVM tests).
     */
    public interface MainThreadDispatcher {
        void dispatch(@NonNull Runnable runnable);
    }

    private static final class QueuedUtterance {
        @NonNull
        final String messageId;
        @NonNull
        final String text;

        QueuedUtterance(@NonNull String messageId, @NonNull String text) {
            this.messageId = messageId;
            this.text = text;
        }
    }

    private final MainThreadDispatcher dispatcher;
    @Nullable
    private TtsListener listener;
    @Nullable
    private TtsEngine engine;

    private boolean initialized = false;
    private boolean available = false;
    private boolean activeForSpeech = false;
    private boolean shutdownRequested = false;

    @Nullable
    private QueuedUtterance pendingUtterance;
    @Nullable
    private String activeMessageId;

    /**
     * Production constructor backed by Android native {@link TextToSpeech}.
     */
    public SpeakWiseTtsManager(@NonNull Context context, @Nullable TtsListener listener) {
        this.listener = listener;
        Handler mainHandler = new Handler(Looper.getMainLooper());
        this.dispatcher = mainHandler::post;

        final TextToSpeech[] ttsHolder = new TextToSpeech[1];
        ttsHolder[0] = new TextToSpeech(context.getApplicationContext(), status -> {
            TextToSpeech tts = ttsHolder[0];
            if (tts == null) {
                onEngineInitialized(TextToSpeech.ERROR);
                return;
            }
            if (status == TextToSpeech.SUCCESS) {
                tts.setOnUtteranceProgressListener(new UtteranceProgressListener() {
                    @Override
                    public void onStart(String utteranceId) {
                        onUtteranceStarted(utteranceId);
                    }

                    @Override
                    public void onDone(String utteranceId) {
                        onUtteranceFinished(utteranceId);
                    }

                    @Override
                    @Deprecated
                    public void onError(String utteranceId) {
                        onUtteranceError(utteranceId);
                    }

                    @Override
                    public void onError(String utteranceId, int errorCode) {
                        onUtteranceError(utteranceId);
                    }
                });
            }
            onEngineInitialized(status);
        });

        this.engine = new TtsEngine() {
            @Override
            public int setLanguage(@NonNull Locale locale) {
                return ttsHolder[0].setLanguage(locale);
            }

            @Override
            public int speak(@NonNull String text, int queueMode, @NonNull String utteranceId) {
                return ttsHolder[0].speak(text, queueMode, null, utteranceId);
            }

            @Override
            public void stop() {
                ttsHolder[0].stop();
            }

            @Override
            public void shutdown() {
                ttsHolder[0].shutdown();
            }
        };
    }

    /**
     * Testable constructor accepting a fake {@link TtsEngine} and synchronous dispatcher.
     */
    public SpeakWiseTtsManager(
            @NonNull TtsEngine engine,
            @NonNull MainThreadDispatcher dispatcher,
            @Nullable TtsListener listener
    ) {
        this.engine = engine;
        this.dispatcher = dispatcher;
        this.listener = listener;
    }

    public synchronized void onActivityStarted() {
        if (!shutdownRequested) {
            activeForSpeech = true;
        }
    }

    /**
     * Must be called from {@code Activity.onStop()}. Immediately silences playback and clears
     * any queued utterance so a late async {@code onInit} cannot start speaking in the background.
     */
    public synchronized void onActivityStopped() {
        activeForSpeech = false;
        pendingUtterance = null;
        stopInternal();
    }

    /**
     * Must be called from {@code Activity.onDestroy()}. Permanently tears down the TTS engine.
     */
    public synchronized void shutdown() {
        if (shutdownRequested) {
            return;
        }
        shutdownRequested = true;
        activeForSpeech = false;
        pendingUtterance = null;
        stopInternal();
        if (engine != null) {
            try {
                engine.shutdown();
            } catch (RuntimeException ignored) {
                // Best-effort teardown
            }
            engine = null;
        }
        listener = null;
    }

    public synchronized boolean isSpeaking() {
        return activeMessageId != null;
    }

    @Nullable
    public synchronized String getActiveMessageId() {
        return activeMessageId;
    }

    public synchronized boolean isAvailable() {
        return available;
    }

    /**
     * Speaks {@code text} using {@link TextToSpeech#QUEUE_FLUSH}. If initialization is still in
     * progress while the Activity is active, only the latest utterance is queued for playback.
     */
    public synchronized void speak(@NonNull String messageId, @NonNull String text) {
        String cleanText = text.trim();
        if (cleanText.isEmpty() || shutdownRequested || !activeForSpeech) {
            return;
        }

        if (!initialized) {
            pendingUtterance = new QueuedUtterance(messageId, cleanText);
            return;
        }

        if (!available || engine == null) {
            return;
        }

        speakNow(messageId, cleanText);
    }

    /**
     * Stops any ongoing or queued speech immediately.
     */
    public synchronized void stop() {
        pendingUtterance = null;
        stopInternal();
    }

    /**
     * Invoked when the underlying TTS engine finishes asynchronous initialization.
     */
    public synchronized void onEngineInitialized(int status) {
        if (shutdownRequested) {
            // Activity was already destroyed before onInit arrived; ensure engine is shut down.
            if (engine != null) {
                try {
                    engine.shutdown();
                } catch (RuntimeException ignored) {
                    // Best-effort teardown
                }
                engine = null;
            }
            pendingUtterance = null;
            return;
        }

        initialized = true;
        if (status != TextToSpeech.SUCCESS || engine == null) {
            available = false;
            pendingUtterance = null;
            notifyUnavailable("Device text-to-speech is unavailable. You can still read all AI replies.");
            return;
        }

        int langResult = engine.setLanguage(Locale.US);
        if (isLanguageUnavailable(langResult)) {
            langResult = engine.setLanguage(Locale.ENGLISH);
        }

        if (isLanguageUnavailable(langResult)) {
            available = false;
            pendingUtterance = null;
            notifyUnavailable("English voice data is not installed on this device.");
            return;
        }

        available = true;

        // Guard: NEVER start speech if the Activity stopped before async init completed.
        if (!activeForSpeech) {
            pendingUtterance = null;
            return;
        }

        if (pendingUtterance != null) {
            QueuedUtterance queued = pendingUtterance;
            pendingUtterance = null;
            speakNow(queued.messageId, queued.text);
        }
    }

    public synchronized void onUtteranceStarted(@Nullable String utteranceId) {
        if (shutdownRequested || !activeForSpeech) {
            stopInternal();
            return;
        }
        activeMessageId = utteranceId;
        notifySpeakingState(true, utteranceId);
    }

    public synchronized void onUtteranceFinished(@Nullable String utteranceId) {
        if (utteranceId == null || utteranceId.equals(activeMessageId)) {
            activeMessageId = null;
            notifySpeakingState(false, null);
        }
    }

    public synchronized void onUtteranceError(@Nullable String utteranceId) {
        if (utteranceId == null || utteranceId.equals(activeMessageId)) {
            activeMessageId = null;
            notifySpeakingState(false, null);
        }
    }

    private void speakNow(@NonNull String messageId, @NonNull String text) {
        if (engine == null || shutdownRequested || !activeForSpeech) {
            return;
        }
        activeMessageId = messageId;
        notifySpeakingState(true, messageId);
        int result = engine.speak(text, TextToSpeech.QUEUE_FLUSH, messageId);
        if (result == TextToSpeech.ERROR) {
            activeMessageId = null;
            notifySpeakingState(false, null);
        }
    }

    private void stopInternal() {
        boolean wasSpeaking = activeMessageId != null;
        activeMessageId = null;
        if (engine != null) {
            try {
                engine.stop();
            } catch (RuntimeException ignored) {
                // Best-effort stop
            }
        }
        if (wasSpeaking) {
            notifySpeakingState(false, null);
        }
    }

    private void notifySpeakingState(boolean speaking, @Nullable String msgId) {
        TtsListener target = listener;
        if (target != null) {
            dispatcher.dispatch(() -> target.onSpeakingStateChanged(speaking, msgId));
        }
    }

    private void notifyUnavailable(@NonNull String reason) {
        TtsListener target = listener;
        if (target != null) {
            dispatcher.dispatch(() -> target.onTtsUnavailable(reason));
        }
    }

    private static boolean isLanguageUnavailable(int code) {
        return code == TextToSpeech.LANG_MISSING_DATA || code == TextToSpeech.LANG_NOT_SUPPORTED;
    }
}
