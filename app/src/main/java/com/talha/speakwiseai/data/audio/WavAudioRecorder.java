package com.talha.speakwiseai.data.audio;

import android.Manifest;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Handler;
import android.os.Looper;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.annotation.RequiresPermission;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Records 16,000 Hz, mono, 16-bit PCM audio via Android {@link AudioRecord} on a background thread,
 * writes a valid 44-byte WAV file to the app cache directory, enforces 0.5s–90s and 5 MB bounds,
 * and cleans up temporary files on cancel or error.
 */
public class WavAudioRecorder {

    public static final String CACHE_SUBDIR = "audio_recordings";
    private static final long TIMER_UPDATE_INTERVAL_MS = 200L;
    private static final Set<String> IN_USE_FILE_NAMES = ConcurrentHashMap.newKeySet();

    /**
     * Marks a temporary WAV file as actively in use (recording or pending upload) so
     * startup/orphan cleanup will never delete it.
     */
    public static void markFileInUse(@Nullable File wavFile) {
        if (wavFile != null && wavFile.getName() != null && !wavFile.getName().isEmpty()) {
            IN_USE_FILE_NAMES.add(wavFile.getName());
        }
    }

    /**
     * Unmarks a temporary WAV file after recording/upload finishes or is discarded.
     */
    public static void unmarkFileInUse(@Nullable File wavFile) {
        if (wavFile != null && wavFile.getName() != null) {
            IN_USE_FILE_NAMES.remove(wavFile.getName());
        }
    }

    public interface RecordingListener {
        void onRecordingStarted();

        void onElapsedTimeChanged(long elapsedMs);

        void onRecordingCompleted(@NonNull File wavFile, double durationSec, boolean reachedMaxLimit);

        void onRecordingCancelled();

        void onRecordingError(@NonNull String errorMessage);
    }

    private final File recordingsDir;
    private final Handler mainHandler;
    private final ExecutorService executor;

    private final AtomicBoolean recording = new AtomicBoolean(false);
    private final AtomicBoolean stopRequested = new AtomicBoolean(false);
    private final AtomicBoolean cancelRequested = new AtomicBoolean(false);
    private final AtomicBoolean released = new AtomicBoolean(false);

    public WavAudioRecorder(@NonNull File cacheDir) {
        this.recordingsDir = new File(cacheDir, CACHE_SUBDIR);
        this.mainHandler = new Handler(Looper.getMainLooper());
        this.executor = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "SpeakWise-WavAudioRecorder");
            t.setPriority(Thread.NORM_PRIORITY);
            return t;
        });
    }

    public boolean isRecording() {
        return recording.get();
    }

    /**
     * Starts a new recording session on the background thread. Duplicate calls while already
     * recording are ignored safely.
     */
    @RequiresPermission(Manifest.permission.RECORD_AUDIO)
    public boolean startRecording(@NonNull RecordingListener listener) {
        if (released.get()) {
            return false;
        }
        if (!recording.compareAndSet(false, true)) {
            // Prevent duplicate concurrent recording sessions
            return false;
        }
        stopRequested.set(false);
        cancelRequested.set(false);

        try {
            executor.execute(() -> runRecordingLoop(listener));
            return true;
        } catch (RuntimeException e) {
            recording.set(false);
            postError(listener, "Unable to start audio recorder right now. Please try again.");
            return false;
        }
    }

    /**
     * Requests the active recording to stop, finalize the WAV header, validate, and emit result.
     */
    public void stopAndFinalize() {
        if (recording.get()) {
            stopRequested.set(true);
        }
    }

    /**
     * Requests the active recording to stop and discard its temporary WAV file.
     */
    public void cancelRecording() {
        if (recording.get()) {
            cancelRequested.set(true);
            stopRequested.set(true);
        }
    }

    /**
     * Releases recorder resources for lifecycle teardown. Cancels any in-flight recording.
     */
    public void release() {
        if (released.compareAndSet(false, true)) {
            cancelRequested.set(true);
            stopRequested.set(true);
            executor.shutdown();
        }
    }

    /**
     * Cleans up any orphaned temporary WAV files inside the app cache subdirectory,
     * safely skipping any file currently marked as active (recording or pending upload).
     */
    public static void cleanupOrphanedFiles(@NonNull File cacheDir) {
        File dir = new File(cacheDir, CACHE_SUBDIR);
        if (!dir.exists() || !dir.isDirectory()) {
            return;
        }
        File[] files = dir.listFiles();
        if (files == null) {
            return;
        }
        for (File f : files) {
            if (f != null
                    && f.isFile()
                    && f.getName().endsWith(".wav")
                    && !IN_USE_FILE_NAMES.contains(f.getName())) {
                WavAudioHelper.deleteQuietly(f);
            }
        }
    }

    @RequiresPermission(Manifest.permission.RECORD_AUDIO)
    private void runRecordingLoop(@NonNull RecordingListener listener) {
        AudioRecord audioRecord = null;
        RandomAccessFile wavRaf = null;
        File outputFile = null;
        long totalPcmBytes = 0L;
        boolean reachedMaxLimit = false;
        boolean handedOff = false;

        try {
            if (!recordingsDir.exists() && !recordingsDir.mkdirs()) {
                postError(listener, "Unable to prepare temporary storage for audio recording.");
                return;
            }

            int minBufferSize = AudioRecord.getMinBufferSize(
                    WavAudioHelper.SAMPLE_RATE_HZ,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT
            );
            if (minBufferSize <= 0) {
                postError(listener, "Microphone audio configuration is not supported on this device.");
                return;
            }

            int bufferSizeBytes = Math.max(minBufferSize * 2, 4096);
            audioRecord = new AudioRecord(
                    MediaRecorder.AudioSource.MIC,
                    WavAudioHelper.SAMPLE_RATE_HZ,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufferSizeBytes
            );

            if (audioRecord.getState() != AudioRecord.STATE_INITIALIZED) {
                postError(listener, "Unable to initialize the microphone. Please check permissions and try again.");
                return;
            }

            outputFile = new File(recordingsDir, "turn_" + UUID.randomUUID() + ".wav");
            markFileInUse(outputFile);
            wavRaf = new RandomAccessFile(outputFile, "rw");
            wavRaf.setLength(0L);
            // Write 44-byte placeholder header; patched with exact byte count on completion
            WavAudioHelper.writeWavHeader(wavRaf, 0L);

            audioRecord.startRecording();
            if (audioRecord.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) {
                postError(listener, "Microphone could not start recording. Another app may be using it.");
                WavAudioHelper.deleteQuietly(outputFile);
                return;
            }

            postStarted(listener);

            byte[] readBuffer = new byte[bufferSizeBytes];
            long maxAllowedPcmBytes = Math.min(
                    WavAudioHelper.MAX_PCM_DATA_BYTES,
                    WavAudioHelper.MAX_FILE_SIZE_BYTES - WavAudioHelper.WAV_HEADER_SIZE
            );
            long lastTimerPostMs = 0L;

            while (!stopRequested.get() && !cancelRequested.get()) {
                int bytesRead = audioRecord.read(readBuffer, 0, readBuffer.length);
                if (bytesRead > 0) {
                    long remaining = maxAllowedPcmBytes - totalPcmBytes;
                    if (remaining <= 0L) {
                        reachedMaxLimit = true;
                        break;
                    }
                    int bytesToWrite = (int) Math.min(bytesRead, remaining);
                    // Keep 16-bit PCM frame alignment (even number of bytes)
                    bytesToWrite -= (bytesToWrite % WavAudioHelper.BLOCK_ALIGN);
                    if (bytesToWrite > 0) {
                        wavRaf.write(readBuffer, 0, bytesToWrite);
                        totalPcmBytes += bytesToWrite;
                    }

                    long elapsedMs = (long) (WavAudioHelper.calculateDurationSeconds(totalPcmBytes) * 1000.0);
                    if (elapsedMs - lastTimerPostMs >= TIMER_UPDATE_INTERVAL_MS) {
                        lastTimerPostMs = elapsedMs;
                        postElapsed(listener, elapsedMs);
                    }

                    if (totalPcmBytes >= maxAllowedPcmBytes) {
                        reachedMaxLimit = true;
                        break;
                    }
                } else if (bytesRead < 0) {
                    throw new IOException("AudioRecord read error code: " + bytesRead);
                }
            }

            // Finalize WAV header before closing file
            if (!cancelRequested.get()) {
                WavAudioHelper.writeWavHeader(wavRaf, totalPcmBytes);
                wavRaf.getFD().sync();
            }
            wavRaf.close();
            wavRaf = null;

            if (cancelRequested.get()) {
                WavAudioHelper.deleteQuietly(outputFile);
                postCancelled(listener);
                return;
            }

            WavAudioHelper.ValidationResult validation = WavAudioHelper.validateWavFile(outputFile);
            if (!validation.isValid()) {
                WavAudioHelper.deleteQuietly(outputFile);
                String msg = validation.getErrorMessage();
                postError(listener, msg != null ? msg : "Recorded audio could not be validated.");
                return;
            }

            handedOff = true;
            postCompleted(listener, outputFile, validation.getDurationSec(), reachedMaxLimit);
        } catch (SecurityException e) {
            WavAudioHelper.deleteQuietly(outputFile);
            postError(listener, "Microphone permission is required to record your spoken response.");
        } catch (IllegalStateException | IOException e) {
            WavAudioHelper.deleteQuietly(outputFile);
            postError(listener, "Audio recording failed. Please try again.");
        } finally {
            if (wavRaf != null) {
                try {
                    wavRaf.close();
                } catch (IOException ignored) {
                    // Best-effort close
                }
            }
            if (audioRecord != null) {
                try {
                    if (audioRecord.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) {
                        audioRecord.stop();
                    }
                } catch (IllegalStateException ignored) {
                    // Already stopped
                } finally {
                    audioRecord.release();
                }
            }
            recording.set(false);
            if (!handedOff || released.get()) {
                unmarkFileInUse(outputFile);
            }
        }
    }

    private void postStarted(@NonNull RecordingListener listener) {
        if (!released.get()) {
            mainHandler.post(listener::onRecordingStarted);
        }
    }

    private void postElapsed(@NonNull RecordingListener listener, long elapsedMs) {
        if (!released.get()) {
            mainHandler.post(() -> listener.onElapsedTimeChanged(elapsedMs));
        }
    }

    private void postCompleted(
            @NonNull RecordingListener listener,
            @NonNull File wavFile,
            double durationSec,
            boolean reachedMaxLimit
    ) {
        if (!released.get()) {
            mainHandler.post(() -> listener.onRecordingCompleted(wavFile, durationSec, reachedMaxLimit));
        } else {
            WavAudioHelper.deleteQuietly(wavFile);
        }
    }

    private void postCancelled(@NonNull RecordingListener listener) {
        if (!released.get()) {
            mainHandler.post(listener::onRecordingCancelled);
        }
    }

    private void postError(@NonNull RecordingListener listener, @NonNull String errorMessage) {
        if (!released.get()) {
            mainHandler.post(() -> listener.onRecordingError(errorMessage));
        }
    }
}
