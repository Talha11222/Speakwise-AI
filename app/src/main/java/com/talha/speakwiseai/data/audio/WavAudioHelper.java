package com.talha.speakwiseai.data.audio;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Pure-Java WAV header generator, byte/duration calculator, and pre-upload validator
 * for 16,000 Hz, mono, 16-bit PCM recordings.
 */
public final class WavAudioHelper {

    public static final int SAMPLE_RATE_HZ = 16_000;
    public static final int CHANNELS = 1;
    public static final int BITS_PER_SAMPLE = 16;
    public static final int BYTES_PER_SAMPLE = BITS_PER_SAMPLE / 8;
    public static final int BYTE_RATE = SAMPLE_RATE_HZ * CHANNELS * BYTES_PER_SAMPLE; // 32,000 B/s
    public static final int BLOCK_ALIGN = CHANNELS * BYTES_PER_SAMPLE; // 2 bytes
    public static final int PCM_AUDIO_FORMAT = 1;
    public static final int PCM_SUBCHUNK1_SIZE = 16;
    public static final int WAV_HEADER_SIZE = 44;

    public static final double MIN_DURATION_SEC = 0.5;
    public static final double MAX_DURATION_SEC = 90.0;
    public static final long MAX_FILE_SIZE_BYTES = 5L * 1024L * 1024L; // 5 MB

    public static final long MIN_PCM_DATA_BYTES = (long) (MIN_DURATION_SEC * BYTE_RATE); // 16,000 B
    public static final long MAX_PCM_DATA_BYTES = (long) (MAX_DURATION_SEC * BYTE_RATE); // 2,880,000 B

    private WavAudioHelper() {
        // Utility class
    }

    public static final class ValidationResult {
        private final boolean valid;
        private final double durationSec;
        private final long fileSizeBytes;
        @Nullable
        private final String errorMessage;

        private ValidationResult(
                boolean valid,
                double durationSec,
                long fileSizeBytes,
                @Nullable String errorMessage
        ) {
            this.valid = valid;
            this.durationSec = durationSec;
            this.fileSizeBytes = fileSizeBytes;
            this.errorMessage = errorMessage;
        }

        @NonNull
        public static ValidationResult valid(double durationSec, long fileSizeBytes) {
            return new ValidationResult(true, durationSec, fileSizeBytes, null);
        }

        @NonNull
        public static ValidationResult invalid(@NonNull String errorMessage) {
            return new ValidationResult(false, 0.0, 0L, errorMessage);
        }

        public boolean isValid() {
            return valid;
        }

        public double getDurationSec() {
            return durationSec;
        }

        public long getFileSizeBytes() {
            return fileSizeBytes;
        }

        @Nullable
        public String getErrorMessage() {
            return errorMessage;
        }
    }

    /**
     * Builds a standard 44-byte RIFF/WAVE header for 16 kHz, mono, 16-bit PCM audio.
     */
    @NonNull
    public static byte[] buildWavHeader(long pcmDataSizeBytes) {
        if (pcmDataSizeBytes < 0 || pcmDataSizeBytes > (Integer.MAX_VALUE - 36L)) {
            throw new IllegalArgumentException("Invalid PCM data size: " + pcmDataSizeBytes);
        }
        int dataSize = (int) pcmDataSizeBytes;
        int riffChunkSize = 36 + dataSize;

        ByteBuffer buffer = ByteBuffer.allocate(WAV_HEADER_SIZE).order(ByteOrder.LITTLE_ENDIAN);
        // RIFF chunk descriptor
        buffer.put((byte) 'R');
        buffer.put((byte) 'I');
        buffer.put((byte) 'F');
        buffer.put((byte) 'F');
        buffer.putInt(riffChunkSize);
        buffer.put((byte) 'W');
        buffer.put((byte) 'A');
        buffer.put((byte) 'V');
        buffer.put((byte) 'E');

        // fmt sub-chunk
        buffer.put((byte) 'f');
        buffer.put((byte) 'm');
        buffer.put((byte) 't');
        buffer.put((byte) ' ');
        buffer.putInt(PCM_SUBCHUNK1_SIZE);
        buffer.putShort((short) PCM_AUDIO_FORMAT);
        buffer.putShort((short) CHANNELS);
        buffer.putInt(SAMPLE_RATE_HZ);
        buffer.putInt(BYTE_RATE);
        buffer.putShort((short) BLOCK_ALIGN);
        buffer.putShort((short) BITS_PER_SAMPLE);

        // data sub-chunk
        buffer.put((byte) 'd');
        buffer.put((byte) 'a');
        buffer.put((byte) 't');
        buffer.put((byte) 'a');
        buffer.putInt(dataSize);

        return buffer.array();
    }

    /**
     * Writes or updates the 44-byte WAV header at byte offset 0 of the given file.
     */
    public static void writeWavHeader(
            @NonNull RandomAccessFile randomAccessFile,
            long pcmDataSizeBytes
    ) throws IOException {
        randomAccessFile.seek(0L);
        randomAccessFile.write(buildWavHeader(pcmDataSizeBytes));
    }

    public static double calculateDurationSeconds(long pcmDataSizeBytes) {
        if (pcmDataSizeBytes <= 0L) {
            return 0.0;
        }
        return pcmDataSizeBytes / (double) BYTE_RATE;
    }

    public static long calculateTotalWavSizeBytes(long pcmDataSizeBytes) {
        return WAV_HEADER_SIZE + Math.max(0L, pcmDataSizeBytes);
    }

    /**
     * Validates that the file exists, has a valid 16 kHz mono 16-bit PCM WAV header,
     * meets the 0.5s minimum duration, and stays within the 90s / 5 MB limits.
     */
    @NonNull
    public static ValidationResult validateWavFile(@Nullable File file) {
        if (file == null || !file.exists() || !file.isFile() || !file.canRead()) {
            return ValidationResult.invalid("Recorded audio file could not be read. Please try again.");
        }

        long fileLength = file.length();
        if (fileLength == 0L) {
            return ValidationResult.invalid("Recording is empty. Please speak into the microphone and try again.");
        }
        if (fileLength > MAX_FILE_SIZE_BYTES) {
            return ValidationResult.invalid("Audio recording exceeds the 5 MB upload limit. Please record a shorter response.");
        }
        if (fileLength < WAV_HEADER_SIZE) {
            return ValidationResult.invalid("Recorded audio file is incomplete. Please try again.");
        }

        byte[] header = new byte[WAV_HEADER_SIZE];
        try (FileInputStream fis = new FileInputStream(file)) {
            int totalRead = 0;
            while (totalRead < WAV_HEADER_SIZE) {
                int read = fis.read(header, totalRead, WAV_HEADER_SIZE - totalRead);
                if (read < 0) {
                    break;
                }
                totalRead += read;
            }
            if (totalRead < WAV_HEADER_SIZE) {
                return ValidationResult.invalid("Recorded audio header is incomplete. Please try again.");
            }
        } catch (IOException e) {
            return ValidationResult.invalid("Unable to inspect recorded audio file. Please try again.");
        }

        ByteBuffer buf = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN);
        if (header[0] != 'R' || header[1] != 'I' || header[2] != 'F' || header[3] != 'F'
                || header[8] != 'W' || header[9] != 'A' || header[10] != 'V' || header[11] != 'E'
                || header[12] != 'f' || header[13] != 'm' || header[14] != 't' || header[15] != ' '
                || header[36] != 'd' || header[37] != 'a' || header[38] != 't' || header[39] != 'a') {
            return ValidationResult.invalid("Invalid WAV file format. Please record again.");
        }

        long riffChunkSize = Integer.toUnsignedLong(buf.getInt(4));
        int subchunk1Size = buf.getInt(16);
        int audioFormat = Short.toUnsignedInt(buf.getShort(20));
        int channels = Short.toUnsignedInt(buf.getShort(22));
        int sampleRate = buf.getInt(24);
        int byteRate = buf.getInt(28);
        int blockAlign = Short.toUnsignedInt(buf.getShort(32));
        int bitsPerSample = Short.toUnsignedInt(buf.getShort(34));
        long dataChunkSize = Integer.toUnsignedLong(buf.getInt(40));

        if (subchunk1Size != PCM_SUBCHUNK1_SIZE
                || audioFormat != PCM_AUDIO_FORMAT
                || channels != CHANNELS
                || sampleRate != SAMPLE_RATE_HZ
                || byteRate != BYTE_RATE
                || blockAlign != BLOCK_ALIGN
                || bitsPerSample != BITS_PER_SAMPLE) {
            return ValidationResult.invalid("Unsupported WAV audio encoding. Expected 16 kHz mono 16-bit PCM.");
        }

        long expectedDataSize = fileLength - WAV_HEADER_SIZE;
        if (dataChunkSize != expectedDataSize || riffChunkSize != (36L + dataChunkSize)) {
            return ValidationResult.invalid("Recorded audio file size is inconsistent. Please record again.");
        }

        if (dataChunkSize < MIN_PCM_DATA_BYTES) {
            return ValidationResult.invalid(
                    "Recording is too short. Please speak for at least 0.5 seconds."
            );
        }
        if (dataChunkSize > MAX_PCM_DATA_BYTES) {
            return ValidationResult.invalid(
                    "Recording exceeds the 90-second limit. Please record a shorter response."
            );
        }

        double durationSec = calculateDurationSeconds(dataChunkSize);
        return ValidationResult.valid(durationSec, fileLength);
    }

    public static void deleteQuietly(@Nullable File file) {
        if (file != null && file.exists()) {
            //noinspection ResultOfMethodCallIgnored
            file.delete();
        }
    }
}
