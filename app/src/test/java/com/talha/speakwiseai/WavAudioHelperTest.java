package com.talha.speakwiseai;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import com.talha.speakwiseai.data.audio.WavAudioHelper;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.File;
import java.io.FileOutputStream;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Unit tests for Stage 2B.3 WAV header generation, byte/duration calculations,
 * and min/max/corruption validation.
 */
public class WavAudioHelperTest {

    @Rule
    public TemporaryFolder tempFolder = new TemporaryFolder();

    @Test
    public void buildWavHeader_generatesExact44BytePcm16kHzMonoHeader() {
        long pcmBytes = 32_000L; // 1.0 second
        byte[] header = WavAudioHelper.buildWavHeader(pcmBytes);

        assertEquals(44, header.length);
        assertEquals("RIFF", new String(header, 0, 4));
        assertEquals("WAVE", new String(header, 8, 4));
        assertEquals("fmt ", new String(header, 12, 4));
        assertEquals("data", new String(header, 36, 4));

        ByteBuffer buf = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(36 + 32_000, buf.getInt(4));   // RIFF chunk size
        assertEquals(16, buf.getInt(16));           // PCM subchunk1 size
        assertEquals(1, buf.getShort(20));          // AudioFormat = PCM (1)
        assertEquals(1, buf.getShort(22));          // NumChannels = Mono (1)
        assertEquals(16_000, buf.getInt(24));       // SampleRate = 16000 Hz
        assertEquals(32_000, buf.getInt(28));       // ByteRate = 16000 * 1 * 2
        assertEquals(2, buf.getShort(32));          // BlockAlign = 1 * 2
        assertEquals(16, buf.getShort(34));         // BitsPerSample = 16
        assertEquals(32_000, buf.getInt(40));       // Data subchunk2 size
    }

    @Test
    public void durationAndByteSizeCalculations_match16kHzMono16BitPcm() {
        assertEquals(16_000L, WavAudioHelper.MIN_PCM_DATA_BYTES);
        assertEquals(2_880_000L, WavAudioHelper.MAX_PCM_DATA_BYTES);

        assertEquals(0.5, WavAudioHelper.calculateDurationSeconds(16_000L), 0.0001);
        assertEquals(1.0, WavAudioHelper.calculateDurationSeconds(32_000L), 0.0001);
        assertEquals(90.0, WavAudioHelper.calculateDurationSeconds(2_880_000L), 0.0001);
        assertEquals(0.0, WavAudioHelper.calculateDurationSeconds(0L), 0.0001);

        assertEquals(16_044L, WavAudioHelper.calculateTotalWavSizeBytes(16_000L));
        long max90sTotal = WavAudioHelper.calculateTotalWavSizeBytes(2_880_000L);
        assertEquals(2_880_044L, max90sTotal);
        assertTrue("90s WAV must fit safely under 5 MB", max90sTotal < WavAudioHelper.MAX_FILE_SIZE_BYTES);
    }

    @Test
    public void validateWavFile_acceptsValidHalfSecondAndThreeSecondWav() throws Exception {
        File minValid = createSyntheticWav("min_valid.wav", WavAudioHelper.MIN_PCM_DATA_BYTES);
        WavAudioHelper.ValidationResult resMin = WavAudioHelper.validateWavFile(minValid);
        assertTrue(resMin.isValid());
        assertEquals(0.5, resMin.getDurationSec(), 0.001);
        assertEquals(16_044L, resMin.getFileSizeBytes());

        File threeSec = createSyntheticWav("three_sec.wav", 96_000L);
        WavAudioHelper.ValidationResult res3s = WavAudioHelper.validateWavFile(threeSec);
        assertTrue(res3s.isValid());
        assertEquals(3.0, res3s.getDurationSec(), 0.001);
    }

    @Test
    public void validateWavFile_rejectsRecordingShorterThanHalfSecond() throws Exception {
        // 0.49 seconds = 15,680 bytes (< 16,000 byte minimum)
        File tooShort = createSyntheticWav("too_short.wav", 15_680L);
        WavAudioHelper.ValidationResult result = WavAudioHelper.validateWavFile(tooShort);

        assertFalse(result.isValid());
        assertNotNull(result.getErrorMessage());
        assertTrue(result.getErrorMessage().contains("0.5 seconds"));
    }

    @Test
    public void validateWavFile_rejectsRecordingExceeding90Seconds() throws Exception {
        // 91 seconds = 2,912,000 PCM bytes (> 90s limit, still < 5 MB)
        File tooLong = createSyntheticWav("too_long.wav", 91L * WavAudioHelper.BYTE_RATE);
        WavAudioHelper.ValidationResult result = WavAudioHelper.validateWavFile(tooLong);

        assertFalse(result.isValid());
        assertNotNull(result.getErrorMessage());
        assertTrue(result.getErrorMessage().contains("90-second"));
    }

    @Test
    public void validateWavFile_rejectsFileExceeding5MB() throws Exception {
        File oversized = tempFolder.newFile("oversized.wav");
        try (RandomAccessFile raf = new RandomAccessFile(oversized, "rw")) {
            raf.setLength(WavAudioHelper.MAX_FILE_SIZE_BYTES + 1024L);
        }
        WavAudioHelper.ValidationResult result = WavAudioHelper.validateWavFile(oversized);

        assertFalse(result.isValid());
        assertNotNull(result.getErrorMessage());
        assertTrue(result.getErrorMessage().contains("5 MB"));
    }

    @Test
    public void validateWavFile_rejectsEmptyCorruptAndMismatchedFiles() throws Exception {
        // 1. Empty 0-byte file
        File empty = tempFolder.newFile("empty.wav");
        assertFalse(WavAudioHelper.validateWavFile(empty).isValid());

        // 2. Non-RIFF garbage bytes
        File nonWav = tempFolder.newFile("not_wav.wav");
        try (FileOutputStream fos = new FileOutputStream(nonWav)) {
            fos.write(new byte[20_000]);
        }
        assertFalse(WavAudioHelper.validateWavFile(nonWav).isValid());

        // 3. Header claims 32,000 bytes but actual file only has 16,000 PCM bytes
        File mismatched = createSyntheticWav("mismatched.wav", 16_000L);
        try (RandomAccessFile raf = new RandomAccessFile(mismatched, "rw")) {
            WavAudioHelper.writeWavHeader(raf, 32_000L);
        }
        assertFalse(WavAudioHelper.validateWavFile(mismatched).isValid());
    }

    private File createSyntheticWav(String filename, long pcmBytes) throws Exception {
        File file = tempFolder.newFile(filename);
        try (RandomAccessFile raf = new RandomAccessFile(file, "rw")) {
            WavAudioHelper.writeWavHeader(raf, pcmBytes);
            raf.setLength(WavAudioHelper.WAV_HEADER_SIZE + pcmBytes);
        }
        return file;
    }
}
