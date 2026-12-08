import array
import math
import random
import struct

import pytest
from pydantic import ValidationError

from app.schemas.conversation import WordTimestampSchema
from app.schemas.turn_evidence import TurnEvidenceDocumentSchema
from app.services.audio_evidence_extractor import (
    analyze_wav_audio,
    extract_turn_evidence,
    sanitize_whisper_words,
)


def _build_pcm16_wav(
    samples: list[int],
    sample_rate: int = 16000,
    channels: int = 1,
    audio_format: int = 1,
    bits_per_sample: int = 16,
) -> bytes:
    pcm = array.array("h", samples).tobytes()
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    riff_size = 36 + len(pcm)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        audio_format,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        len(pcm),
    )
    return header + pcm


def _sine_segment(
    duration_sec: float,
    amplitude: int,
    freq_hz: float = 440.0,
    sample_rate: int = 16000,
) -> list[int]:
    n = int(round(duration_sec * sample_rate))
    return [
        int(max(-32768, min(32767, round(amplitude * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)))))
        for i in range(n)
    ]


def _silence_segment(duration_sec: float, sample_rate: int = 16000) -> list[int]:
    return [0] * int(round(duration_sec * sample_rate))


def _noise_segment(
    duration_sec: float,
    amplitude: int,
    seed: int = 42,
    sample_rate: int = 16000,
) -> list[int]:
    rng = random.Random(seed)
    n = int(round(duration_sec * sample_rate))
    return [rng.randint(-amplitude, amplitude) for _ in range(n)]


def test_clean_synthetic_speech_bursts_and_timestamps_produce_completed_evidence():
    # Controlled synthetic audio: 0.4s silence, 1.5s tone, 0.9s silence (long pause), 1.5s tone, 0.7s silence = 5.0s
    samples = (
        _silence_segment(0.4)
        + _sine_segment(1.5, amplitude=7000)
        + _silence_segment(0.9)
        + _sine_segment(1.5, amplitude=7000)
        + _silence_segment(0.7)
    )
    wav = _build_pcm16_wav(samples)

    transcript = "I usually wake up early and drink a warm cup of tea."
    words = [
        WordTimestampSchema(word="I", start_sec=0.40, end_sec=0.52),
        WordTimestampSchema(word="usually", start_sec=0.55, end_sec=0.90),
        WordTimestampSchema(word="wake", start_sec=0.92, end_sec=1.12),
        WordTimestampSchema(word="up", start_sec=1.15, end_sec=1.28),
        WordTimestampSchema(word="early", start_sec=1.30, end_sec=1.60),
        WordTimestampSchema(word="and", start_sec=1.62, end_sec=1.80),
        # 0.95s long pause before next run
        WordTimestampSchema(word="drink", start_sec=2.75, end_sec=3.00),
        WordTimestampSchema(word="a", start_sec=3.02, end_sec=3.10),
        WordTimestampSchema(word="warm", start_sec=3.12, end_sec=3.40),
        WordTimestampSchema(word="cup", start_sec=3.42, end_sec=3.65),
        # 0.30s short pause
        WordTimestampSchema(word="of", start_sec=3.95, end_sec=4.05),
        WordTimestampSchema(word="tea.", start_sec=4.07, end_sec=4.30),
    ]

    evidence = extract_turn_evidence(
        session_id="sess_clean_1",
        turn_id="turn_clean_001",
        uid="uid_learner_1",
        wav_bytes=wav,
        transcript=transcript,
        duration_sec=5.0,
        words=words,
        now_ms=1765123456789,
    )

    assert evidence.extraction_status == "COMPLETED"
    assert evidence.quality.flags == []
    assert evidence.quality.confidence == 1.0

    # Audio summary
    assert evidence.audio_summary is not None
    assert evidence.audio_summary.total_duration_sec == 5.0
    assert evidence.audio_summary.speech_duration_reliable is True
    assert 2.5 <= evidence.audio_summary.speech_duration_sec <= 3.6
    assert evidence.audio_summary.acoustic_pause_count == 1
    assert evidence.audio_summary.clipping_ratio == 0.0

    # Whisper & fluency metrics
    fm = evidence.fluency_metrics
    assert evidence.whisper_summary.word_count == 12
    assert evidence.whisper_summary.timestamped_word_count == 12
    assert fm.wpm == pytest.approx(144.0, abs=0.5)
    assert fm.lexical_pause_count == 2  # 0.95s and 0.30s
    assert fm.long_pause_count == 1  # 0.95s >= 0.75s
    assert fm.max_pause_duration_sec == pytest.approx(0.95, abs=0.01)
    assert fm.mean_pause_duration_sec == pytest.approx(0.625, abs=0.01)
    # Runs: [6 words, 4 words, 2 words] -> MLR = 4.0
    assert fm.mean_length_of_run == pytest.approx(4.0, abs=0.01)
    assert fm.filler_count == 0
    assert fm.immediate_repetition_count == 0

    # Articulation rate uses VAD speech duration (< 5.0s) so must exceed overall WPM
    assert fm.articulation_rate_wpm is not None
    assert fm.articulation_rate_wpm > fm.wpm
    assert "wpm" in fm.whisper_derived_metrics
    assert "articulation_rate_wpm" in fm.audio_derived_metrics
    assert fm.unavailable_metrics == []


def test_all_silence_audio_marks_unreliable_and_never_fabricates_articulation_rate():
    wav = _build_pcm16_wav(_silence_segment(3.0))
    evidence = extract_turn_evidence(
        session_id="sess_silent",
        turn_id="turn_silent_1",
        uid="uid_1",
        wav_bytes=wav,
        transcript="Hello this is a test sentence here",
        duration_sec=3.0,
        words=[
            {"word": "Hello", "start_sec": 0.1, "end_sec": 0.4},
            {"word": "this", "start_sec": 0.5, "end_sec": 0.7},
            {"word": "is", "start_sec": 0.8, "end_sec": 0.9},
            {"word": "a", "start_sec": 1.0, "end_sec": 1.1},
            {"word": "test", "start_sec": 1.2, "end_sec": 1.5},
            {"word": "sentence", "start_sec": 1.6, "end_sec": 2.0},
            {"word": "here", "start_sec": 2.1, "end_sec": 2.4},
        ],
    )

    assert evidence.extraction_status == "PARTIAL"
    assert evidence.audio_summary is not None
    assert evidence.audio_summary.speech_duration_reliable is False
    assert "ALL_SILENCE" in evidence.quality.flags
    assert "LOW_VOLUME" in evidence.quality.flags
    assert evidence.fluency_metrics.articulation_rate_wpm is None
    assert "articulation_rate_wpm" in evidence.fluency_metrics.unavailable_metrics
    assert evidence.fluency_metrics.wpm is not None


def test_high_background_noise_flags_noise_and_withholds_articulation_rate():
    # Loud constant noise floor (~ -11 dBFS) drowning out speech contrast
    wav = _build_pcm16_wav(_noise_segment(3.0, amplitude=14000, seed=7))
    audio_summary, flags = analyze_wav_audio(wav)

    assert audio_summary is not None
    assert "HIGH_BACKGROUND_NOISE" in flags
    assert audio_summary.speech_duration_reliable is False

    evidence = extract_turn_evidence(
        session_id="sess_noisy",
        turn_id="turn_noisy_1",
        uid="uid_1",
        wav_bytes=wav,
        transcript="This recording has very loud background noise around me",
        duration_sec=3.0,
        words=[],
    )
    assert evidence.extraction_status == "PARTIAL"
    assert evidence.fluency_metrics.articulation_rate_wpm is None
    assert "articulation_rate_wpm" in evidence.fluency_metrics.unavailable_metrics


def test_clipped_audio_flags_audio_clipping():
    # Hard-clipped square-like burst hitting full scale 32767
    clipped_burst = [32767 if (i // 20) % 2 == 0 else -32768 for i in range(16000)]
    samples = _silence_segment(0.5) + clipped_burst + _silence_segment(0.5)
    wav = _build_pcm16_wav(samples)

    audio_summary, flags = analyze_wav_audio(wav)
    assert audio_summary is not None
    assert audio_summary.clipping_ratio is not None
    assert audio_summary.clipping_ratio >= 0.45
    assert "AUDIO_CLIPPING" in flags


def test_short_utterance_marks_unavailable_rates_without_fabrication():
    samples = _silence_segment(0.1) + _sine_segment(0.6, amplitude=6000) + _silence_segment(0.1)
    wav = _build_pcm16_wav(samples)

    evidence = extract_turn_evidence(
        session_id="sess_short",
        turn_id="turn_short_1",
        uid="uid_1",
        wav_bytes=wav,
        transcript="Yes sure",
        duration_sec=0.8,
        words=[
            {"word": "Yes", "start_sec": 0.1, "end_sec": 0.35},
            {"word": "sure", "start_sec": 0.4, "end_sec": 0.7},
        ],
    )

    assert evidence.extraction_status == "PARTIAL"
    assert "SHORT_UTTERANCE" in evidence.quality.flags
    assert "TOO_FEW_WORDS" in evidence.quality.flags
    assert evidence.fluency_metrics.pauses_per_minute is None
    assert evidence.fluency_metrics.mean_length_of_run is None
    assert "pauses_per_minute" in evidence.fluency_metrics.unavailable_metrics
    assert "mean_length_of_run" in evidence.fluency_metrics.unavailable_metrics


def test_malformed_overlapping_and_zero_duration_timestamps_handled_safely():
    raw_words = [
        {"word": "   ", "start_sec": 0.1, "end_sec": 0.2},  # blank -> reject
        {"word": "neg", "start_sec": -0.5, "end_sec": 0.2},  # negative -> reject
        {"word": "inv", "start_sec": 1.0, "end_sec": 0.5},  # inverted -> reject
        {"word": "nan", "start_sec": float("nan"), "end_sec": 0.5},  # NaN -> reject
        {"word": "huge", "start_sec": 999.0, "end_sec": 999.5},  # out of bounds -> reject
        {"word": "Hello", "start_sec": 0.20, "end_sec": 0.60},  # valid #1
        {"word": "backward", "start_sec": 0.10, "end_sec": 0.30},  # jumps before prev start -> reject
        {"word": "world", "start_sec": 0.55, "end_sec": 0.90},  # overlaps prev_end (0.60) -> clamp gap to 0.0
        {"word": "today", "start_sec": 1.20, "end_sec": 1.20},  # zero-duration -> keep & flag
    ]

    summary, flags, gaps = sanitize_whisper_words(
        raw_words=raw_words,
        transcript="Hello world today",
        duration_sec=3.0,
    )

    assert summary.rejected_word_count == 6
    assert summary.timestamped_word_count == 3
    assert [w.word for w in summary.words] == ["Hello", "world", "today"]
    assert summary.overlap_adjusted_count == 1
    assert summary.zero_duration_word_count == 1
    assert gaps == [0.0, 0.3]
    assert "MALFORMED_TIMESTAMPS_DROPPED" in flags
    assert "TIMESTAMP_OVERLAP_ADJUSTED" in flags
    assert "ZERO_DURATION_WORDS" in flags


def test_fillers_and_immediate_repetitions_counted_accurately():
    samples = _silence_segment(0.3) + _sine_segment(2.4, amplitude=6500) + _silence_segment(0.3)
    wav = _build_pcm16_wav(samples)

    transcript = "Um, I, I think, you know, uh the the food was erm really good."
    evidence = extract_turn_evidence(
        session_id="sess_fillers",
        turn_id="turn_fillers_1",
        uid="uid_1",
        wav_bytes=wav,
        transcript=transcript,
        duration_sec=3.0,
        words=[],
    )

    fm = evidence.fluency_metrics
    # Fillers: um, you know, uh, erm = 4
    assert fm.filler_count == 4
    # Immediate repetitions: "i i" and "the the" = 2
    assert fm.immediate_repetition_count == 2
    assert fm.filler_rate_per_100_words is not None
    assert "MISSING_WORD_TIMESTAMPS" in evidence.quality.flags
    assert fm.lexical_pause_count is None
    assert "lexical_pause_count" in fm.unavailable_metrics


def test_unsupported_pcm_encoding_and_total_failure_handled_without_crashing():
    # IEEE float WAV (audio_format=3) -> unsupported for 16-bit PCM analyzer
    float_wav = _build_pcm16_wav(_sine_segment(2.5, amplitude=5000), audio_format=3)
    partial = extract_turn_evidence(
        session_id="sess_enc",
        turn_id="turn_enc_1",
        uid="uid_1",
        wav_bytes=float_wav,
        transcript="Speaking clearly even with float wav",
        duration_sec=2.5,
        words=[],
    )
    assert partial.extraction_status == "PARTIAL"
    assert partial.audio_summary is None
    assert "UNSUPPORTED_PCM_ENCODING" in partial.quality.flags
    assert partial.fluency_metrics.articulation_rate_wpm is None

    # Completely unusable audio + blank transcript -> FAILED with 0.0 confidence
    failed = extract_turn_evidence(
        session_id="sess_bad",
        turn_id="turn_bad_1",
        uid="uid_1",
        wav_bytes=b"not-a-wav",
        transcript="   ",
        duration_sec=0.0,
        words=[],
    )
    assert failed.extraction_status == "FAILED"
    assert failed.quality.confidence == 0.0
    assert failed.quality.error_code == "NO_USABLE_EVIDENCE"


def test_turn_evidence_schema_rejects_unsafe_doc_ids():
    with pytest.raises(ValidationError):
        TurnEvidenceDocumentSchema(
            session_id="bad/session",
            turn_id="turn_valid_1",
            uid="uid_1",
            extraction_status="FAILED",
            created_at=1,
            updated_at=1,
            whisper_summary={"word_count": 0},
            fluency_metrics={},
            quality={"confidence": 0.0},
        )


def test_valid_audio_with_empty_transcript_has_low_confidence_and_never_0_80():
    # Valid clean 3.0s audio with speech-like tone, but empty transcript
    samples = _silence_segment(0.3) + _sine_segment(2.4, amplitude=7000) + _silence_segment(0.3)
    wav = _build_pcm16_wav(samples)

    evidence = extract_turn_evidence(
        session_id="sess_empty_tx",
        turn_id="turn_empty_tx_1",
        uid="uid_1",
        wav_bytes=wav,
        transcript="   ",
        duration_sec=3.0,
        words=[],
    )

    assert evidence.extraction_status == "PARTIAL"
    assert "EMPTY_TRANSCRIPT" in evidence.quality.flags
    assert evidence.quality.confidence <= 0.15
    assert evidence.fluency_metrics.wpm is None
    assert evidence.fluency_metrics.articulation_rate_wpm is None


def test_unreliable_short_speech_on_long_recording_flags_and_caps_confidence():
    # 3.0s recording with only a 0.20s tone burst (total speech with 100ms hangover ~0.30s < 0.50s)
    samples = _silence_segment(1.4) + _sine_segment(0.2, amplitude=8000) + _silence_segment(1.4)
    wav = _build_pcm16_wav(samples)

    words = [
        {"word": "I", "start_sec": 0.2, "end_sec": 0.4},
        {"word": "think", "start_sec": 0.5, "end_sec": 0.8},
        {"word": "this", "start_sec": 0.9, "end_sec": 1.1},
        {"word": "works", "start_sec": 1.2, "end_sec": 1.5},
        {"word": "well", "start_sec": 1.6, "end_sec": 1.9},
    ]
    evidence = extract_turn_evidence(
        session_id="sess_short_speech",
        turn_id="turn_short_speech_1",
        uid="uid_1",
        wav_bytes=wav,
        transcript="I think this works well",
        duration_sec=3.0,
        words=words,
    )

    assert evidence.audio_summary is not None
    assert evidence.audio_summary.speech_duration_reliable is False
    assert "INSUFFICIENT_SPEECH_DURATION" in evidence.quality.flags
    assert evidence.extraction_status == "PARTIAL"
    assert evidence.quality.confidence <= 0.75
    assert evidence.quality.confidence < 1.0
    assert evidence.fluency_metrics.articulation_rate_wpm is None
    assert "articulation_rate_wpm" in evidence.fluency_metrics.unavailable_metrics


def test_zero_duration_and_sub_half_second_recordings_leave_wpm_unavailable():
    # Sub-0.5s WAV (0.3s)
    short_wav = _build_pcm16_wav(_sine_segment(0.3, amplitude=7000))
    sub_half = extract_turn_evidence(
        session_id="sess_sub",
        turn_id="turn_sub_1",
        uid="uid_1",
        wav_bytes=short_wav,
        transcript="Hello",
        duration_sec=0.3,
        words=[{"word": "Hello", "start_sec": 0.05, "end_sec": 0.25}],
    )
    assert sub_half.fluency_metrics.wpm is None
    assert "wpm" in sub_half.fluency_metrics.unavailable_metrics
    assert sub_half.quality.confidence <= 0.75

    # Zero duration with no WAV
    zero_dur = extract_turn_evidence(
        session_id="sess_zero",
        turn_id="turn_zero_1",
        uid="uid_1",
        wav_bytes=None,
        transcript="Hello world",
        duration_sec=0.0,
        words=[],
    )
    assert zero_dur.fluency_metrics.wpm is None
    assert "wpm" in zero_dur.fluency_metrics.unavailable_metrics
    assert zero_dur.quality.confidence <= 0.75


def test_word_entirely_beyond_duration_within_tolerance_is_rejected():
    # Recording duration = 3.0s; word (3.10..3.20) is entirely outside duration even though within +0.35s
    samples = _silence_segment(0.2) + _sine_segment(2.6, amplitude=7000) + _silence_segment(0.2)
    wav = _build_pcm16_wav(samples)

    words = [
        {"word": "I", "start_sec": 0.20, "end_sec": 0.40},
        {"word": "enjoy", "start_sec": 0.45, "end_sec": 0.80},
        {"word": "reading", "start_sec": 0.85, "end_sec": 1.30},
        {"word": "books", "start_sec": 1.35, "end_sec": 1.80},
        {"word": "hallucinated", "start_sec": 3.10, "end_sec": 3.20},  # start > 3.0 -> MUST reject
    ]
    evidence = extract_turn_evidence(
        session_id="sess_beyond",
        turn_id="turn_beyond_1",
        uid="uid_1",
        wav_bytes=wav,
        transcript="I enjoy reading books",
        duration_sec=3.0,
        words=words,
    )

    assert evidence.whisper_summary.rejected_word_count == 1
    assert evidence.whisper_summary.timestamped_word_count == 4
    assert evidence.whisper_summary.zero_duration_word_count == 0
    assert [w.word for w in evidence.whisper_summary.words] == ["I", "enjoy", "reading", "books"]
    assert "MALFORMED_TIMESTAMPS_DROPPED" in evidence.quality.flags
    assert "TIMESTAMP_END_CLAMPED" not in evidence.quality.flags
    # Rejected word must NOT create a fake pause or distort MLR
    assert evidence.fluency_metrics.lexical_pause_count == 0
    assert evidence.fluency_metrics.long_pause_count == 0
    assert evidence.fluency_metrics.mean_length_of_run == pytest.approx(4.0, abs=0.01)


def test_timestamp_beyond_0_35s_tolerance_is_rejected():
    # Recording duration = 3.0s; boundary is 3.35s
    summary, flags, gaps = sanitize_whisper_words(
        raw_words=[
            {"word": "Hello", "start_sec": 0.50, "end_sec": 1.00},
            {"word": "at_limit", "start_sec": 3.35, "end_sec": 3.35},  # start >= 3.35 -> reject
            {"word": "over_end", "start_sec": 2.90, "end_sec": 3.40},  # end > 3.35 -> reject
        ],
        transcript="Hello",
        duration_sec=3.0,
    )

    assert summary.timestamped_word_count == 1
    assert summary.rejected_word_count == 2
    assert gaps == []
    assert "MALFORMED_TIMESTAMPS_DROPPED" in flags


def test_word_ending_slightly_beyond_audio_boundary_is_clamped_to_duration():
    summary, flags, gaps = sanitize_whisper_words(
        raw_words=[
            {"word": "Good", "start_sec": 2.10, "end_sec": 2.50},
            {"word": "morning", "start_sec": 2.60, "end_sec": 3.25},  # overrun 0.25s <= 0.35s
        ],
        transcript="Good morning",
        duration_sec=3.0,
    )

    assert summary.rejected_word_count == 0
    assert summary.timestamped_word_count == 2
    assert summary.words[1].start_sec == 2.6
    assert summary.words[1].end_sec == 3.0
    assert gaps == [0.1]
    assert "TIMESTAMP_END_CLAMPED" in flags


def test_zero_lexical_pauses_produces_correct_mlr_and_none_pause_durations():
    samples = _silence_segment(0.2) + _sine_segment(2.6, amplitude=7000) + _silence_segment(0.2)
    wav = _build_pcm16_wav(samples)
    # 5 words with all inter-word gaps = 0.05s (< 0.25s pause threshold)
    words = [
        {"word": "I", "start_sec": 0.20, "end_sec": 0.50},
        {"word": "speak", "start_sec": 0.55, "end_sec": 1.00},
        {"word": "English", "start_sec": 1.05, "end_sec": 1.60},
        {"word": "every", "start_sec": 1.65, "end_sec": 2.10},
        {"word": "day", "start_sec": 2.15, "end_sec": 2.70},
    ]

    evidence = extract_turn_evidence(
        session_id="sess_nopause",
        turn_id="turn_nopause_1",
        uid="uid_1",
        wav_bytes=wav,
        transcript="I speak English every day",
        duration_sec=3.0,
        words=words,
    )

    fm = evidence.fluency_metrics
    assert fm.lexical_pause_count == 0
    assert fm.long_pause_count == 0
    assert fm.mean_pause_duration_sec is None
    assert fm.max_pause_duration_sec is None
    assert "mean_pause_duration_sec" in fm.unavailable_metrics
    assert "max_pause_duration_sec" in fm.unavailable_metrics
    assert fm.mean_length_of_run == pytest.approx(5.0, abs=0.01)


def test_stereo_16bit_pcm_downmixing_analyzes_cleanly():
    # Build stereo interleaved samples (L=7000 sine, R=7000 sine) with 0.5s silence + 2.0s tone + 0.5s silence
    mono = _silence_segment(0.5) + _sine_segment(2.0, amplitude=7000) + _silence_segment(0.5)
    stereo_interleaved: list[int] = []
    for s in mono:
        stereo_interleaved.append(s)
        stereo_interleaved.append(s)
    stereo_wav = _build_pcm16_wav(stereo_interleaved, channels=2)

    audio_summary, flags = analyze_wav_audio(stereo_wav)
    assert audio_summary is not None
    assert audio_summary.channels == 2
    assert audio_summary.total_duration_sec == 3.0
    assert audio_summary.speech_duration_reliable is True
    assert 1.8 <= audio_summary.speech_duration_sec <= 2.3
    assert flags == []
