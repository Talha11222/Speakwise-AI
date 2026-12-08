import array
import math
import re
import struct
import sys
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from app.schemas.turn_evidence import (
    AUDIO_EVIDENCE_EXTRACTOR_VERSION,
    TURN_EVIDENCE_SCHEMA_VERSION,
    AudioAnalysisSummarySchema,
    EvidenceQualityFlag,
    EvidenceQualitySchema,
    ExtractionStatus,
    SanitizedWordTimestampSchema,
    TurnEvidenceDocumentSchema,
    TurnFluencyMetricsSchema,
    WhisperEvidenceSummarySchema,
)

# PCM & adaptive energy-VAD constants (pure standard-library implementation)
PCM_FULL_SCALE_16BIT = 32768.0
CLIPPING_SAMPLE_THRESHOLD = 32700
CLIPPING_RATIO_FLAG_THRESHOLD = 0.01  # 1% clipped samples
FRAME_DURATION_SEC = 0.020  # 20 ms analysis windows
VAD_HANGOVER_FRAMES = 5  # 100 ms hangover to avoid splitting intra-syllable dips
ABSOLUTE_MIN_SPEECH_RMS = 320.0  # ~ -40.2 dBFS minimum speech amplitude
VAD_NOISE_MULTIPLIER = 2.5  # ~ +8 dB above adaptive noise floor
RMS_FLOOR_DB = -96.0
LOW_VOLUME_RMS_DB = -42.0
HIGH_NOISE_FLOOR_DB = -25.0
MIN_RELIABLE_SNR_DB = 6.0
MIN_RELIABLE_SPEECH_SEC = 0.5

# Fluency measurement constants (descriptive thresholds, not scoring cutoffs)
PAUSE_THRESHOLD_SEC = 0.25
LONG_PAUSE_THRESHOLD_SEC = 0.75
SHORT_UTTERANCE_SEC = 2.0
MIN_WORDS_FOR_FULL_EVIDENCE = 5
MIN_WORDS_FOR_MLR = 3
MAX_STORED_WORDS = 500
# Single documented upper timestamp boundary tolerance beyond actual audio duration
TIMESTAMP_END_TOLERANCE_SEC = 0.35

# Provisional engineering safeguards for confidence (NOT statistically calibrated probabilities)
PARTIAL_CONFIDENCE_CEILING = 0.75
EMPTY_TRANSCRIPT_CONFIDENCE_CEILING = 0.15

# Conservative lexical filler vocabulary (punctuation-stripped, lowercase)
SINGLE_WORD_FILLERS = frozenset({"um", "uh", "er", "erm", "ah", "hmm", "mm", "uhh", "umm"})
MULTI_WORD_FILLERS: tuple[tuple[str, ...], ...] = (("you", "know"),)
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9']+")


@dataclass(frozen=True)
class _ParsedPcmAudio:
    sample_rate_hz: int
    channels: int
    bits_per_sample: int
    mono_samples: array.array
    total_duration_sec: float


def _now_ms() -> int:
    return int(time.time() * 1000)


def _rms_to_dbfs(rms: float) -> float:
    if rms <= 0.0:
        return RMS_FLOOR_DB
    db = 20.0 * math.log10(rms / PCM_FULL_SCALE_16BIT)
    return round(max(RMS_FLOOR_DB, min(0.0, db)), 2)


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    idx = max(0.0, min(1.0, fraction)) * (len(sorted_values) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_values[lo]
    weight = idx - lo
    return sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight


def _parse_pcm16_wav(
    wav_bytes: bytes,
) -> tuple[Optional[_ParsedPcmAudio], Optional[EvidenceQualityFlag]]:
    """
    Extracts mono 16-bit signed PCM samples from in-memory RIFF/WAVE bytes.
    Returns `(None, flag)` on malformed or unsupported encodings without raising.
    """
    size = len(wav_bytes)
    if size < 44 or wav_bytes[0:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        return None, "AUDIO_ANALYSIS_UNAVAILABLE"

    offset = 12
    audio_format = 0
    channels = 0
    sample_rate = 0
    bits_per_sample = 0
    found_fmt = False
    pcm_raw: Optional[bytes] = None

    while offset + 8 <= size:
        chunk_id = wav_bytes[offset : offset + 4]
        (chunk_size,) = struct.unpack_from("<I", wav_bytes, offset + 4)
        body_start = offset + 8
        if body_start > size:
            break

        if chunk_id == b"fmt ":
            if chunk_size < 16 or body_start + 16 > size:
                return None, "AUDIO_ANALYSIS_UNAVAILABLE"
            audio_format, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                "<HHIIHH", wav_bytes, body_start
            )
            found_fmt = True
        elif chunk_id == b"data":
            available = max(0, size - body_start)
            take = min(chunk_size, available)
            pcm_raw = wav_bytes[body_start : body_start + take]
            break

        advance = chunk_size + (chunk_size % 2)
        offset = body_start + advance

    if not found_fmt or pcm_raw is None or len(pcm_raw) < 2:
        return None, "AUDIO_ANALYSIS_UNAVAILABLE"

    if (
        audio_format != 1
        or bits_per_sample != 16
        or channels not in (1, 2)
        or sample_rate < 8000
        or sample_rate > 96000
    ):
        return None, "UNSUPPORTED_PCM_ENCODING"

    frame_bytes = channels * 2
    usable_len = len(pcm_raw) - (len(pcm_raw) % frame_bytes)
    if usable_len < frame_bytes:
        return None, "AUDIO_ANALYSIS_UNAVAILABLE"

    samples = array.array("h")
    samples.frombytes(pcm_raw[:usable_len])
    if sys.byteorder != "little":
        samples.byteswap()

    if channels == 2:
        mono = array.array(
            "h",
            ((samples[i] + samples[i + 1]) // 2 for i in range(0, len(samples), 2)),
        )
    else:
        mono = samples

    total_duration_sec = round(len(mono) / float(sample_rate), 3)
    return (
        _ParsedPcmAudio(
            sample_rate_hz=sample_rate,
            channels=channels,
            bits_per_sample=bits_per_sample,
            mono_samples=mono,
            total_duration_sec=total_duration_sec,
        ),
        None,
    )


def analyze_wav_audio(
    wav_bytes: Optional[bytes],
) -> tuple[Optional[AudioAnalysisSummarySchema], list[EvidenceQualityFlag]]:
    """
    Computes acoustic energy, adaptive noise-floor VAD speech/silence estimates,
    SNR, clipping ratio, and audio quality flags from in-memory PCM WAV bytes.
    """
    flags: list[EvidenceQualityFlag] = []
    if not wav_bytes:
        flags.append("AUDIO_ANALYSIS_UNAVAILABLE")
        return None, flags

    parsed, parse_flag = _parse_pcm16_wav(wav_bytes)
    if parsed is None:
        flags.append(parse_flag or "AUDIO_ANALYSIS_UNAVAILABLE")
        return None, flags

    samples = parsed.mono_samples
    n_samples = len(samples)
    if n_samples == 0:
        flags.append("AUDIO_ANALYSIS_UNAVAILABLE")
        return None, flags

    # Overall RMS & clipping ratio
    sum_sq = 0.0
    clipped = 0
    for s in samples:
        sum_sq += float(s) * float(s)
        if s >= CLIPPING_SAMPLE_THRESHOLD or s <= -CLIPPING_SAMPLE_THRESHOLD:
            clipped += 1

    overall_rms = math.sqrt(sum_sq / float(n_samples))
    rms_db = _rms_to_dbfs(overall_rms)
    clipping_ratio = round(clipped / float(n_samples), 4)

    if clipping_ratio >= CLIPPING_RATIO_FLAG_THRESHOLD:
        flags.append("AUDIO_CLIPPING")
    if rms_db < LOW_VOLUME_RMS_DB:
        flags.append("LOW_VOLUME")

    # 20 ms frame RMS calculation
    frame_len = max(1, int(round(parsed.sample_rate_hz * FRAME_DURATION_SEC)))
    frame_rms_values: list[float] = []
    for start in range(0, n_samples, frame_len):
        end = min(n_samples, start + frame_len)
        frame = samples[start:end]
        if not frame:
            continue
        f_sq = 0.0
        for s in frame:
            f_sq += float(s) * float(s)
        frame_rms_values.append(math.sqrt(f_sq / float(len(frame))))

    sorted_rms = sorted(frame_rms_values)
    noise_floor_rms = _percentile(sorted_rms, 0.15)
    noise_floor_db = _rms_to_dbfs(noise_floor_rms)
    if noise_floor_db > HIGH_NOISE_FLOOR_DB:
        flags.append("HIGH_BACKGROUND_NOISE")

    # Adaptive energy VAD with hangover smoothing
    vad_threshold = max(ABSOLUTE_MIN_SPEECH_RMS, noise_floor_rms * VAD_NOISE_MULTIPLIER)
    raw_active = [rms >= vad_threshold for rms in frame_rms_values]

    smoothed_active: list[bool] = []
    hangover_left = 0
    for is_active in raw_active:
        if is_active:
            smoothed_active.append(True)
            hangover_left = VAD_HANGOVER_FRAMES
        elif hangover_left > 0:
            smoothed_active.append(True)
            hangover_left -= 1
        else:
            smoothed_active.append(False)

    active_frame_count = sum(1 for active in smoothed_active if active)
    total_frames = len(smoothed_active)
    actual_frame_sec = parsed.total_duration_sec / float(total_frames) if total_frames > 0 else 0.0

    speech_duration_sec = round(min(parsed.total_duration_sec, active_frame_count * actual_frame_sec), 3)
    silence_duration_sec = round(max(0.0, parsed.total_duration_sec - speech_duration_sec), 3)
    speech_ratio = (
        round(min(1.0, max(0.0, speech_duration_sec / parsed.total_duration_sec)), 3)
        if parsed.total_duration_sec > 0.0
        else 0.0
    )

    if active_frame_count == 0:
        flags.append("ALL_SILENCE")
        estimated_snr_db = 0.0
        acoustic_pause_count = 0
    else:
        speech_rms_values = [
            rms for rms, active in zip(frame_rms_values, raw_active) if active
        ]
        mean_speech_rms = (
            sum(speech_rms_values) / float(len(speech_rms_values))
            if speech_rms_values
            else overall_rms
        )
        # Floor noise denominator at 1.0 (~ -90.3 dBFS) to avoid division-by-zero on digital silence
        estimated_snr_db = round(
            20.0 * math.log10(max(mean_speech_rms, 1.0) / max(noise_floor_rms, 1.0)),
            2,
        )
        if estimated_snr_db < MIN_RELIABLE_SNR_DB:
            flags.append("LOW_SNR")

        # Count interior acoustic pauses (>= PAUSE_THRESHOLD_SEC) between first & last active frame
        first_active = smoothed_active.index(True)
        last_active = len(smoothed_active) - 1 - smoothed_active[::-1].index(True)
        min_pause_frames = max(1, int(math.ceil(PAUSE_THRESHOLD_SEC / max(actual_frame_sec, 0.001))))
        acoustic_pause_count = 0
        silent_run = 0
        for is_active in smoothed_active[first_active : last_active + 1]:
            if not is_active:
                silent_run += 1
            else:
                if silent_run >= min_pause_frames:
                    acoustic_pause_count += 1
                silent_run = 0

    if speech_duration_sec < MIN_RELIABLE_SPEECH_SEC and "ALL_SILENCE" not in flags:
        flags.append("INSUFFICIENT_SPEECH_DURATION")

    speech_duration_reliable = (
        speech_duration_sec >= MIN_RELIABLE_SPEECH_SEC
        and "ALL_SILENCE" not in flags
        and "INSUFFICIENT_SPEECH_DURATION" not in flags
        and "LOW_VOLUME" not in flags
        and "LOW_SNR" not in flags
        and "HIGH_BACKGROUND_NOISE" not in flags
    )

    summary = AudioAnalysisSummarySchema(
        sample_rate_hz=parsed.sample_rate_hz,
        channels=parsed.channels,
        bits_per_sample=parsed.bits_per_sample,
        total_duration_sec=parsed.total_duration_sec,
        vad_method="energy_adaptive_v1",
        speech_duration_sec=speech_duration_sec,
        silence_duration_sec=silence_duration_sec,
        speech_ratio=speech_ratio,
        speech_duration_reliable=speech_duration_reliable,
        rms_db=rms_db,
        noise_floor_db=noise_floor_db,
        estimated_snr_db=estimated_snr_db,
        clipping_ratio=clipping_ratio,
        acoustic_pause_count=acoustic_pause_count,
    )
    return summary, flags


def sanitize_whisper_words(
    raw_words: Optional[Sequence[Any]],
    transcript: str,
    duration_sec: float,
) -> tuple[WhisperEvidenceSummarySchema, list[EvidenceQualityFlag], list[float]]:
    """
    Validates Whisper word timestamps, preserves chronological word order, handles
    zero-duration and overlapping timestamps, rejects malformed/out-of-bounds values,
    and returns sanitized inter-word gaps.

    Upper boundary policy (when duration_sec > 0):
    - Reject any word that starts beyond actual duration (start_sec > duration_sec)
      or ends beyond the permitted tolerance (end_sec > duration_sec + 0.35).
    - If a word starts inside the recording (start_sec <= duration_sec) and ends
      slightly beyond it within tolerance (duration_sec < end_sec <= duration_sec + 0.35),
      clamp end_sec to duration_sec and record TIMESTAMP_END_CLAMPED.
    """
    flags: list[EvidenceQualityFlag] = []
    lexical_tokens = _tokenize_transcript(transcript)
    safe_duration = max(0.0, float(duration_sec)) if math.isfinite(duration_sec) else 0.0
    max_allowed_sec = (
        safe_duration + TIMESTAMP_END_TOLERANCE_SEC if safe_duration > 0.0 else 600.0
    )

    sanitized: list[SanitizedWordTimestampSchema] = []
    inter_word_gaps: list[float] = []
    rejected_count = 0
    overlap_adjusted_count = 0
    zero_duration_count = 0
    clamped_end_count = 0
    truncated = False

    prev_start: Optional[float] = None
    prev_end: Optional[float] = None

    for item in raw_words or []:
        if isinstance(item, dict):
            raw_word = item.get("word")
            raw_start = item.get("start_sec", item.get("start"))
            raw_end = item.get("end_sec", item.get("end"))
        else:
            raw_word = getattr(item, "word", None)
            raw_start = getattr(item, "start_sec", getattr(item, "start", None))
            raw_end = getattr(item, "end_sec", getattr(item, "end", None))

        if not isinstance(raw_word, str) or not raw_word.strip():
            rejected_count += 1
            continue
        if not isinstance(raw_start, (int, float)) or not isinstance(raw_end, (int, float)):
            rejected_count += 1
            continue

        start_val = float(raw_start)
        end_val = float(raw_end)

        if (
            not math.isfinite(start_val)
            or not math.isfinite(end_val)
            or start_val < 0.0
            or end_val < 0.0
            or end_val < start_val
            or (safe_duration > 0.0 and start_val > safe_duration)
            or start_val >= max_allowed_sec
            or end_val > max_allowed_sec
        ):
            rejected_count += 1
            continue

        # Clamp slight frame-rounding end overruns (within +0.35s) for words starting inside recording
        if safe_duration > 0.0 and end_val > safe_duration:
            end_val = safe_duration
            clamped_end_count += 1

        # Reject out-of-order timestamps that jump backward before previous word's start
        if prev_start is not None and start_val < prev_start:
            rejected_count += 1
            continue

        if end_val == start_val:
            zero_duration_count += 1

        if prev_end is not None:
            raw_gap = start_val - prev_end
            if raw_gap < 0.0:
                overlap_adjusted_count += 1
                inter_word_gaps.append(0.0)
            else:
                inter_word_gaps.append(round(raw_gap, 3))

        prev_start = start_val
        prev_end = max(prev_end, end_val) if prev_end is not None else end_val

        if len(sanitized) < MAX_STORED_WORDS:
            sanitized.append(
                SanitizedWordTimestampSchema(
                    word=raw_word.strip()[:128],
                    start_sec=round(start_val, 3),
                    end_sec=round(end_val, 3),
                )
            )
        else:
            truncated = True

    if rejected_count > 0:
        flags.append("MALFORMED_TIMESTAMPS_DROPPED")
    if overlap_adjusted_count > 0:
        flags.append("TIMESTAMP_OVERLAP_ADJUSTED")
    if clamped_end_count > 0:
        flags.append("TIMESTAMP_END_CLAMPED")
    if zero_duration_count > 0:
        flags.append("ZERO_DURATION_WORDS")
    if truncated:
        flags.append("WORDS_TRUNCATED")
    if len(lexical_tokens) > 0 and len(sanitized) == 0:
        flags.append("MISSING_WORD_TIMESTAMPS")

    summary = WhisperEvidenceSummarySchema(
        word_count=len(lexical_tokens),
        timestamped_word_count=len(sanitized),
        rejected_word_count=rejected_count,
        overlap_adjusted_count=overlap_adjusted_count,
        zero_duration_word_count=zero_duration_count,
        duration_sec=round(safe_duration, 3),
        words=sanitized,
    )
    return summary, flags, inter_word_gaps


def _tokenize_transcript(transcript: str) -> list[str]:
    if not transcript:
        return []
    return [m.group(0).lower() for m in TOKEN_PATTERN.finditer(transcript)]


def _count_fillers(tokens: list[str]) -> int:
    if not tokens:
        return 0
    count = sum(1 for tok in tokens if tok in SINGLE_WORD_FILLERS)
    for phrase in MULTI_WORD_FILLERS:
        plen = len(phrase)
        i = 0
        while i <= len(tokens) - plen:
            if tuple(tokens[i : i + plen]) == phrase:
                count += 1
                i += plen
            else:
                i += 1
    return count


def _count_immediate_repetitions(tokens: list[str]) -> int:
    if len(tokens) < 2:
        return 0
    reps = 0
    for i in range(1, len(tokens)):
        if tokens[i] == tokens[i - 1]:
            reps += 1
    return reps


def compute_fluency_metrics(
    transcript: str,
    whisper_summary: WhisperEvidenceSummarySchema,
    inter_word_gaps: list[float],
    audio_summary: Optional[AudioAnalysisSummarySchema],
) -> TurnFluencyMetricsSchema:
    """
    Computes descriptive timing, pause, filler, repetition, and articulation-rate
    measurements while explicitly tracking metric provenance and unavailable fields.
    """
    tokens = _tokenize_transcript(transcript)
    word_count = len(tokens)

    effective_duration_sec = (
        audio_summary.total_duration_sec
        if audio_summary is not None and audio_summary.total_duration_sec > 0.0
        else whisper_summary.duration_sec
    )

    whisper_derived: list[str] = []
    audio_derived: list[str] = []
    unavailable: list[str] = []

    # 1. Gross recording WPM: word_count / total_recording_duration_sec * 60
    #    (intentionally includes leading and trailing recording silence;
    #    articulation_rate_wpm separately measures tempo over VAD speech duration).
    if word_count > 0 and effective_duration_sec >= MIN_RELIABLE_SPEECH_SEC:
        wpm: Optional[float] = round((word_count / effective_duration_sec) * 60.0, 2)
        whisper_derived.append("wpm")
    else:
        wpm = None
        unavailable.append("wpm")

    # 2. Pause measurements (Whisper inter-word timestamp gaps)
    if whisper_summary.timestamped_word_count >= 2:
        pauses = [g for g in inter_word_gaps if g >= PAUSE_THRESHOLD_SEC]
        long_pauses = [g for g in pauses if g >= LONG_PAUSE_THRESHOLD_SEC]

        lexical_pause_count: Optional[int] = len(pauses)
        long_pause_count: Optional[int] = len(long_pauses)
        whisper_derived.extend(["lexical_pause_count", "long_pause_count"])

        if effective_duration_sec >= SHORT_UTTERANCE_SEC:
            pauses_per_minute: Optional[float] = round(
                (len(pauses) / effective_duration_sec) * 60.0, 2
            )
            whisper_derived.append("pauses_per_minute")
        else:
            pauses_per_minute = None
            unavailable.append("pauses_per_minute")

        if pauses:
            mean_pause_duration_sec: Optional[float] = round(
                sum(pauses) / float(len(pauses)), 3
            )
            max_pause_duration_sec: Optional[float] = round(max(pauses), 3)
            whisper_derived.extend(["mean_pause_duration_sec", "max_pause_duration_sec"])
        else:
            mean_pause_duration_sec = None
            max_pause_duration_sec = None
            unavailable.extend(["mean_pause_duration_sec", "max_pause_duration_sec"])
    else:
        lexical_pause_count = None
        long_pause_count = None
        pauses_per_minute = None
        mean_pause_duration_sec = None
        max_pause_duration_sec = None
        unavailable.extend(
            [
                "lexical_pause_count",
                "long_pause_count",
                "pauses_per_minute",
                "mean_pause_duration_sec",
                "max_pause_duration_sec",
            ]
        )

    # 3. Mean Length of Run (words between pauses >= PAUSE_THRESHOLD_SEC)
    if whisper_summary.timestamped_word_count >= MIN_WORDS_FOR_MLR:
        run_lengths: list[int] = []
        current_run = 1
        for gap in inter_word_gaps:
            if gap >= PAUSE_THRESHOLD_SEC:
                run_lengths.append(current_run)
                current_run = 1
            else:
                current_run += 1
        run_lengths.append(current_run)
        mean_length_of_run: Optional[float] = round(
            sum(run_lengths) / float(len(run_lengths)), 2
        )
        whisper_derived.append("mean_length_of_run")
    else:
        mean_length_of_run = None
        unavailable.append("mean_length_of_run")

    # 4. Fillers & immediate repetitions (lexical)
    filler_count = _count_fillers(tokens)
    immediate_repetition_count = _count_immediate_repetitions(tokens)
    whisper_derived.extend(["filler_count", "immediate_repetition_count"])

    if word_count > 0:
        filler_rate_per_100: Optional[float] = round((filler_count / float(word_count)) * 100.0, 2)
        whisper_derived.append("filler_rate_per_100_words")
    else:
        filler_rate_per_100 = None
        unavailable.append("filler_rate_per_100_words")

    # 5. Articulation rate (Hybrid: words / reliable audio-VAD speech duration)
    if (
        audio_summary is not None
        and audio_summary.speech_duration_reliable
        and audio_summary.speech_duration_sec is not None
        and audio_summary.speech_duration_sec >= MIN_RELIABLE_SPEECH_SEC
        and word_count > 0
    ):
        articulation_rate_wpm: Optional[float] = round(
            (word_count / audio_summary.speech_duration_sec) * 60.0, 2
        )
        audio_derived.append("articulation_rate_wpm")
    else:
        articulation_rate_wpm = None
        unavailable.append("articulation_rate_wpm")

    return TurnFluencyMetricsSchema(
        pause_threshold_sec=PAUSE_THRESHOLD_SEC,
        long_pause_threshold_sec=LONG_PAUSE_THRESHOLD_SEC,
        wpm=wpm,
        lexical_pause_count=lexical_pause_count,
        pauses_per_minute=pauses_per_minute,
        mean_pause_duration_sec=mean_pause_duration_sec,
        max_pause_duration_sec=max_pause_duration_sec,
        long_pause_count=long_pause_count,
        mean_length_of_run=mean_length_of_run,
        filler_count=filler_count,
        filler_rate_per_100_words=filler_rate_per_100,
        immediate_repetition_count=immediate_repetition_count,
        articulation_rate_wpm=articulation_rate_wpm,
        whisper_derived_metrics=whisper_derived,
        audio_derived_metrics=audio_derived,
        unavailable_metrics=unavailable,
    )


def _compute_status_and_quality(
    audio_summary: Optional[AudioAnalysisSummarySchema],
    whisper_summary: WhisperEvidenceSummarySchema,
    flags: list[EvidenceQualityFlag],
) -> tuple[ExtractionStatus, EvidenceQualitySchema]:
    """
    Computes extraction status and a bounded [0.0, 1.0] diagnostic confidence value.

    IMPORTANT: All penalty weights and confidence ceilings below are provisional
    engineering safeguards to prevent insufficient evidence from appearing reliable;
    they are NOT statistically calibrated probabilities.
    """
    # Deduplicate flags preserving order
    unique_flags: list[EvidenceQualityFlag] = list(dict.fromkeys(flags))

    has_audio = audio_summary is not None
    has_words = whisper_summary.word_count > 0

    if not has_audio and not has_words:
        return (
            "FAILED",
            EvidenceQualitySchema(
                confidence=0.0,
                flags=unique_flags,
                error_code="NO_USABLE_EVIDENCE",
            ),
        )

    if not has_words and "ALL_SILENCE" in unique_flags:
        return (
            "FAILED",
            EvidenceQualitySchema(
                confidence=0.0,
                flags=unique_flags,
                error_code="EMPTY_SILENT_UTTERANCE",
            ),
        )

    confidence = 1.0
    flag_penalties: dict[EvidenceQualityFlag, float] = {
        "EMPTY_TRANSCRIPT": 0.65,
        "ALL_SILENCE": 0.45,
        "INSUFFICIENT_SPEECH_DURATION": 0.35,
        "AUDIO_ANALYSIS_UNAVAILABLE": 0.35,
        "UNSUPPORTED_PCM_ENCODING": 0.35,
        "MISSING_WORD_TIMESTAMPS": 0.35,
        "LOW_SNR": 0.25,
        "HIGH_BACKGROUND_NOISE": 0.25,
        "LOW_VOLUME": 0.20,
        "SHORT_UTTERANCE": 0.20,
        "TOO_FEW_WORDS": 0.20,
        "AUDIO_CLIPPING": 0.15,
        "MALFORMED_TIMESTAMPS_DROPPED": 0.15,
        "TIMESTAMP_OVERLAP_ADJUSTED": 0.05,
        "TIMESTAMP_END_CLAMPED": 0.05,
        "ZERO_DURATION_WORDS": 0.05,
        "WORDS_TRUNCATED": 0.05,
    }
    for flag in unique_flags:
        confidence -= flag_penalties.get(flag, 0.05)

    degrading_flags = {
        "EMPTY_TRANSCRIPT",
        "AUDIO_ANALYSIS_UNAVAILABLE",
        "UNSUPPORTED_PCM_ENCODING",
        "ALL_SILENCE",
        "INSUFFICIENT_SPEECH_DURATION",
        "LOW_VOLUME",
        "LOW_SNR",
        "HIGH_BACKGROUND_NOISE",
        "AUDIO_CLIPPING",
        "SHORT_UTTERANCE",
        "TOO_FEW_WORDS",
        "MISSING_WORD_TIMESTAMPS",
        "MALFORMED_TIMESTAMPS_DROPPED",
    }
    is_partial = (
        not has_audio
        or not has_words
        or (audio_summary is not None and not audio_summary.speech_duration_reliable)
        or any(f in degrading_flags for f in unique_flags)
    )

    if is_partial:
        confidence = min(confidence, PARTIAL_CONFIDENCE_CEILING)
    if not has_words:
        confidence = min(confidence, EMPTY_TRANSCRIPT_CONFIDENCE_CEILING)

    confidence = round(max(0.0, min(1.0, confidence)), 3)
    status: ExtractionStatus = "PARTIAL" if is_partial else "COMPLETED"
    return status, EvidenceQualitySchema(confidence=confidence, flags=unique_flags, error_code=None)


def extract_turn_evidence(
    *,
    session_id: str,
    turn_id: str,
    uid: str,
    wav_bytes: Optional[bytes],
    transcript: str,
    duration_sec: float,
    words: Optional[Sequence[Any]],
    now_ms: Optional[int] = None,
) -> TurnEvidenceDocumentSchema:
    """
    Pure-Python entry point extracting compact acoustic, Whisper-timestamp, and
    descriptive fluency evidence for a single spoken turn.
    Independent of Firestore, FastAPI routes, and Android.
    """
    timestamp_ms = now_ms if now_ms is not None else _now_ms()

    audio_summary, audio_flags = analyze_wav_audio(wav_bytes)
    effective_duration = (
        audio_summary.total_duration_sec
        if audio_summary is not None and audio_summary.total_duration_sec > 0.0
        else max(0.0, float(duration_sec) if math.isfinite(duration_sec) else 0.0)
    )

    whisper_summary, whisper_flags, inter_word_gaps = sanitize_whisper_words(
        raw_words=words,
        transcript=transcript,
        duration_sec=effective_duration,
    )

    all_flags: list[EvidenceQualityFlag] = list(audio_flags) + list(whisper_flags)
    if effective_duration < SHORT_UTTERANCE_SEC:
        all_flags.append("SHORT_UTTERANCE")
    if whisper_summary.word_count == 0:
        all_flags.append("EMPTY_TRANSCRIPT")
    if whisper_summary.word_count < MIN_WORDS_FOR_FULL_EVIDENCE:
        all_flags.append("TOO_FEW_WORDS")

    fluency_metrics = compute_fluency_metrics(
        transcript=transcript,
        whisper_summary=whisper_summary,
        inter_word_gaps=inter_word_gaps,
        audio_summary=audio_summary,
    )

    extraction_status, quality = _compute_status_and_quality(
        audio_summary=audio_summary,
        whisper_summary=whisper_summary,
        flags=all_flags,
    )

    return TurnEvidenceDocumentSchema(
        schema_version=TURN_EVIDENCE_SCHEMA_VERSION,
        extractor_version=AUDIO_EVIDENCE_EXTRACTOR_VERSION,
        session_id=session_id,
        turn_id=turn_id,
        uid=uid,
        extraction_status=extraction_status,
        created_at=timestamp_ms,
        updated_at=timestamp_ms,
        audio_summary=audio_summary,
        whisper_summary=whisper_summary,
        fluency_metrics=fluency_metrics,
        quality=quality,
    )
