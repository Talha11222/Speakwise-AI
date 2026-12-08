from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from app.schemas.conversation import validate_safe_doc_id

TURN_EVIDENCE_SCHEMA_VERSION = "1.0"
AUDIO_EVIDENCE_EXTRACTOR_VERSION = "audio-evidence-v1.0"

ExtractionStatus = Literal["COMPLETED", "PARTIAL", "FAILED"]

EvidenceQualityFlag = Literal[
    "SHORT_UTTERANCE",
    "TOO_FEW_WORDS",
    "EMPTY_TRANSCRIPT",
    "ALL_SILENCE",
    "INSUFFICIENT_SPEECH_DURATION",
    "LOW_VOLUME",
    "AUDIO_CLIPPING",
    "LOW_SNR",
    "HIGH_BACKGROUND_NOISE",
    "UNSUPPORTED_PCM_ENCODING",
    "AUDIO_ANALYSIS_UNAVAILABLE",
    "MISSING_WORD_TIMESTAMPS",
    "MALFORMED_TIMESTAMPS_DROPPED",
    "TIMESTAMP_OVERLAP_ADJUSTED",
    "TIMESTAMP_END_CLAMPED",
    "ZERO_DURATION_WORDS",
    "WORDS_TRUNCATED",
]


class SanitizedWordTimestampSchema(BaseModel):
    """Validated compact word-level timestamp retained from Whisper output."""

    word: str = Field(..., min_length=1, max_length=128)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)


class AudioAnalysisSummarySchema(BaseModel):
    """
    Acoustic evidence estimated directly from in-memory PCM WAV bytes using
    standard-library frame energy and adaptive noise-floor VAD.
    """

    sample_rate_hz: int = Field(..., ge=8000, le=96000)
    channels: int = Field(..., ge=1, le=2)
    bits_per_sample: int = Field(..., ge=8, le=32)
    total_duration_sec: float = Field(..., ge=0.0)
    vad_method: str = Field(default="energy_adaptive_v1", min_length=1, max_length=64)
    speech_duration_sec: Optional[float] = Field(default=None, ge=0.0)
    silence_duration_sec: Optional[float] = Field(default=None, ge=0.0)
    speech_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    speech_duration_reliable: bool = False
    rms_db: Optional[float] = Field(default=None, le=0.0)
    noise_floor_db: Optional[float] = Field(default=None, le=0.0)
    estimated_snr_db: Optional[float] = None
    clipping_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    acoustic_pause_count: Optional[int] = Field(default=None, ge=0)


class WhisperEvidenceSummarySchema(BaseModel):
    """Sanitised Whisper word-timestamp inventory for a single spoken turn."""

    word_count: int = Field(default=0, ge=0)
    timestamped_word_count: int = Field(default=0, ge=0)
    rejected_word_count: int = Field(default=0, ge=0)
    overlap_adjusted_count: int = Field(default=0, ge=0)
    zero_duration_word_count: int = Field(default=0, ge=0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    words: list[SanitizedWordTimestampSchema] = Field(default_factory=list)


class TurnFluencyMetricsSchema(BaseModel):
    """
    Per-turn fluency measurements with explicit separation between Whisper-derived
    and audio-analysis-derived values. Unavailable metrics remain `None` and are
    listed in `unavailable_metrics` rather than fabricated.
    """

    # Measurement definitions
    pause_threshold_sec: float = Field(default=0.25, gt=0.0)
    long_pause_threshold_sec: float = Field(default=0.75, gt=0.0)

    # Whisper-timestamp & lexical-derived measurements
    # Gross recording WPM: word_count / total_recording_duration_sec * 60
    # (includes leading and trailing recording silence; see articulation_rate_wpm for VAD speech tempo).
    wpm: Optional[float] = Field(default=None, ge=0.0)
    lexical_pause_count: Optional[int] = Field(default=None, ge=0)
    pauses_per_minute: Optional[float] = Field(default=None, ge=0.0)
    mean_pause_duration_sec: Optional[float] = Field(default=None, ge=0.0)
    max_pause_duration_sec: Optional[float] = Field(default=None, ge=0.0)
    long_pause_count: Optional[int] = Field(default=None, ge=0)
    mean_length_of_run: Optional[float] = Field(default=None, ge=0.0)
    filler_count: int = Field(default=0, ge=0)
    filler_rate_per_100_words: Optional[float] = Field(default=None, ge=0.0)
    immediate_repetition_count: int = Field(default=0, ge=0)

    # Hybrid Whisper + audio-VAD measurement (None unless speech_duration_reliable is True)
    articulation_rate_wpm: Optional[float] = Field(default=None, ge=0.0)

    # Explicit metric provenance & availability tracking
    whisper_derived_metrics: list[str] = Field(default_factory=list)
    audio_derived_metrics: list[str] = Field(default_factory=list)
    unavailable_metrics: list[str] = Field(default_factory=list)


class EvidenceQualitySchema(BaseModel):
    """Diagnostic confidence and quality flags; never a substitute for missing evidence."""

    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    flags: list[EvidenceQualityFlag] = Field(default_factory=list)
    error_code: Optional[str] = Field(default=None, max_length=64)


class TurnEvidenceDocumentSchema(BaseModel):
    """
    Compact structured evidence document for a single spoken turn, designed for
    `users/{uid}/sessions/{sessionId}/turn_evidence/{clientTurnId}`.
    """

    schema_version: str = Field(default=TURN_EVIDENCE_SCHEMA_VERSION, min_length=1, max_length=32)
    extractor_version: str = Field(
        default=AUDIO_EVIDENCE_EXTRACTOR_VERSION, min_length=1, max_length=64
    )
    session_id: str
    turn_id: str
    uid: str = Field(..., min_length=1, max_length=128)
    extraction_status: ExtractionStatus
    created_at: int = Field(..., ge=0)
    updated_at: int = Field(..., ge=0)
    audio_summary: Optional[AudioAnalysisSummarySchema] = None
    whisper_summary: WhisperEvidenceSummarySchema
    fluency_metrics: TurnFluencyMetricsSchema
    quality: EvidenceQualitySchema

    @field_validator("session_id")
    @classmethod
    def check_session_id(cls, value: str) -> str:
        return validate_safe_doc_id(value, "session_id")

    @field_validator("turn_id")
    @classmethod
    def check_turn_id(cls, value: str) -> str:
        return validate_safe_doc_id(value, "turn_id")
