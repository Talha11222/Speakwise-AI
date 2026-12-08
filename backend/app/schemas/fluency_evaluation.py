from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from app.schemas.assessment import DimensionResultSchema, DimensionStatus
from app.schemas.conversation import validate_safe_doc_id

FLUENCY_EVALUATOR_SCHEMA_VERSION = "1.0"
FLUENCY_EVALUATOR_VERSION = "fluency-evaluator-v1.0"

FluencyTurnExclusionReason = Literal[
    "MISSING_EVIDENCE",
    "MALFORMED_EVIDENCE",
    "EXTRACTION_FAILED",
    "EMPTY_TRANSCRIPT",
    "INSUFFICIENT_SPEECH_DURATION",
    "NO_TIMING_METRICS",
]


class FluencySessionMetricsSummarySchema(BaseModel):
    """
    Session-level aggregated fluency metrics derived strictly from usable committed turns.
    Unavailable metrics remain `None` and are listed in `unavailable_metrics` rather than
    being silently coerced to zero.
    """

    wpm_mean: Optional[float] = Field(default=None, ge=0.0)
    wpm_std: Optional[float] = Field(default=None, ge=0.0)
    articulation_rate_wpm_mean: Optional[float] = Field(default=None, ge=0.0)
    articulation_rate_turn_count: int = Field(default=0, ge=0)
    pauses_per_minute_mean: Optional[float] = Field(default=None, ge=0.0)
    mean_pause_duration_sec: Optional[float] = Field(default=None, ge=0.0)
    max_pause_duration_sec: Optional[float] = Field(default=None, ge=0.0)
    total_long_pauses: Optional[int] = Field(default=None, ge=0)
    mean_length_of_run_mean: Optional[float] = Field(default=None, ge=0.0)
    total_words: int = Field(default=0, ge=0)
    total_fillers: int = Field(default=0, ge=0)
    filler_rate_per_100_words: Optional[float] = Field(default=None, ge=0.0)
    total_immediate_repetitions: int = Field(default=0, ge=0)
    repetition_rate_per_100_words: Optional[float] = Field(default=None, ge=0.0)
    consistency_cv: Optional[float] = Field(default=None, ge=0.0)
    unavailable_metrics: list[str] = Field(default_factory=list)


class FluencyEvaluationResultSchema(BaseModel):
    """
    Deterministic fluency dimension evaluation result aligned with Mission 3.2
    `DimensionResultSchema` conventions.

    NOTE: Score and confidence thresholds are provisional engineering heuristics,
    not statistically calibrated measurements or certified proficiency equivalents
    (e.g., CEFR/IELTS).
    """

    dimension: Literal["fluency"] = "fluency"
    schema_version: str = Field(
        default=FLUENCY_EVALUATOR_SCHEMA_VERSION, min_length=1, max_length=32
    )
    evaluator_version: str = Field(
        default=FLUENCY_EVALUATOR_VERSION, min_length=1, max_length=64
    )
    session_id: str
    status: DimensionStatus = "UNAVAILABLE"
    score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    evidence_summary: str = ""
    strengths: list[str] = Field(default_factory=list)
    areas_to_improve: list[str] = Field(default_factory=list)
    committed_turn_count: int = Field(default=0, ge=0)
    usable_turn_count: int = Field(default=0, ge=0)
    excluded_turn_count: int = Field(default=0, ge=0)
    partial_turn_count: int = Field(default=0, ge=0)
    orphan_evidence_count: int = Field(default=0, ge=0)
    exclusion_reasons: dict[str, int] = Field(default_factory=dict)
    quality_flags_observed: list[str] = Field(default_factory=list)
    metrics: FluencySessionMetricsSummarySchema = Field(
        default_factory=FluencySessionMetricsSummarySchema
    )

    @field_validator("session_id")
    @classmethod
    def check_session_id(cls, value: str) -> str:
        return validate_safe_doc_id(value, "session_id")

    def to_dimension_result(self) -> DimensionResultSchema:
        """Converts this detailed fluency evaluation into Mission 3.2's `DimensionResultSchema`."""
        return DimensionResultSchema(
            score=self.score,
            confidence=self.confidence,
            status=self.status,
            evidence_summary=self.evidence_summary,
            strengths=list(self.strengths),
            areas_to_improve=list(self.areas_to_improve),
            evaluator_version=self.evaluator_version,
        )
