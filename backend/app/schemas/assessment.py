from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from app.schemas.conversation import validate_safe_doc_id

AssessmentStatus = Literal["PENDING", "PROCESSING", "COMPLETED", "FAILED"]

AssessmentProgressStage = Literal[
    "QUEUED",
    "LOADING_SESSION",
    "EVALUATING",
    "AGGREGATING",
    "DONE",
    "FAILED",
]

DimensionStatus = Literal["SCORED", "LOW_CONFIDENCE", "UNAVAILABLE"]

LearningTierRecommendation = Literal[
    "FOUNDATION",
    "DEVELOPING",
    "COMPETENT",
    "ADVANCED",
]


class AssessmentTriggerResponse(BaseModel):
    """Response payload for `POST /api/v1/assessment/session/{session_id}`."""

    assessment_id: str
    session_id: str
    status: AssessmentStatus
    progress_stage: AssessmentProgressStage
    attempt_count: int = Field(default=0, ge=0)
    idempotent_replay: bool = False
    requested_at: int = Field(..., ge=0)
    updated_at: int = Field(..., ge=0)

    @field_validator("assessment_id")
    @classmethod
    def check_assessment_id(cls, value: str) -> str:
        return validate_safe_doc_id(value, "assessment_id")

    @field_validator("session_id")
    @classmethod
    def check_session_id(cls, value: str) -> str:
        return validate_safe_doc_id(value, "session_id")


class AssessmentStatusResponse(BaseModel):
    """Response payload for `GET /api/v1/assessment/session/{session_id}/status`."""

    assessment_id: str
    session_id: str
    status: AssessmentStatus
    progress_stage: AssessmentProgressStage
    attempt_count: int = Field(default=0, ge=0)
    requested_at: int = Field(..., ge=0)
    started_at: int = Field(default=0, ge=0)
    completed_at: int = Field(default=0, ge=0)
    updated_at: int = Field(..., ge=0)
    last_error_code: Optional[str] = None
    last_error_at: int = Field(default=0, ge=0)

    @field_validator("assessment_id")
    @classmethod
    def check_assessment_id(cls, value: str) -> str:
        return validate_safe_doc_id(value, "assessment_id")

    @field_validator("session_id")
    @classmethod
    def check_session_id(cls, value: str) -> str:
        return validate_safe_doc_id(value, "session_id")


class DimensionResultSchema(BaseModel):
    """
    Independent assessment result for a single speaking dimension.
    Scores and confidence default to `None` so insufficient evidence never
    produces fabricated numeric values.
    """

    score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    status: DimensionStatus = "UNAVAILABLE"
    evidence_summary: str = ""
    strengths: list[str] = Field(default_factory=list)
    areas_to_improve: list[str] = Field(default_factory=list)
    evaluator_version: str = ""


class AssessmentReportResponse(BaseModel):
    """
    Response payload for `GET /api/v1/assessment/session/{session_id}`.
    Report containers default to empty/null until real dimension evaluators execute.
    """

    assessment_id: str
    session_id: str
    status: AssessmentStatus
    schema_version: str = Field(..., min_length=1, max_length=32)
    rubric_version: str = Field(..., min_length=1, max_length=64)
    pipeline_version: str = Field(..., min_length=1, max_length=64)
    evaluated_turn_count: int = Field(default=0, ge=0)
    overall_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    overall_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    learning_tier_recommendation: Optional[LearningTierRecommendation] = None
    dimension_results: dict[str, DimensionResultSchema] = Field(default_factory=dict)
    strengths: list[str] = Field(default_factory=list)
    areas_to_improve: list[str] = Field(default_factory=list)
    model_versions: dict[str, str] = Field(default_factory=dict)
    requested_at: int = Field(..., ge=0)
    started_at: int = Field(default=0, ge=0)
    completed_at: int = Field(default=0, ge=0)
    updated_at: int = Field(..., ge=0)

    @field_validator("assessment_id")
    @classmethod
    def check_assessment_id(cls, value: str) -> str:
        return validate_safe_doc_id(value, "assessment_id")

    @field_validator("session_id")
    @classmethod
    def check_session_id(cls, value: str) -> str:
        return validate_safe_doc_id(value, "session_id")
