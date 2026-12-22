from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

ExerciseType = Literal["MULTIPLE_CHOICE", "SPEAKING_DRILL"]


class PersonalizedExerciseSchema(BaseModel):
    """Single personalized practice drill generated from a completed assessment report."""

    exercise_id: str = Field(..., min_length=1, max_length=64)
    target_dimension: str = Field(..., min_length=1, max_length=32)
    exercise_type: ExerciseType
    title: str = Field(..., min_length=1, max_length=120)
    focus_reason: str = Field(..., min_length=1, max_length=240)
    instruction: str = Field(..., min_length=1, max_length=300)
    prompt: str = Field(..., min_length=1, max_length=600)
    options: list[str] = Field(default_factory=list)
    correct_option_index: Optional[int] = None
    explanation: str = Field(..., min_length=1, max_length=500)
    practice_targets: list[str] = Field(default_factory=list)
    min_words: int = Field(default=8, ge=1, le=200)

    @model_validator(mode="after")
    def validate_exercise_shape(self) -> "PersonalizedExerciseSchema":
        if self.exercise_type == "MULTIPLE_CHOICE":
            if len(self.options) < 3:
                raise ValueError("MULTIPLE_CHOICE exercise must provide at least 3 options.")
            if (
                self.correct_option_index is None
                or self.correct_option_index < 0
                or self.correct_option_index >= len(self.options)
            ):
                raise ValueError("MULTIPLE_CHOICE exercise must have a valid correct_option_index.")
        else:
            self.options = []
            self.correct_option_index = None
        return self


class PersonalizedExercisePlanResponseSchema(BaseModel):
    """Response payload for `GET /api/v1/assessment/session/{session_id}/exercises`."""

    session_id: str = Field(..., min_length=1, max_length=128)
    overall_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    learning_tier_recommendation: Optional[str] = None
    primary_focus_dimension: str = Field(..., min_length=1, max_length=32)
    secondary_focus_dimension: Optional[str] = Field(default=None, max_length=32)
    plan_summary: str = Field(..., min_length=1, max_length=400)
    exercises: list[PersonalizedExerciseSchema] = Field(..., min_length=1)


class SpeakingDrillEvaluationResponseSchema(BaseModel):
    """Response payload for `POST /api/v1/assessment/exercises/evaluate-speaking`."""

    exercise_id: str = Field(..., min_length=1, max_length=64)
    target_dimension: str = Field(..., min_length=1, max_length=32)
    transcript: str
    word_count: int = Field(..., ge=0)
    passed: bool
    score: float = Field(..., ge=0.0, le=100.0)
    targets_hit: list[str] = Field(default_factory=list)
    targets_missed: list[str] = Field(default_factory=list)
    feedback: str = Field(..., min_length=1, max_length=400)
