"""
Schemas and provider data contracts for Mission 3.4 Grammar Assessment.

All scoring and confidence thresholds referenced by the grammar evaluator are
provisional engineering heuristics, not statistically calibrated psychometric
measurements or certified proficiency equivalents (e.g., CEFR/IELTS).
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from app.schemas.assessment import DimensionResultSchema, DimensionStatus
from app.schemas.conversation import validate_safe_doc_id

GRAMMAR_EVALUATOR_SCHEMA_VERSION = "1.0"
GRAMMAR_EVALUATOR_VERSION = "grammar-evaluator-v1.0"

GrammarErrorCategory = Literal[
    "SUBJECT_VERB_AGREEMENT",
    "VERB_TENSE_FORM",
    "ARTICLE_DETERMINER",
    "PREPOSITION",
    "NOUN_NUMBER",
    "PRONOUN",
    "WORD_ORDER",
    "MISSING_FUNCTION_WORD",
    "MORPHOLOGY",
]

GRAMMAR_CATEGORY_LABELS: dict[GrammarErrorCategory, str] = {
    "SUBJECT_VERB_AGREEMENT": "subject-verb agreement",
    "VERB_TENSE_FORM": "verb tense and verb forms",
    "ARTICLE_DETERMINER": "articles and determiners",
    "PREPOSITION": "prepositions",
    "NOUN_NUMBER": "singular and plural noun forms",
    "PRONOUN": "pronoun usage",
    "WORD_ORDER": "word order",
    "MISSING_FUNCTION_WORD": "missing auxiliary or function words",
    "MORPHOLOGY": "word forms and morphology",
}

GrammarEditDisposition = Literal[
    "ACCEPTED",
    "IGNORED_PUNCTUATION",
    "IGNORED_CAPITALIZATION",
    "IGNORED_CONTRACTION",
    "REJECTED_STYLISTIC_OR_SYNONYM",
    "REJECTED_MEANING_CHANGE",
    "REJECTED_EXCESSIVE_REWRITE",
    "REJECTED_OVERLAPPING",
    "REJECTED_INVALID_SPAN",
    "EXCLUDED_AMBIGUOUS",
]

PreprocessingSpanReason = Literal[
    "HESITATION_FILLER",
    "PUNCTUATION_DISFLUENCY_REPEAT",
    "PAUSE_PUNCTUATION_NORMALIZATION",
]

GrammarTurnExclusionReason = Literal[
    "EMPTY_TRANSCRIPT",
    "PROVIDER_ERROR",
    "MALFORMED_PROVIDER_RESULT",
    "UNRELIABLE_CORRECTION",
]


class ProviderGrammarEditSchema(BaseModel):
    """Structured edit optionally returned by a `GrammarCorrectionProvider`."""

    start_offset: int
    end_offset: int
    original_text: str = ""
    replacement_text: str = ""
    rule_category: Optional[str] = None
    message: Optional[str] = None


class GrammarCorrectionResultSchema(BaseModel):
    """Output returned by `GrammarCorrectionProvider.correct_text(text)`."""

    provider_name: str = Field(..., min_length=1, max_length=64)
    provider_version: str = Field(..., min_length=1, max_length=64)
    original_text: str
    corrected_text: str
    edits: list[ProviderGrammarEditSchema] = Field(default_factory=list)


class RemovedSpanSchema(BaseModel):
    """Traceable record of a span normalized or removed during spoken preprocessing."""

    start_char: int = Field(..., ge=0)
    end_char: int = Field(..., ge=0)
    text: str
    reason: PreprocessingSpanReason


class PreprocessedTranscriptSchema(BaseModel):
    """
    Conservative spoken-English preprocessing output.
    `original_text` is always preserved verbatim.
    """

    original_text: str
    normalized_text: str
    removed_spans: list[RemovedSpanSchema] = Field(default_factory=list)
    filler_removals_count: int = Field(default=0, ge=0)
    disfluency_repeat_removals_count: int = Field(default=0, ge=0)
    pause_normalizations_count: int = Field(default=0, ge=0)
    uncertain_repetitions_preserved: int = Field(default=0, ge=0)
    transformation_uncertainty: float = Field(default=0.0, ge=0.0, le=1.0)


class AnalyzedGrammarEditSchema(BaseModel):
    """
    Single provider-suggested edit after alignment, filtering, and categorization.
    Explicitly separates provider suggestions from accepted, scored grammatical errors.
    """

    original_span: str
    corrected_span: str
    disposition: GrammarEditDisposition
    category: Optional[GrammarErrorCategory] = None
    included_in_scoring: bool = False
    explanation: str = ""


class GrammarTurnEvaluationSchema(BaseModel):
    """Per-turn grammar analysis summary preserving original and normalized transcripts."""

    turn_id: str
    turn_number: int = Field(..., ge=1)
    original_transcript: str
    normalized_transcript: str
    eligible_word_count: int = Field(default=0, ge=0)
    provider_suggested_edit_count: int = Field(default=0, ge=0)
    accepted_error_count: int = Field(default=0, ge=0)
    excluded_or_uncertain_edit_count: int = Field(default=0, ge=0)
    rewrite_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    correction_reliable: bool = True
    excluded_reason: Optional[GrammarTurnExclusionReason] = None
    edits: list[AnalyzedGrammarEditSchema] = Field(default_factory=list)


class GrammarSessionMetricsSchema(BaseModel):
    """
    Deterministic session-level grammar metrics.
    Unavailable metrics remain `None` and are listed in `unavailable_metrics` rather
    than being silently coerced to zero.
    """

    eligible_word_count: int = Field(default=0, ge=0)
    provider_suggested_edit_count: int = Field(default=0, ge=0)
    accepted_error_count: int = Field(default=0, ge=0)
    excluded_or_uncertain_edit_count: int = Field(default=0, ge=0)
    error_rate_per_100_words: Optional[float] = Field(default=None, ge=0.0)
    error_free_turn_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    evidence_coverage_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    category_counts: dict[str, int] = Field(default_factory=dict)
    unavailable_metrics: list[str] = Field(default_factory=list)


class GrammarEvaluationResultSchema(BaseModel):
    """
    Deterministic grammar dimension evaluation result aligned with Mission 3.2
    `DimensionResultSchema` conventions.

    NOTE: Score and confidence thresholds are provisional engineering heuristics,
    not statistically calibrated measurements or certified proficiency equivalents
    (e.g., CEFR/IELTS).
    """

    dimension: Literal["grammar"] = "grammar"
    schema_version: str = Field(
        default=GRAMMAR_EVALUATOR_SCHEMA_VERSION, min_length=1, max_length=32
    )
    evaluator_version: str = Field(
        default=GRAMMAR_EVALUATOR_VERSION, min_length=1, max_length=64
    )
    provider_name: str = ""
    provider_version: str = ""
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
    unreliable_correction_turn_count: int = Field(default=0, ge=0)
    exclusion_reasons: dict[str, int] = Field(default_factory=dict)
    metrics: GrammarSessionMetricsSchema = Field(
        default_factory=GrammarSessionMetricsSchema
    )
    turn_evaluations: list[GrammarTurnEvaluationSchema] = Field(default_factory=list)

    @field_validator("session_id")
    @classmethod
    def check_session_id(cls, value: str) -> str:
        return validate_safe_doc_id(value, "session_id")

    def to_dimension_result(self) -> DimensionResultSchema:
        """Converts this grammar evaluation into Mission 3.2's `DimensionResultSchema`."""
        return DimensionResultSchema(
            score=self.score,
            confidence=self.confidence,
            status=self.status,
            evidence_summary=self.evidence_summary,
            strengths=list(self.strengths),
            areas_to_improve=list(self.areas_to_improve),
            evaluator_version=self.evaluator_version,
        )
