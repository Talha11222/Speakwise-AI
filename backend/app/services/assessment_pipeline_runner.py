"""
AssessmentPipelineRunner connecting Mission 3.2's `AssessmentRunner` execution
contract to Mission 3.3.5's deterministic `FluencyEvaluator`.

Strictly read-only with respect to Firestore: final report persistence, lease
fencing, and retry state transitions remain owned by `AssessmentJobManager` and
`FirestoreAssessmentService`.
"""

from typing import Any, Callable, Optional

from pydantic import ValidationError

from app.schemas.assessment import AssessmentProgressStage, DimensionResultSchema
from app.schemas.conversation import validate_safe_doc_id
from app.schemas.fluency_evaluation import FLUENCY_EVALUATOR_VERSION
from app.services.assessment_job_manager import AssessmentExecutionResult
from app.services.firestore_assessment_service import ClaimedAssessmentJob
from app.services.fluency_evaluator import FluencyEvaluator

DIMENSION_FLUENCY = "fluency"
VALID_REUSABLE_DIMENSION_STATUSES = frozenset({"SCORED", "LOW_CONFIDENCE"})


def _dimension_result_to_firestore_dict(result: DimensionResultSchema) -> dict[str, Any]:
    """
    Explicitly serializes `DimensionResultSchema` into the exact camelCase keys
    expected by `FirestoreAssessmentService` / `report_dict_to_report_schema()`.
    """
    return {
        "score": result.score,
        "confidence": result.confidence,
        "status": result.status,
        "evidenceSummary": result.evidence_summary,
        "strengths": list(result.strengths),
        "areasToImprove": list(result.areas_to_improve),
        "evaluatorVersion": result.evaluator_version,
    }


def _extract_valid_existing_dimension(raw_entry: Any) -> Optional[dict[str, Any]]:
    """
    Validates an existing Firestore camelCase dimension entry from `job.job_data` and
    returns a normalized camelCase dict only if it represents a valid scored or
    low-confidence result with numeric score, confidence, and non-empty evaluator version.
    """
    if not isinstance(raw_entry, dict):
        return None
    try:
        parsed = DimensionResultSchema(
            score=raw_entry.get("score"),
            confidence=raw_entry.get("confidence"),
            status=raw_entry.get("status", "UNAVAILABLE"),
            evidence_summary=str(raw_entry.get("evidenceSummary", "")),
            strengths=list(raw_entry.get("strengths") or []),
            areas_to_improve=list(raw_entry.get("areasToImprove") or []),
            evaluator_version=str(raw_entry.get("evaluatorVersion", "")),
        )
    except (ValidationError, TypeError, ValueError):
        return None

    if (
        parsed.status not in VALID_REUSABLE_DIMENSION_STATUSES
        or parsed.score is None
        or parsed.confidence is None
        or not parsed.evaluator_version.strip()
    ):
        return None

    return _dimension_result_to_firestore_dict(parsed)


class AssessmentPipelineRunner:
    """
    Pluggable `AssessmentRunner` implementation executing independent speaking
    dimension evaluators (currently `FluencyEvaluator`) under Mission 3.2's
    lease-fenced job execution lifecycle.
    """

    def __init__(
        self,
        fluency_evaluator: FluencyEvaluator,
        fluency_evaluator_version: str = FLUENCY_EVALUATOR_VERSION,
    ) -> None:
        self._fluency_evaluator = fluency_evaluator
        self._fluency_evaluator_version = fluency_evaluator_version

    def run(
        self,
        job: ClaimedAssessmentJob,
        renew_lease: Callable[[Optional[AssessmentProgressStage]], dict[str, Any]],
    ) -> AssessmentExecutionResult:
        """
        Executes fluency evaluation for the claimed assessment job, renewing the
        worker lease across `EVALUATING` and `AGGREGATING` stages and returning
        a whitelisted report payload for fenced completion by `AssessmentJobManager`.
        """
        clean_uid = (job.uid or "").strip()
        if not clean_uid:
            raise ValueError("Claimed assessment job is missing a valid uid.")
        clean_session_id = validate_safe_doc_id(job.session_id, "session_id")

        # 1. Advance lease to EVALUATING before running dimension evaluators.
        renew_lease("EVALUATING")

        # 2. Read existing report dictionaries from claimed job snapshot so retries
        #    preserve unrelated dimensions and valid completed results.
        existing_job_data = job.job_data if isinstance(job.job_data, dict) else {}
        raw_existing_dims = existing_job_data.get("dimensionResults")
        merged_dimensions: dict[str, Any] = (
            dict(raw_existing_dims) if isinstance(raw_existing_dims, dict) else {}
        )
        raw_existing_models = existing_job_data.get("modelVersions")
        merged_model_versions: dict[str, str] = (
            {str(k): str(v) for k, v in raw_existing_models.items()}
            if isinstance(raw_existing_models, dict)
            else {}
        )

        existing_valid_fluency = _extract_valid_existing_dimension(
            merged_dimensions.get(DIMENSION_FLUENCY)
        )

        # 3. Reuse matching-version valid fluency result if already present;
        #    otherwise evaluate via FluencyEvaluator.
        if (
            existing_valid_fluency is not None
            and existing_valid_fluency["evaluatorVersion"] == self._fluency_evaluator_version
        ):
            fluency_dict = existing_valid_fluency
            fluency_version = existing_valid_fluency["evaluatorVersion"]
        else:
            # Propagate lease conflicts, ownership/not-found errors, and unexpected
            # infrastructure exceptions so AssessmentJobManager handles fencing/retry.
            fluency_result = self._fluency_evaluator.evaluate_session(
                verified_uid=clean_uid,
                session_id=clean_session_id,
            )
            candidate_dict = _dimension_result_to_firestore_dict(
                fluency_result.to_dimension_result()
            )

            # Never overwrite an already valid fluency result with UNAVAILABLE on retry.
            if (
                candidate_dict["status"] == "UNAVAILABLE"
                and existing_valid_fluency is not None
            ):
                fluency_dict = existing_valid_fluency
                fluency_version = existing_valid_fluency["evaluatorVersion"]
            else:
                fluency_dict = candidate_dict
                fluency_version = fluency_result.evaluator_version

        merged_dimensions[DIMENSION_FLUENCY] = fluency_dict
        if fluency_version:
            merged_model_versions[DIMENSION_FLUENCY] = fluency_version

        # 4. Advance lease to AGGREGATING before returning whitelisted report payload.
        renew_lease("AGGREGATING")

        # Fluency-only stage: keep overall score/confidence/tier and top-level feedback
        # empty/None until multi-dimension aggregation is implemented.
        report_payload: dict[str, Any] = {
            "dimensionResults": merged_dimensions,
            "modelVersions": merged_model_versions,
            "overallScore": None,
            "overallConfidence": None,
            "learningTierRecommendation": None,
            "strengths": [],
            "areasToImprove": [],
        }
        return AssessmentExecutionResult(report_payload=report_payload)
