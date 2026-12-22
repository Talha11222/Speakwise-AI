from typing import Any, Optional

import pytest

from app.schemas.assessment import AssessmentProgressStage, DimensionResultSchema
from app.schemas.fluency_evaluation import (
    FLUENCY_EVALUATOR_VERSION,
    FluencyEvaluationResultSchema,
    FluencySessionMetricsSummarySchema,
)
from app.services.assessment_job_manager import AssessmentJobManager
from app.services.assessment_pipeline_runner import (
    AssessmentPipelineRunner,
    _dimension_result_to_firestore_dict,
)
from app.services.firestore_assessment_service import (
    ALLOWED_REPORT_PAYLOAD_FIELDS,
    AssessmentLeaseConflictError,
    ClaimedAssessmentJob,
    FirestoreAssessmentService,
    report_dict_to_report_schema,
)
from app.services.firestore_session_service import (
    COLLECTION_SESSION_OWNERS,
    COLLECTION_SESSIONS,
    COLLECTION_TURNS,
    COLLECTION_USERS,
    SessionNotFoundError,
    SessionOwnershipError,
)
from tests.conftest import FakeTransactionalFirestore


class _FakeFluencyEvaluator:
    def __init__(
        self,
        result: Optional[FluencyEvaluationResultSchema] = None,
        error: Optional[Exception] = None,
    ) -> None:
        self._result = result
        self._error = error
        self.calls: list[tuple[str, str]] = []

    def evaluate_session(
        self,
        *,
        verified_uid: str,
        session_id: str,
    ) -> FluencyEvaluationResultSchema:
        self.calls.append((verified_uid, session_id))
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


def _make_claimed_job(
    *,
    uid: str = "uid_alice",
    session_id: str = "sess_run_001",
    dimension_results: Optional[dict[str, Any]] = None,
    model_versions: Optional[dict[str, str]] = None,
) -> ClaimedAssessmentJob:
    job_data: dict[str, Any] = {
        "assessmentId": session_id,
        "sessionId": session_id,
        "uid": uid,
        "status": "PROCESSING",
        "progressStage": "LOADING_SESSION",
        "schemaVersion": "1.0",
        "rubricVersion": "rubric-v1.0",
        "pipelineVersion": "assessment-v0.1",
        "evaluatedTurnCount": 3,
        "attemptCount": 1,
        "leaseOwner": "worker_1",
        "leaseExpiresAt": 9_999_999_999_999,
        "requestedAt": 1_700_000_000_000,
        "startedAt": 1_700_000_001_000,
        "completedAt": 0,
        "updatedAt": 1_700_000_001_000,
        "dimensionResults": dimension_results if dimension_results is not None else {},
        "modelVersions": model_versions if model_versions is not None else {},
    }
    return ClaimedAssessmentJob(
        assessment_id=session_id,
        session_id=session_id,
        uid=uid,
        attempt_count=1,
        lease_owner="worker_1",
        lease_expires_at=9_999_999_999_999,
        job_data=job_data,
    )


def _make_fluency_result(
    *,
    session_id: str = "sess_run_001",
    status: str = "SCORED",
    score: Optional[float] = 88.5,
    confidence: Optional[float] = 0.87,
    evaluator_version: str = FLUENCY_EVALUATOR_VERSION,
) -> FluencyEvaluationResultSchema:
    return FluencyEvaluationResultSchema(
        session_id=session_id,
        evaluator_version=evaluator_version,
        status=status,  # type: ignore[arg-type]
        score=score,
        confidence=confidence,
        evidence_summary=f"Summary for {status} fluency.",
        strengths=["Controlled pausing."] if status != "UNAVAILABLE" else [],
        areas_to_improve=["Reduce minor fillers."] if status == "LOW_CONFIDENCE" else [],
        committed_turn_count=3,
        usable_turn_count=3 if status != "UNAVAILABLE" else 0,
        excluded_turn_count=0 if status != "UNAVAILABLE" else 3,
        metrics=FluencySessionMetricsSummarySchema(),
    )


def test_dimension_result_to_firestore_dict_exact_camelcase_and_round_trip() -> None:
    dim = DimensionResultSchema(
        score=86.4,
        confidence=0.88,
        status="SCORED",
        evidence_summary="Evaluated 3/3 committed turns.",
        strengths=["Connected phrasing.", "Steady pace."],
        areas_to_improve=["Slightly reduce long pauses."],
        evaluator_version=FLUENCY_EVALUATOR_VERSION,
    )

    serialized = _dimension_result_to_firestore_dict(dim)
    assert set(serialized.keys()) == {
        "score",
        "confidence",
        "status",
        "evidenceSummary",
        "strengths",
        "areasToImprove",
        "evaluatorVersion",
    }
    assert serialized["evidenceSummary"] == "Evaluated 3/3 committed turns."
    assert serialized["areasToImprove"] == ["Slightly reduce long pauses."]
    assert serialized["evaluatorVersion"] == FLUENCY_EVALUATOR_VERSION

    # Round-trip through FirestoreAssessmentService's report parser
    candidate_report_doc = {
        **_make_claimed_job().job_data,
        "status": "COMPLETED",
        "progressStage": "DONE",
        "dimensionResults": {"fluency": serialized},
        "modelVersions": {"fluency": FLUENCY_EVALUATOR_VERSION},
        "overallScore": None,
        "overallConfidence": None,
        "learningTierRecommendation": None,
        "strengths": [],
        "areasToImprove": [],
    }
    parsed_report = report_dict_to_report_schema(candidate_report_doc)
    parsed_fluency = parsed_report.dimension_results["fluency"]
    assert parsed_fluency == dim
    assert parsed_report.model_versions["fluency"] == FLUENCY_EVALUATOR_VERSION


@pytest.mark.parametrize(
    ("status", "score", "confidence"),
    [
        ("SCORED", 91.2, 0.90),
        ("LOW_CONFIDENCE", 74.5, 0.48),
        ("UNAVAILABLE", None, None),
    ],
)
def test_runner_handles_scored_low_confidence_and_unavailable_with_ordered_lease_renewals(
    status: str,
    score: Optional[float],
    confidence: Optional[float],
) -> None:
    fake_eval = _FakeFluencyEvaluator(
        result=_make_fluency_result(status=status, score=score, confidence=confidence)
    )
    runner = AssessmentPipelineRunner(fluency_evaluator=fake_eval)  # type: ignore[arg-type]
    job = _make_claimed_job()
    renewed_stages: list[Optional[AssessmentProgressStage]] = []

    def _renew(stage: Optional[AssessmentProgressStage] = None) -> dict[str, Any]:
        renewed_stages.append(stage)
        return job.job_data

    exec_result = runner.run(job, _renew)

    assert renewed_stages == ["EVALUATING", "AGGREGATING"]
    assert fake_eval.calls == [("uid_alice", "sess_run_001")]
    payload = exec_result.report_payload
    assert payload is not None
    assert set(payload.keys()) <= ALLOWED_REPORT_PAYLOAD_FIELDS
    if status == "UNAVAILABLE":
        assert payload["overallScore"] is None
        assert payload["overallConfidence"] == 0.0
        assert payload["learningTierRecommendation"] is None
        assert payload["strengths"] == []
        assert payload["areasToImprove"] == []
    else:
        assert payload["overallScore"] == score
        assert payload["overallConfidence"] == confidence
        assert payload["learningTierRecommendation"] is not None
    assert payload["modelVersions"] == {"fluency": FLUENCY_EVALUATOR_VERSION}

    fluency_payload = payload["dimensionResults"]["fluency"]
    assert fluency_payload["status"] == status
    assert fluency_payload["score"] == score
    assert fluency_payload["confidence"] == confidence
    assert fluency_payload["evidenceSummary"] == f"Summary for {status} fluency."
    assert fluency_payload["evaluatorVersion"] == FLUENCY_EVALUATOR_VERSION


def test_runner_preserves_unrelated_dimensions_and_model_versions() -> None:
    existing_grammar = {
        "score": 82.0,
        "confidence": 0.85,
        "status": "SCORED",
        "evidenceSummary": "Grammar summary.",
        "strengths": ["Clear verb tenses."],
        "areasToImprove": [],
        "evaluatorVersion": "grammar-v1.0",
    }
    job = _make_claimed_job(
        dimension_results={"grammar": existing_grammar},
        model_versions={"grammar": "grammar-v1.0"},
    )
    fake_eval = _FakeFluencyEvaluator(result=_make_fluency_result())
    runner = AssessmentPipelineRunner(fluency_evaluator=fake_eval)  # type: ignore[arg-type]

    exec_result = runner.run(job, lambda _stage=None: job.job_data)
    payload = exec_result.report_payload
    assert payload is not None
    assert payload["dimensionResults"]["grammar"] == existing_grammar
    assert payload["dimensionResults"]["fluency"]["status"] == "SCORED"
    assert payload["modelVersions"] == {
        "grammar": "grammar-v1.0",
        "fluency": FLUENCY_EVALUATOR_VERSION,
    }


def test_runner_reuses_matching_version_existing_fluency_result_without_reevaluating() -> None:
    existing_fluency = {
        "score": 89.0,
        "confidence": 0.91,
        "status": "SCORED",
        "evidenceSummary": "Previously computed valid fluency.",
        "strengths": ["Smooth delivery."],
        "areasToImprove": [],
        "evaluatorVersion": FLUENCY_EVALUATOR_VERSION,
    }
    job = _make_claimed_job(
        dimension_results={"fluency": existing_fluency},
        model_versions={"fluency": FLUENCY_EVALUATOR_VERSION},
    )
    fake_eval = _FakeFluencyEvaluator(result=_make_fluency_result(score=50.0))
    runner = AssessmentPipelineRunner(fluency_evaluator=fake_eval)  # type: ignore[arg-type]

    exec_result = runner.run(job, lambda _stage=None: job.job_data)

    assert fake_eval.calls == []
    assert exec_result.report_payload is not None
    assert exec_result.report_payload["dimensionResults"]["fluency"] == existing_fluency


def test_runner_reevaluates_when_existing_evaluator_version_differs() -> None:
    older_fluency = {
        "score": 70.0,
        "confidence": 0.75,
        "status": "SCORED",
        "evidenceSummary": "Old version fluency.",
        "strengths": [],
        "areasToImprove": [],
        "evaluatorVersion": "fluency-evaluator-v0.9",
    }
    job = _make_claimed_job(
        dimension_results={"fluency": older_fluency},
        model_versions={"fluency": "fluency-evaluator-v0.9"},
    )
    fake_eval = _FakeFluencyEvaluator(
        result=_make_fluency_result(status="SCORED", score=88.5, confidence=0.87)
    )
    runner = AssessmentPipelineRunner(fluency_evaluator=fake_eval)  # type: ignore[arg-type]

    exec_result = runner.run(job, lambda _stage=None: job.job_data)

    assert fake_eval.calls == [("uid_alice", "sess_run_001")]
    assert exec_result.report_payload is not None
    fluency = exec_result.report_payload["dimensionResults"]["fluency"]
    assert fluency["score"] == 88.5
    assert fluency["evaluatorVersion"] == FLUENCY_EVALUATOR_VERSION
    assert exec_result.report_payload["modelVersions"]["fluency"] == FLUENCY_EVALUATOR_VERSION


def test_runner_does_not_overwrite_valid_existing_result_with_unavailable_on_retry() -> None:
    older_valid_fluency = {
        "score": 81.0,
        "confidence": 0.80,
        "status": "SCORED",
        "evidenceSummary": "Earlier valid fluency.",
        "strengths": ["Steady rhythm."],
        "areasToImprove": [],
        "evaluatorVersion": "fluency-evaluator-v0.9",
    }
    job = _make_claimed_job(
        dimension_results={"fluency": older_valid_fluency},
        model_versions={"fluency": "fluency-evaluator-v0.9"},
    )
    fake_eval = _FakeFluencyEvaluator(
        result=_make_fluency_result(status="UNAVAILABLE", score=None, confidence=None)
    )
    runner = AssessmentPipelineRunner(fluency_evaluator=fake_eval)  # type: ignore[arg-type]

    exec_result = runner.run(job, lambda _stage=None: job.job_data)

    assert fake_eval.calls == [("uid_alice", "sess_run_001")]
    assert exec_result.report_payload is not None
    assert exec_result.report_payload["dimensionResults"]["fluency"] == older_valid_fluency
    assert exec_result.report_payload["modelVersions"]["fluency"] == "fluency-evaluator-v0.9"


def test_runner_propagates_lease_conflict_ownership_not_found_and_unexpected_errors() -> None:
    job = _make_claimed_job()

    # 1. Lease conflict during renew_lease propagates immediately before evaluator runs
    fake_eval = _FakeFluencyEvaluator(result=_make_fluency_result())
    runner = AssessmentPipelineRunner(fluency_evaluator=fake_eval)  # type: ignore[arg-type]

    def _conflict_renew(_stage: Optional[AssessmentProgressStage] = None) -> dict[str, Any]:
        raise AssessmentLeaseConflictError("Lost lease")

    with pytest.raises(AssessmentLeaseConflictError):
        runner.run(job, _conflict_renew)
    assert fake_eval.calls == []

    # 2. SessionOwnershipError propagates
    owner_runner = AssessmentPipelineRunner(
        fluency_evaluator=_FakeFluencyEvaluator(error=SessionOwnershipError("Forbidden"))  # type: ignore[arg-type]
    )
    with pytest.raises(SessionOwnershipError):
        owner_runner.run(job, lambda _stage=None: job.job_data)

    # 3. SessionNotFoundError propagates
    not_found_runner = AssessmentPipelineRunner(
        fluency_evaluator=_FakeFluencyEvaluator(error=SessionNotFoundError("Missing"))  # type: ignore[arg-type]
    )
    with pytest.raises(SessionNotFoundError):
        not_found_runner.run(job, lambda _stage=None: job.job_data)

    # 4. Unexpected transient error propagates for AssessmentJobManager retry handling
    transient_runner = AssessmentPipelineRunner(
        fluency_evaluator=_FakeFluencyEvaluator(error=RuntimeError("Transient Firestore error"))  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError):
        transient_runner.run(job, lambda _stage=None: job.job_data)


def test_runner_integrates_cleanly_with_assessment_job_manager_round_trip() -> None:
    db = FakeTransactionalFirestore()
    uid = "uid_alice"
    session_id = "sess_mgr_roundtrip"

    db.collection(COLLECTION_SESSION_OWNERS).document(session_id).set(
        {"uid": uid, "sessionId": session_id}
    )
    session_ref = (
        db.collection(COLLECTION_USERS)
        .document(uid)
        .collection(COLLECTION_SESSIONS)
        .document(session_id)
    )
    session_ref.set(
        {
            "sessionId": session_id,
            "uid": uid,
            "status": "COMPLETED",
            "turnCount": 1,
        }
    )
    session_ref.collection(COLLECTION_TURNS).document("turn_1").set(
        {
            "turnId": "turn_1",
            "turnNumber": 1,
            "userTranscript": "I practice English every day.",
            "audioDurationSec": 3.0,
            "userCreatedAt": 1_700_000_001_000,
            "aiStatus": "COMPLETED",
        }
    )

    assessment_service = FirestoreAssessmentService(db=db)
    assessment_service.request_or_reuse_assessment(verified_uid=uid, session_id=session_id)

    fake_eval = _FakeFluencyEvaluator(
        result=_make_fluency_result(
            session_id=session_id, status="SCORED", score=87.5, confidence=0.84
        )
    )
    runner = AssessmentPipelineRunner(fluency_evaluator=fake_eval)  # type: ignore[arg-type]
    manager = AssessmentJobManager(assessment_service=assessment_service, runner=runner)

    completed_doc = manager.execute_job(verified_uid=uid, session_id=session_id, worker_id="w1")
    assert completed_doc is not None
    assert completed_doc["status"] == "COMPLETED"

    report = report_dict_to_report_schema(completed_doc)
    assert report.overall_score == 87.5
    assert report.overall_confidence == 0.84
    assert report.learning_tier_recommendation == "ADVANCED"
    assert isinstance(report.strengths, list)
    assert isinstance(report.areas_to_improve, list)
    assert "fluency" in report.dimension_results
    assert report.dimension_results["fluency"].score == 87.5
    assert report.dimension_results["fluency"].confidence == 0.84
    assert report.dimension_results["fluency"].status == "SCORED"
    assert report.dimension_results["fluency"].evaluator_version == FLUENCY_EVALUATOR_VERSION
    assert report.model_versions["fluency"] == FLUENCY_EVALUATOR_VERSION
