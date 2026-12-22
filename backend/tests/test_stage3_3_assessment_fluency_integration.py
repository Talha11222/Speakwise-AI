from collections.abc import Iterator
from typing import Any, Optional

import pytest
from fastapi import Header, HTTPException, status
from fastapi.testclient import TestClient

from app.api.routes.assessment import (
    get_assessment_dispatcher,
    get_assessment_job_manager,
    get_assessment_runner,
    get_assessment_service,
    get_evidence_service,
    get_fluency_evaluator,
)
from app.core.config import Settings, get_settings
from app.core.security import VerifiedUser, get_firestore_client, verify_firebase_token
from app.main import create_app
from app.schemas.fluency_evaluation import FLUENCY_EVALUATOR_VERSION
from app.schemas.turn_evidence import (
    AudioAnalysisSummarySchema,
    EvidenceQualityFlag,
    EvidenceQualitySchema,
    ExtractionStatus,
    SanitizedWordTimestampSchema,
    TurnEvidenceDocumentSchema,
    TurnFluencyMetricsSchema,
    WhisperEvidenceSummarySchema,
)
from app.services.assessment_dispatcher import SingleWorkerAssessmentDispatcher
from app.services.assessment_job_manager import (
    AssessmentJobManager,
    DeferredJobDispatcher,
)
from app.services.assessment_pipeline_runner import AssessmentPipelineRunner
from app.services.firestore_assessment_service import (
    COLLECTION_REPORTS,
    FirestoreAssessmentService,
)
from app.services.firestore_evidence_service import (
    COLLECTION_TURN_EVIDENCE,
    FirestoreEvidenceService,
)
from app.services.firestore_session_service import (
    COLLECTION_SESSION_OWNERS,
    COLLECTION_SESSIONS,
    COLLECTION_TURNS,
    COLLECTION_USERS,
)
from app.services.fluency_evaluator import FluencyEvaluator
from tests.conftest import FakeTransactionalFirestore


def _build_turn_evidence_dict(
    *,
    session_id: str,
    turn_id: str,
    uid: str = "uid_alice",
    extraction_status: ExtractionStatus = "COMPLETED",
    word_count: int = 18,
    timestamped_word_count: Optional[int] = None,
    wpm: Optional[float] = 132.0,
    articulation_rate_wpm: Optional[float] = 148.0,
    speech_duration_reliable: bool = True,
    pauses_per_minute: Optional[float] = 6.0,
    mean_pause_duration_sec: Optional[float] = 0.35,
    max_pause_duration_sec: Optional[float] = 0.45,
    long_pause_count: Optional[int] = 0,
    mean_length_of_run: Optional[float] = 8.5,
    confidence: float = 0.92,
    flags: Optional[list[EvidenceQualityFlag]] = None,
) -> dict[str, Any]:
    ts_count = word_count if timestamped_word_count is None else timestamped_word_count
    words = [
        SanitizedWordTimestampSchema(
            word=f"word{i}",
            start_sec=round(i * 0.3, 3),
            end_sec=round(i * 0.3 + 0.2, 3),
        )
        for i in range(min(ts_count, 5))
    ]
    doc = TurnEvidenceDocumentSchema(
        session_id=session_id,
        turn_id=turn_id,
        uid=uid,
        extraction_status=extraction_status,
        created_at=1_700_000_001_000,
        updated_at=1_700_000_001_000,
        audio_summary=AudioAnalysisSummarySchema(
            sample_rate_hz=16000,
            channels=1,
            bits_per_sample=16,
            total_duration_sec=8.0,
            speech_duration_sec=6.8 if speech_duration_reliable else 0.3,
            silence_duration_sec=1.2 if speech_duration_reliable else 7.7,
            speech_ratio=0.85 if speech_duration_reliable else 0.04,
            speech_duration_reliable=speech_duration_reliable,
            rms_db=-16.0,
            noise_floor_db=-45.0,
            estimated_snr_db=29.0,
            clipping_ratio=0.0,
            acoustic_pause_count=1,
        ),
        whisper_summary=WhisperEvidenceSummarySchema(
            word_count=word_count,
            timestamped_word_count=ts_count,
            duration_sec=8.0,
            words=words,
        ),
        fluency_metrics=TurnFluencyMetricsSchema(
            wpm=wpm,
            lexical_pause_count=1 if pauses_per_minute is not None else None,
            pauses_per_minute=pauses_per_minute,
            mean_pause_duration_sec=mean_pause_duration_sec,
            max_pause_duration_sec=max_pause_duration_sec,
            long_pause_count=long_pause_count,
            mean_length_of_run=mean_length_of_run,
            filler_count=0,
            filler_rate_per_100_words=0.0 if word_count > 0 else None,
            immediate_repetition_count=0,
            articulation_rate_wpm=articulation_rate_wpm if speech_duration_reliable else None,
        ),
        quality=EvidenceQualitySchema(confidence=confidence, flags=flags or []),
    )
    return doc.model_dump(mode="json")


def _seed_completed_session_with_turns(
    db: FakeTransactionalFirestore,
    *,
    uid: str = "uid_alice",
    session_id: str = "sess_int_001",
    turn_ids: list[str],
) -> None:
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
            "topicId": "daily_routine",
            "topicTitle": "Daily Routine",
            "status": "COMPLETED",
            "turnCount": len(turn_ids),
            "startedAt": 1_700_000_000_000,
            "updatedAt": 1_700_000_010_000,
            "endedAt": 1_700_000_010_000,
        }
    )
    for idx, tid in enumerate(turn_ids, start=1):
        session_ref.collection(COLLECTION_TURNS).document(tid).set(
            {
                "turnId": tid,
                "turnNumber": idx,
                "userTranscript": f"Committed spoken turn {idx} about my daily routine.",
                "audioDurationSec": 8.0,
                "userCreatedAt": 1_700_000_000_000 + idx * 1000,
                "aiStatus": "COMPLETED",
            }
        )


def _seed_turn_evidence(
    db: FakeTransactionalFirestore,
    *,
    uid: str = "uid_alice",
    session_id: str,
    turn_id: str,
    payload: dict[str, Any],
) -> None:
    (
        db.collection(COLLECTION_USERS)
        .document(uid)
        .collection(COLLECTION_SESSIONS)
        .document(session_id)
        .collection(COLLECTION_TURN_EVIDENCE)
        .document(turn_id)
        .set(payload)
    )


def _build_wired_job_manager(
    db: FakeTransactionalFirestore,
    settings: Settings,
    clock_ms_fn: Any = None,
) -> AssessmentJobManager:
    assessment_service = (
        FirestoreAssessmentService.from_settings(db=db, settings=settings, clock_ms_fn=clock_ms_fn)
        if clock_ms_fn is not None
        else get_assessment_service(db=db, settings=settings)
    )
    evidence_service = get_evidence_service(db=db)
    fluency_evaluator = get_fluency_evaluator(evidence_service=evidence_service)
    runner = get_assessment_runner(fluency_evaluator=fluency_evaluator)
    return get_assessment_job_manager(
        assessment_service=assessment_service,
        runner=runner,
    )


@pytest.fixture()
def integration_env() -> Iterator[tuple[TestClient, FakeTransactionalFirestore, Settings]]:
    db = FakeTransactionalFirestore()
    settings = Settings(app_env="test")

    token_map = {
        "valid-alice": VerifiedUser(uid="uid_alice", email="alice@example.com"),
        "valid-bob": VerifiedUser(uid="uid_bob", email="bob@example.com"),
    }

    async def _verify_header(
        authorization: Optional[str] = Header(default=None),
    ) -> VerifiedUser:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid Authorization header.",
            )
        token = authorization.split(" ", 1)[1].strip()
        user = token_map.get(token)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired token.",
            )
        return user

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_firestore_client] = lambda: db
    app.dependency_overrides[verify_firebase_token] = _verify_header
    # Keep Stage 3.3 manual execute_job() tests deterministic by deferring dispatch
    app.dependency_overrides[get_assessment_dispatcher] = lambda: DeferredJobDispatcher()

    with TestClient(app) as client:
        yield client, db, settings


def test_di_wiring_constructs_expected_runner_evaluator_and_deferred_dispatcher(
    integration_env,
) -> None:
    _client, db, settings = integration_env
    manager = _build_wired_job_manager(db, settings)

    assert isinstance(manager, AssessmentJobManager)
    assert isinstance(manager._runner, AssessmentPipelineRunner)
    assert isinstance(manager._runner._fluency_evaluator, FluencyEvaluator)
    assert isinstance(
        manager._runner._fluency_evaluator._evidence_service,
        FirestoreEvidenceService,
    )
    assert isinstance(manager._dispatcher, SingleWorkerAssessmentDispatcher)
    assert manager._dispatcher.dispatch("uid_alice", "sess_any") is False


def test_trigger_defers_execution_and_execute_job_persists_scored_fluency_report(
    integration_env,
) -> None:
    client, db, settings = integration_env
    session_id = "sess_scored_001"
    turn_ids = ["turn_1", "turn_2", "turn_3"]
    _seed_completed_session_with_turns(db, session_id=session_id, turn_ids=turn_ids)
    for tid in turn_ids:
        _seed_turn_evidence(
            db,
            session_id=session_id,
            turn_id=tid,
            payload=_build_turn_evidence_dict(session_id=session_id, turn_id=tid),
        )

    # 1. Trigger creates PENDING job without running evaluator directly
    r_trigger = client.post(
        f"/api/v1/assessment/session/{session_id}",
        headers={"Authorization": "Bearer valid-alice"},
    )
    assert r_trigger.status_code == 202
    trigger_body = r_trigger.json()
    assert trigger_body["status"] == "PENDING"
    assert trigger_body["idempotent_replay"] is False

    # 2. Repeated trigger before execution preserves idempotency (202 + replay)
    r_trigger_dup = client.post(
        f"/api/v1/assessment/session/{session_id}",
        headers={"Authorization": "Bearer valid-alice"},
    )
    assert r_trigger_dup.status_code == 202
    assert r_trigger_dup.json()["idempotent_replay"] is True
    assert r_trigger_dup.json()["status"] == "PENDING"

    # 3. Report endpoint returns 409 while still PENDING
    r_not_ready = client.get(
        f"/api/v1/assessment/session/{session_id}",
        headers={"Authorization": "Bearer valid-alice"},
    )
    assert r_not_ready.status_code == 409

    # 4. Explicit worker execution via wired AssessmentJobManager.execute_job()
    manager = _build_wired_job_manager(db, settings)
    completed_doc = manager.execute_job(
        verified_uid="uid_alice",
        session_id=session_id,
        worker_id="worker_scored_1",
    )
    assert completed_doc is not None
    assert completed_doc["status"] == "COMPLETED"

    # 5. Report endpoint returns persisted SCORED fluency dimension
    r_report = client.get(
        f"/api/v1/assessment/session/{session_id}",
        headers={"Authorization": "Bearer valid-alice"},
    )
    assert r_report.status_code == 200
    report = r_report.json()
    assert report["status"] == "COMPLETED"
    assert report["overall_score"] is not None and report["overall_score"] >= 85.0
    assert report["overall_confidence"] is not None and report["overall_confidence"] >= 0.85
    assert report["learning_tier_recommendation"] == "ADVANCED"
    assert isinstance(report["strengths"], list)
    assert isinstance(report["areas_to_improve"], list)
    assert report["model_versions"]["fluency"] == FLUENCY_EVALUATOR_VERSION

    fluency = report["dimension_results"]["fluency"]
    assert fluency["status"] == "SCORED"
    assert fluency["score"] is not None and fluency["score"] >= 85.0
    assert fluency["confidence"] is not None and fluency["confidence"] >= 0.85
    assert fluency["evaluator_version"] == FLUENCY_EVALUATOR_VERSION
    assert "3/3 committed turn" in fluency["evidence_summary"]

    # 6. Repeated trigger after completion returns 200 idempotent replay
    r_trigger_after = client.post(
        f"/api/v1/assessment/session/{session_id}",
        headers={"Authorization": "Bearer valid-alice"},
    )
    assert r_trigger_after.status_code == 200
    assert r_trigger_after.json()["status"] == "COMPLETED"
    assert r_trigger_after.json()["idempotent_replay"] is True


def test_execute_job_persists_low_confidence_for_single_usable_turn(
    integration_env,
) -> None:
    client, db, settings = integration_env
    session_id = "sess_low_conf_001"
    _seed_completed_session_with_turns(db, session_id=session_id, turn_ids=["turn_1"])
    _seed_turn_evidence(
        db,
        session_id=session_id,
        turn_id="turn_1",
        payload=_build_turn_evidence_dict(session_id=session_id, turn_id="turn_1"),
    )

    assert (
        client.post(
            f"/api/v1/assessment/session/{session_id}",
            headers={"Authorization": "Bearer valid-alice"},
        ).status_code
        == 202
    )

    manager = _build_wired_job_manager(db, settings)
    completed_doc = manager.execute_job(
        verified_uid="uid_alice", session_id=session_id, worker_id="w_low"
    )
    assert completed_doc is not None

    r_report = client.get(
        f"/api/v1/assessment/session/{session_id}",
        headers={"Authorization": "Bearer valid-alice"},
    )
    assert r_report.status_code == 200
    fluency = r_report.json()["dimension_results"]["fluency"]
    assert fluency["status"] == "LOW_CONFIDENCE"
    assert fluency["score"] is not None
    assert fluency["confidence"] is not None and fluency["confidence"] <= 0.55


def test_execute_job_persists_unavailable_without_fabricating_score(
    integration_env,
) -> None:
    client, db, settings = integration_env
    session_id = "sess_unavail_001"
    _seed_completed_session_with_turns(
        db, session_id=session_id, turn_ids=["turn_1", "turn_2"]
    )
    # No turn_evidence seeded -> all committed turns have MISSING evidence
    assert (
        client.post(
            f"/api/v1/assessment/session/{session_id}",
            headers={"Authorization": "Bearer valid-alice"},
        ).status_code
        == 202
    )

    manager = _build_wired_job_manager(db, settings)
    completed_doc = manager.execute_job(
        verified_uid="uid_alice", session_id=session_id, worker_id="w_unavail"
    )
    assert completed_doc is not None
    assert completed_doc["status"] == "COMPLETED"

    r_report = client.get(
        f"/api/v1/assessment/session/{session_id}",
        headers={"Authorization": "Bearer valid-alice"},
    )
    assert r_report.status_code == 200
    fluency = r_report.json()["dimension_results"]["fluency"]
    assert fluency["status"] == "UNAVAILABLE"
    assert fluency["score"] is None
    assert fluency["confidence"] is None
    assert "unavailable" in fluency["evidence_summary"].lower()


def test_execute_job_handles_missing_malformed_and_orphan_evidence_cleanly(
    integration_env,
) -> None:
    client, db, settings = integration_env
    session_id = "sess_mixed_ev_001"
    _seed_completed_session_with_turns(
        db,
        session_id=session_id,
        turn_ids=["turn_valid", "turn_missing", "turn_malformed"],
    )
    _seed_turn_evidence(
        db,
        session_id=session_id,
        turn_id="turn_valid",
        payload=_build_turn_evidence_dict(session_id=session_id, turn_id="turn_valid"),
    )
    _seed_turn_evidence(
        db,
        session_id=session_id,
        turn_id="turn_malformed",
        payload={"corrupt": True, "turn_id": "turn_malformed"},
    )
    # Orphan evidence with terrible metrics (must be ignored)
    _seed_turn_evidence(
        db,
        session_id=session_id,
        turn_id="turn_orphan_unused",
        payload=_build_turn_evidence_dict(
            session_id=session_id,
            turn_id="turn_orphan_unused",
            wpm=35.0,
            pauses_per_minute=45.0,
            mean_length_of_run=1.0,
            long_pause_count=6,
        ),
    )

    assert (
        client.post(
            f"/api/v1/assessment/session/{session_id}",
            headers={"Authorization": "Bearer valid-alice"},
        ).status_code
        == 202
    )

    manager = _build_wired_job_manager(db, settings)
    completed_doc = manager.execute_job(
        verified_uid="uid_alice", session_id=session_id, worker_id="w_mixed"
    )
    assert completed_doc is not None

    r_report = client.get(
        f"/api/v1/assessment/session/{session_id}",
        headers={"Authorization": "Bearer valid-alice"},
    )
    assert r_report.status_code == 200
    fluency = r_report.json()["dimension_results"]["fluency"]
    assert fluency["status"] == "LOW_CONFIDENCE"
    assert fluency["score"] is not None and fluency["score"] >= 85.0
    assert "1/3 committed turn" in fluency["evidence_summary"]
    assert "2 excluded, 1 orphan ignored" in fluency["evidence_summary"]


def test_ownership_failure_prevents_misleading_completed_report(
    integration_env,
) -> None:
    client, db, settings = integration_env
    session_id = "sess_owner_fail_001"
    _seed_completed_session_with_turns(db, session_id=session_id, turn_ids=["turn_1"])

    # Cross-user HTTP trigger rejected with 403
    r_bob = client.post(
        f"/api/v1/assessment/session/{session_id}",
        headers={"Authorization": "Bearer valid-bob"},
    )
    assert r_bob.status_code == 403

    # Alice queues valid job, then session_owners doc is corrupted/deleted before worker runs
    assert (
        client.post(
            f"/api/v1/assessment/session/{session_id}",
            headers={"Authorization": "Bearer valid-alice"},
        ).status_code
        == 202
    )
    db.collection(COLLECTION_SESSION_OWNERS).document(session_id).delete()

    manager = _build_wired_job_manager(db, settings)
    failed_doc = manager.execute_job(
        verified_uid="uid_alice", session_id=session_id, worker_id="w_owner"
    )
    assert failed_doc is not None
    assert failed_doc["status"] == "FAILED"
    assert failed_doc["lastErrorCode"] == "RUNNER_SESSIONOWNERSHIPERROR"

    # Report endpoint must NOT return a COMPLETED report
    r_report = client.get(
        f"/api/v1/assessment/session/{session_id}",
        headers={"Authorization": "Bearer valid-alice"},
    )
    assert r_report.status_code == 409


def test_lease_conflict_fences_out_stale_worker_during_fluency_execution(
    integration_env,
) -> None:
    _client, db, settings = integration_env
    session_id = "sess_lease_fence_001"
    _seed_completed_session_with_turns(
        db, session_id=session_id, turn_ids=["turn_1", "turn_2", "turn_3"]
    )
    for tid in ("turn_1", "turn_2", "turn_3"):
        _seed_turn_evidence(
            db,
            session_id=session_id,
            turn_id=tid,
            payload=_build_turn_evidence_dict(session_id=session_id, turn_id=tid),
        )

    now_box = [1_700_000_000_000]
    assessment_service = FirestoreAssessmentService.from_settings(
        db=db, settings=settings, clock_ms_fn=lambda: now_box[0]
    )
    assessment_service.request_or_reuse_assessment(
        verified_uid="uid_alice", session_id=session_id
    )

    real_evaluator = get_fluency_evaluator(evidence_service=get_evidence_service(db=db))
    worker2_manager = _build_wired_job_manager(
        db, settings, clock_ms_fn=lambda: now_box[0]
    )

    class _SlowTakeoverFluencyEvaluator:
        def evaluate_session(self, *, verified_uid: str, session_id: str):
            # Advance clock past worker 1's lease expiry and let worker 2 claim & complete
            now_box[0] += (settings.assessment_lease_seconds + 10) * 1000
            w2_doc = worker2_manager.execute_job(
                verified_uid=verified_uid,
                session_id=session_id,
                worker_id="worker_2",
            )
            assert w2_doc is not None and w2_doc["status"] == "COMPLETED"
            return real_evaluator.evaluate_session(
                verified_uid=verified_uid, session_id=session_id
            )

    worker1_runner = AssessmentPipelineRunner(
        fluency_evaluator=_SlowTakeoverFluencyEvaluator()  # type: ignore[arg-type]
    )
    worker1_manager = AssessmentJobManager(
        assessment_service=assessment_service,
        runner=worker1_runner,
    )

    # Worker 1 must be fenced out cleanly (returns None) when renewing AGGREGATING lease
    w1_result = worker1_manager.execute_job(
        verified_uid="uid_alice", session_id=session_id, worker_id="worker_1"
    )
    assert w1_result is None

    # Canonical report remains worker 2's completed report (attemptCount == 2)
    stored_report = assessment_service.get_assessment_job(
        verified_uid="uid_alice", session_id=session_id
    )
    assert stored_report["status"] == "COMPLETED"
    assert stored_report["attemptCount"] == 2
    assert stored_report["dimensionResults"]["fluency"]["status"] == "SCORED"


def test_execute_job_preserves_unrelated_dimensions_and_model_versions(
    integration_env,
) -> None:
    client, db, settings = integration_env
    session_id = "sess_preserve_dims_001"
    _seed_completed_session_with_turns(
        db, session_id=session_id, turn_ids=["turn_1", "turn_2", "turn_3"]
    )
    for tid in ("turn_1", "turn_2", "turn_3"):
        _seed_turn_evidence(
            db,
            session_id=session_id,
            turn_id=tid,
            payload=_build_turn_evidence_dict(session_id=session_id, turn_id=tid),
        )

    assert (
        client.post(
            f"/api/v1/assessment/session/{session_id}",
            headers={"Authorization": "Bearer valid-alice"},
        ).status_code
        == 202
    )

    # Pre-populate an unrelated completed dimension on the canonical report before claim
    existing_grammar = {
        "score": 84.0,
        "confidence": 0.86,
        "status": "SCORED",
        "evidenceSummary": "Strong sentence structure.",
        "strengths": ["Clear verb agreement."],
        "areasToImprove": [],
        "evaluatorVersion": "grammar-v1.0",
    }
    (
        db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_REPORTS)
        .document(session_id)
        .update(
            {
                "dimensionResults": {"grammar": existing_grammar},
                "modelVersions": {"grammar": "grammar-v1.0"},
            }
        )
    )

    manager = _build_wired_job_manager(db, settings)
    completed_doc = manager.execute_job(
        verified_uid="uid_alice", session_id=session_id, worker_id="w_preserve"
    )
    assert completed_doc is not None

    r_report = client.get(
        f"/api/v1/assessment/session/{session_id}",
        headers={"Authorization": "Bearer valid-alice"},
    )
    assert r_report.status_code == 200
    report = r_report.json()
    assert report["dimension_results"]["grammar"]["score"] == 84.0
    assert report["dimension_results"]["grammar"]["evaluator_version"] == "grammar-v1.0"
    assert report["dimension_results"]["fluency"]["status"] == "SCORED"
    assert report["model_versions"] == {
        "grammar": "grammar-v1.0",
        "fluency": FLUENCY_EVALUATOR_VERSION,
    }
