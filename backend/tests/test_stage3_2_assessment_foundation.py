import json
import sys
from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings  # noqa: E402
from app.schemas.assessment import (  # noqa: E402
    AssessmentProgressStage,
    AssessmentReportResponse,
    AssessmentStatus,
    AssessmentStatusResponse,
    AssessmentTriggerResponse,
    DimensionResultSchema,
)


# ---------------------------------------------------------------------------
# 1. Valid & Invalid Assessment Status and Progress-Stage Values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("valid_status", get_args(AssessmentStatus))
@pytest.mark.parametrize("valid_stage", get_args(AssessmentProgressStage))
def test_valid_assessment_status_and_progress_stage_values(
    valid_status: str, valid_stage: str
):
    trigger = AssessmentTriggerResponse(
        assessment_id="asmt_0001_valid",
        session_id="sess_0001_valid",
        status=valid_status,  # type: ignore[arg-type]
        progress_stage=valid_stage,  # type: ignore[arg-type]
        requested_at=1700000000000,
        updated_at=1700000000500,
    )
    assert trigger.status == valid_status
    assert trigger.progress_stage == valid_stage

    status_resp = AssessmentStatusResponse(
        assessment_id="asmt_0001_valid",
        session_id="sess_0001_valid",
        status=valid_status,  # type: ignore[arg-type]
        progress_stage=valid_stage,  # type: ignore[arg-type]
        requested_at=1700000000000,
        updated_at=1700000000500,
    )
    assert status_resp.status == valid_status
    assert status_resp.progress_stage == valid_stage


@pytest.mark.parametrize(
    "bad_status", ["QUEUED", "RUNNING", "DONE", "pending", "", "CANCELLED"]
)
def test_invalid_assessment_status_is_rejected(bad_status: str):
    with pytest.raises(ValidationError):
        AssessmentTriggerResponse(
            assessment_id="asmt_0001",
            session_id="sess_0001",
            status=bad_status,  # type: ignore[arg-type]
            progress_stage="QUEUED",
            requested_at=1700000000000,
            updated_at=1700000000000,
        )

    with pytest.raises(ValidationError):
        AssessmentReportResponse(
            assessment_id="asmt_0001",
            session_id="sess_0001",
            status=bad_status,  # type: ignore[arg-type]
            schema_version="1.0",
            rubric_version="rubric-v1.0",
            pipeline_version="assessment-v0.1",
            requested_at=1700000000000,
            updated_at=1700000000000,
        )


@pytest.mark.parametrize(
    "bad_stage", ["PENDING", "STARTING", "queued", "", "COMPLETE"]
)
def test_invalid_progress_stage_is_rejected(bad_stage: str):
    with pytest.raises(ValidationError):
        AssessmentStatusResponse(
            assessment_id="asmt_0001",
            session_id="sess_0001",
            status="PENDING",
            progress_stage=bad_stage,  # type: ignore[arg-type]
            requested_at=1700000000000,
            updated_at=1700000000000,
        )


# ---------------------------------------------------------------------------
# 2. Safe Document ID Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "valid_id",
    ["abcd", "asmt_1234-ABCD", "a" * 128, "  sess_trimmed_01  "],
)
def test_valid_document_ids_are_accepted_and_trimmed(valid_id: str):
    resp = AssessmentTriggerResponse(
        assessment_id=valid_id,
        session_id=valid_id,
        status="PENDING",
        progress_stage="QUEUED",
        requested_at=1000,
        updated_at=1000,
    )
    assert resp.assessment_id == valid_id.strip()
    assert resp.session_id == valid_id.strip()


@pytest.mark.parametrize(
    "unsafe_id",
    [
        "",
        "abc",  # shorter than 4 chars
        "a" * 129,  # longer than 128 chars
        "../other_user/sess",
        "sess/subdoc",
        "sess with space",
        "sess$bad",
    ],
)
def test_unsafe_document_ids_are_rejected(unsafe_id: str):
    with pytest.raises(ValidationError):
        AssessmentTriggerResponse(
            assessment_id=unsafe_id,
            session_id="sess_valid_01",
            status="PENDING",
            progress_stage="QUEUED",
            requested_at=1000,
            updated_at=1000,
        )

    with pytest.raises(ValidationError):
        AssessmentStatusResponse(
            assessment_id="asmt_valid_01",
            session_id=unsafe_id,
            status="PENDING",
            progress_stage="QUEUED",
            requested_at=1000,
            updated_at=1000,
        )

    with pytest.raises(ValidationError):
        AssessmentReportResponse(
            assessment_id="asmt_valid_01",
            session_id=unsafe_id,
            status="COMPLETED",
            schema_version="1.0",
            rubric_version="rubric-v1.0",
            pipeline_version="assessment-v0.1",
            requested_at=1000,
            updated_at=1000,
        )


# ---------------------------------------------------------------------------
# 3. Non-Negative Timestamp & Counter Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ts_field", ["requested_at", "updated_at"])
def test_trigger_response_rejects_negative_timestamps(ts_field: str):
    kwargs = {
        "assessment_id": "asmt_0001",
        "session_id": "sess_0001",
        "status": "PENDING",
        "progress_stage": "QUEUED",
        "requested_at": 1000,
        "updated_at": 1000,
    }
    kwargs[ts_field] = -1
    with pytest.raises(ValidationError):
        AssessmentTriggerResponse(**kwargs)


@pytest.mark.parametrize(
    "ts_field",
    ["requested_at", "started_at", "completed_at", "updated_at", "last_error_at"],
)
def test_status_response_rejects_negative_timestamps(ts_field: str):
    kwargs = {
        "assessment_id": "asmt_0001",
        "session_id": "sess_0001",
        "status": "PENDING",
        "progress_stage": "QUEUED",
        "requested_at": 1000,
        "updated_at": 1000,
    }
    kwargs[ts_field] = -5
    with pytest.raises(ValidationError):
        AssessmentStatusResponse(**kwargs)


@pytest.mark.parametrize(
    "ts_field", ["requested_at", "started_at", "completed_at", "updated_at"]
)
def test_report_response_rejects_negative_timestamps(ts_field: str):
    kwargs = {
        "assessment_id": "asmt_0001",
        "session_id": "sess_0001",
        "status": "COMPLETED",
        "schema_version": "1.0",
        "rubric_version": "rubric-v1.0",
        "pipeline_version": "assessment-v0.1",
        "requested_at": 1000,
        "updated_at": 1000,
    }
    kwargs[ts_field] = -10
    with pytest.raises(ValidationError):
        AssessmentReportResponse(**kwargs)


# ---------------------------------------------------------------------------
# 4. Optional Scores, Confidence & Empty Report Containers (No Fabrication)
# ---------------------------------------------------------------------------


def test_dimension_result_defaults_to_null_score_and_confidence():
    dim = DimensionResultSchema()
    assert dim.score is None
    assert dim.confidence is None
    assert dim.status == "UNAVAILABLE"
    assert dim.evidence_summary == ""
    assert dim.strengths == []
    assert dim.areas_to_improve == []
    assert dim.evaluator_version == ""


def test_dimension_result_enforces_score_and_confidence_bounds():
    valid_dim = DimensionResultSchema(
        score=78.5,
        confidence=0.85,
        status="SCORED",
        evidence_summary="Steady articulation rate.",
        evaluator_version="fluency-v1",
    )
    assert valid_dim.score == 78.5
    assert valid_dim.confidence == 0.85

    with pytest.raises(ValidationError):
        DimensionResultSchema(score=-0.1)
    with pytest.raises(ValidationError):
        DimensionResultSchema(score=100.1)
    with pytest.raises(ValidationError):
        DimensionResultSchema(confidence=-0.01)
    with pytest.raises(ValidationError):
        DimensionResultSchema(confidence=1.01)


def test_report_response_defaults_to_empty_containers_and_serializes_cleanly():
    report = AssessmentReportResponse(
        assessment_id="asmt_0001",
        session_id="sess_0001",
        status="PENDING",
        schema_version="1.0",
        rubric_version="rubric-v1.0",
        pipeline_version="assessment-v0.1",
        requested_at=1700000000000,
        updated_at=1700000000000,
    )
    assert report.overall_score is None
    assert report.overall_confidence is None
    assert report.learning_tier_recommendation is None
    assert report.evaluated_turn_count == 0
    assert report.dimension_results == {}
    assert report.strengths == []
    assert report.areas_to_improve == []
    assert report.model_versions == {}

    serialized = json.loads(report.model_dump_json())
    assert serialized["overall_score"] is None
    assert serialized["overall_confidence"] is None
    assert serialized["learning_tier_recommendation"] is None
    assert serialized["dimension_results"] == {}
    assert serialized["strengths"] == []
    assert serialized["areas_to_improve"] == []
    assert serialized["model_versions"] == {}


# ---------------------------------------------------------------------------
# 5. Assessment Configuration Defaults & Bounds
# ---------------------------------------------------------------------------


def test_assessment_configuration_defaults():
    settings = Settings(_env_file=None)
    assert settings.assessment_lease_seconds == 60
    assert settings.assessment_pending_stale_seconds == 30
    assert settings.assessment_max_attempts == 3
    assert settings.assessment_schema_version == "1.0"
    assert settings.assessment_rubric_version == "rubric-v1.0"
    assert settings.assessment_pipeline_version == "assessment-v0.1"


@pytest.mark.parametrize(
    "override",
    [
        {"assessment_lease_seconds": 9},
        {"assessment_lease_seconds": 601},
        {"assessment_pending_stale_seconds": 4},
        {"assessment_pending_stale_seconds": 301},
        {"assessment_max_attempts": 0},
        {"assessment_max_attempts": 11},
        {"assessment_schema_version": ""},
        {"assessment_rubric_version": ""},
        {"assessment_pipeline_version": ""},
    ],
)
def test_assessment_configuration_rejects_out_of_bounds_values(override: dict):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **override)


# ===========================================================================
# Checkpoint 3.2.2 — FirestoreAssessmentService & Idempotent Job Creation
# ===========================================================================

from concurrent.futures import ThreadPoolExecutor  # noqa: E402
import threading  # noqa: E402

from app.services.firestore_assessment_service import (  # noqa: E402
    AssessmentMaxAttemptsExceededError,
    AssessmentNotFoundError,
    FirestoreAssessmentService,
    SessionHasNoSpokenTurnsError,
    SessionNotCompletedError,
    report_dict_to_report_schema,
    report_dict_to_status_schema,
)
from app.services.firestore_session_service import (  # noqa: E402
    COLLECTION_REPORTS,
    COLLECTION_SESSIONS,
    COLLECTION_USERS,
    FirestoreSessionService,
    SessionNotFoundError,
    SessionOwnershipError,
)
from app.services.topic_catalog import resolve_topic  # noqa: E402
from tests.conftest import FakeTransactionalFirestore  # noqa: E402


class _MutableClock:
    def __init__(self, initial_ms: int = 1_700_000_000_000) -> None:
        self.now_ms = initial_ms

    def __call__(self) -> int:
        return self.now_ms

    def advance_ms(self, delta_ms: int) -> None:
        self.now_ms += delta_ms


def _create_session_for_alice(
    fake_db: FakeTransactionalFirestore,
    *,
    num_spoken_turns: int = 2,
    complete_session: bool = True,
) -> str:
    session_service = FirestoreSessionService(db=fake_db, pending_turn_stale_seconds=30)
    topic = resolve_topic("tech_in_daily_life", "DEVELOPING", "seed_322")
    summary, _ = session_service.create_session_with_opening(
        verified_uid="uid_alice",
        topic=topic,
        learning_tier="DEVELOPING",
        opening_text="Welcome! How do you use technology every day?",
    )
    session_id = summary.session_id

    for idx in range(1, num_spoken_turns + 1):
        turn_id = f"turn_322_{idx:03d}"
        session_service.reserve_or_replay_user_turn(
            verified_uid="uid_alice",
            session_id=session_id,
            client_turn_id=turn_id,
            user_transcript=f"Spoken user turn number {idx} about daily technology.",
            duration_sec=3.5,
        )
        session_service.mark_turn_completed(
            verified_uid="uid_alice",
            session_id=session_id,
            client_turn_id=turn_id,
            ai_reply=f"Great point on turn {idx}! Can you tell me more?",
        )

    if complete_session:
        session_service.end_session(verified_uid="uid_alice", session_id=session_id)

    return session_id


def test_new_assessment_creation_and_schema_mapping(fake_db: FakeTransactionalFirestore):
    clock = _MutableClock(1_700_000_100_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=2, complete_session=True)
    session_before = (
        fake_db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_SESSIONS)
        .document(session_id)
        .get()
        .to_dict()
    )

    service = FirestoreAssessmentService.from_settings(
        db=fake_db, settings=Settings(_env_file=None), clock_ms_fn=clock
    )
    assert service.count_committed_spoken_turns("uid_alice", session_id) == 2

    outcome = service.request_or_reuse_assessment("uid_alice", session_id)
    assert outcome.idempotent_replay is False
    assert outcome.should_dispatch is True
    assert outcome.is_completed is False

    job = outcome.job_data
    assert job["assessmentId"].startswith("asmt_")
    assert job["sessionId"] == session_id
    assert job["uid"] == "uid_alice"
    assert job["status"] == "PENDING"
    assert job["progressStage"] == "QUEUED"
    assert job["attemptCount"] == 0
    assert job["leaseOwner"] is None
    assert job["leaseExpiresAt"] == 0
    assert job["requestedAt"] == 1_700_000_100_000
    assert job["startedAt"] == 0
    assert job["completedAt"] == 0
    assert job["updatedAt"] == 1_700_000_100_000
    assert job["lastErrorCode"] is None
    assert job["lastErrorAt"] == 0
    assert job["schemaVersion"] == "1.0"
    assert job["evaluatedTurnCount"] == 2
    assert job["overallScore"] is None
    assert job["overallConfidence"] is None
    assert job["dimensionResults"] == {}

    # Verify Decision 4: session document is NOT modified in Mission 3.2
    session_after = (
        fake_db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_SESSIONS)
        .document(session_id)
        .get()
        .to_dict()
    )
    assert session_after == session_before

    # Verify read-back and Pydantic schema mappers
    loaded = service.get_assessment_job("uid_alice", session_id)
    status_schema = report_dict_to_status_schema(loaded)
    report_schema = report_dict_to_report_schema(loaded)
    assert status_schema.assessment_id == job["assessmentId"]
    assert status_schema.status == "PENDING"
    assert status_schema.progress_stage == "QUEUED"
    assert report_schema.overall_score is None
    assert report_schema.overall_confidence is None
    assert report_schema.dimension_results == {}


def test_duplicate_request_reuses_active_pending_job_and_handles_staleness(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_000_200_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service = FirestoreAssessmentService(
        db=fake_db, pending_stale_seconds=30, clock_ms_fn=clock
    )

    first = service.request_or_reuse_assessment("uid_alice", session_id)
    assert first.idempotent_replay is False
    assert first.should_dispatch is True

    # Immediate duplicate while PENDING is fresh -> reused, no re-dispatch
    clock.advance_ms(5_000)
    second = service.request_or_reuse_assessment("uid_alice", session_id)
    assert second.idempotent_replay is True
    assert second.should_dispatch is False
    assert second.is_completed is False
    assert second.job_data["assessmentId"] == first.job_data["assessmentId"]

    # After PENDING becomes stale (>= 30s) -> still reuses same doc, flags should_dispatch
    clock.advance_ms(30_000)
    stale_replay = service.request_or_reuse_assessment("uid_alice", session_id)
    assert stale_replay.idempotent_replay is True
    assert stale_replay.should_dispatch is True
    assert stale_replay.job_data["assessmentId"] == first.job_data["assessmentId"]


def test_existing_completed_report_is_reused_without_recalculation(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_000_300_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=2, complete_session=True)
    service = FirestoreAssessmentService(db=fake_db, clock_ms_fn=clock)

    first = service.request_or_reuse_assessment("uid_alice", session_id)
    report_ref = (
        fake_db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_REPORTS)
        .document(session_id)
    )
    report_ref.update(
        {
            "status": "COMPLETED",
            "progressStage": "DONE",
            "attemptCount": 1,
            "completedAt": 1_700_000_305_000,
            "updatedAt": 1_700_000_305_000,
        }
    )

    clock.advance_ms(60_000)
    replayed = service.request_or_reuse_assessment("uid_alice", session_id)
    assert replayed.idempotent_replay is True
    assert replayed.should_dispatch is False
    assert replayed.is_completed is True
    assert replayed.job_data["assessmentId"] == first.job_data["assessmentId"]
    assert replayed.job_data["completedAt"] == 1_700_000_305_000


def test_existing_processing_job_with_valid_and_expired_lease(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_000_400_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service = FirestoreAssessmentService(db=fake_db, max_attempts=3, clock_ms_fn=clock)

    first = service.request_or_reuse_assessment("uid_alice", session_id)
    report_ref = (
        fake_db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_REPORTS)
        .document(session_id)
    )
    report_ref.update(
        {
            "status": "PROCESSING",
            "progressStage": "EVALUATING",
            "attemptCount": 1,
            "leaseOwner": "worker_a",
            "leaseExpiresAt": 1_700_000_460_000,
            "startedAt": 1_700_000_400_000,
        }
    )

    # Valid lease -> reused without dispatch
    clock.advance_ms(10_000)
    active = service.request_or_reuse_assessment("uid_alice", session_id)
    assert active.idempotent_replay is True
    assert active.should_dispatch is False
    assert active.job_data["assessmentId"] == first.job_data["assessmentId"]

    # Expired lease with attempts remaining -> reused and flagged for recovery dispatch
    clock.advance_ms(55_000)
    expired_recoverable = service.request_or_reuse_assessment("uid_alice", session_id)
    assert expired_recoverable.idempotent_replay is True
    assert expired_recoverable.should_dispatch is True

    # Expired lease with attempts exhausted -> commits FAILED state, then raises outside tx
    report_ref.update({"attemptCount": 3})
    with pytest.raises(AssessmentMaxAttemptsExceededError):
        service.request_or_reuse_assessment("uid_alice", session_id)

    persisted = report_ref.get().to_dict()
    assert persisted is not None
    assert persisted["status"] == "FAILED"
    assert persisted["progressStage"] == "FAILED"
    assert persisted["leaseOwner"] is None
    assert persisted["leaseExpiresAt"] == 0
    assert persisted["lastErrorCode"] == "LEASE_EXPIRED_MAX_ATTEMPTS"


def test_failed_job_retry_and_max_attempts_exhausted(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_000_500_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service = FirestoreAssessmentService(db=fake_db, max_attempts=3, clock_ms_fn=clock)

    first = service.request_or_reuse_assessment("uid_alice", session_id)
    report_ref = (
        fake_db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_REPORTS)
        .document(session_id)
    )
    report_ref.update(
        {
            "status": "FAILED",
            "progressStage": "FAILED",
            "attemptCount": 2,
            "lastErrorCode": "TRANSIENT_FAILURE",
            "lastErrorAt": 1_700_000_505_000,
        }
    )

    # Eligible FAILED retry (attemptCount 2 < 3)
    clock.advance_ms(10_000)
    retried = service.request_or_reuse_assessment("uid_alice", session_id)
    assert retried.idempotent_replay is False
    assert retried.should_dispatch is True
    assert retried.job_data["assessmentId"] == first.job_data["assessmentId"]
    assert retried.job_data["status"] == "PENDING"
    assert retried.job_data["progressStage"] == "QUEUED"
    assert retried.job_data["attemptCount"] == 2  # preserved until worker claims
    assert retried.job_data["lastErrorCode"] is None

    # Exhausted FAILED retry (attemptCount 3 >= 3)
    report_ref.update(
        {
            "status": "FAILED",
            "progressStage": "FAILED",
            "attemptCount": 3,
            "lastErrorCode": "UPSTREAM_ERROR",
        }
    )
    with pytest.raises(AssessmentMaxAttemptsExceededError):
        service.request_or_reuse_assessment("uid_alice", session_id)

    still_failed = report_ref.get().to_dict()
    assert still_failed is not None
    assert still_failed["status"] == "FAILED"


def test_active_session_and_zero_spoken_turns_are_rejected(
    fake_db: FakeTransactionalFirestore,
):
    service = FirestoreAssessmentService(db=fake_db)

    # Active session with spoken turns -> rejected with SessionNotCompletedError
    active_sid = _create_session_for_alice(
        fake_db, num_spoken_turns=1, complete_session=False
    )
    with pytest.raises(SessionNotCompletedError):
        service.request_or_reuse_assessment("uid_alice", active_sid)
    assert (
        fake_db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_REPORTS)
        .document(active_sid)
        .get()
        .exists
        is False
    )

    # Completed session with ONLY opening AI turn (0 spoken user turns) -> rejected
    zero_turns_sid = _create_session_for_alice(
        fake_db, num_spoken_turns=0, complete_session=True
    )
    assert service.count_committed_spoken_turns("uid_alice", zero_turns_sid) == 0
    with pytest.raises(SessionHasNoSpokenTurnsError):
        service.request_or_reuse_assessment("uid_alice", zero_turns_sid)
    assert (
        fake_db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_REPORTS)
        .document(zero_turns_sid)
        .get()
        .exists
        is False
    )


def test_missing_session_and_non_owner_access_are_rejected(
    fake_db: FakeTransactionalFirestore,
):
    service = FirestoreAssessmentService(db=fake_db)
    alice_sid = _create_session_for_alice(
        fake_db, num_spoken_turns=1, complete_session=True
    )

    # Missing session
    with pytest.raises(SessionNotFoundError):
        service.request_or_reuse_assessment("uid_alice", "nonexistent_session_99")
    with pytest.raises(SessionNotFoundError):
        service.get_assessment_job("uid_alice", "nonexistent_session_99")

    # Session exists, no assessment requested yet
    with pytest.raises(AssessmentNotFoundError):
        service.get_assessment_job("uid_alice", alice_sid)

    # Non-owner (Bob) cannot request or read Alice's assessment
    with pytest.raises(SessionOwnershipError):
        service.request_or_reuse_assessment("uid_bob", alice_sid)
    with pytest.raises(SessionOwnershipError):
        service.get_assessment_job("uid_bob", alice_sid)


def test_concurrent_trigger_requests_create_exactly_one_assessment_document(
    fake_db: FakeTransactionalFirestore,
):
    session_id = _create_session_for_alice(
        fake_db, num_spoken_turns=2, complete_session=True
    )
    service = FirestoreAssessmentService(db=fake_db)

    num_threads = 8
    barrier = threading.Barrier(num_threads)

    def _worker(_idx: int):
        barrier.wait(timeout=5.0)
        return service.request_or_reuse_assessment("uid_alice", session_id)

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        outcomes = list(pool.map(_worker, range(num_threads)))

    created_count = sum(1 for o in outcomes if not o.idempotent_replay)
    replayed_count = sum(1 for o in outcomes if o.idempotent_replay)
    assessment_ids = {o.job_data["assessmentId"] for o in outcomes}

    assert created_count == 1
    assert replayed_count == num_threads - 1
    assert len(assessment_ids) == 1

    reports = (
        fake_db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_REPORTS)
        .stream()
    )
    assert len(reports) == 1


def test_firestore_occ_conflict_retry_and_reads_before_writes(
    fake_db: FakeTransactionalFirestore,
):
    session_id = _create_session_for_alice(
        fake_db, num_spoken_turns=1, complete_session=True
    )
    service = FirestoreAssessmentService(db=fake_db)

    attempts_seen = {"count": 0}

    def _inject_two_conflicts(_attempt_num: int, _read_versions: dict[str, int]) -> bool:
        attempts_seen["count"] += 1
        return attempts_seen["count"] <= 2

    fake_db.conflict_hook = _inject_two_conflicts
    try:
        outcome = service.request_or_reuse_assessment("uid_alice", session_id)
    finally:
        fake_db.conflict_hook = None

    assert attempts_seen["count"] == 3
    assert fake_db.aborted_commits_count >= 2
    assert outcome.idempotent_replay is False
    assert outcome.job_data["status"] == "PENDING"


# ===========================================================================
# Checkpoint 3.2.3 — Transactional Claiming, Lease Management & Fencing
# ===========================================================================

from app.services.firestore_assessment_service import (  # noqa: E402
    AssessmentLeaseConflictError,
)


def test_claim_pending_job_assigns_lease_and_increments_attempt(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_001_000_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=2, complete_session=True)
    service = FirestoreAssessmentService(
        db=fake_db, lease_seconds=60, max_attempts=3, clock_ms_fn=clock
    )
    created = service.request_or_reuse_assessment("uid_alice", session_id)

    clock.advance_ms(2_000)
    claimed = service.claim_job_lease("uid_alice", session_id, worker_id="worker_alpha")
    assert claimed.assessment_id == created.job_data["assessmentId"]
    assert claimed.session_id == session_id
    assert claimed.uid == "uid_alice"
    assert claimed.attempt_count == 1
    assert claimed.lease_owner == "worker_alpha"
    assert claimed.lease_expires_at == 1_700_001_062_000
    assert claimed.job_data["status"] == "PROCESSING"
    assert claimed.job_data["progressStage"] == "LOADING_SESSION"
    assert claimed.job_data["startedAt"] == 1_700_001_002_000

    # Active PROCESSING lease cannot be claimed by another worker
    clock.advance_ms(10_000)
    with pytest.raises(AssessmentLeaseConflictError):
        service.claim_job_lease("uid_alice", session_id, worker_id="worker_beta")


def test_expired_processing_lease_takeover_and_stale_worker_fencing(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_002_000_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service = FirestoreAssessmentService(
        db=fake_db, lease_seconds=60, max_attempts=3, clock_ms_fn=clock
    )
    service.request_or_reuse_assessment("uid_alice", session_id)

    claim_a = service.claim_job_lease("uid_alice", session_id, worker_id="worker_a")
    assert claim_a.attempt_count == 1

    # Advance past worker_a's 60s lease
    clock.advance_ms(61_000)
    claim_b = service.claim_job_lease("uid_alice", session_id, worker_id="worker_b")
    assert claim_b.attempt_count == 2
    assert claim_b.lease_owner == "worker_b"
    assert claim_b.lease_expires_at == 1_700_002_121_000

    # Stale worker_a cannot renew, complete, or fail the job
    with pytest.raises(AssessmentLeaseConflictError):
        service.renew_job_lease(
            "uid_alice", session_id, worker_id="worker_a", expected_attempt=1
        )
    with pytest.raises(AssessmentLeaseConflictError):
        service.mark_job_completed(
            "uid_alice", session_id, worker_id="worker_a", expected_attempt=1
        )
    with pytest.raises(AssessmentLeaseConflictError):
        service.mark_job_failed(
            "uid_alice",
            session_id,
            worker_id="worker_a",
            expected_attempt=1,
            error_code="STALE_ERR",
        )

    # Even if worker_b passes stale attemptCount=1, fencing rejects it
    with pytest.raises(AssessmentLeaseConflictError):
        service.renew_job_lease(
            "uid_alice", session_id, worker_id="worker_b", expected_attempt=1
        )

    # Job remains cleanly owned by worker_b at attempt 2
    persisted = service.get_assessment_job("uid_alice", session_id)
    assert persisted["status"] == "PROCESSING"
    assert persisted["leaseOwner"] == "worker_b"
    assert persisted["attemptCount"] == 2


def test_lease_renewal_by_current_owner_and_rejection_after_expiry(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_003_000_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=2, complete_session=True)
    service = FirestoreAssessmentService(
        db=fake_db, lease_seconds=60, max_attempts=3, clock_ms_fn=clock
    )
    service.request_or_reuse_assessment("uid_alice", session_id)
    claimed = service.claim_job_lease("uid_alice", session_id, worker_id="worker_a")

    clock.advance_ms(30_000)
    renewed = service.renew_job_lease(
        "uid_alice",
        session_id,
        worker_id="worker_a",
        expected_attempt=claimed.attempt_count,
        progress_stage="EVALUATING",
    )
    assert renewed["leaseExpiresAt"] == 1_700_003_090_000
    assert renewed["progressStage"] == "EVALUATING"

    # Non-owner cannot renew
    with pytest.raises(AssessmentLeaseConflictError):
        service.renew_job_lease(
            "uid_alice",
            session_id,
            worker_id="worker_other",
            expected_attempt=claimed.attempt_count,
        )

    # Renewal rejected once lease expires even before another worker claims
    clock.advance_ms(65_000)
    with pytest.raises(AssessmentLeaseConflictError):
        service.renew_job_lease(
            "uid_alice",
            session_id,
            worker_id="worker_a",
            expected_attempt=claimed.attempt_count,
        )


def test_guarded_completion_and_failure_transitions(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_004_000_000)
    sid_complete = _create_session_for_alice(fake_db, num_spoken_turns=2, complete_session=True)
    sid_fail = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service = FirestoreAssessmentService(
        db=fake_db, lease_seconds=60, max_attempts=3, clock_ms_fn=clock
    )

    # Completion path
    service.request_or_reuse_assessment("uid_alice", sid_complete)
    c1 = service.claim_job_lease("uid_alice", sid_complete, worker_id="worker_1")
    clock.advance_ms(5_000)
    completed = service.mark_job_completed(
        "uid_alice",
        sid_complete,
        worker_id="worker_1",
        expected_attempt=c1.attempt_count,
        report_payload={
            "strengths": ["Clear structure."],
            "areasToImprove": ["Vary connectors."],
            "modelVersions": {"fluency": "algorithmic-v1"},
        },
    )
    assert completed["status"] == "COMPLETED"
    assert completed["progressStage"] == "DONE"
    assert completed["leaseOwner"] is None
    assert completed["leaseExpiresAt"] == 0
    assert completed["completedAt"] == 1_700_004_005_000
    assert completed["strengths"] == ["Clear structure."]
    assert completed["overallScore"] is None

    # Completed job cannot be claimed again
    with pytest.raises(AssessmentLeaseConflictError):
        service.claim_job_lease("uid_alice", sid_complete, worker_id="worker_2")

    # Failure path
    service.request_or_reuse_assessment("uid_alice", sid_fail)
    c2 = service.claim_job_lease("uid_alice", sid_fail, worker_id="worker_1")
    clock.advance_ms(3_000)
    failed = service.mark_job_failed(
        "uid_alice",
        sid_fail,
        worker_id="worker_1",
        expected_attempt=c2.attempt_count,
        error_code="EVALUATOR_TIMEOUT",
    )
    assert failed["status"] == "FAILED"
    assert failed["progressStage"] == "FAILED"
    assert failed["leaseOwner"] is None
    assert failed["leaseExpiresAt"] == 0
    assert failed["lastErrorCode"] == "EVALUATOR_TIMEOUT"
    assert failed["lastErrorAt"] == 1_700_004_008_000

    # Failed job cannot be claimed directly without an explicit retry request
    with pytest.raises(AssessmentLeaseConflictError):
        service.claim_job_lease("uid_alice", sid_fail, worker_id="worker_2")


def test_claim_enforces_max_attempts_and_commits_failed_before_raising(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_005_000_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service = FirestoreAssessmentService(
        db=fake_db, lease_seconds=60, max_attempts=3, clock_ms_fn=clock
    )
    service.request_or_reuse_assessment("uid_alice", session_id)

    # Exhaust 3 attempts via simulated crashes (lease expiry)
    for attempt_num in range(1, 4):
        claimed = service.claim_job_lease(
            "uid_alice", session_id, worker_id=f"worker_{attempt_num}"
        )
        assert claimed.attempt_count == attempt_num
        clock.advance_ms(65_000)

    # 4th claim attempt sees attemptCount == 3 -> commits FAILED, then raises outside tx
    with pytest.raises(AssessmentMaxAttemptsExceededError):
        service.claim_job_lease("uid_alice", session_id, worker_id="worker_4")

    persisted = service.get_assessment_job("uid_alice", session_id)
    assert persisted["status"] == "FAILED"
    assert persisted["progressStage"] == "FAILED"
    assert persisted["leaseOwner"] is None
    assert persisted["leaseExpiresAt"] == 0
    assert persisted["attemptCount"] == 3
    assert persisted["lastErrorCode"] == "LEASE_EXPIRED_MAX_ATTEMPTS"


def test_report_payload_cannot_overwrite_protected_job_control_metadata(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_006_000_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service = FirestoreAssessmentService(db=fake_db, lease_seconds=60, clock_ms_fn=clock)
    service.request_or_reuse_assessment("uid_alice", session_id)
    claimed = service.claim_job_lease("uid_alice", session_id, worker_id="worker_1")

    for forbidden_field, bad_value in [
        ("uid", "uid_bob"),
        ("sessionId", "other_session"),
        ("assessmentId", "asmt_forged"),
        ("status", "PENDING"),
        ("attemptCount", 99),
        ("leaseOwner", "worker_evil"),
        ("leaseExpiresAt", 9999999999999),
        ("requestedAt", 1),
        ("startedAt", 1),
        ("completedAt", 1),
    ]:
        with pytest.raises(ValueError, match="Disallowed report payload field"):
            service.mark_job_completed(
                "uid_alice",
                session_id,
                worker_id="worker_1",
                expected_attempt=claimed.attempt_count,
                report_payload={forbidden_field: bad_value},
            )

    # Document must remain unmodified in PROCESSING state
    persisted = service.get_assessment_job("uid_alice", session_id)
    assert persisted["status"] == "PROCESSING"
    assert persisted["uid"] == "uid_alice"
    assert persisted["attemptCount"] == 1
    assert persisted["leaseOwner"] == "worker_1"


def test_concurrent_worker_claims_allow_only_one_winner_and_occ_retry_succeeds(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_007_000_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=2, complete_session=True)
    service = FirestoreAssessmentService(db=fake_db, lease_seconds=60, clock_ms_fn=clock)
    service.request_or_reuse_assessment("uid_alice", session_id)

    num_workers = 6
    barrier = threading.Barrier(num_workers)

    def _claim_worker(idx: int) -> str:
        barrier.wait(timeout=5.0)
        try:
            claimed = service.claim_job_lease(
                "uid_alice", session_id, worker_id=f"worker_{idx}"
            )
            return f"WON:{claimed.lease_owner}:{claimed.attempt_count}"
        except AssessmentLeaseConflictError:
            return "CONFLICT"

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        results = list(pool.map(_claim_worker, range(num_workers)))

    winners = [r for r in results if r.startswith("WON:")]
    conflicts = [r for r in results if r == "CONFLICT"]
    assert len(winners) == 1
    assert len(conflicts) == num_workers - 1
    assert winners[0].endswith(":1")

    # Verify OCC retry safety during lease renewal (reads strictly before writes)
    winner_id = winners[0].split(":")[1]
    attempts_seen = {"count": 0}

    def _inject_two_conflicts(_attempt_num: int, _read_versions: dict[str, int]) -> bool:
        attempts_seen["count"] += 1
        return attempts_seen["count"] <= 2

    fake_db.conflict_hook = _inject_two_conflicts
    try:
        renewed = service.renew_job_lease(
            "uid_alice",
            session_id,
            worker_id=winner_id,
            expected_attempt=1,
            progress_stage="AGGREGATING",
        )
    finally:
        fake_db.conflict_hook = None

    assert attempts_seen["count"] == 3
    assert renewed["progressStage"] == "AGGREGATING"
    assert renewed["leaseOwner"] == winner_id


# ===========================================================================
# Checkpoint 3.2.4 — Queue Index, Stale Discovery, Recovery & Job Manager
# ===========================================================================

from app.services.assessment_job_manager import (  # noqa: E402
    AssessmentExecutionResult,
    AssessmentJobManager,
    DeferredJobDispatcher,
)
from app.services.firestore_session_service import (  # noqa: E402
    COLLECTION_ASSESSMENT_JOB_QUEUE,
)


class _RecordingDispatcher:
    def __init__(self) -> None:
        self.dispatched: list[tuple[str, str]] = []

    def dispatch(self, verified_uid: str, session_id: str) -> bool:
        self.dispatched.append((verified_uid, session_id))
        return True


def test_queue_index_lifecycle_atomic_with_report_transitions(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_010_000_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=2, complete_session=True)
    service = FirestoreAssessmentService(
        db=fake_db, lease_seconds=60, max_attempts=3, clock_ms_fn=clock
    )
    queue_ref = fake_db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE).document(session_id)

    # 1. Initial PENDING creation writes queue index atomically
    service.request_or_reuse_assessment("uid_alice", session_id)
    q_doc = queue_ref.get().to_dict()
    assert q_doc is not None
    assert q_doc == {
        "sessionId": session_id,
        "uid": "uid_alice",
        "status": "PENDING",
        "requestedAt": 1_700_010_000_000,
        "updatedAt": 1_700_010_000_000,
        "leaseExpiresAt": 0,
        "attemptCount": 0,
    }

    # 2. Claim updates queue index to PROCESSING with leaseExpiresAt and attemptCount=1
    clock.advance_ms(2_000)
    claimed = service.claim_job_lease("uid_alice", session_id, worker_id="worker_1")
    q_claimed = queue_ref.get().to_dict()
    assert q_claimed is not None
    assert q_claimed["status"] == "PROCESSING"
    assert q_claimed["attemptCount"] == 1
    assert q_claimed["leaseExpiresAt"] == claimed.lease_expires_at

    # 3. Lease renewal updates queue index leaseExpiresAt atomically
    clock.advance_ms(20_000)
    renewed = service.renew_job_lease(
        "uid_alice", session_id, worker_id="worker_1", expected_attempt=1, progress_stage="EVALUATING"
    )
    q_renewed = queue_ref.get().to_dict()
    assert q_renewed is not None
    assert q_renewed["leaseExpiresAt"] == renewed["leaseExpiresAt"]

    # 4. Failure deletes queue index atomically
    clock.advance_ms(5_000)
    service.mark_job_failed(
        "uid_alice", session_id, worker_id="worker_1", expected_attempt=1, error_code="TRANSIENT"
    )
    assert queue_ref.get().exists is False

    # 5. Retry from FAILED -> PENDING restores queue index atomically
    clock.advance_ms(5_000)
    service.request_or_reuse_assessment("uid_alice", session_id)
    q_retried = queue_ref.get().to_dict()
    assert q_retried is not None
    assert q_retried["status"] == "PENDING"
    assert q_retried["attemptCount"] == 1

    # 6. Claim + Completion deletes queue index atomically (with OCC conflict retry check)
    claimed2 = service.claim_job_lease("uid_alice", session_id, worker_id="worker_2")
    attempts_seen = {"count": 0}

    def _inject_one_conflict(_attempt_num: int, _read_versions: dict[str, int]) -> bool:
        attempts_seen["count"] += 1
        return attempts_seen["count"] == 1

    fake_db.conflict_hook = _inject_one_conflict
    try:
        service.mark_job_completed(
            "uid_alice", session_id, worker_id="worker_2", expected_attempt=claimed2.attempt_count
        )
    finally:
        fake_db.conflict_hook = None

    assert attempts_seen["count"] == 2
    assert queue_ref.get().exists is False


def test_stale_discovery_pagination_malformed_orphaned_and_mismatched_entries(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_020_000_000)
    service = FirestoreAssessmentService(
        db=fake_db,
        lease_seconds=60,
        pending_stale_seconds=30,
        max_attempts=3,
        clock_ms_fn=clock,
    )

    # Create 5 jobs: 3 will become stale PENDING, 1 expired PROCESSING, 1 active PROCESSING
    sids = [
        _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
        for _ in range(5)
    ]
    for sid in sids:
        service.request_or_reuse_assessment("uid_alice", sid)

    # Claim sids[3] (will expire) and sids[4] (will be renewed so it stays active)
    service.claim_job_lease("uid_alice", sids[3], worker_id="worker_expiring")
    service.claim_job_lease("uid_alice", sids[4], worker_id="worker_active")

    # Advance 65s: sids[0..2] are stale PENDING, sids[3] is expired PROCESSING
    clock.advance_ms(50_000)
    service.renew_job_lease(
        "uid_alice", sids[4], worker_id="worker_active", expected_attempt=1
    )
    clock.advance_ms(15_000)

    # Inject malformed, orphaned, and canonical-mismatched queue entries
    q_col = fake_db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE)
    q_col.document("zz_malformed_1").set({"sessionId": "zz_malformed_1"})  # missing uid
    q_col.document("zz_orphaned_2").set(
        {"sessionId": "zz_orphaned_2", "uid": "uid_alice", "status": "PENDING"}
    )  # no canonical session/report
    q_col.document("zz_mismatch_3").set(
        {"sessionId": "wrong_id", "uid": "uid_alice", "status": "PENDING"}
    )  # doc id != sessionId

    # Paginate with bounded batch_size=2 until exhausted
    all_candidates = []
    total_skipped = 0
    cursor = None
    pages = 0
    while True:
        page = service.discover_stale_jobs(batch_size=2, cursor=cursor)
        pages += 1
        assert page.scanned_count <= 2
        all_candidates.extend(page.candidates)
        total_skipped += page.skipped_invalid_count
        if not page.has_more:
            assert page.next_cursor is None
            break
        assert page.next_cursor is not None
        cursor = page.next_cursor

    assert pages >= 4  # 8 queue entries across batch_size=2
    assert total_skipped == 3
    discovered_by_sid = {c.session_id: c.reason for c in all_candidates}
    assert discovered_by_sid == {
        sids[0]: "STALE_PENDING",
        sids[1]: "STALE_PENDING",
        sids[2]: "STALE_PENDING",
        sids[3]: "EXPIRED_PROCESSING",
    }
    assert sids[4] not in discovered_by_sid

    # Discovery must NOT grant leases or increment attemptCount
    for sid in sids[:3]:
        doc = service.get_assessment_job("uid_alice", sid)
        assert doc["status"] == "PENDING"
        assert doc["attemptCount"] == 0
        assert doc["leaseOwner"] is None


def test_canonical_report_mismatch_does_not_trust_stale_queue_index(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_025_000_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service = FirestoreAssessmentService(
        db=fake_db, lease_seconds=60, pending_stale_seconds=30, clock_ms_fn=clock
    )
    service.request_or_reuse_assessment("uid_alice", session_id)
    claimed = service.claim_job_lease("uid_alice", session_id, worker_id="worker_1")
    service.mark_job_completed(
        "uid_alice", session_id, worker_id="worker_1", expected_attempt=claimed.attempt_count
    )

    # Re-inject a stale lingering queue entry claiming PENDING after canonical is COMPLETED
    fake_db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE).document(session_id).set(
        {
            "sessionId": session_id,
            "uid": "uid_alice",
            "status": "PENDING",
            "requestedAt": 1_700_025_000_000,
            "updatedAt": 1_700_025_000_000,
            "leaseExpiresAt": 0,
            "attemptCount": 0,
        }
    )
    clock.advance_ms(60_000)

    page = service.discover_stale_jobs(batch_size=10)
    assert page.candidates == []
    assert page.skipped_invalid_count == 1

    # Direct recovery cleans up the stale terminal queue entry idempotently
    rec = service.recover_stale_job("uid_alice", session_id)
    assert rec.action == "CLEANED_TERMINAL_INDEX"
    assert rec.should_dispatch is False
    assert (
        fake_db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE).document(session_id).get().exists
        is False
    )


def test_proactive_recovery_pending_expired_exhausted_and_idempotency(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_030_000_000)
    service = FirestoreAssessmentService(
        db=fake_db,
        lease_seconds=60,
        pending_stale_seconds=30,
        max_attempts=2,
        clock_ms_fn=clock,
    )
    dispatcher = _RecordingDispatcher()
    manager = AssessmentJobManager(assessment_service=service, dispatcher=dispatcher)

    sid_pending = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    sid_expired = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    sid_exhausted = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)

    service.request_or_reuse_assessment("uid_alice", sid_pending)
    service.request_or_reuse_assessment("uid_alice", sid_expired)
    service.request_or_reuse_assessment("uid_alice", sid_exhausted)

    # sid_expired: 1 attempt (< max_attempts=2)
    service.claim_job_lease("uid_alice", sid_expired, worker_id="w_exp_1")
    # sid_exhausted: 2 attempts (== max_attempts=2)
    service.claim_job_lease("uid_alice", sid_exhausted, worker_id="w_exh_1")
    clock.advance_ms(65_000)
    service.claim_job_lease("uid_alice", sid_exhausted, worker_id="w_exh_2")
    clock.advance_ms(65_000)

    # First recovery pass
    summary1 = manager.recover_stale_jobs(batch_size=10)
    assert summary1.discovered_count == 3
    assert summary1.eligible_pending_count == 1
    assert summary1.eligible_expired_processing_count == 1
    assert summary1.failed_max_attempts_count == 1
    assert summary1.dispatched_count == 2

    # Stale PENDING stayed PENDING with attemptCount == 0
    doc_pending = service.get_assessment_job("uid_alice", sid_pending)
    assert doc_pending["status"] == "PENDING"
    assert doc_pending["attemptCount"] == 0

    # Expired PROCESSING (< max_attempts) remains claimable by claim_job_lease()
    doc_expired = service.get_assessment_job("uid_alice", sid_expired)
    assert doc_expired["status"] == "PROCESSING"
    assert doc_expired["attemptCount"] == 1

    # Exhausted PROCESSING transitioned atomically to FAILED and removed from queue
    doc_exhausted = service.get_assessment_job("uid_alice", sid_exhausted)
    assert doc_exhausted["status"] == "FAILED"
    assert doc_exhausted["leaseOwner"] is None
    assert doc_exhausted["leaseExpiresAt"] == 0
    assert doc_exhausted["lastErrorCode"] == "LEASE_EXPIRED_MAX_ATTEMPTS"
    assert (
        fake_db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE)
        .document(sid_exhausted)
        .get()
        .exists
        is False
    )

    # Second recovery pass is idempotent: exhausted job gone, pending attemptCount still 0
    summary2 = manager.recover_stale_jobs(batch_size=10)
    assert summary2.discovered_count == 2
    assert summary2.failed_max_attempts_count == 0
    assert service.get_assessment_job("uid_alice", sid_pending)["attemptCount"] == 0

    # New worker can now claim sid_expired cleanly
    reclaimed = service.claim_job_lease("uid_alice", sid_expired, worker_id="w_recovery")
    assert reclaimed.attempt_count == 2
    assert reclaimed.lease_owner == "w_recovery"


def test_deferred_dispatcher_leaves_jobs_pending_without_fake_scores(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_040_000_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=2, complete_session=True)
    service = FirestoreAssessmentService(db=fake_db, clock_ms_fn=clock)
    manager = AssessmentJobManager(
        assessment_service=service,
        runner=None,
        dispatcher=DeferredJobDispatcher(),
    )

    outcome = service.request_or_reuse_assessment("uid_alice", session_id)
    assert manager.submit_job("uid_alice", session_id, outcome) is False
    assert manager.submit_job("uid_alice", session_id, outcome) is False
    assert manager.execute_job("uid_alice", session_id) is None

    persisted = service.get_assessment_job("uid_alice", session_id)
    assert persisted["status"] == "PENDING"
    assert persisted["attemptCount"] == 0
    assert persisted["overallScore"] is None
    assert persisted["overallConfidence"] is None


def test_job_manager_with_fake_runner_success_failure_and_stale_worker_fencing(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_050_000_000)
    service = FirestoreAssessmentService(
        db=fake_db, lease_seconds=60, max_attempts=3, clock_ms_fn=clock
    )

    # 1. Happy path with lease renewal
    sid_ok = _create_session_for_alice(fake_db, num_spoken_turns=2, complete_session=True)
    service.request_or_reuse_assessment("uid_alice", sid_ok)

    class _HappyRunner:
        def __init__(self) -> None:
            self.stages_renewed: list[str] = []

        def run(self, job, renew_lease):
            clock.advance_ms(10_000)
            renewed = renew_lease("EVALUATING")
            self.stages_renewed.append(renewed["progressStage"])
            return AssessmentExecutionResult(
                report_payload={
                    "strengths": ["Clear ideas."],
                    "modelVersions": {"test_runner": "v1"},
                }
            )

    happy_runner = _HappyRunner()
    mgr_ok = AssessmentJobManager(assessment_service=service, runner=happy_runner)
    completed = mgr_ok.execute_job("uid_alice", sid_ok, worker_id="worker_ok")
    assert completed is not None
    assert completed["status"] == "COMPLETED"
    assert completed["progressStage"] == "DONE"
    assert completed["strengths"] == ["Clear ideas."]
    assert happy_runner.stages_renewed == ["EVALUATING"]
    assert (
        fake_db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE).document(sid_ok).get().exists
        is False
    )

    # 2. Runner exception -> sanitized fenced FAILED
    sid_err = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service.request_or_reuse_assessment("uid_alice", sid_err)

    class _FailingRunner:
        def run(self, job, renew_lease):
            raise RuntimeError("sensitive internal trace details")

    mgr_err = AssessmentJobManager(assessment_service=service, runner=_FailingRunner())
    failed = mgr_err.execute_job("uid_alice", sid_err, worker_id="worker_err")
    assert failed is not None
    assert failed["status"] == "FAILED"
    assert failed["lastErrorCode"] == "RUNNER_RUNTIMEERROR"
    assert "sensitive" not in failed["lastErrorCode"]
    assert (
        fake_db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE).document(sid_err).get().exists
        is False
    )

    # 3. Stale worker loses lease mid-run -> newer worker wins and stale worker is fenced out
    sid_race = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service.request_or_reuse_assessment("uid_alice", sid_race)

    class _SlowStaleRunner:
        def run(self, job, renew_lease):
            # Simulate slow worker exceeding lease while Worker B takes over and finishes
            clock.advance_ms(65_000)
            mgr_b = AssessmentJobManager(assessment_service=service, runner=happy_runner)
            res_b = mgr_b.execute_job("uid_alice", sid_race, worker_id="worker_new")
            assert res_b is not None and res_b["status"] == "COMPLETED"
            return AssessmentExecutionResult(
                report_payload={"strengths": ["STALE_OVERWRITE_ATTEMPT"]}
            )

    mgr_stale = AssessmentJobManager(assessment_service=service, runner=_SlowStaleRunner())
    stale_result = mgr_stale.execute_job("uid_alice", sid_race, worker_id="worker_stale")
    assert stale_result is None

    final_doc = service.get_assessment_job("uid_alice", sid_race)
    assert final_doc["status"] == "COMPLETED"
    assert final_doc["attemptCount"] == 2
    assert final_doc["strengths"] == ["Clear ideas."]


# ===========================================================================
# Checkpoint 3.2.5 — Assessment API Routes & Router Registration
# ===========================================================================

import asyncio  # noqa: E402
import httpx  # noqa: E402

from app.api.routes.assessment import (  # noqa: E402
    get_assessment_job_manager,
    get_assessment_service,
)
from app.core.config import get_settings  # noqa: E402
from app.core.security import VerifiedUser, get_firestore_client  # noqa: E402
from app.main import create_app  # noqa: E402


_API_TOKEN_MAP = {
    "valid-alice-token": VerifiedUser(uid="uid_alice", email="alice@example.com"),
    "valid-bob-token": VerifiedUser(uid="uid_bob", email="bob@example.com"),
}


def _build_assessment_test_app(
    fake_db: FakeTransactionalFirestore,
    monkeypatch: pytest.MonkeyPatch,
    clock: _MutableClock,
    max_attempts: int = 3,
):
    import app.core.security as security_mod
    from firebase_admin import auth as fb_auth

    monkeypatch.setattr(security_mod, "ensure_firebase_initialized", lambda _s: object())

    def _fake_verify(token: str, check_revoked: bool = True):
        assert check_revoked is True
        if token == "expired-token":
            raise fb_auth.ExpiredIdTokenError("Expired", cause=None)
        if token == "revoked-token":
            raise fb_auth.RevokedIdTokenError("Revoked")
        user = _API_TOKEN_MAP.get(token)
        if user is None:
            raise fb_auth.InvalidIdTokenError("Invalid token")
        return {"uid": user.uid, "email": user.email}

    monkeypatch.setattr(security_mod.firebase_auth, "verify_id_token", _fake_verify)

    settings = Settings(_env_file=None, app_env="test", assessment_max_attempts=max_attempts)
    service = FirestoreAssessmentService.from_settings(
        db=fake_db, settings=settings, clock_ms_fn=clock
    )
    manager = AssessmentJobManager(assessment_service=service)

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_firestore_client] = lambda: fake_db
    app.dependency_overrides[get_assessment_service] = lambda: service
    app.dependency_overrides[get_assessment_job_manager] = lambda: manager
    return app, service


def _run_asgi(app, coro_fn):
    async def _runner():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await coro_fn(client)

    return asyncio.run(_runner())


def test_assessment_router_registered_and_requires_auth_on_all_endpoints(
    fake_db: FakeTransactionalFirestore, monkeypatch: pytest.MonkeyPatch
):
    clock = _MutableClock(1_700_060_000_000)
    app, _ = _build_assessment_test_app(fake_db, monkeypatch, clock)

    openapi_paths = app.openapi()["paths"]
    assert "/api/v1/assessment/session/{session_id}" in openapi_paths
    assert "post" in openapi_paths["/api/v1/assessment/session/{session_id}"]
    assert "get" in openapi_paths["/api/v1/assessment/session/{session_id}"]
    assert "/api/v1/assessment/session/{session_id}/status" in openapi_paths
    assert "get" in openapi_paths["/api/v1/assessment/session/{session_id}/status"]

    async def _check(client: httpx.AsyncClient):
        for headers in [{}, {"Authorization": "Bearer invalid-token"}, {"Authorization": "Bearer expired-token"}]:
            r_post = await client.post("/api/v1/assessment/session/sess_0001", headers=headers)
            r_status = await client.get("/api/v1/assessment/session/sess_0001/status", headers=headers)
            r_get = await client.get("/api/v1/assessment/session/sess_0001", headers=headers)
            assert r_post.status_code == 401
            assert r_status.status_code == 401
            assert r_get.status_code == 401

    _run_asgi(app, _check)


def test_assessment_trigger_status_and_report_lifecycle_via_http(
    fake_db: FakeTransactionalFirestore, monkeypatch: pytest.MonkeyPatch
):
    clock = _MutableClock(1_700_061_000_000)
    app, service = _build_assessment_test_app(fake_db, monkeypatch, clock)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=2, complete_session=True)
    alice_hdr = {"Authorization": "Bearer valid-alice-token"}

    async def _check(client: httpx.AsyncClient):
        # Missing report before trigger -> 404 on status and report
        assert (
            await client.get(f"/api/v1/assessment/session/{session_id}/status", headers=alice_hdr)
        ).status_code == 404
        assert (
            await client.get(f"/api/v1/assessment/session/{session_id}", headers=alice_hdr)
        ).status_code == 404

        # First POST -> 202 Accepted, remains PENDING (deferred dispatcher)
        r1 = await client.post(f"/api/v1/assessment/session/{session_id}", headers=alice_hdr)
        assert r1.status_code == 202
        body1 = r1.json()
        assert body1["status"] == "PENDING"
        assert body1["progress_stage"] == "QUEUED"
        assert body1["idempotent_replay"] is False
        assert body1["attempt_count"] == 0

        # Repeated POST while PENDING -> 202 Accepted, idempotent replay
        r2 = await client.post(f"/api/v1/assessment/session/{session_id}", headers=alice_hdr)
        assert r2.status_code == 202
        assert r2.json()["idempotent_replay"] is True
        assert r2.json()["assessment_id"] == body1["assessment_id"]

        # GET /status while PENDING -> 200 and never leaks leaseOwner / leaseExpiresAt
        s_pending = await client.get(
            f"/api/v1/assessment/session/{session_id}/status", headers=alice_hdr
        )
        assert s_pending.status_code == 200
        s_body = s_pending.json()
        assert s_body["status"] == "PENDING"
        assert "leaseOwner" not in s_body and "lease_owner" not in s_body
        assert "leaseExpiresAt" not in s_body and "lease_expires_at" not in s_body

        # GET report while PENDING -> 409 Conflict
        assert (
            await client.get(f"/api/v1/assessment/session/{session_id}", headers=alice_hdr)
        ).status_code == 409

        # Claim lease -> PROCESSING: POST returns 202, GET status returns PROCESSING, GET report returns 409
        claimed = service.claim_job_lease("uid_alice", session_id, worker_id="worker_http")
        r_proc = await client.post(f"/api/v1/assessment/session/{session_id}", headers=alice_hdr)
        assert r_proc.status_code == 202
        assert r_proc.json()["status"] == "PROCESSING"
        assert r_proc.json()["idempotent_replay"] is True
        assert (
            await client.get(f"/api/v1/assessment/session/{session_id}/status", headers=alice_hdr)
        ).json()["status"] == "PROCESSING"
        assert (
            await client.get(f"/api/v1/assessment/session/{session_id}", headers=alice_hdr)
        ).status_code == 409

        # Mark COMPLETED -> POST returns 200, GET report returns 200 AssessmentReportResponse
        service.mark_job_completed(
            "uid_alice",
            session_id,
            worker_id="worker_http",
            expected_attempt=claimed.attempt_count,
            report_payload={"strengths": ["Clear delivery."]},
        )
        r_done = await client.post(f"/api/v1/assessment/session/{session_id}", headers=alice_hdr)
        assert r_done.status_code == 200
        assert r_done.json()["status"] == "COMPLETED"
        assert r_done.json()["idempotent_replay"] is True

        rep = await client.get(f"/api/v1/assessment/session/{session_id}", headers=alice_hdr)
        assert rep.status_code == 200
        rep_body = rep.json()
        assert rep_body["assessment_id"] == body1["assessment_id"]
        assert rep_body["status"] == "COMPLETED"
        assert rep_body["overall_score"] is None
        assert rep_body["strengths"] == ["Clear delivery."]

    _run_asgi(app, _check)


def test_assessment_api_error_cases_ownership_and_invalid_ids(
    fake_db: FakeTransactionalFirestore, monkeypatch: pytest.MonkeyPatch
):
    clock = _MutableClock(1_700_062_000_000)
    app, service = _build_assessment_test_app(fake_db, monkeypatch, clock, max_attempts=2)
    alice_hdr = {"Authorization": "Bearer valid-alice-token"}
    bob_hdr = {"Authorization": "Bearer valid-bob-token"}

    active_sid = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=False)
    zero_turns_sid = _create_session_for_alice(fake_db, num_spoken_turns=0, complete_session=True)
    failed_sid = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)

    async def _check(client: httpx.AsyncClient):
        # Active session -> 409
        assert (
            await client.post(f"/api/v1/assessment/session/{active_sid}", headers=alice_hdr)
        ).status_code == 409

        # Zero spoken turns -> 422
        assert (
            await client.post(f"/api/v1/assessment/session/{zero_turns_sid}", headers=alice_hdr)
        ).status_code == 422

        # Missing session -> 404
        assert (
            await client.post("/api/v1/assessment/session/missing_sess_99", headers=alice_hdr)
        ).status_code == 404

        # Invalid session IDs -> 422 on all 3 endpoints
        for bad_id in ["ab", "bad$id", "bad id"]:
            assert (
                await client.post(f"/api/v1/assessment/session/{bad_id}", headers=alice_hdr)
            ).status_code == 422
            assert (
                await client.get(f"/api/v1/assessment/session/{bad_id}/status", headers=alice_hdr)
            ).status_code == 422
            assert (
                await client.get(f"/api/v1/assessment/session/{bad_id}", headers=alice_hdr)
            ).status_code == 422

        # FAILED job -> GET report returns 409; eligible retry returns 202; exhausted returns 409
        assert (
            await client.post(f"/api/v1/assessment/session/{failed_sid}", headers=alice_hdr)
        ).status_code == 202
        c1 = service.claim_job_lease("uid_alice", failed_sid, worker_id="w1")
        service.mark_job_failed(
            "uid_alice", failed_sid, worker_id="w1", expected_attempt=c1.attempt_count, error_code="ERR1"
        )
        assert (
            await client.get(f"/api/v1/assessment/session/{failed_sid}", headers=alice_hdr)
        ).status_code == 409
        assert (
            await client.get(f"/api/v1/assessment/session/{failed_sid}/status", headers=alice_hdr)
        ).json()["last_error_code"] == "ERR1"

        # Retry attempt 2 -> 202
        r_retry = await client.post(f"/api/v1/assessment/session/{failed_sid}", headers=alice_hdr)
        assert r_retry.status_code == 202
        assert r_retry.json()["status"] == "PENDING"
        c2 = service.claim_job_lease("uid_alice", failed_sid, worker_id="w2")
        service.mark_job_failed(
            "uid_alice", failed_sid, worker_id="w2", expected_attempt=c2.attempt_count, error_code="ERR2"
        )
        # Attempt limit (2) exhausted -> 409
        assert (
            await client.post(f"/api/v1/assessment/session/{failed_sid}", headers=alice_hdr)
        ).status_code == 409

        # Cross-user access (Bob -> Alice's session) -> 403 on all 3 endpoints
        assert (
            await client.post(f"/api/v1/assessment/session/{failed_sid}", headers=bob_hdr)
        ).status_code == 403
        assert (
            await client.get(f"/api/v1/assessment/session/{failed_sid}/status", headers=bob_hdr)
        ).status_code == 403
        assert (
            await client.get(f"/api/v1/assessment/session/{failed_sid}", headers=bob_hdr)
        ).status_code == 403

    _run_asgi(app, _check)


# ===========================================================================
# Checkpoint 3.2.6 — Full Integrated Coverage, Concurrency & Edge-Case Tests
# ===========================================================================


def test_report_response_score_confidence_tier_and_dimension_status_validation():
    # Valid DimensionStatus & LearningTierRecommendation values
    report = AssessmentReportResponse(
        assessment_id="asmt_valid_326",
        session_id="sess_valid_326",
        status="COMPLETED",
        schema_version="1.0",
        rubric_version="rubric-v1.0",
        pipeline_version="assessment-v0.1",
        evaluated_turn_count=3,
        overall_score=74.5,
        overall_confidence=0.82,
        learning_tier_recommendation="COMPETENT",
        dimension_results={
            "fluency": DimensionResultSchema(
                score=75.0,
                confidence=0.9,
                status="LOW_CONFIDENCE",
                evidence_summary="Moderate pace.",
                evaluator_version="fluency-v1",
            )
        },
        requested_at=1000,
        updated_at=2000,
    )
    assert report.overall_score == 74.5
    assert report.learning_tier_recommendation == "COMPETENT"
    assert report.dimension_results["fluency"].status == "LOW_CONFIDENCE"

    # Out-of-bounds overall_score / overall_confidence and invalid literals
    with pytest.raises(ValidationError):
        AssessmentReportResponse(
            assessment_id="asmt_valid_326",
            session_id="sess_valid_326",
            status="COMPLETED",
            schema_version="1.0",
            rubric_version="rubric-v1.0",
            pipeline_version="assessment-v0.1",
            overall_score=101.0,
            requested_at=1000,
            updated_at=2000,
        )
    with pytest.raises(ValidationError):
        AssessmentReportResponse(
            assessment_id="asmt_valid_326",
            session_id="sess_valid_326",
            status="COMPLETED",
            schema_version="1.0",
            rubric_version="rubric-v1.0",
            pipeline_version="assessment-v0.1",
            overall_confidence=1.5,
            requested_at=1000,
            updated_at=2000,
        )
    with pytest.raises(ValidationError):
        AssessmentReportResponse(
            assessment_id="asmt_valid_326",
            session_id="sess_valid_326",
            status="COMPLETED",
            schema_version="1.0",
            rubric_version="rubric-v1.0",
            pipeline_version="assessment-v0.1",
            learning_tier_recommendation="EXPERT",  # type: ignore[arg-type]
            requested_at=1000,
            updated_at=2000,
        )
    with pytest.raises(ValidationError):
        DimensionResultSchema(status="PARTIAL")  # type: ignore[arg-type]


def test_claim_pending_job_at_max_attempts_commits_failed_and_cleans_queue(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_070_000_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service = FirestoreAssessmentService(
        db=fake_db, lease_seconds=60, max_attempts=3, clock_ms_fn=clock
    )
    service.request_or_reuse_assessment("uid_alice", session_id)

    # Simulate a PENDING job that somehow reached attemptCount == max_attempts
    report_ref = (
        fake_db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_REPORTS)
        .document(session_id)
    )
    report_ref.update({"attemptCount": 3})

    with pytest.raises(AssessmentMaxAttemptsExceededError):
        service.claim_job_lease("uid_alice", session_id, worker_id="worker_x")

    persisted = service.get_assessment_job("uid_alice", session_id)
    assert persisted["status"] == "FAILED"
    assert persisted["lastErrorCode"] == "MAX_ATTEMPTS_EXCEEDED"
    assert (
        fake_db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE)
        .document(session_id)
        .get()
        .exists
        is False
    )


def test_discovery_pagination_cursor_advances_across_skipped_boundary_entries(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_071_000_000)
    service = FirestoreAssessmentService(
        db=fake_db, lease_seconds=60, pending_stale_seconds=30, clock_ms_fn=clock
    )
    sid_first = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    sid_last = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service.request_or_reuse_assessment("uid_alice", sid_first)
    service.request_or_reuse_assessment("uid_alice", sid_last)

    # Make both stale, and inject malformed/orphaned entries that sort between them
    clock.advance_ms(40_000)
    q_col = fake_db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE)
    q_col.document("000_malformed_boundary").set({"sessionId": "000_malformed_boundary"})
    q_col.document("mmm_orphaned_boundary").set(
        {"sessionId": "mmm_orphaned_boundary", "uid": "uid_alice", "status": "PENDING"}
    )

    # Paginate with batch_size=1 so every skipped entry is itself the page boundary
    seen_candidates: list[str] = []
    skipped_total = 0
    cursor = None
    iterations = 0
    while True:
        iterations += 1
        assert iterations <= 10  # Guarantees no infinite loop on skipped cursor boundaries
        page = service.discover_stale_jobs(batch_size=1, cursor=cursor)
        seen_candidates.extend(c.session_id for c in page.candidates)
        skipped_total += page.skipped_invalid_count
        if not page.has_more:
            break
        cursor = page.next_cursor

    assert sorted(seen_candidates) == sorted([sid_first, sid_last])
    assert skipped_total == 2


def test_lease_loss_during_runner_renewal_does_not_fail_or_overwrite_newer_worker(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_072_000_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service = FirestoreAssessmentService(
        db=fake_db, lease_seconds=60, max_attempts=3, clock_ms_fn=clock
    )
    service.request_or_reuse_assessment("uid_alice", session_id)

    class _RunnerLosingLeaseOnRenew:
        def run(self, job, renew_lease):
            # Lease expires and Worker B takes over while Worker A is still running
            clock.advance_ms(65_000)
            claim_b = service.claim_job_lease("uid_alice", session_id, worker_id="worker_b")
            assert claim_b.attempt_count == 2
            # Worker A now tries to renew -> raises AssessmentLeaseConflictError
            renew_lease("EVALUATING")
            return AssessmentExecutionResult()

    mgr_a = AssessmentJobManager(
        assessment_service=service, runner=_RunnerLosingLeaseOnRenew()
    )
    result = mgr_a.execute_job("uid_alice", session_id, worker_id="worker_a")
    assert result is None

    # Worker B's active PROCESSING lease must be completely untouched (not marked FAILED!)
    doc = service.get_assessment_job("uid_alice", session_id)
    assert doc["status"] == "PROCESSING"
    assert doc["leaseOwner"] == "worker_b"
    assert doc["attemptCount"] == 2
    assert doc["lastErrorCode"] is None


def test_simulated_backend_restart_recovery_reclaims_and_completes_crashed_job(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_073_000_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=2, complete_session=True)
    service_before_restart = FirestoreAssessmentService(
        db=fake_db, lease_seconds=60, pending_stale_seconds=30, max_attempts=3, clock_ms_fn=clock
    )
    service_before_restart.request_or_reuse_assessment("uid_alice", session_id)
    # Worker 1 claims and crashes hard before completing or failing
    crashed_claim = service_before_restart.claim_job_lease(
        "uid_alice", session_id, worker_id="worker_pre_restart"
    )
    assert crashed_claim.attempt_count == 1

    # Simulate backend restart after lease expiry with fresh service + job manager instances
    clock.advance_ms(65_000)
    service_after_restart = FirestoreAssessmentService(
        db=fake_db, lease_seconds=60, pending_stale_seconds=30, max_attempts=3, clock_ms_fn=clock
    )

    class _SimpleRunner:
        def run(self, job, renew_lease):
            return AssessmentExecutionResult(
                report_payload={"strengths": ["Recovered cleanly after restart."]}
            )

    class _InlineExecutingDispatcher:
        def __init__(self, mgr: AssessmentJobManager) -> None:
            self._mgr = mgr

        def dispatch(self, verified_uid: str, sid: str) -> bool:
            return self._mgr.execute_job(verified_uid, sid, worker_id="worker_post_restart") is not None

    # Wire fresh manager + inline test dispatcher for post-restart recovery sweep
    mgr_after_restart = AssessmentJobManager(
        assessment_service=service_after_restart, runner=_SimpleRunner()
    )
    mgr_after_restart._dispatcher = _InlineExecutingDispatcher(mgr_after_restart)

    summary = mgr_after_restart.recover_stale_jobs(batch_size=10)
    assert summary.eligible_expired_processing_count == 1
    assert summary.dispatched_count == 1

    final_doc = service_after_restart.get_assessment_job("uid_alice", session_id)
    assert final_doc["status"] == "COMPLETED"
    assert final_doc["attemptCount"] == 2
    assert final_doc["strengths"] == ["Recovered cleanly after restart."]
    assert (
        fake_db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE).document(session_id).get().exists
        is False
    )


def test_concurrent_http_post_assessment_triggers_create_single_job(
    fake_db: FakeTransactionalFirestore, monkeypatch: pytest.MonkeyPatch
):
    clock = _MutableClock(1_700_074_000_000)
    app, _ = _build_assessment_test_app(fake_db, monkeypatch, clock)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=2, complete_session=True)
    alice_hdr = {"Authorization": "Bearer valid-alice-token"}

    async def _run_concurrent(client: httpx.AsyncClient):
        async def _post_one():
            return await client.post(
                f"/api/v1/assessment/session/{session_id}", headers=alice_hdr
            )

        return await asyncio.gather(*(_post_one() for _ in range(6)))

    responses = _run_asgi(app, _run_concurrent)
    assert all(r.status_code == 202 for r in responses)
    bodies = [r.json() for r in responses]
    assert sum(1 for b in bodies if b["idempotent_replay"] is False) == 1
    assert sum(1 for b in bodies if b["idempotent_replay"] is True) == 5
    assert len({b["assessment_id"] for b in bodies}) == 1
    assert (
        len(
            fake_db.collection(COLLECTION_USERS)
            .document("uid_alice")
            .collection(COLLECTION_REPORTS)
            .stream()
        )
        == 1
    )
    assert len(fake_db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE).stream()) == 1


def test_unhandled_internal_exception_returns_generic_500_without_leaking_details(
    fake_db: FakeTransactionalFirestore, monkeypatch: pytest.MonkeyPatch
):
    clock = _MutableClock(1_700_075_000_000)
    app, _ = _build_assessment_test_app(fake_db, monkeypatch, clock)

    class _ExplodingAssessmentService:
        def get_assessment_job(self, verified_uid: str, session_id: str):
            raise RuntimeError("secret-firestore-internal-path-/var/private")

    app.dependency_overrides[get_assessment_service] = lambda: _ExplodingAssessmentService()
    alice_hdr = {"Authorization": "Bearer valid-alice-token"}

    async def _check(client: httpx.AsyncClient):
        # Need raise_app_exceptions=False on ASGITransport to inspect Starlette's 500 response
        return await client.get("/api/v1/assessment/session/sess_boom_01/status", headers=alice_hdr)

    async def _run_with_500_capture():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await _check(client)

    resp = asyncio.run(_run_with_500_capture())
    assert resp.status_code == 500
    assert resp.json() == {"detail": "An internal server error occurred."}
    assert "secret-firestore" not in resp.text


# ===========================================================================
# Final Review Fixes — Regression Tests (Fix 1 & Fix 2)
# ===========================================================================


def test_request_or_reuse_rejects_unknown_status_without_overwriting_report_or_queue(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_080_000_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=2, complete_session=True)
    service = FirestoreAssessmentService(db=fake_db, clock_ms_fn=clock)

    service.request_or_reuse_assessment("uid_alice", session_id)
    report_ref = (
        fake_db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_REPORTS)
        .document(session_id)
    )
    queue_ref = fake_db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE).document(session_id)

    report_ref.update({"status": "CORRUPTED_UNKNOWN"})
    report_before = report_ref.get().to_dict()
    queue_before = queue_ref.get().to_dict()

    with pytest.raises(AssessmentLeaseConflictError, match="unexpected state"):
        service.request_or_reuse_assessment("uid_alice", session_id)

    # Neither the canonical report nor its queue entry may be overwritten or reset
    assert report_ref.get().to_dict() == report_before
    assert queue_ref.get().to_dict() == queue_before


def test_execute_job_marks_failed_on_invalid_runner_payload_value_and_validation_errors(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_081_000_000)
    service = FirestoreAssessmentService(
        db=fake_db, lease_seconds=60, max_attempts=3, clock_ms_fn=clock
    )

    # Case 1: Disallowed protected field -> ValueError -> fenced FAILED
    sid_val = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service.request_or_reuse_assessment("uid_alice", sid_val)

    class _DisallowedFieldRunner:
        def run(self, job, renew_lease):
            return AssessmentExecutionResult(
                report_payload={"uid": "uid_bob", "strengths": ["bad"]}
            )

    mgr_val = AssessmentJobManager(
        assessment_service=service, runner=_DisallowedFieldRunner()
    )
    res_val = mgr_val.execute_job("uid_alice", sid_val, worker_id="worker_val")
    assert res_val is not None
    assert res_val["status"] == "FAILED"
    assert res_val["progressStage"] == "FAILED"
    assert res_val["leaseOwner"] is None
    assert res_val["leaseExpiresAt"] == 0
    assert res_val["lastErrorCode"] == "RUNNER_INVALID_PAYLOAD"
    assert res_val["uid"] == "uid_alice"
    assert (
        fake_db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE).document(sid_val).get().exists
        is False
    )

    # Case 2: Out-of-bounds score -> Pydantic ValidationError -> fenced FAILED
    sid_pyd = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service.request_or_reuse_assessment("uid_alice", sid_pyd)

    class _InvalidScoreRunner:
        def run(self, job, renew_lease):
            return AssessmentExecutionResult(report_payload={"overallScore": 999.0})

    mgr_pyd = AssessmentJobManager(
        assessment_service=service, runner=_InvalidScoreRunner()
    )
    res_pyd = mgr_pyd.execute_job("uid_alice", sid_pyd, worker_id="worker_pyd")
    assert res_pyd is not None
    assert res_pyd["status"] == "FAILED"
    assert res_pyd["progressStage"] == "FAILED"
    assert res_pyd["leaseOwner"] is None
    assert res_pyd["leaseExpiresAt"] == 0
    assert res_pyd["lastErrorCode"] == "RUNNER_INVALID_PAYLOAD"
    assert res_pyd["overallScore"] is None
    assert (
        fake_db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE).document(sid_pyd).get().exists
        is False
    )


def test_stale_worker_with_invalid_runner_payload_cannot_overwrite_newer_worker(
    fake_db: FakeTransactionalFirestore,
):
    clock = _MutableClock(1_700_082_000_000)
    session_id = _create_session_for_alice(fake_db, num_spoken_turns=1, complete_session=True)
    service = FirestoreAssessmentService(
        db=fake_db, lease_seconds=60, max_attempts=3, clock_ms_fn=clock
    )
    service.request_or_reuse_assessment("uid_alice", session_id)

    class _StaleInvalidPayloadRunner:
        def run(self, job, renew_lease):
            # Lease expires and Worker B claims attempt 2 while Worker A is still running
            clock.advance_ms(65_000)
            claim_b = service.claim_job_lease("uid_alice", session_id, worker_id="worker_b")
            assert claim_b.attempt_count == 2
            # Worker A returns an invalid payload -> ValueError triggers fenced mark_job_failed()
            return AssessmentExecutionResult(report_payload={"uid": "uid_forged"})

    mgr_a = AssessmentJobManager(
        assessment_service=service, runner=_StaleInvalidPayloadRunner()
    )
    result = mgr_a.execute_job("uid_alice", session_id, worker_id="worker_a")
    assert result is None

    # Worker B's active lease and job state must be completely untouched
    persisted = service.get_assessment_job("uid_alice", session_id)
    assert persisted["status"] == "PROCESSING"
    assert persisted["leaseOwner"] == "worker_b"
    assert persisted["attemptCount"] == 2
    assert persisted["lastErrorCode"] is None
    assert (
        fake_db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE)
        .document(session_id)
        .get()
        .exists
        is True
    )
