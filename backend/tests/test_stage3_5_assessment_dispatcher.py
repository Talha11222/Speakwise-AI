"""
Focused tests for Mission 3.5.2 — Bounded Single-Worker Assessment Dispatcher
and FastAPI Lifespan Startup/Shutdown Recovery.

Uses FakeTransactionalFirestore and deterministic mocks; requires zero real
Firebase credentials, network calls, or model weights.
"""

import asyncio
import threading
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app.api.routes.assessment import get_grammar_provider
from app.core import security as security_module
from app.core.config import Settings, get_settings
from app.core.security import VerifiedUser, get_firestore_client, verify_firebase_token
from app.main import create_app
from app.schemas.turn_evidence import (
    AudioAnalysisSummarySchema,
    EvidenceQualitySchema,
    SanitizedWordTimestampSchema,
    TurnEvidenceDocumentSchema,
    TurnFluencyMetricsSchema,
    WhisperEvidenceSummarySchema,
)
from app.services.assessment_dispatcher import (
    PeriodicAssessmentRecovery,
    SingleWorkerAssessmentDispatcher,
)
from app.services.assessment_job_manager import AssessmentJobManager, RecoveryBatchSummary
from app.services.firestore_assessment_service import (
    COLLECTION_ASSESSMENT_JOB_QUEUE,
    COLLECTION_REPORTS,
    FirestoreAssessmentService,
)
from app.services.firestore_evidence_service import COLLECTION_TURN_EVIDENCE
from app.services.firestore_session_service import (
    COLLECTION_SESSION_OWNERS,
    COLLECTION_SESSIONS,
    COLLECTION_TURNS,
    COLLECTION_USERS,
)
from app.services.grammar_provider_adapter import GrammarProviderAdapter
from tests.conftest import FakeTransactionalFirestore


def _seed_completed_session(
    db: FakeTransactionalFirestore,
    *,
    uid: str = "uid_alice",
    session_id: str = "sess_disp_001",
    transcripts: list[str] | None = None,
) -> None:
    texts = transcripts or [
        "Yesterday I go to the library and read several chapters about distributed systems.",
        "After lunch I met my teammates to review our Android architecture and unit tests.",
    ]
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
            "turnCount": len(texts),
            "startedAt": 1_700_000_000_000,
            "updatedAt": 1_700_000_010_000,
            "endedAt": 1_700_000_010_000,
        }
    )
    for idx, text in enumerate(texts, start=1):
        tid = f"turn_{idx}"
        session_ref.collection(COLLECTION_TURNS).document(tid).set(
            {
                "turnId": tid,
                "turnNumber": idx,
                "userTranscript": text,
                "audioDurationSec": 8.0,
                "userCreatedAt": 1_700_000_000_000 + idx * 1000,
                "aiStatus": "COMPLETED",
            }
        )
        words = [
            SanitizedWordTimestampSchema(
                word=w,
                start_sec=round(i * 0.3, 3),
                end_sec=round(i * 0.3 + 0.2, 3),
            )
            for i, w in enumerate(text.split()[:6])
        ]
        ev = TurnEvidenceDocumentSchema(
            session_id=session_id,
            turn_id=tid,
            uid=uid,
            extraction_status="COMPLETED",
            created_at=1_700_000_001_000 + idx * 1000,
            updated_at=1_700_000_001_000 + idx * 1000,
            audio_summary=AudioAnalysisSummarySchema(
                sample_rate_hz=16000,
                channels=1,
                bits_per_sample=16,
                total_duration_sec=8.0,
                speech_duration_sec=6.8,
                silence_duration_sec=1.2,
                speech_ratio=0.85,
                speech_duration_reliable=True,
                rms_db=-16.0,
                noise_floor_db=-45.0,
                estimated_snr_db=29.0,
                clipping_ratio=0.0,
                acoustic_pause_count=1,
            ),
            whisper_summary=WhisperEvidenceSummarySchema(
                word_count=len(text.split()),
                timestamped_word_count=len(words),
                duration_sec=8.0,
                words=words,
            ),
            fluency_metrics=TurnFluencyMetricsSchema(
                wpm=130.0,
                lexical_pause_count=1,
                pauses_per_minute=6.0,
                mean_pause_duration_sec=0.35,
                max_pause_duration_sec=0.45,
                long_pause_count=0,
                mean_length_of_run=8.5,
                filler_count=0,
                filler_rate_per_100_words=0.0,
                immediate_repetition_count=0,
                articulation_rate_wpm=145.0,
            ),
            quality=EvidenceQualitySchema(confidence=0.92, flags=[]),
        )
        session_ref.collection(COLLECTION_TURN_EVIDENCE).document(tid).set(
            ev.model_dump(by_alias=True, mode="json")
        )


def _wait_for_status(
    client: TestClient,
    session_id: str,
    target_status: str = "COMPLETED",
    timeout_sec: float = 3.0,
) -> dict[str, Any]:
    deadline = time.perf_counter() + timeout_sec
    last_body: dict[str, Any] = {}
    while time.perf_counter() < deadline:
        resp = client.get(f"/api/v1/assessment/session/{session_id}/status")
        assert resp.status_code == 200
        last_body = resp.json()
        if last_body["status"] == target_status:
            return last_body
        time.sleep(0.03)
    raise AssertionError(
        f"Timed out waiting for status='{target_status}', last={last_body}"
    )


def _build_test_app(
    db: FakeTransactionalFirestore,
    *,
    uid: str = "uid_alice",
    settings: Settings | None = None,
):
    app = create_app()
    cfg = settings or Settings(
        app_env="test",
        grammar_provider_enabled=False,
        assessment_queue_capacity=16,
        assessment_shutdown_timeout_seconds=2.0,
    )
    app.dependency_overrides[get_settings] = lambda: cfg
    app.dependency_overrides[get_firestore_client] = lambda: db
    app.dependency_overrides[verify_firebase_token] = lambda: VerifiedUser(
        uid=uid, email="alice@example.com"
    )
    return app


# ---------------------------------------------------------------------------
# 1. End-to-End HTTP Dispatch, Async Worker Execution, Status & Report
# ---------------------------------------------------------------------------


def test_post_dispatches_outside_http_thread_and_completes_with_fluency_and_unavailable_grammar() -> None:
    db = FakeTransactionalFirestore()
    _seed_completed_session(db, session_id="sess_e2e_001")
    app = _build_test_app(db)

    with TestClient(app) as client:
        # POST returns 202 non-blockingly and triggers background worker execution
        trigger = client.post("/api/v1/assessment/session/sess_e2e_001")
        assert trigger.status_code == 202
        assert trigger.json()["status"] == "PENDING"

        # Poll GET /status until background worker completes
        status_body = _wait_for_status(client, "sess_e2e_001", "COMPLETED")
        assert status_body["progress_stage"] == "DONE"
        assert status_body["attempt_count"] == 1

        # GET /session/{id} returns completed report: Fluency SCORED, Grammar UNAVAILABLE (GECToR disabled)
        report_resp = client.get("/api/v1/assessment/session/sess_e2e_001")
        assert report_resp.status_code == 200
        report = report_resp.json()
        assert report["status"] == "COMPLETED"
        assert report["overall_score"] is None
        assert report["learning_tier_recommendation"] is None
        assert report["dimension_results"]["fluency"]["status"] in ("SCORED", "LOW_CONFIDENCE")
        assert report["dimension_results"]["fluency"]["score"] is not None
        assert report["dimension_results"]["grammar"]["status"] == "UNAVAILABLE"
        assert report["dimension_results"]["grammar"]["score"] is None


def test_post_executes_both_fluency_and_grammar_when_provider_enabled() -> None:
    db = FakeTransactionalFirestore()
    _seed_completed_session(db, session_id="sess_e2e_002")

    class _FakeGrammarBackend:
        def correct(self, text: str, timeout_seconds: float) -> dict[str, Any]:
            corrected = text.replace(" go ", " went ")
            edits = []
            if corrected != text:
                idx = text.index("go")
                edits.append(
                    {
                        "start_offset": idx,
                        "end_offset": idx + 2,
                        "original_text": "go",
                        "replacement_text": "went",
                    }
                )
            return {
                "original_text": text,
                "corrected_text": corrected,
                "edits": edits,
            }

    settings = Settings(
        app_env="test",
        grammar_provider_enabled=True,
        grammar_provider_name="gector",
        assessment_queue_capacity=16,
    )
    app = _build_test_app(db, settings=settings)
    app.dependency_overrides[get_grammar_provider] = lambda: GrammarProviderAdapter(
        backend=_FakeGrammarBackend(),
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
    )

    with TestClient(app) as client:
        trigger = client.post("/api/v1/assessment/session/sess_e2e_002")
        assert trigger.status_code == 202
        _wait_for_status(client, "sess_e2e_002", "COMPLETED")

        report = client.get("/api/v1/assessment/session/sess_e2e_002").json()
        assert report["dimension_results"]["fluency"]["status"] in ("SCORED", "LOW_CONFIDENCE")
        assert report["dimension_results"]["grammar"]["status"] in ("SCORED", "LOW_CONFIDENCE")
        assert report["dimension_results"]["grammar"]["score"] is not None


# ---------------------------------------------------------------------------
# 2. Dispatcher Unit Guarantees: Thread Isolation, Queue Capacity, Dedup, Shutdown
# ---------------------------------------------------------------------------


def test_dispatcher_runs_on_dedicated_worker_thread_deduplicates_and_enforces_capacity() -> None:
    caller_thread_id = threading.get_ident()
    worker_thread_ids: list[int] = []
    executed_sessions: list[str] = []
    first_started = threading.Event()
    release_first = threading.Event()

    def _executor(uid: str, session_id: str) -> dict[str, Any]:
        worker_thread_ids.append(threading.get_ident())
        executed_sessions.append(session_id)
        if session_id == "s1":
            first_started.set()
            release_first.wait(timeout=2.0)
        return {"status": "COMPLETED"}

    dispatcher = SingleWorkerAssessmentDispatcher(max_queue_size=1)
    dispatcher.start(executor=_executor)
    # Calling start() a second time must never spawn a duplicate worker
    dispatcher.start(executor=_executor)

    try:
        assert dispatcher.dispatch("uid_a", "s1") is True
        assert first_started.wait(timeout=1.0)

        # Duplicate dispatch while s1 is active is deduplicated (returns True, no second execution)
        assert dispatcher.dispatch("uid_a", "s1") is True

        # Queue capacity = 1: s2 enters queue; s3 is rejected explicitly (False)
        assert dispatcher.dispatch("uid_a", "s2") is True
        assert dispatcher.dispatch("uid_a", "s3") is False
    finally:
        release_first.set()
        assert dispatcher.shutdown(timeout_seconds=2.0) is True

    assert all(tid != caller_thread_id for tid in worker_thread_ids)
    assert len(set(worker_thread_ids)) == 1  # Strictly one worker thread
    assert executed_sessions.count("s1") == 1
    assert "s3" not in executed_sessions


def test_queue_full_or_stopped_dispatch_preserves_durable_firestore_pending_job() -> None:
    db = FakeTransactionalFirestore()
    _seed_completed_session(db, session_id="sess_qfull_001")
    service = FirestoreAssessmentService.from_settings(
        db=db, settings=Settings(app_env="test")
    )

    outcome = service.request_or_reuse_assessment(
        verified_uid="uid_alice", session_id="sess_qfull_001"
    )
    assert outcome.should_dispatch is True

    # Stopped dispatcher refuses dispatch without mutating Firestore
    stopped_dispatcher = SingleWorkerAssessmentDispatcher(max_queue_size=1)
    assert stopped_dispatcher.dispatch("uid_alice", "sess_qfull_001") is False

    # Durable Firestore job remains PENDING and recoverable
    job = service.get_assessment_job(verified_uid="uid_alice", session_id="sess_qfull_001")
    assert job["status"] == "PENDING"
    assert job["progressStage"] == "QUEUED"


def test_shutdown_stops_accepting_work_and_leaves_unstarted_jobs_recoverable() -> None:
    active_started = threading.Event()
    release_active = threading.Event()
    executed: list[str] = []

    def _executor(uid: str, session_id: str) -> dict[str, Any]:
        executed.append(session_id)
        if session_id == "active_job":
            active_started.set()
            release_active.wait(timeout=2.0)
        return {"status": "COMPLETED"}

    dispatcher = SingleWorkerAssessmentDispatcher(max_queue_size=4)
    dispatcher.start(executor=_executor)
    assert dispatcher.dispatch("uid_a", "active_job") is True
    assert active_started.wait(timeout=1.0)
    assert dispatcher.dispatch("uid_a", "queued_job") is True

    # Release active job shortly after shutdown begins so active finishes cleanly,
    # while queued_job is NOT executed and remains durably recoverable
    threading.Timer(0.05, release_active.set).start()
    exited = dispatcher.shutdown(timeout_seconds=2.0)
    assert exited is True
    assert dispatcher.is_running is False
    assert dispatcher.dispatch("uid_a", "after_shutdown") is False
    assert executed == ["active_job"]


# ---------------------------------------------------------------------------
# 3. Startup Recovery: Fresh PENDING, Expired PROCESSING, Active Lease Protection
# ---------------------------------------------------------------------------


def test_startup_recovery_recovers_pending_and_expired_processing_without_stealing_active_lease() -> None:
    db = FakeTransactionalFirestore()
    _seed_completed_session(db, session_id="sess_rec_pending")
    _seed_completed_session(db, session_id="sess_rec_expired")
    _seed_completed_session(db, session_id="sess_rec_active")

    now_ms = int(time.time() * 1000)
    service = FirestoreAssessmentService.from_settings(
        db=db, settings=Settings(app_env="test")
    )

    # 1. Fresh PENDING job (created just now — would be skipped without include_fresh_pending=True)
    service.request_or_reuse_assessment(
        verified_uid="uid_alice", session_id="sess_rec_pending"
    )

    # 2. Expired PROCESSING job (lease expired 60s ago)
    service.request_or_reuse_assessment(
        verified_uid="uid_alice", session_id="sess_rec_expired"
    )
    exp_ref = (
        db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_REPORTS)
        .document("sess_rec_expired")
    )
    exp_ref.update(
        {
            "status": "PROCESSING",
            "progressStage": "EVALUATING",
            "attemptCount": 1,
            "leaseOwner": "dead_worker_1",
            "leaseExpiresAt": now_ms - 60_000,
        }
    )
    db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE).document("sess_rec_expired").update(
        {
            "status": "PROCESSING",
            "attemptCount": 1,
            "leaseExpiresAt": now_ms - 60_000,
        }
    )

    # 3. Actively leased PROCESSING job (lease valid for another 5 minutes — MUST NOT be stolen!)
    service.request_or_reuse_assessment(
        verified_uid="uid_alice", session_id="sess_rec_active"
    )
    act_ref = (
        db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_REPORTS)
        .document("sess_rec_active")
    )
    act_ref.update(
        {
            "status": "PROCESSING",
            "progressStage": "EVALUATING",
            "attemptCount": 1,
            "leaseOwner": "live_other_worker",
            "leaseExpiresAt": now_ms + 300_000,
        }
    )
    db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE).document("sess_rec_active").update(
        {
            "status": "PROCESSING",
            "attemptCount": 1,
            "leaseExpiresAt": now_ms + 300_000,
        }
    )

    # Starting the FastAPI app triggers lifespan startup recovery!
    app = _build_test_app(db)
    with TestClient(app) as client:
        summary = app.state.startup_recovery_summary
        assert summary is not None
        assert summary["eligible_pending"] == 1
        assert summary["eligible_expired_processing"] == 1
        assert summary["dispatched"] == 2

        _wait_for_status(client, "sess_rec_pending", "COMPLETED")
        _wait_for_status(client, "sess_rec_expired", "COMPLETED")

        # Actively leased job MUST still belong to live_other_worker and remain PROCESSING
        active_job = service.get_assessment_job(
            verified_uid="uid_alice", session_id="sess_rec_active"
        )
        assert active_job["status"] == "PROCESSING"
        assert active_job["leaseOwner"] == "live_other_worker"
        assert active_job["attemptCount"] == 1


# ---------------------------------------------------------------------------
# 4. Mission 3.5.2a Periodic Recovery Tests
# ---------------------------------------------------------------------------


def test_periodic_recovery_reclaims_queue_full_pending_job_once_capacity_frees() -> None:
    db = FakeTransactionalFirestore()
    _seed_completed_session(db, session_id="sess_qf_1")
    _seed_completed_session(db, session_id="sess_qf_2")
    _seed_completed_session(db, session_id="sess_qf_3")

    settings = Settings(
        app_env="test",
        assessment_queue_capacity=1,
        assessment_startup_recovery_enabled=False,
        assessment_periodic_recovery_enabled=True,
        assessment_periodic_recovery_interval_seconds=0.08,
        assessment_periodic_recovery_batch_size=10,
    )
    app = _build_test_app(db, settings=settings)

    with TestClient(app) as client:
        # Pause the single worker by holding the first job briefly so capacity=1 overflows
        dispatcher: SingleWorkerAssessmentDispatcher = app.state.assessment_dispatcher
        original_exec = dispatcher._executor
        first_started = threading.Event()
        release_first = threading.Event()

        def _gated_exec(uid: str, sid: str):
            if sid == "sess_qf_1":
                first_started.set()
                release_first.wait(timeout=2.0)
            assert original_exec is not None
            return original_exec(uid, sid)

        dispatcher.bind_executor(_gated_exec)

        # sess_qf_1 occupies worker; sess_qf_2 fills queue(1); sess_qf_3 overflows queue
        assert client.post("/api/v1/assessment/session/sess_qf_1").status_code == 202
        assert first_started.wait(timeout=1.0)
        assert client.post("/api/v1/assessment/session/sess_qf_2").status_code == 202
        assert client.post("/api/v1/assessment/session/sess_qf_3").status_code == 202

        # sess_qf_3 is still durably PENDING (rejected from full in-memory queue)
        assert (
            client.get("/api/v1/assessment/session/sess_qf_3/status").json()["status"]
            == "PENDING"
        )

        # Release worker; periodic recovery automatically picks up sess_qf_3!
        release_first.set()
        _wait_for_status(client, "sess_qf_1", "COMPLETED")
        _wait_for_status(client, "sess_qf_2", "COMPLETED")
        _wait_for_status(client, "sess_qf_3", "COMPLETED")

    # Shutdown cleanly cancels the periodic recovery task
    assert app.state.periodic_recovery is not None
    assert app.state.periodic_recovery.is_running is False


def test_periodic_recovery_recovers_expired_processing_and_preserves_active_lease() -> None:
    db = FakeTransactionalFirestore()
    _seed_completed_session(db, session_id="sess_per_exp")
    _seed_completed_session(db, session_id="sess_per_act")

    settings = Settings(
        app_env="test",
        assessment_startup_recovery_enabled=False,
        assessment_periodic_recovery_enabled=True,
        assessment_periodic_recovery_interval_seconds=0.06,
        assessment_periodic_recovery_batch_size=10,
    )
    app = _build_test_app(db, settings=settings)
    service = FirestoreAssessmentService.from_settings(db=db, settings=settings)

    with TestClient(app) as client:
        now_ms = int(time.time() * 1000)

        # Seed expired PROCESSING job AFTER startup so only periodic recovery can catch it
        service.request_or_reuse_assessment(verified_uid="uid_alice", session_id="sess_per_exp")
        (
            db.collection(COLLECTION_USERS)
            .document("uid_alice")
            .collection(COLLECTION_REPORTS)
            .document("sess_per_exp")
            .update(
                {
                    "status": "PROCESSING",
                    "progressStage": "EVALUATING",
                    "attemptCount": 1,
                    "leaseOwner": "crashed_worker",
                    "leaseExpiresAt": now_ms - 30_000,
                }
            )
        )
        db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE).document("sess_per_exp").update(
            {"status": "PROCESSING", "attemptCount": 1, "leaseExpiresAt": now_ms - 30_000}
        )

        # Seed actively leased PROCESSING job AFTER startup (must NOT be stolen)
        service.request_or_reuse_assessment(verified_uid="uid_alice", session_id="sess_per_act")
        (
            db.collection(COLLECTION_USERS)
            .document("uid_alice")
            .collection(COLLECTION_REPORTS)
            .document("sess_per_act")
            .update(
                {
                    "status": "PROCESSING",
                    "progressStage": "EVALUATING",
                    "attemptCount": 1,
                    "leaseOwner": "active_worker_99",
                    "leaseExpiresAt": now_ms + 300_000,
                }
            )
        )
        db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE).document("sess_per_act").update(
            {"status": "PROCESSING", "attemptCount": 1, "leaseExpiresAt": now_ms + 300_000}
        )

        _wait_for_status(client, "sess_per_exp", "COMPLETED")
        active_doc = service.get_assessment_job(
            verified_uid="uid_alice", session_id="sess_per_act"
        )
        assert active_doc["status"] == "PROCESSING"
        assert active_doc["leaseOwner"] == "active_worker_99"
        assert active_doc["attemptCount"] == 1


def test_periodic_recovery_respects_batch_limit_tolerates_errors_and_prevents_overlap() -> None:
    seen_batch_sizes: list[int] = []
    call_count = 0
    block_first = threading.Event()
    in_first = threading.Event()

    class _MockManager:
        def recover_stale_jobs(
            self,
            batch_size: int = 25,
            cursor: str | None = None,
            *,
            include_fresh_pending: bool = False,
        ) -> RecoveryBatchSummary:
            nonlocal call_count
            call_count += 1
            seen_batch_sizes.append(batch_size)
            if call_count == 1:
                raise RuntimeError("Transient Firestore outage")
            if call_count == 2:
                in_first.set()
                block_first.wait(timeout=2.0)
            return RecoveryBatchSummary(
                scanned_count=batch_size,
                discovered_count=0,
                eligible_pending_count=0,
                eligible_expired_processing_count=0,
                failed_max_attempts_count=0,
                cleaned_terminal_count=0,
                dispatched_count=0,
                skipped_invalid_count=0,
                next_cursor=None,
                has_more=False,
            )

    recovery = PeriodicAssessmentRecovery(
        job_manager=_MockManager(),
        interval_seconds=1.0,
        batch_size=7,
    )

    # 1. Transient failure is logged and recorded without crashing or stopping future cycles
    assert recovery.run_once() is None
    assert recovery.error_count == 1
    assert recovery.completed_cycles == 0

    # 2. Overlapping cycle is skipped while an earlier cycle is active
    t = threading.Thread(target=recovery.run_once)
    t.start()
    assert in_first.wait(timeout=1.0)
    assert recovery.run_once() is None
    assert recovery.skipped_overlap_count == 1
    block_first.set()
    t.join(timeout=2.0)

    # 3. Subsequent cycle succeeds and batch_size limit (7) was strictly respected
    assert recovery.completed_cycles == 1
    assert seen_batch_sizes == [7, 7]


# ---------------------------------------------------------------------------
# 5. Mission 3.5.2b Cooperative Shutdown & Race-Prevention Tests
# ---------------------------------------------------------------------------


def test_periodic_recovery_cooperative_shutdown_waits_stops_between_pages_and_releases_lock() -> None:
    page_calls = 0
    in_page_1 = threading.Event()
    release_page_1 = threading.Event()

    class _PagedManager:
        def recover_stale_jobs(
            self,
            batch_size: int = 25,
            cursor: str | None = None,
            *,
            include_fresh_pending: bool = False,
        ) -> RecoveryBatchSummary:
            nonlocal page_calls
            page_calls += 1
            if page_calls == 1:
                in_page_1.set()
                release_page_1.wait(timeout=2.0)
            return RecoveryBatchSummary(
                scanned_count=1,
                discovered_count=0,
                eligible_pending_count=0,
                eligible_expired_processing_count=0,
                failed_max_attempts_count=0,
                cleaned_terminal_count=0,
                dispatched_count=0,
                skipped_invalid_count=0,
                next_cursor=f"cursor_{page_calls}",
                has_more=True,  # Would continue to page 2+ unless stop_flag stops it!
            )

    async def _run() -> None:
        recovery = PeriodicAssessmentRecovery(
            job_manager=_PagedManager(),
            interval_seconds=0.02,
            batch_size=5,
            max_pages_per_cycle=5,
        )
        await recovery.start()
        assert await asyncio.to_thread(in_page_1.wait, 1.0)
        assert recovery.is_cycle_active is True

        # Release page 1 shortly after stop() begins so stop() waits for page 1 to finish
        threading.Timer(0.05, release_page_1.set).start()
        clean = await recovery.stop(timeout_seconds=2.0)

        assert clean is True
        assert recovery.is_cycle_active is False
        assert page_calls == 1  # Stop flag prevented additional recovery pages
        # Cycle lock MUST be released after cooperative shutdown
        assert recovery._cycle_lock.acquire(blocking=False) is True
        recovery._cycle_lock.release()

    asyncio.run(_run())


def test_periodic_recovery_shutdown_timeout_does_not_claim_thread_terminated_and_rejects_late_dispatch() -> None:
    in_blocking_call = threading.Event()
    release_blocking_call = threading.Event()
    late_dispatch_result: list[bool] = []

    dispatcher = SingleWorkerAssessmentDispatcher(max_queue_size=4)
    dispatcher.start(executor=lambda _u, _s: {"status": "COMPLETED"})

    class _HungManager:
        def recover_stale_jobs(
            self,
            batch_size: int = 25,
            cursor: str | None = None,
            *,
            include_fresh_pending: bool = False,
        ) -> RecoveryBatchSummary:
            in_blocking_call.set()
            release_blocking_call.wait(timeout=2.0)
            # Simulate a late recovery thread attempting dispatch AFTER shutdown began
            late_dispatch_result.append(dispatcher.dispatch("uid_late", "sess_late"))
            return RecoveryBatchSummary(
                scanned_count=1,
                discovered_count=0,
                eligible_pending_count=0,
                eligible_expired_processing_count=0,
                failed_max_attempts_count=0,
                cleaned_terminal_count=0,
                dispatched_count=0,
                skipped_invalid_count=0,
                next_cursor=None,
                has_more=False,
            )

    async def _run() -> None:
        recovery = PeriodicAssessmentRecovery(
            job_manager=_HungManager(),
            interval_seconds=0.02,
            batch_size=5,
        )
        await recovery.start()
        assert await asyncio.to_thread(in_blocking_call.wait, 1.0)

        # Lifespan ordering: dispatcher stops accepting FIRST, then recovery stop times out
        dispatcher.stop_accepting()
        clean = await recovery.stop(timeout_seconds=0.06)

        # Timeout MUST return False and MUST NOT claim the underlying thread terminated
        assert clean is False
        assert recovery.is_cycle_active is True

        # Now unblock the hung thread; its late dispatch MUST be rejected and lock released
        release_blocking_call.set()
        assert await asyncio.to_thread(recovery._active_cycle_finished.wait, 2.0)
        assert recovery.is_cycle_active is False
        assert late_dispatch_result == [False]
        assert recovery._cycle_lock.acquire(blocking=False) is True
        recovery._cycle_lock.release()
        assert dispatcher.shutdown(timeout_seconds=2.0) is True

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. Mission 3.5.5a Real Lifespan Dependency Resolution & Fail-Fast Startup Tests
# ---------------------------------------------------------------------------


def test_lifespan_resolves_real_get_firestore_client_with_settings_without_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Exercises the real FastAPI lifespan path WITHOUT overriding `get_firestore_client`
    in `app.dependency_overrides` (the exact path that failed with TypeError in Uvicorn).
    """
    db = FakeTransactionalFirestore()
    _seed_completed_session(db, session_id="sess_real_life_001")
    received_settings: list[Settings] = []

    def _fake_ensure_firebase(settings: Settings):
        received_settings.append(settings)
        return object()

    monkeypatch.setattr(security_module, "ensure_firebase_initialized", _fake_ensure_firebase)
    monkeypatch.setattr(security_module.firestore, "client", lambda: db)

    app = create_app()
    # Intentionally DO NOT set app.dependency_overrides[get_firestore_client]
    assert get_firestore_client not in app.dependency_overrides

    with TestClient(app):
        assert len(received_settings) == 1
        assert isinstance(received_settings[0], Settings)
        assert app.state.assessment_dispatcher.is_running is True
        assert app.state.startup_recovery_summary is not None
        assert app.state.periodic_recovery is not None
        assert app.state.periodic_recovery.is_running is True

    # Shutdown cleanly stopped both periodic recovery and single worker
    assert app.state.periodic_recovery.is_running is False
    assert app.state.assessment_dispatcher.is_running is False


def test_lifespan_fails_fast_when_firestore_initialization_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _broken_firebase_init(_settings: Settings):
        raise RuntimeError("Simulated Firebase credential failure")

    monkeypatch.setattr(security_module, "ensure_firebase_initialized", _broken_firebase_init)

    app = create_app()
    assert get_firestore_client not in app.dependency_overrides

    with pytest.raises(RuntimeError, match="Simulated Firebase credential failure"):
        with TestClient(app):
            pass

    assert app.state.assessment_dispatcher.is_running is False
