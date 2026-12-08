from typing import Any

import pytest

from app.schemas.turn_evidence import (
    AudioAnalysisSummarySchema,
    EvidenceQualitySchema,
    ExtractionStatus,
    SanitizedWordTimestampSchema,
    TurnEvidenceDocumentSchema,
    TurnFluencyMetricsSchema,
    WhisperEvidenceSummarySchema,
)
from app.services.audio_evidence_extractor import extract_turn_evidence
from app.services.firestore_evidence_service import (
    COLLECTION_TURN_EVIDENCE,
    FirestoreEvidenceService,
)
from app.services.firestore_session_service import (
    COLLECTION_SESSION_OWNERS,
    COLLECTION_SESSIONS,
    COLLECTION_TURNS,
    COLLECTION_USERS,
    FirestoreSessionService,
    SessionClosedError,
    SessionNotFoundError,
    SessionOwnershipError,
)
from tests.conftest import FakeTransactionalFirestore, build_valid_wav_bytes


def _seed_active_session(
    db: FakeTransactionalFirestore,
    *,
    uid: str = "user_alpha",
    session_id: str = "sess_ev_001",
    status: str = "ACTIVE",
) -> None:
    db.collection(COLLECTION_SESSION_OWNERS).document(session_id).set(
        {"uid": uid, "sessionId": session_id}
    )
    db.collection(COLLECTION_USERS).document(uid).collection(COLLECTION_SESSIONS).document(
        session_id
    ).set(
        {
            "sessionId": session_id,
            "uid": uid,
            "topicId": "daily_routine",
            "topicTitle": "Daily Routine",
            "status": status,
            "turnCount": 0,
            "createdAt": 1_700_000_000_000,
            "updatedAt": 1_700_000_000_000,
        }
    )


def _seed_turn(
    db: FakeTransactionalFirestore,
    *,
    uid: str,
    session_id: str,
    turn_id: str,
    turn_number: int,
    transcript: str,
    user_created_at: int = 1_700_000_001_000,
    audio_duration_sec: float = 2.4,
    ai_status: str = "COMPLETED",
) -> None:
    (
        db.collection(COLLECTION_USERS)
        .document(uid)
        .collection(COLLECTION_SESSIONS)
        .document(session_id)
        .collection(COLLECTION_TURNS)
        .document(turn_id)
        .set(
            {
                "turnId": turn_id,
                "turnNumber": turn_number,
                "userTranscript": transcript,
                "audioDurationSec": audio_duration_sec,
                "userCreatedAt": user_created_at,
                "aiReply": "That sounds great!",
                "aiStatus": ai_status,
            }
        )
    )


def _build_evidence_doc(
    *,
    uid: str = "user_alpha",
    session_id: str = "sess_ev_001",
    turn_id: str = "turn_001",
    status: ExtractionStatus = "COMPLETED",
    confidence: float = 0.92,
    wpm: float | None = 135.0,
    created_at: int = 1_700_000_001_000,
) -> TurnEvidenceDocumentSchema:
    return TurnEvidenceDocumentSchema(
        session_id=session_id,
        turn_id=turn_id,
        uid=uid,
        extraction_status=status,
        created_at=created_at,
        updated_at=created_at,
        audio_summary=AudioAnalysisSummarySchema(
            sample_rate_hz=16000,
            channels=1,
            bits_per_sample=16,
            total_duration_sec=2.4,
            speech_duration_sec=1.9,
            silence_duration_sec=0.5,
            speech_ratio=0.79,
            speech_duration_reliable=True,
            rms_db=-16.5,
            noise_floor_db=-45.0,
            estimated_snr_db=28.5,
            clipping_ratio=0.0,
            acoustic_pause_count=1,
        ),
        whisper_summary=WhisperEvidenceSummarySchema(
            word_count=5,
            timestamped_word_count=5,
            duration_sec=2.4,
            words=[
                SanitizedWordTimestampSchema(word="I", start_sec=0.1, end_sec=0.3),
                SanitizedWordTimestampSchema(word="wake", start_sec=0.35, end_sec=0.7),
                SanitizedWordTimestampSchema(word="up", start_sec=0.72, end_sec=0.95),
                SanitizedWordTimestampSchema(word="early", start_sec=1.0, end_sec=1.45),
                SanitizedWordTimestampSchema(word="today", start_sec=1.5, end_sec=2.0),
            ],
        ),
        fluency_metrics=TurnFluencyMetricsSchema(
            wpm=wpm,
            lexical_pause_count=1,
            pauses_per_minute=25.0,
            mean_pause_duration_sec=0.3,
            max_pause_duration_sec=0.3,
            long_pause_count=0,
            mean_length_of_run=5.0,
            filler_count=0,
            filler_rate_per_100_words=0.0,
            immediate_repetition_count=0,
            articulation_rate_wpm=157.89,
            whisper_derived_metrics=["wpm", "lexical_pause_count"],
            audio_derived_metrics=["articulation_rate_wpm"],
            unavailable_metrics=[],
        ),
        quality=EvidenceQualitySchema(
            confidence=confidence,
            flags=[],
            error_code="EXTRACTION_FAILED" if status == "FAILED" else None,
        ),
    )


def test_save_and_get_turn_evidence_persists_compact_sanitized_doc() -> None:
    db = FakeTransactionalFirestore()
    _seed_active_session(db)
    service = FirestoreEvidenceService(db)

    wav_bytes = build_valid_wav_bytes(duration_sec=1.2)
    extracted = extract_turn_evidence(
        session_id="sess_ev_001",
        turn_id="turn_001",
        uid="user_alpha",
        wav_bytes=wav_bytes,
        transcript="I enjoy morning walks",
        duration_sec=1.2,
        words=[
            {"word": "I", "start": 0.1, "end": 0.25},
            {"word": "enjoy", "start": 0.3, "end": 0.55},
            {"word": "morning", "start": 0.6, "end": 0.85},
            {"word": "walks", "start": 0.9, "end": 1.1},
        ],
    )

    save_result = service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_ev_001",
        client_turn_id="turn_001",
        evidence=extracted,
    )

    assert save_result.action == "CREATED"
    assert save_result.written is True
    assert save_result.evidence.turn_id == "turn_001"

    # Verify exact Firestore path and compact sanitized payload (no raw bytes/frames)
    stored_snap = (
        db.collection(COLLECTION_USERS)
        .document("user_alpha")
        .collection(COLLECTION_SESSIONS)
        .document("sess_ev_001")
        .collection(COLLECTION_TURN_EVIDENCE)
        .document("turn_001")
        .get()
    )
    assert stored_snap.exists
    raw_doc: dict[str, Any] = stored_snap.to_dict() or {}
    assert "audio_bytes" not in raw_doc
    assert "raw_audio" not in raw_doc
    assert "frames" not in raw_doc
    assert raw_doc["schema_version"] == "1.0"
    assert len(raw_doc["whisper_summary"]["words"]) == 4

    fetched = service.get_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_ev_001",
        client_turn_id="turn_001",
    )
    assert fetched is not None
    assert fetched.turn_id == "turn_001"
    assert fetched.uid == "user_alpha"
    assert fetched.whisper_summary.word_count == 4


def test_duplicate_pre_commit_upsert_preserves_created_at_and_single_doc() -> None:
    db = FakeTransactionalFirestore()
    _seed_active_session(db)
    service = FirestoreEvidenceService(db)

    first = _build_evidence_doc(turn_id="turn_dup", wpm=120.0, created_at=1_700_000_001_000)
    res1 = service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_ev_001",
        client_turn_id="turn_dup",
        evidence=first,
    )
    assert res1.action == "CREATED"
    assert res1.written is True

    second = _build_evidence_doc(turn_id="turn_dup", wpm=140.0, created_at=1_700_000_009_000)
    res2 = service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_ev_001",
        client_turn_id="turn_dup",
        evidence=second,
    )
    assert res2.action == "UPDATED_PRE_COMMIT"
    assert res2.written is True
    assert res2.evidence.created_at == res1.evidence.created_at
    assert res2.evidence.fluency_metrics.wpm == 140.0

    all_docs = list(
        db.collection(COLLECTION_USERS)
        .document("user_alpha")
        .collection(COLLECTION_SESSIONS)
        .document("sess_ev_001")
        .collection(COLLECTION_TURN_EVIDENCE)
        .stream()
    )
    assert len(all_docs) == 1


def test_dual_ownership_and_session_state_enforcement() -> None:
    db = FakeTransactionalFirestore()
    _seed_active_session(db, uid="user_alpha", session_id="sess_ev_001")
    service = FirestoreEvidenceService(db)

    # 1. Cross-user access blocked via session_owners/{sessionId}
    other_ev = _build_evidence_doc(uid="user_beta", session_id="sess_ev_001", turn_id="turn_1")
    with pytest.raises(SessionOwnershipError):
        service.save_turn_evidence(
            verified_uid="user_beta",
            session_id="sess_ev_001",
            client_turn_id="turn_1",
            evidence=other_ev,
        )
    with pytest.raises(SessionOwnershipError):
        service.get_turn_evidence(
            verified_uid="user_beta",
            session_id="sess_ev_001",
            client_turn_id="turn_1",
        )
    with pytest.raises(SessionOwnershipError):
        service.load_committed_turn_evidence(
            verified_uid="user_beta",
            session_id="sess_ev_001",
        )

    # 2. Cross-user access blocked via session doc uid mismatch even if owner doc absent
    db.collection(COLLECTION_USERS).document("user_beta").collection(COLLECTION_SESSIONS).document(
        "sess_mismatch"
    ).set({"sessionId": "sess_mismatch", "uid": "user_alpha", "status": "ACTIVE"})
    with pytest.raises(SessionOwnershipError):
        service.get_turn_evidence(
            verified_uid="user_beta",
            session_id="sess_mismatch",
            client_turn_id="turn_1",
        )

    # 3. Missing session raises SessionNotFoundError
    missing_ev = _build_evidence_doc(uid="user_alpha", session_id="sess_missing", turn_id="turn_1")
    with pytest.raises(SessionNotFoundError):
        service.save_turn_evidence(
            verified_uid="user_alpha",
            session_id="sess_missing",
            client_turn_id="turn_1",
            evidence=missing_ev,
        )

    # 4. Mismatched identifiers between arguments and payload rejected
    mismatched_ev = _build_evidence_doc(uid="user_alpha", session_id="sess_ev_001", turn_id="turn_2")
    with pytest.raises(ValueError):
        service.save_turn_evidence(
            verified_uid="user_alpha",
            session_id="sess_ev_001",
            client_turn_id="turn_1",
            evidence=mismatched_ev,
        )

    # 5. Closed session rejects writes with SessionClosedError, allows reads
    _seed_active_session(db, uid="user_alpha", session_id="sess_closed", status="COMPLETED")
    closed_ev = _build_evidence_doc(uid="user_alpha", session_id="sess_closed", turn_id="turn_1")
    with pytest.raises(SessionClosedError):
        service.save_turn_evidence(
            verified_uid="user_alpha",
            session_id="sess_closed",
            client_turn_id="turn_1",
            evidence=closed_ev,
        )
    loaded_closed = service.load_committed_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_closed",
    )
    assert loaded_closed.session_status == "COMPLETED"
    assert loaded_closed.committed_turns == []


@pytest.mark.parametrize("existing_status", ["COMPLETED", "PARTIAL"])
def test_committed_turn_preserves_valid_evidence_against_stale_duplicate(
    existing_status: ExtractionStatus,
) -> None:
    db = FakeTransactionalFirestore()
    _seed_active_session(db)
    service = FirestoreEvidenceService(db)

    # Pre-commit evidence written first
    original = _build_evidence_doc(
        turn_id="turn_commit",
        status=existing_status,
        confidence=0.88 if existing_status == "COMPLETED" else 0.70,
        wpm=130.0,
    )
    res_create = service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_ev_001",
        client_turn_id="turn_commit",
        evidence=original,
    )
    assert res_create.action == "CREATED"

    # Turn is now committed in Firestore
    _seed_turn(
        db,
        uid="user_alpha",
        session_id="sess_ev_001",
        turn_id="turn_commit",
        turn_number=1,
        transcript="I wake up early today",
    )

    # Stale duplicate STT attempts to overwrite with different WPM
    stale_dup = _build_evidence_doc(
        turn_id="turn_commit",
        status="COMPLETED",
        confidence=0.50,
        wpm=80.0,
    )
    res_dup = service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_ev_001",
        client_turn_id="turn_commit",
        evidence=stale_dup,
    )
    assert res_dup.action == "PRESERVED_COMMITTED"
    assert res_dup.written is False
    assert res_dup.evidence.fluency_metrics.wpm == 130.0
    assert res_dup.evidence.extraction_status == existing_status

    # Confirm persisted document remained untouched
    fetched = service.get_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_ev_001",
        client_turn_id="turn_commit",
    )
    assert fetched is not None
    assert fetched.fluency_metrics.wpm == 130.0


def test_committed_turn_allows_retry_when_prior_evidence_failed_or_missing() -> None:
    db = FakeTransactionalFirestore()
    _seed_active_session(db)
    service = FirestoreEvidenceService(db)

    # Case A: Prior evidence was FAILED, then turn committed, then retry succeeds
    failed_ev = _build_evidence_doc(
        turn_id="turn_failed_retry",
        status="FAILED",
        confidence=0.0,
        wpm=None,
    )
    service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_ev_001",
        client_turn_id="turn_failed_retry",
        evidence=failed_ev,
    )
    _seed_turn(
        db,
        uid="user_alpha",
        session_id="sess_ev_001",
        turn_id="turn_failed_retry",
        turn_number=1,
        transcript="Retry turn one",
    )

    recovered_ev = _build_evidence_doc(
        turn_id="turn_failed_retry",
        status="COMPLETED",
        confidence=0.91,
        wpm=142.0,
    )
    res_overwrite = service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_ev_001",
        client_turn_id="turn_failed_retry",
        evidence=recovered_ev,
    )
    assert res_overwrite.action == "OVERWROTE_FAILED"
    assert res_overwrite.written is True
    assert res_overwrite.evidence.extraction_status == "COMPLETED"
    assert res_overwrite.evidence.fluency_metrics.wpm == 142.0

    # Case B: Turn committed without prior evidence, then evidence is backfilled
    _seed_turn(
        db,
        uid="user_alpha",
        session_id="sess_ev_001",
        turn_id="turn_missing_backfill",
        turn_number=2,
        transcript="Backfill turn two",
    )
    backfill_ev = _build_evidence_doc(
        turn_id="turn_missing_backfill",
        status="COMPLETED",
        confidence=0.90,
        wpm=138.0,
    )
    res_backfill = service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_ev_001",
        client_turn_id="turn_missing_backfill",
        evidence=backfill_ev,
    )
    assert res_backfill.action == "CREATED_FOR_COMMITTED_TURN"
    assert res_backfill.written is True


def test_load_committed_turn_evidence_orders_joins_and_handles_orphans_missing_malformed() -> None:
    db = FakeTransactionalFirestore()
    _seed_active_session(db)
    service = FirestoreEvidenceService(db)

    # Seed opening turn (turnNumber == 0) which must be excluded
    _seed_turn(
        db,
        uid="user_alpha",
        session_id="sess_ev_001",
        turn_id="opening",
        turn_number=0,
        transcript="",
    )
    # Seed committed turns out of order
    _seed_turn(
        db,
        uid="user_alpha",
        session_id="sess_ev_001",
        turn_id="turn_003",
        turn_number=3,
        transcript="Third committed turn",
        user_created_at=1_700_000_003_000,
    )
    _seed_turn(
        db,
        uid="user_alpha",
        session_id="sess_ev_001",
        turn_id="turn_001",
        turn_number=1,
        transcript="First committed turn",
        user_created_at=1_700_000_001_000,
    )
    _seed_turn(
        db,
        uid="user_alpha",
        session_id="sess_ev_001",
        turn_id="turn_002",
        turn_number=2,
        transcript="Second committed turn",
        user_created_at=1_700_000_002_000,
    )

    # Valid evidence for turn_001
    service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_ev_001",
        client_turn_id="turn_001",
        evidence=_build_evidence_doc(turn_id="turn_001", wpm=125.0),
    )
    # No evidence for turn_002 -> MISSING
    # Malformed evidence for turn_003 -> MALFORMED
    (
        db.collection(COLLECTION_USERS)
        .document("user_alpha")
        .collection(COLLECTION_SESSIONS)
        .document("sess_ev_001")
        .collection(COLLECTION_TURN_EVIDENCE)
        .document("turn_003")
        .set({"corrupt": True, "turn_id": "turn_003"})
    )
    # Orphan evidence with no committed turn -> excluded & counted
    service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_ev_001",
        client_turn_id="turn_orphan_cancelled",
        evidence=_build_evidence_doc(turn_id="turn_orphan_cancelled", wpm=99.0),
    )

    # End the session to confirm assessment-time retrieval works on COMPLETED sessions
    session_service = FirestoreSessionService(db)
    session_service.end_session(verified_uid="user_alpha", session_id="sess_ev_001")

    result = service.load_committed_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_ev_001",
    )

    assert result.session_id == "sess_ev_001"
    assert result.uid == "user_alpha"
    assert result.session_status == "COMPLETED"
    assert result.orphan_evidence_count == 1
    assert result.missing_evidence_count == 1
    assert result.malformed_evidence_count == 1

    assert [t.turn_id for t in result.committed_turns] == [
        "turn_001",
        "turn_002",
        "turn_003",
    ]
    assert [t.turn_number for t in result.committed_turns] == [1, 2, 3]

    t1, t2, t3 = result.committed_turns
    assert t1.evidence_state == "PRESENT"
    assert t1.evidence is not None
    assert t1.evidence.fluency_metrics.wpm == 125.0

    assert t2.evidence_state == "MISSING"
    assert t2.evidence is None

    assert t3.evidence_state == "MALFORMED"
    assert t3.evidence is None


def test_save_turn_evidence_handles_transactional_occ_retry_safely() -> None:
    db = FakeTransactionalFirestore()
    _seed_active_session(db)
    service = FirestoreEvidenceService(db)

    # Force a single OCC conflict on attempt 1 so @firestore.transactional retries
    db.conflict_hook = lambda attempt, _read_versions: attempt == 1

    res = service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_ev_001",
        client_turn_id="turn_occ_retry",
        evidence=_build_evidence_doc(turn_id="turn_occ_retry", wpm=150.0),
    )

    assert db.aborted_commits_count == 1
    assert res.action == "CREATED"
    assert res.written is True
    fetched = service.get_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_ev_001",
        client_turn_id="turn_occ_retry",
    )
    assert fetched is not None
    assert fetched.fluency_metrics.wpm == 150.0


def test_strict_dual_ownership_rejects_missing_owner_and_missing_session_docs() -> None:
    db = FakeTransactionalFirestore()
    service = FirestoreEvidenceService(db)

    # 1. Missing session_owners/{sessionId} + matching users/{uid}/sessions/{sessionId} -> rejected
    db.collection(COLLECTION_USERS).document("user_alpha").collection(COLLECTION_SESSIONS).document(
        "sess_no_owner"
    ).set({"sessionId": "sess_no_owner", "uid": "user_alpha", "status": "ACTIVE"})
    ev_no_owner = _build_evidence_doc(
        uid="user_alpha", session_id="sess_no_owner", turn_id="turn_1"
    )
    with pytest.raises(SessionOwnershipError):
        service.save_turn_evidence(
            verified_uid="user_alpha",
            session_id="sess_no_owner",
            client_turn_id="turn_1",
            evidence=ev_no_owner,
        )
    with pytest.raises(SessionOwnershipError):
        service.get_turn_evidence(
            verified_uid="user_alpha",
            session_id="sess_no_owner",
            client_turn_id="turn_1",
        )
    with pytest.raises(SessionOwnershipError):
        service.load_committed_turn_evidence(
            verified_uid="user_alpha",
            session_id="sess_no_owner",
        )

    # 2. Existing owner doc matching UID + missing users/{uid}/sessions/{sessionId} -> SessionNotFoundError
    db.collection(COLLECTION_SESSION_OWNERS).document("sess_no_user_doc").set(
        {"uid": "user_alpha", "sessionId": "sess_no_user_doc"}
    )
    ev_no_user_doc = _build_evidence_doc(
        uid="user_alpha", session_id="sess_no_user_doc", turn_id="turn_1"
    )
    with pytest.raises(SessionNotFoundError):
        service.save_turn_evidence(
            verified_uid="user_alpha",
            session_id="sess_no_user_doc",
            client_turn_id="turn_1",
            evidence=ev_no_user_doc,
        )
    with pytest.raises(SessionNotFoundError):
        service.get_turn_evidence(
            verified_uid="user_alpha",
            session_id="sess_no_user_doc",
            client_turn_id="turn_1",
        )

    # 3. Existing owner doc matching UID + session doc with mismatched embedded UID -> SessionOwnershipError
    db.collection(COLLECTION_SESSION_OWNERS).document("sess_bad_embedded_uid").set(
        {"uid": "user_alpha", "sessionId": "sess_bad_embedded_uid"}
    )
    db.collection(COLLECTION_USERS).document("user_alpha").collection(COLLECTION_SESSIONS).document(
        "sess_bad_embedded_uid"
    ).set({"sessionId": "sess_bad_embedded_uid", "uid": "user_beta", "status": "ACTIVE"})
    with pytest.raises(SessionOwnershipError):
        service.get_turn_evidence(
            verified_uid="user_alpha",
            session_id="sess_bad_embedded_uid",
            client_turn_id="turn_1",
        )

    # 4. Both documents exist and match -> allowed
    _seed_active_session(db, uid="user_alpha", session_id="sess_both_valid", status="ACTIVE")
    valid_ev = _build_evidence_doc(
        uid="user_alpha", session_id="sess_both_valid", turn_id="turn_1"
    )
    res = service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_both_valid",
        client_turn_id="turn_1",
        evidence=valid_ev,
    )
    assert res.action == "CREATED"
    assert res.written is True


def test_completed_session_allows_committed_turn_recovery_and_blocks_uncommitted() -> None:
    db = FakeTransactionalFirestore()
    _seed_active_session(db, uid="user_alpha", session_id="sess_comp_rec", status="ACTIVE")
    service = FirestoreEvidenceService(db)

    # Commit turn_missing (no prior evidence) and turn_failed (prior FAILED evidence)
    _seed_turn(
        db,
        uid="user_alpha",
        session_id="sess_comp_rec",
        turn_id="turn_missing",
        turn_number=1,
        transcript="Committed turn without evidence",
    )
    _seed_turn(
        db,
        uid="user_alpha",
        session_id="sess_comp_rec",
        turn_id="turn_failed",
        turn_number=2,
        transcript="Committed turn with failed evidence",
    )
    service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_comp_rec",
        client_turn_id="turn_failed",
        evidence=_build_evidence_doc(
            session_id="sess_comp_rec",
            turn_id="turn_failed",
            status="FAILED",
            confidence=0.0,
            wpm=None,
        ),
    )

    # End the session -> status is now COMPLETED
    session_service = FirestoreSessionService(db)
    session_service.end_session(verified_uid="user_alpha", session_id="sess_comp_rec")

    # 1. COMPLETED + committed turn + missing evidence -> allowed recovery
    res_missing = service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_comp_rec",
        client_turn_id="turn_missing",
        evidence=_build_evidence_doc(
            session_id="sess_comp_rec",
            turn_id="turn_missing",
            status="COMPLETED",
            confidence=0.90,
            wpm=132.0,
        ),
    )
    assert res_missing.action == "CREATED_FOR_COMMITTED_TURN"
    assert res_missing.written is True
    assert res_missing.evidence.fluency_metrics.wpm == 132.0

    # 2. COMPLETED + committed turn + FAILED evidence -> allowed recovery
    res_failed = service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_comp_rec",
        client_turn_id="turn_failed",
        evidence=_build_evidence_doc(
            session_id="sess_comp_rec",
            turn_id="turn_failed",
            status="COMPLETED",
            confidence=0.91,
            wpm=145.0,
        ),
    )
    assert res_failed.action == "OVERWROTE_FAILED"
    assert res_failed.written is True
    assert res_failed.evidence.fluency_metrics.wpm == 145.0

    # 3. COMPLETED + uncommitted turn -> still rejected
    with pytest.raises(SessionClosedError):
        service.save_turn_evidence(
            verified_uid="user_alpha",
            session_id="sess_comp_rec",
            client_turn_id="turn_uncommitted",
            evidence=_build_evidence_doc(
                session_id="sess_comp_rec",
                turn_id="turn_uncommitted",
                status="COMPLETED",
                wpm=120.0,
            ),
        )


@pytest.mark.parametrize("existing_status", ["COMPLETED", "PARTIAL"])
def test_completed_session_preserves_valid_committed_evidence_idempotently(
    existing_status: ExtractionStatus,
) -> None:
    db = FakeTransactionalFirestore()
    _seed_active_session(db, uid="user_alpha", session_id="sess_comp_idem", status="ACTIVE")
    service = FirestoreEvidenceService(db)

    _seed_turn(
        db,
        uid="user_alpha",
        session_id="sess_comp_idem",
        turn_id="turn_valid",
        turn_number=1,
        transcript="Valid committed turn",
    )
    service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_comp_idem",
        client_turn_id="turn_valid",
        evidence=_build_evidence_doc(
            session_id="sess_comp_idem",
            turn_id="turn_valid",
            status=existing_status,
            confidence=0.89 if existing_status == "COMPLETED" else 0.72,
            wpm=136.0,
        ),
    )

    session_service = FirestoreSessionService(db)
    session_service.end_session(verified_uid="user_alpha", session_id="sess_comp_idem")

    # Stale duplicate after completion returns PRESERVED_COMMITTED without overwriting
    res_dup = service.save_turn_evidence(
        verified_uid="user_alpha",
        session_id="sess_comp_idem",
        client_turn_id="turn_valid",
        evidence=_build_evidence_doc(
            session_id="sess_comp_idem",
            turn_id="turn_valid",
            status="COMPLETED",
            confidence=0.40,
            wpm=70.0,
        ),
    )
    assert res_dup.action == "PRESERVED_COMMITTED"
    assert res_dup.written is False
    assert res_dup.evidence.extraction_status == existing_status
    assert res_dup.evidence.fluency_metrics.wpm == 136.0


def test_invalid_closed_session_status_rejects_even_committed_turn() -> None:
    db = FakeTransactionalFirestore()
    _seed_active_session(db, uid="user_alpha", session_id="sess_archived", status="ARCHIVED")
    _seed_turn(
        db,
        uid="user_alpha",
        session_id="sess_archived",
        turn_id="turn_1",
        turn_number=1,
        transcript="Archived turn",
    )
    service = FirestoreEvidenceService(db)

    with pytest.raises(SessionClosedError):
        service.save_turn_evidence(
            verified_uid="user_alpha",
            session_id="sess_archived",
            client_turn_id="turn_1",
            evidence=_build_evidence_doc(
                session_id="sess_archived",
                turn_id="turn_1",
                status="COMPLETED",
            ),
        )
