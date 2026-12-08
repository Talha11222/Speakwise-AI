import logging
from collections.abc import Iterator
from typing import Any, Optional

import pytest
from fastapi import HTTPException, status
from fastapi.testclient import TestClient

from app.api.routes.conversation import (
    get_evidence_service,
    get_session_service,
    get_stt_service,
)
from app.core.config import Settings, get_settings
from app.core.security import VerifiedUser, get_firestore_client, verify_firebase_token
from app.main import create_app
from app.schemas.conversation import WordTimestampSchema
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
)
from app.services.stt_service import SttTranscriptionResult
from tests.conftest import FakeTransactionalFirestore, build_valid_wav_bytes


class _FakeSttService:
    def __init__(self) -> None:
        self.transcript = "I enjoy practicing English every morning."
        self.words = [
            WordTimestampSchema(word="I", start_sec=0.05, end_sec=0.15),
            WordTimestampSchema(word="enjoy", start_sec=0.18, end_sec=0.42),
            WordTimestampSchema(word="practicing", start_sec=0.45, end_sec=0.80),
            WordTimestampSchema(word="English", start_sec=0.82, end_sec=1.10),
        ]
        self.calls = 0

    def transcribe_wav_bytes(
        self, wav_bytes: bytes, fallback_duration_sec: float
    ) -> SttTranscriptionResult:
        self.calls += 1
        return SttTranscriptionResult(
            transcript=self.transcript,
            duration_sec=fallback_duration_sec,
            words=list(self.words),
        )


class _SpyEvidenceService(FirestoreEvidenceService):
    def __init__(self, db: Any) -> None:
        super().__init__(db)
        self.save_calls: list[str] = []
        self.raise_on_save: Optional[Exception] = None

    def save_turn_evidence(self, **kwargs: Any):
        self.save_calls.append(str(kwargs.get("client_turn_id")))
        if self.raise_on_save is not None:
            raise self.raise_on_save
        return super().save_turn_evidence(**kwargs)


def _seed_session(
    db: FakeTransactionalFirestore,
    *,
    uid: str = "uid_alice",
    session_id: str = "sess_stt_ev_001",
    status_val: str = "ACTIVE",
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
            "status": status_val,
            "turnCount": 0,
            "startedAt": 1_700_000_000_000,
            "updatedAt": 1_700_000_000_000,
            "endedAt": 0,
        }
    )


@pytest.fixture()
def stt_env() -> Iterator[tuple[TestClient, FakeTransactionalFirestore, _SpyEvidenceService, _FakeSttService]]:
    db = FakeTransactionalFirestore()
    _seed_session(db)
    settings = Settings(
        app_env="test",
        min_audio_upload_bytes=1024,
        max_audio_upload_bytes=5 * 1024 * 1024,
    )
    stt_service = _FakeSttService()
    evidence_service = _SpyEvidenceService(db)
    session_service = FirestoreSessionService(db=db)

    token_map = {
        "valid-alice": VerifiedUser(uid="uid_alice", email="alice@example.com"),
        "valid-bob": VerifiedUser(uid="uid_bob", email="bob@example.com"),
    }

    async def _fake_verify_token(
        authorization: Optional[str] = None,
    ) -> VerifiedUser:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing token")

    from fastapi import Header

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
    app.dependency_overrides[get_session_service] = lambda: session_service
    app.dependency_overrides[get_evidence_service] = lambda: evidence_service
    app.dependency_overrides[get_stt_service] = lambda: stt_service
    app.dependency_overrides[verify_firebase_token] = _verify_header

    with TestClient(app) as client:
        yield client, db, evidence_service, stt_service


def test_stt_without_client_turn_id_remains_backward_compatible_and_skips_evidence(
    stt_env,
) -> None:
    client, db, evidence_service, _ = stt_env
    wav = build_valid_wav_bytes(duration_sec=1.2)

    resp = client.post(
        "/api/v1/stt/transcribe",
        headers={"Authorization": "Bearer valid-alice"},
        data={"session_id": "sess_stt_ev_001"},
        files={"audio_file": ("utterance.wav", wav, "audio/wav")},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["session_id"] == "sess_stt_ev_001"
    assert body["transcript"] == "I enjoy practicing English every morning."
    assert len(body["words"]) == 4
    assert evidence_service.save_calls == []

    stored_docs = list(
        db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_SESSIONS)
        .document("sess_stt_ev_001")
        .collection(COLLECTION_TURN_EVIDENCE)
        .stream()
    )
    assert stored_docs == []


def test_stt_with_client_turn_id_extracts_and_persists_evidence_without_committing_turn(
    stt_env,
) -> None:
    client, db, evidence_service, _ = stt_env
    wav = build_valid_wav_bytes(duration_sec=1.2)

    resp = client.post(
        "/api/v1/stt/transcribe",
        headers={"Authorization": "Bearer valid-alice"},
        data={"session_id": "sess_stt_ev_001", "client_turn_id": "turn_stable_001"},
        files={"audio_file": ("utterance.wav", wav, "audio/wav")},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {"session_id", "transcript", "duration_sec", "words"}
    assert evidence_service.save_calls == ["turn_stable_001"]

    # Evidence persisted at users/{uid}/sessions/{sessionId}/turn_evidence/{clientTurnId}
    fetched = evidence_service.get_turn_evidence(
        verified_uid="uid_alice",
        session_id="sess_stt_ev_001",
        client_turn_id="turn_stable_001",
    )
    assert fetched is not None
    assert fetched.turn_id == "turn_stable_001"
    assert fetched.uid == "uid_alice"
    assert fetched.whisper_summary.timestamped_word_count == 4
    assert fetched.audio_summary is not None

    # STT must NOT create or commit a conversation turn
    turns = list(
        db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_SESSIONS)
        .document("sess_stt_ev_001")
        .collection(COLLECTION_TURNS)
        .stream()
    )
    assert turns == []


def test_stt_degrades_gracefully_when_evidence_persistence_fails(
    stt_env, caplog
) -> None:
    client, db, evidence_service, _ = stt_env
    evidence_service.raise_on_save = RuntimeError("Simulated Firestore write outage")
    wav = build_valid_wav_bytes(duration_sec=1.2)

    with caplog.at_level(logging.WARNING):
        resp = client.post(
            "/api/v1/stt/transcribe",
            headers={"Authorization": "Bearer valid-alice"},
            data={"session_id": "sess_stt_ev_001", "client_turn_id": "turn_fail_ev"},
            files={"audio_file": ("utterance.wav", wav, "audio/wav")},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["transcript"] == "I enjoy practicing English every morning."
    assert evidence_service.save_calls == ["turn_fail_ev"]

    # Safe diagnostic logged without leaking transcript or credentials
    joined_logs = " ".join(record.getMessage() for record in caplog.records)
    assert "turn_fail_ev" in joined_logs
    assert "RuntimeError" in joined_logs
    assert "I enjoy practicing English" not in joined_logs
    assert "valid-alice" not in joined_logs

    # Evidence remains missing so later evaluator recognizes MISSING state
    assert (
        evidence_service.get_turn_evidence(
            verified_uid="uid_alice",
            session_id="sess_stt_ev_001",
            client_turn_id="turn_fail_ev",
        )
        is None
    )


def test_stt_degrades_gracefully_when_evidence_extraction_raises(
    stt_env, monkeypatch
) -> None:
    client, _db, evidence_service, _ = stt_env
    wav = build_valid_wav_bytes(duration_sec=1.2)

    def _boom(**_kwargs: Any):
        raise RuntimeError("Unexpected extractor crash")

    monkeypatch.setattr("app.api.routes.conversation.extract_turn_evidence", _boom)

    resp = client.post(
        "/api/v1/stt/transcribe",
        headers={"Authorization": "Bearer valid-alice"},
        data={"session_id": "sess_stt_ev_001", "client_turn_id": "turn_extract_err"},
        files={"audio_file": ("utterance.wav", wav, "audio/wav")},
    )

    assert resp.status_code == 200
    assert resp.json()["transcript"] == "I enjoy practicing English every morning."
    assert evidence_service.save_calls == []


def test_stt_does_not_hide_auth_ownership_or_wav_validation_failures(stt_env) -> None:
    client, db, evidence_service, _ = stt_env
    wav = build_valid_wav_bytes(duration_sec=1.2)

    # 1. Missing auth -> 401
    r_unauth = client.post(
        "/api/v1/stt/transcribe",
        data={"session_id": "sess_stt_ev_001", "client_turn_id": "turn_unauth"},
        files={"audio_file": ("utterance.wav", wav, "audio/wav")},
    )
    assert r_unauth.status_code == 401

    # 2. Cross-user ownership failure -> 403
    r_forbidden = client.post(
        "/api/v1/stt/transcribe",
        headers={"Authorization": "Bearer valid-bob"},
        data={"session_id": "sess_stt_ev_001", "client_turn_id": "turn_bob"},
        files={"audio_file": ("utterance.wav", wav, "audio/wav")},
    )
    assert r_forbidden.status_code == 403

    # 3. Invalid WAV -> 400
    r_bad_wav = client.post(
        "/api/v1/stt/transcribe",
        headers={"Authorization": "Bearer valid-alice"},
        data={"session_id": "sess_stt_ev_001", "client_turn_id": "turn_bad_wav"},
        files={"audio_file": ("utterance.wav", b"not-a-valid-wav-file" * 100, "audio/wav")},
    )
    assert r_bad_wav.status_code == 400

    # 4. Unsafe client_turn_id -> 400
    r_bad_id = client.post(
        "/api/v1/stt/transcribe",
        headers={"Authorization": "Bearer valid-alice"},
        data={"session_id": "sess_stt_ev_001", "client_turn_id": "../evil"},
        files={"audio_file": ("utterance.wav", wav, "audio/wav")},
    )
    assert r_bad_id.status_code == 400

    assert evidence_service.save_calls == []


def test_stt_duplicate_client_turn_id_preserves_valid_committed_evidence(
    stt_env,
) -> None:
    client, db, evidence_service, stt_service = stt_env
    wav = build_valid_wav_bytes(duration_sec=1.5)

    # First STT upload persists initial evidence
    r1 = client.post(
        "/api/v1/stt/transcribe",
        headers={"Authorization": "Bearer valid-alice"},
        data={"session_id": "sess_stt_ev_001", "client_turn_id": "turn_committed_dup"},
        files={"audio_file": ("utterance.wav", wav, "audio/wav")},
    )
    assert r1.status_code == 200
    initial_ev = evidence_service.get_turn_evidence(
        verified_uid="uid_alice",
        session_id="sess_stt_ev_001",
        client_turn_id="turn_committed_dup",
    )
    assert initial_ev is not None
    assert initial_ev.extraction_status in ("COMPLETED", "PARTIAL")

    # Simulate the turn now being committed in Firestore
    (
        db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_SESSIONS)
        .document("sess_stt_ev_001")
        .collection(COLLECTION_TURNS)
        .document("turn_committed_dup")
        .set(
            {
                "turnId": "turn_committed_dup",
                "turnNumber": 1,
                "userTranscript": initial_ev.whisper_summary.words[0].word,
                "audioDurationSec": 1.5,
                "userCreatedAt": 1_700_000_005_000,
                "aiStatus": "COMPLETED",
            }
        )
    )

    # Second duplicate STT with different transcript must NOT overwrite committed valid evidence
    stt_service.transcript = "Completely different stale duplicate words"
    stt_service.words = [
        WordTimestampSchema(word="Completely", start_sec=0.1, end_sec=0.5),
    ]
    r2 = client.post(
        "/api/v1/stt/transcribe",
        headers={"Authorization": "Bearer valid-alice"},
        data={"session_id": "sess_stt_ev_001", "client_turn_id": "turn_committed_dup"},
        files={"audio_file": ("utterance.wav", wav, "audio/wav")},
    )
    assert r2.status_code == 200

    after_ev = evidence_service.get_turn_evidence(
        verified_uid="uid_alice",
        session_id="sess_stt_ev_001",
        client_turn_id="turn_committed_dup",
    )
    assert after_ev is not None
    assert after_ev.whisper_summary.timestamped_word_count == initial_ev.whisper_summary.timestamped_word_count
    assert after_ev.whisper_summary.words == initial_ev.whisper_summary.words
