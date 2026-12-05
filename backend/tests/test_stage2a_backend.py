import asyncio
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import httpx
import pytest
from fastapi import HTTPException, status
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.routes.conversation import (  # noqa: E402
    get_gemini_service,
    get_session_service,
    get_stt_service,
)
from app.core.config import Settings, get_settings  # noqa: E402
from app.core.security import VerifiedUser, get_firestore_client  # noqa: E402
from app.main import create_app  # noqa: E402
from app.schemas.conversation import WordTimestampSchema  # noqa: E402
from app.services.firestore_session_service import (  # noqa: E402
    FirestoreSessionService,
    TurnInFlightError,
)
from app.services.gemini_conversation_service import GeminiServiceError  # noqa: E402
from app.services.stt_service import SttTranscriptionResult  # noqa: E402
from app.services.topic_catalog import resolve_topic  # noqa: E402
from tests.conftest import FakeTransactionalFirestore, build_valid_wav_bytes  # noqa: E402


class FakeSttService:
    def __init__(self) -> None:
        self.next_transcript: str = "I really enjoy using technology to organize my university notes."
        self.next_error: Optional[HTTPException] = None
        self.call_count: int = 0

    def transcribe_wav_bytes(
        self, wav_bytes: bytes, fallback_duration_sec: float
    ) -> SttTranscriptionResult:
        self.call_count += 1
        if self.next_error is not None:
            raise self.next_error
        cleaned = self.next_transcript.strip()
        if not cleaned:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="No clear speech was detected.",
            )
        return SttTranscriptionResult(
            transcript=cleaned,
            duration_sec=fallback_duration_sec,
            words=[
                WordTimestampSchema(word="I", start_sec=0.05, end_sec=0.18),
                WordTimestampSchema(word="really", start_sec=0.20, end_sec=0.52),
            ],
        )


class FakeGeminiService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.opening_calls: int = 0
        self.turn_calls: int = 0
        self.last_history: list[tuple[str, str]] = []
        self.fail_with: Optional[GeminiServiceError] = None
        self.artificial_delay_sec: float = 0.0

    def generate_opening_question(
        self,
        topic_title: str,
        topic_description: str,
        learning_tier: str,
        speaking_goal: Optional[str] = None,
    ) -> str:
        with self._lock:
            self.opening_calls += 1
            err = self.fail_with
        if err is not None:
            raise err
        return f"Welcome! Let's talk about {topic_title}. How does it fit into your daily routine?"

    def generate_turn_reply(
        self,
        topic_title: str,
        topic_description: str,
        learning_tier: str,
        speaking_goal: Optional[str],
        prior_messages: list[tuple[str, str]],
        current_user_transcript: str,
    ) -> str:
        if self.artificial_delay_sec > 0:
            time.sleep(self.artificial_delay_sec)
        with self._lock:
            self.turn_calls += 1
            call_num = self.turn_calls
            self.last_history = list(prior_messages)
            err = self.fail_with
        if err is not None:
            raise err
        return (
            f"That is a thoughtful point about '{current_user_transcript[:30]}'. "
            f"(Reply #{call_num}) Could you share a specific example from this week?"
        )


TOKEN_MAP: dict[str, VerifiedUser] = {
    "valid-alice-token": VerifiedUser(uid="uid_alice", email="alice@example.com"),
    "valid-bob-token": VerifiedUser(uid="uid_bob", email="bob@example.com"),
}


@pytest.fixture()
def test_settings() -> Settings:
    return Settings(
        app_env="test",
        app_version="0.2.0",
        service_name="speakwise-ai-backend",
        gemini_model="gemini-3.5-flash-lite",
        groq_stt_model="whisper-large-v3-turbo",
        max_audio_upload_bytes=128 * 1024,  # 128 KB cap in tests for fast 413 checks
        min_audio_upload_bytes=512,
        pending_turn_stale_seconds=30,
    )


@pytest.fixture()
def fake_stt() -> FakeSttService:
    return FakeSttService()


@pytest.fixture()
def fake_gemini() -> FakeGeminiService:
    return FakeGeminiService()


@pytest.fixture()
def app_with_mocks(
    fake_db: FakeTransactionalFirestore,
    test_settings: Settings,
    fake_stt: FakeSttService,
    fake_gemini: FakeGeminiService,
    monkeypatch: pytest.MonkeyPatch,
):
    # Mock Firebase Admin init and verify_id_token inside app.core.security
    import app.core.security as security_mod
    from firebase_admin import auth as fb_auth

    monkeypatch.setattr(security_mod, "ensure_firebase_initialized", lambda _s: object())

    def _fake_verify_id_token(token: str, check_revoked: bool = True) -> dict[str, Any]:
        assert check_revoked is True
        if token == "expired-token":
            raise fb_auth.ExpiredIdTokenError("Expired", cause=None)
        if token == "revoked-token":
            raise fb_auth.RevokedIdTokenError("Revoked")
        user = TOKEN_MAP.get(token)
        if user is None:
            raise fb_auth.InvalidIdTokenError("Invalid token")
        return {"uid": user.uid, "email": user.email}

    monkeypatch.setattr(security_mod.firebase_auth, "verify_id_token", _fake_verify_id_token)

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_firestore_client] = lambda: fake_db
    app.dependency_overrides[get_session_service] = lambda: FirestoreSessionService(
        db=fake_db,
        pending_turn_stale_seconds=test_settings.pending_turn_stale_seconds,
    )
    app.dependency_overrides[get_stt_service] = lambda: fake_stt
    app.dependency_overrides[get_gemini_service] = lambda: fake_gemini
    return app


@pytest.fixture()
def client(app_with_mocks) -> Iterator[TestClient]:
    with TestClient(app_with_mocks) as test_client:
        yield test_client


def _auth_header(token: str = "valid-alice-token") -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _start_alice_session(client: TestClient, topic_id: str = "tech_in_daily_life") -> str:
    resp = client.post(
        "/api/v1/conversation/session/start",
        headers=_auth_header("valid-alice-token"),
        json={"topic_id": topic_id},
    )
    assert resp.status_code == 201
    return resp.json()["session"]["session_id"]


# ---------------------------------------------------------------------------
# 1. Health & Security Confidentiality Tests
# ---------------------------------------------------------------------------


def test_health_endpoint_returns_only_minimal_non_sensitive_fields(client: TestClient):
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {"status", "service", "version"}
    assert body["status"] == "ok"
    assert "gemini" not in str(body).lower()
    assert "firebase" not in str(body).lower()
    assert "key" not in str(body).lower()


# ---------------------------------------------------------------------------
# 2. Firebase Authentication Verification Tests
# ---------------------------------------------------------------------------


def test_missing_or_malformed_auth_headers_return_401(client: TestClient):
    assert client.get("/api/v1/topics").status_code == 401
    assert (
        client.get("/api/v1/topics", headers={"Authorization": "Basic abc"}).status_code
        == 401
    )
    assert (
        client.get("/api/v1/topics", headers={"Authorization": "Bearer   "}).status_code
        == 401
    )


@pytest.mark.parametrize("bad_token", ["invalid-token", "expired-token", "revoked-token"])
def test_invalid_expired_or_revoked_firebase_tokens_return_401(
    client: TestClient, bad_token: str
):
    resp = client.get("/api/v1/topics", headers=_auth_header(bad_token))
    assert resp.status_code == 401


def test_authenticated_topics_and_start_session_derive_uid_from_token(
    client: TestClient, fake_db: FakeTransactionalFirestore
):
    topics_resp = client.get("/api/v1/topics", headers=_auth_header("valid-alice-token"))
    assert topics_resp.status_code == 200
    assert len(topics_resp.json()["topics"]) >= 6

    start_resp = client.post(
        "/api/v1/conversation/session/start",
        headers=_auth_header("valid-alice-token"),
        json={"topic_id": "surprise_ai"},
    )
    assert start_resp.status_code == 201
    data = start_resp.json()
    session_id = data["session"]["session_id"]
    assert data["session"]["learning_tier"] == "DEVELOPING"
    assert data["opening_message"]["role"] == "assistant"
    assert data["opening_message"]["sequence_index"] == 0

    stored = (
        fake_db.collection("users")
        .document("uid_alice")
        .collection("sessions")
        .document(session_id)
        .get()
        .to_dict()
    )
    assert stored is not None
    assert stored["uid"] == "uid_alice"


# ---------------------------------------------------------------------------
# 3. Cross-User Ownership Isolation Tests
# ---------------------------------------------------------------------------


def test_user_cannot_transcribe_post_turn_or_end_another_users_session(
    client: TestClient,
):
    alice_session_id = _start_alice_session(client)
    wav_bytes = build_valid_wav_bytes(0.6)

    # Bob tries to transcribe against Alice's session -> 403
    stt_resp = client.post(
        "/api/v1/stt/transcribe",
        headers=_auth_header("valid-bob-token"),
        data={"session_id": alice_session_id},
        files={"audio_file": ("turn.wav", wav_bytes, "audio/wav")},
    )
    assert stt_resp.status_code == 403

    # Bob tries to submit a turn to Alice's session -> 403
    turn_resp = client.post(
        "/api/v1/conversation/turn",
        headers=_auth_header("valid-bob-token"),
        json={
            "session_id": alice_session_id,
            "client_turn_id": "turn_hijack_01",
            "user_transcript": "Trying to write into Alice's session.",
            "duration_sec": 2.0,
        },
    )
    assert turn_resp.status_code == 403

    # Bob tries to end Alice's session -> 403
    end_resp = client.post(
        f"/api/v1/conversation/session/{alice_session_id}/end",
        headers=_auth_header("valid-bob-token"),
    )
    assert end_resp.status_code == 403


def test_path_traversal_ids_are_rejected(client: TestClient):
    resp = client.post(
        "/api/v1/conversation/turn",
        headers=_auth_header("valid-alice-token"),
        json={
            "session_id": "../other_user/session1",
            "client_turn_id": "turn_valid_001",
            "user_transcript": "Hello there.",
        },
    )
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# 4. Audio Validation & STT Failure Handling Tests
# ---------------------------------------------------------------------------


def test_invalid_and_oversized_audio_uploads_rejected_before_stt(
    client: TestClient, fake_stt: FakeSttService
):
    session_id = _start_alice_session(client)

    # Empty upload -> 400
    r_empty = client.post(
        "/api/v1/stt/transcribe",
        headers=_auth_header("valid-alice-token"),
        data={"session_id": session_id},
        files={"audio_file": ("empty.wav", b"", "audio/wav")},
    )
    assert r_empty.status_code == 400

    # Non-WAV arbitrary text bytes -> 400
    r_text = client.post(
        "/api/v1/stt/transcribe",
        headers=_auth_header("valid-alice-token"),
        data={"session_id": session_id},
        files={"audio_file": ("fake.wav", b"NOT_A_RIFF_WAVE" * 80, "audio/wav")},
    )
    assert r_text.status_code == 400

    # Corrupted RIFF header without valid fmt/data chunks -> 400
    corrupted = b"RIFF" + (1000).to_bytes(4, "little") + b"WAVE" + (b"\x00" * 1000)
    r_corrupt = client.post(
        "/api/v1/stt/transcribe",
        headers=_auth_header("valid-alice-token"),
        data={"session_id": session_id},
        files={"audio_file": ("corrupt.wav", corrupted, "audio/wav")},
    )
    assert r_corrupt.status_code == 400

    # Oversized upload (> 128 KB test limit) -> 413
    oversized = b"RIFF" + (b"\x00" * (140 * 1024))
    r_large = client.post(
        "/api/v1/stt/transcribe",
        headers=_auth_header("valid-alice-token"),
        data={"session_id": session_id},
        files={"audio_file": ("huge.wav", oversized, "audio/wav")},
    )
    assert r_large.status_code == 413
    assert fake_stt.call_count == 0


def test_valid_wav_stt_and_upstream_stt_errors(
    client: TestClient, fake_stt: FakeSttService
):
    session_id = _start_alice_session(client)
    wav_bytes = build_valid_wav_bytes(0.75)

    ok_resp = client.post(
        "/api/v1/stt/transcribe",
        headers=_auth_header("valid-alice-token"),
        data={"session_id": session_id},
        files={"audio_file": ("turn.wav", wav_bytes, "audio/wav")},
    )
    assert ok_resp.status_code == 200
    assert "university notes" in ok_resp.json()["transcript"]
    assert len(ok_resp.json()["words"]) == 2

    # Empty / unintelligible Whisper output -> 422
    fake_stt.next_transcript = "   "
    empty_speech_resp = client.post(
        "/api/v1/stt/transcribe",
        headers=_auth_header("valid-alice-token"),
        data={"session_id": session_id},
        files={"audio_file": ("turn.wav", wav_bytes, "audio/wav")},
    )
    assert empty_speech_resp.status_code == 422

    # Upstream Groq 502 failure
    fake_stt.next_transcript = "Valid text"
    fake_stt.next_error = HTTPException(
        status_code=502, detail="Speech recognition service is temporarily unavailable."
    )
    err_resp = client.post(
        "/api/v1/stt/transcribe",
        headers=_auth_header("valid-alice-token"),
        data={"session_id": session_id},
        files={"audio_file": ("turn.wav", wav_bytes, "audio/wav")},
    )
    assert err_resp.status_code == 502


# ---------------------------------------------------------------------------
# 5. Two-Phase Persistence, Gemini Failure Recovery & Idempotency Tests
# ---------------------------------------------------------------------------


def test_gemini_failure_preserves_user_transcript_and_retry_recovers_without_duplicate(
    client: TestClient,
    fake_db: FakeTransactionalFirestore,
    fake_gemini: FakeGeminiService,
):
    session_id = _start_alice_session(client)

    # Simulate Gemini failing on first attempt
    fake_gemini.fail_with = GeminiServiceError(
        message="AI conversation partner is temporarily unavailable.",
        status_code=502,
        error_code="GEMINI_UPSTREAM_ERROR",
    )

    fail_resp = client.post(
        "/api/v1/conversation/turn",
        headers=_auth_header("valid-alice-token"),
        json={
            "session_id": session_id,
            "client_turn_id": "turn_uuid_0001",
            "user_transcript": "I practice English every evening with podcasts.",
            "duration_sec": 4.2,
        },
    )
    assert fail_resp.status_code == 502
    fail_json = fail_resp.json()
    assert fail_json["transcript_saved"] is True
    assert fail_json["turn_id"] == "turn_uuid_0001"
    assert fail_json["turn_number"] == 1

    # Verify user transcript is ALREADY persisted in Firestore in FAILED state
    turn_doc = (
        fake_db.collection("users")
        .document("uid_alice")
        .collection("sessions")
        .document(session_id)
        .collection("turns")
        .document("turn_uuid_0001")
        .get()
        .to_dict()
    )
    assert turn_doc is not None
    assert turn_doc["userTranscript"] == "I practice English every evening with podcasts."
    assert turn_doc["aiStatus"] == "FAILED"
    assert turn_doc["turnNumber"] == 1

    # Now Gemini recovers and Android retries with the EXACT SAME client_turn_id
    fake_gemini.fail_with = None
    retry_resp = client.post(
        "/api/v1/conversation/turn",
        headers=_auth_header("valid-alice-token"),
        json={
            "session_id": session_id,
            "client_turn_id": "turn_uuid_0001",
            "user_transcript": "I practice English every evening with podcasts.",
            "duration_sec": 4.2,
        },
    )
    assert retry_resp.status_code == 200
    retry_data = retry_resp.json()
    assert retry_data["turn_number"] == 1
    assert retry_data["turn_count"] == 1
    assert retry_data["idempotent_replay"] is False
    assert retry_data["ai_message"]["role"] == "assistant"

    # Re-sending the COMPLETED client_turn_id again must replay without calling Gemini again
    calls_before_replay = fake_gemini.turn_calls
    replay_resp = client.post(
        "/api/v1/conversation/turn",
        headers=_auth_header("valid-alice-token"),
        json={
            "session_id": session_id,
            "client_turn_id": "turn_uuid_0001",
            "user_transcript": "I practice English every evening with podcasts.",
            "duration_sec": 4.2,
        },
    )
    assert replay_resp.status_code == 200
    assert replay_resp.json()["idempotent_replay"] is True
    assert replay_resp.json()["ai_message"]["text"] == retry_data["ai_message"]["text"]
    assert fake_gemini.turn_calls == calls_before_replay


def test_multi_turn_history_and_end_session_lifecycle(
    client: TestClient, fake_gemini: FakeGeminiService
):
    session_id = _start_alice_session(client)

    r1 = client.post(
        "/api/v1/conversation/turn",
        headers=_auth_header("valid-alice-token"),
        json={
            "session_id": session_id,
            "client_turn_id": "turn_step_001",
            "user_transcript": "First turn about smartphones.",
            "duration_sec": 3.1,
        },
    )
    assert r1.status_code == 200
    assert r1.json()["turn_number"] == 1

    r2 = client.post(
        "/api/v1/conversation/turn",
        headers=_auth_header("valid-alice-token"),
        json={
            "session_id": session_id,
            "client_turn_id": "turn_step_002",
            "user_transcript": "Second turn about screen time balance.",
            "duration_sec": 4.5,
        },
    )
    assert r2.status_code == 200
    assert r2.json()["turn_number"] == 2
    assert r2.json()["turn_count"] == 2
    # Prior history passed to Turn 2 must include Turn 0 opening + Turn 1 user + Turn 1 AI
    assert len(fake_gemini.last_history) == 3
    assert fake_gemini.last_history[1] == ("user", "First turn about smartphones.")

    end_resp = client.post(
        f"/api/v1/conversation/session/{session_id}/end",
        headers=_auth_header("valid-alice-token"),
    )
    assert end_resp.status_code == 200
    assert end_resp.json()["session"]["status"] == "COMPLETED"
    assert end_resp.json()["session"]["ended_at"] > 0

    # New turns after session ended must return 409 Conflict
    r3 = client.post(
        "/api/v1/conversation/turn",
        headers=_auth_header("valid-alice-token"),
        json={
            "session_id": session_id,
            "client_turn_id": "turn_step_003",
            "user_transcript": "Late turn after ending.",
            "duration_sec": 2.0,
        },
    )
    assert r3.status_code == 409


# ---------------------------------------------------------------------------
# 6. Concurrency & Firestore Transaction Retry Tests
# ---------------------------------------------------------------------------


def test_concurrent_distinct_turns_allocate_unique_contiguous_turn_numbers(
    app_with_mocks,
    fake_db: FakeTransactionalFirestore,
):
    """Concurrent HTTP POST /conversation/turn requests via AsyncClient + ASGITransport."""
    num_workers = 6

    async def _run_concurrent_http() -> tuple[str, list[dict[str, Any]]]:
        transport = httpx.ASGITransport(app=app_with_mocks)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as async_client:
            start_resp = await async_client.post(
                "/api/v1/conversation/session/start",
                headers=_auth_header("valid-alice-token"),
                json={"topic_id": "tech_in_daily_life"},
            )
            assert start_resp.status_code == 201
            sid = start_resp.json()["session"]["session_id"]

            async def _post_one(idx: int) -> dict[str, Any]:
                resp = await async_client.post(
                    "/api/v1/conversation/turn",
                    headers=_auth_header("valid-alice-token"),
                    json={
                        "session_id": sid,
                        "client_turn_id": f"concurrent_turn_{idx:03d}",
                        "user_transcript": f"Concurrent spoken turn number {idx}.",
                        "duration_sec": 3.0,
                    },
                )
                assert resp.status_code == 200
                return resp.json()

            responses = await asyncio.gather(
                *(_post_one(i) for i in range(1, num_workers + 1))
            )
            return sid, list(responses)

    session_id, results = asyncio.run(_run_concurrent_http())

    allocated_numbers = sorted(r["turn_number"] for r in results)
    assert allocated_numbers == [1, 2, 3, 4, 5, 6]

    session_doc = (
        fake_db.collection("users")
        .document("uid_alice")
        .collection("sessions")
        .document(session_id)
        .get()
        .to_dict()
    )
    assert session_doc is not None
    assert session_doc["turnCount"] == num_workers


def test_concurrent_identical_client_turn_id_never_creates_duplicates(
    app_with_mocks,
    fake_db: FakeTransactionalFirestore,
    fake_gemini: FakeGeminiService,
):
    """Concurrent HTTP duplicate submissions via AsyncClient + ASGITransport."""
    fake_gemini.artificial_delay_sec = 0.08
    num_workers = 4

    async def _run_duplicate_http() -> tuple[str, list[int]]:
        transport = httpx.ASGITransport(app=app_with_mocks)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as async_client:
            start_resp = await async_client.post(
                "/api/v1/conversation/session/start",
                headers=_auth_header("valid-alice-token"),
                json={"topic_id": "tech_in_daily_life"},
            )
            assert start_resp.status_code == 201
            sid = start_resp.json()["session"]["session_id"]

            async def _post_dup() -> int:
                resp = await async_client.post(
                    "/api/v1/conversation/turn",
                    headers=_auth_header("valid-alice-token"),
                    json={
                        "session_id": sid,
                        "client_turn_id": "same_turn_uuid_999",
                        "user_transcript": "Double-tapped send button utterance.",
                        "duration_sec": 2.5,
                    },
                )
                return resp.status_code

            codes = await asyncio.gather(*(_post_dup() for _ in range(num_workers)))
            return sid, list(codes)

    session_id, statuses = asyncio.run(_run_duplicate_http())

    assert statuses.count(200) == 1
    assert statuses.count(409) == num_workers - 1
    assert fake_gemini.turn_calls == 1

    session_doc = (
        fake_db.collection("users")
        .document("uid_alice")
        .collection("sessions")
        .document(session_id)
        .get()
        .to_dict()
    )
    assert session_doc is not None
    assert session_doc["turnCount"] == 1


def test_service_multithreaded_distinct_turns_contention_allocates_unique_numbers(
    fake_db: FakeTransactionalFirestore,
):
    """Direct OS-thread contention on FirestoreSessionService transaction allocation."""
    service = FirestoreSessionService(db=fake_db, pending_turn_stale_seconds=30)
    topic = resolve_topic("tech_in_daily_life", "DEVELOPING", "seed")
    summary, _ = service.create_session_with_opening(
        verified_uid="uid_alice",
        topic=topic,
        learning_tier="DEVELOPING",
        opening_text="Opening question.",
    )
    session_id = summary.session_id

    num_threads = 8
    barrier = threading.Barrier(num_threads)

    def _worker(idx: int) -> int:
        barrier.wait(timeout=5.0)
        reservation = service.reserve_or_replay_user_turn(
            verified_uid="uid_alice",
            session_id=session_id,
            client_turn_id=f"mt_turn_{idx:03d}",
            user_transcript=f"Multithreaded utterance {idx}",
            duration_sec=2.0,
        )
        assert reservation.action == "GENERATE_AI_NEW"
        return int(reservation.turn_data["turnNumber"])

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        turn_numbers = sorted(pool.map(_worker, range(1, num_threads + 1)))

    assert turn_numbers == list(range(1, num_threads + 1))

    session_doc = (
        fake_db.collection("users")
        .document("uid_alice")
        .collection("sessions")
        .document(session_id)
        .get()
        .to_dict()
    )
    assert session_doc is not None
    assert session_doc["turnCount"] == num_threads


def test_service_multithreaded_identical_turn_id_contention_allows_only_one(
    fake_db: FakeTransactionalFirestore,
):
    """Direct OS-thread contention with identical client_turn_id allows only 1 winner."""
    service = FirestoreSessionService(db=fake_db, pending_turn_stale_seconds=30)
    topic = resolve_topic("tech_in_daily_life", "DEVELOPING", "seed")
    summary, _ = service.create_session_with_opening(
        verified_uid="uid_alice",
        topic=topic,
        learning_tier="DEVELOPING",
        opening_text="Opening question.",
    )
    session_id = summary.session_id

    num_threads = 6
    barrier = threading.Barrier(num_threads)

    def _worker(_idx: int) -> str:
        barrier.wait(timeout=5.0)
        try:
            res = service.reserve_or_replay_user_turn(
                verified_uid="uid_alice",
                session_id=session_id,
                client_turn_id="identical_mt_turn_01",
                user_transcript="Simultaneous identical submission.",
                duration_sec=2.5,
            )
            return res.action
        except TurnInFlightError:
            return "IN_FLIGHT_CONFLICT"

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        outcomes = list(pool.map(_worker, range(num_threads)))

    assert outcomes.count("GENERATE_AI_NEW") == 1
    assert outcomes.count("IN_FLIGHT_CONFLICT") == num_threads - 1

    session_doc = (
        fake_db.collection("users")
        .document("uid_alice")
        .collection("sessions")
        .document(session_id)
        .get()
        .to_dict()
    )
    assert session_doc is not None
    assert session_doc["turnCount"] == 1


def test_forced_transaction_retry_on_conflict_does_not_corrupt_turn_count(
    client: TestClient,
    fake_db: FakeTransactionalFirestore,
):
    session_id = _start_alice_session(client)

    # Deterministically abort the first 2 commit attempts to exercise transaction retry logic
    attempts_seen = {"count": 0}

    def _inject_two_conflicts(_attempt_num: int, _read_versions: dict[str, int]) -> bool:
        attempts_seen["count"] += 1
        return attempts_seen["count"] <= 2

    fake_db.conflict_hook = _inject_two_conflicts
    try:
        resp = client.post(
            "/api/v1/conversation/turn",
            headers=_auth_header("valid-alice-token"),
            json={
                "session_id": session_id,
                "client_turn_id": "retried_tx_turn_01",
                "user_transcript": "Testing transaction retry safety.",
                "duration_sec": 3.3,
            },
        )
    finally:
        fake_db.conflict_hook = None

    assert resp.status_code == 200
    assert attempts_seen["count"] == 3
    assert fake_db.aborted_commits_count >= 2
    assert resp.json()["turn_number"] == 1
    assert resp.json()["turn_count"] == 1
