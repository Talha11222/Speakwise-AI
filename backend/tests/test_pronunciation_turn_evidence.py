import asyncio
import math
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app.api.routes import conversation as conv_route
from app.api.routes.conversation import (
    _map_pronunciation_result_to_schema,
    get_evidence_service,
    get_session_service,
    get_stt_service,
)
from app.core.config import Settings, get_settings
from app.core.security import VerifiedUser, verify_firebase_token
from app.main import create_app
from app.schemas.conversation import WordTimestampSchema
from app.schemas.turn_evidence import (
    AudioAnalysisSummarySchema,
    EvidenceQualitySchema,
    PronunciationBoundaryIssueSchema,
    PronunciationPhoneIssueSchema,
    TurnEvidenceDocumentSchema,
    TurnFluencyMetricsSchema,
    TurnPronunciationMetricsSchema,
    WhisperEvidenceSummarySchema,
)
from app.services.firestore_evidence_service import (
    COLLECTION_TURN_EVIDENCE,
    FirestoreEvidenceService,
)
from app.services.firestore_session_service import (
    COLLECTION_SESSION_OWNERS,
    COLLECTION_SESSIONS,
    COLLECTION_USERS,
    FirestoreSessionService,
)
from app.services.pronunciation_inference import (
    BoundaryPrediction,
    PhonePrediction,
    PronunciationInferenceResult,
)
from app.services.stt_service import SttTranscriptionResult
from tests.conftest import FakeTransactionalFirestore, build_valid_wav_bytes


class _FakeSttService:
    def __init__(self, transcript: str = "We call it bear.") -> None:
        self.transcript = transcript
        self.words = (
            [
                WordTimestampSchema(word="We", start_sec=0.05, end_sec=0.20),
                WordTimestampSchema(word="call", start_sec=0.22, end_sec=0.45),
                WordTimestampSchema(word="it", start_sec=0.48, end_sec=0.60),
                WordTimestampSchema(word="bear", start_sec=0.62, end_sec=0.95),
            ]
            if transcript.strip()
            else []
        )

    def transcribe_wav_bytes(
        self, wav_bytes: bytes, fallback_duration_sec: float
    ) -> SttTranscriptionResult:
        return SttTranscriptionResult(
            transcript=self.transcript,
            duration_sec=fallback_duration_sec,
            words=list(self.words),
        )


def _seed_active_session(
    db: FakeTransactionalFirestore, *, uid: str = "user_0001", session_id: str = "sess_0001"
) -> None:
    db.collection(COLLECTION_SESSION_OWNERS).document(session_id).set({"uid": uid})
    (
        db.collection(COLLECTION_USERS)
        .document(uid)
        .collection(COLLECTION_SESSIONS)
        .document(session_id)
        .set({"sessionId": session_id, "uid": uid, "status": "ACTIVE"})
    )


def _build_client(
    db: FakeTransactionalFirestore, settings: Settings, stt: _FakeSttService
) -> TestClient:
    app = create_app()
    app.dependency_overrides[verify_firebase_token] = lambda: VerifiedUser(
        uid="user_0001", email="u1@example.com"
    )
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_session_service] = lambda: FirestoreSessionService(db=db)
    app.dependency_overrides[get_evidence_service] = lambda: FirestoreEvidenceService(db=db)
    app.dependency_overrides[get_stt_service] = lambda: stt
    return TestClient(app)


def _make_base_evidence_doc(pron_metrics: Any = None) -> TurnEvidenceDocumentSchema:
    return TurnEvidenceDocumentSchema(
        session_id="sess_0001",
        turn_id="turn_0001",
        uid="user_0001",
        extraction_status="COMPLETED",
        created_at=1000,
        updated_at=1000,
        audio_summary=AudioAnalysisSummarySchema(
            sample_rate_hz=16000,
            channels=1,
            bits_per_sample=16,
            total_duration_sec=1.5,
        ),
        whisper_summary=WhisperEvidenceSummarySchema(word_count=4),
        fluency_metrics=TurnFluencyMetricsSchema(),
        quality=EvidenceQualitySchema(confidence=0.9),
        pronunciation_metrics=pron_metrics,
    )


def test_schema_roundtrip_and_capping():
    # 1. pronunciation_metrics=None round-trip
    doc_none = _make_base_evidence_doc(None)
    dumped_none = doc_none.model_dump(mode="json")
    restored_none = TurnEvidenceDocumentSchema.model_validate(dumped_none)
    assert restored_none.pronunciation_metrics is None

    # 2. NaN/Inf rejected
    with pytest.raises(ValueError):
        PronunciationPhoneIssueSchema(
            word_index=0,
            word="bear",
            phone="R",
            start_sec=0.1,
            end_sec=0.2,
            error_type="substitution",
            error_prob=math.nan,
        )

    # 3. Capping at 64 phone_issues and 32 boundary_issues
    phones = [
        PhonePrediction(
            index=i,
            canonical_phone="R",
            word=f"w{i}",
            word_index=i,
            start_sec=0.01 * i,
            end_sec=0.01 * (i + 1),
            raw_label="substitution",
            gated_label="substitution",
            error_prob=min(0.99, 0.56 + 0.005 * (i % 80)),
            prob_correct=0.2,
            prob_substitution=0.7,
            prob_deletion=0.1,
            top_alternative_phone="EH",
        )
        for i in range(80)
    ]
    boundaries = [
        BoundaryPrediction(
            boundary_index=k,
            addition_prob=min(0.99, 0.60 + 0.008 * (k % 45)),
            is_addition=True,
        )
        for k in range(45)
    ]
    raw_res = PronunciationInferenceResult(
        status="SCORED",
        transcript="many words",
        duration_sec=2.0,
        num_frames=100,
        min_error_prob=0.55,
        ensemble_b2_threshold=0.57,
        phones=phones,
        boundaries=boundaries,
        timings_ms={"total_ms": 123.4},
    )
    mapped = _map_pronunciation_result_to_schema(raw_res, min_error_prob=0.55)
    assert mapped.status == "SCORED"
    assert len(mapped.phone_issues) == 64
    assert len(mapped.boundary_issues) == 32
    assert mapped.phone_issues[0].error_prob >= mapped.phone_issues[-1].error_prob
    assert mapped.boundary_issues[0].addition_prob >= mapped.boundary_issues[-1].addition_prob

    doc_pop = _make_base_evidence_doc(mapped)
    restored = TurnEvidenceDocumentSchema.model_validate(doc_pop.model_dump(mode="json"))
    assert restored.pronunciation_metrics is not None
    assert restored.pronunciation_metrics.substitution_count == 80
    assert restored.pronunciation_metrics.addition_count == 45
    assert len(restored.pronunciation_metrics.phone_issues) == 64
    assert len(restored.pronunciation_metrics.boundary_issues) == 32


def test_transcribe_with_pronunciation_disabled(monkeypatch):
    db = FakeTransactionalFirestore()
    _seed_active_session(db)
    called = {"count": 0}

    def _boom(_settings):
        called["count"] += 1
        raise AssertionError("Pronunciation service should not be called when disabled")

    monkeypatch.setattr(conv_route, "_get_pronunciation_service", _boom)
    settings = Settings(pronunciation_provider_enabled=False)
    client = _build_client(db, settings, _FakeSttService())

    resp = client.post(
        "/api/v1/stt/transcribe",
        data={"session_id": "sess_0001", "client_turn_id": "turn_0001"},
        files={"audio_file": ("turn.wav", build_valid_wav_bytes(), "audio/wav")},
    )
    assert resp.status_code == 200
    assert called["count"] == 0
    saved = (
        db.collection(COLLECTION_USERS)
        .document("user_0001")
        .collection(COLLECTION_SESSIONS)
        .document("sess_0001")
        .collection(COLLECTION_TURN_EVIDENCE)
        .document("turn_0001")
        .get()
        .to_dict()
    )
    parsed = TurnEvidenceDocumentSchema.model_validate(saved)
    assert parsed.pronunciation_metrics is None


def test_transcribe_with_pronunciation_enabled_and_to_thread(monkeypatch):
    db = FakeTransactionalFirestore()
    _seed_active_session(db)
    to_thread_calls = {"count": 0}
    orig_to_thread = asyncio.to_thread

    async def _spy_to_thread(func, /, *args, **kwargs):
        to_thread_calls["count"] += 1
        return await orig_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(conv_route.asyncio, "to_thread", _spy_to_thread)

    class _StubService:
        def infer_wav_bytes(self, wav_bytes: bytes, transcript: str, min_error_prob: float):
            return PronunciationInferenceResult(
                status="SCORED",
                transcript=transcript,
                duration_sec=1.0,
                num_frames=50,
                min_error_prob=min_error_prob,
                ensemble_b2_threshold=0.57,
                phones=[
                    PhonePrediction(
                        index=0,
                        canonical_phone="W",
                        word="We",
                        word_index=0,
                        start_sec=0.10,
                        end_sec=0.18,
                        raw_label="correct",
                        gated_label="correct",
                        error_prob=0.12,
                        prob_correct=0.88,
                        prob_substitution=0.10,
                        prob_deletion=0.02,
                        top_alternative_phone=None,
                    ),
                    PhonePrediction(
                        index=1,
                        canonical_phone="R",
                        word="bear",
                        word_index=3,
                        start_sec=0.70,
                        end_sec=0.78,
                        raw_label="substitution",
                        gated_label="substitution",
                        error_prob=0.81,
                        prob_correct=0.19,
                        prob_substitution=0.75,
                        prob_deletion=0.06,
                        top_alternative_phone="EH",
                    ),
                ],
                boundaries=[
                    BoundaryPrediction(boundary_index=0, addition_prob=0.1, is_addition=False),
                    BoundaryPrediction(boundary_index=1, addition_prob=0.72, is_addition=True),
                    BoundaryPrediction(boundary_index=2, addition_prob=0.2, is_addition=False),
                ],
                timings_ms={"total_ms": 210.5},
            )

    monkeypatch.setattr(conv_route, "_get_pronunciation_service", lambda _s: _StubService())
    settings = Settings(pronunciation_provider_enabled=True, pronunciation_timeout_seconds=5.0)
    client = _build_client(db, settings, _FakeSttService())

    resp = client.post(
        "/api/v1/stt/transcribe",
        data={"session_id": "sess_0001", "client_turn_id": "turn_0001"},
        files={"audio_file": ("turn.wav", build_valid_wav_bytes(), "audio/wav")},
    )
    assert resp.status_code == 200
    assert to_thread_calls["count"] == 1

    saved = (
        db.collection(COLLECTION_USERS)
        .document("user_0001")
        .collection(COLLECTION_SESSIONS)
        .document("sess_0001")
        .collection(COLLECTION_TURN_EVIDENCE)
        .document("turn_0001")
        .get()
        .to_dict()
    )
    parsed = TurnEvidenceDocumentSchema.model_validate(saved)
    pm = parsed.pronunciation_metrics
    assert pm is not None
    assert pm.status == "SCORED"
    assert pm.phone_count == 2
    assert pm.substitution_count == 1
    assert pm.addition_count == 1
    assert pm.flagged_words == ["bear"]
    assert pm.phone_issues[0].alt_phone == "EH"
    assert pm.boundary_issues[0].boundary_index == 1


def test_transcribe_pronunciation_timeout_and_error_degrade_safely(monkeypatch):
    # 1. Timeout case
    db1 = FakeTransactionalFirestore()
    _seed_active_session(db1, session_id="sess_timeout")

    class _SlowService:
        def infer_wav_bytes(self, wav_bytes: bytes, transcript: str, min_error_prob: float):
            time.sleep(0.25)
            return PronunciationInferenceResult(
                status="SCORED", transcript=transcript, duration_sec=1.0,
                num_frames=50, min_error_prob=0.55, ensemble_b2_threshold=0.57,
            )

    monkeypatch.setattr(conv_route, "_get_pronunciation_service", lambda _s: _SlowService())
    # Bypass Settings ge=1.0 constraint using model_construct for fast timeout test
    fast_timeout_settings = Settings.model_construct(
        pronunciation_provider_enabled=True,
        pronunciation_timeout_seconds=0.05,
        pronunciation_min_error_prob=0.55,
        min_audio_upload_bytes=44,
        max_audio_upload_bytes=5 * 1024 * 1024,
        pending_turn_stale_seconds=30,
    )
    client1 = _build_client(db1, fast_timeout_settings, _FakeSttService())
    resp1 = client1.post(
        "/api/v1/stt/transcribe",
        data={"session_id": "sess_timeout", "client_turn_id": "turn_0001"},
        files={"audio_file": ("turn.wav", build_valid_wav_bytes(), "audio/wav")},
    )
    assert resp1.status_code == 200
    saved1 = (
        db1.collection(COLLECTION_USERS)
        .document("user_0001")
        .collection(COLLECTION_SESSIONS)
        .document("sess_timeout")
        .collection(COLLECTION_TURN_EVIDENCE)
        .document("turn_0001")
        .get()
        .to_dict()
    )
    parsed1 = TurnEvidenceDocumentSchema.model_validate(saved1)
    assert parsed1.audio_summary is not None
    assert parsed1.pronunciation_metrics is not None
    assert parsed1.pronunciation_metrics.status == "FAILED"
    assert "timed out" in (parsed1.pronunciation_metrics.unavailable_reason or "").lower()

    # 2. Exception case
    db2 = FakeTransactionalFirestore()
    _seed_active_session(db2, session_id="sess_error")

    class _ErrService:
        def infer_wav_bytes(self, wav_bytes: bytes, transcript: str, min_error_prob: float):
            raise RuntimeError("boom")

    monkeypatch.setattr(conv_route, "_get_pronunciation_service", lambda _s: _ErrService())
    settings2 = Settings(pronunciation_provider_enabled=True, pronunciation_timeout_seconds=5.0)
    client2 = _build_client(db2, settings2, _FakeSttService())
    resp2 = client2.post(
        "/api/v1/stt/transcribe",
        data={"session_id": "sess_error", "client_turn_id": "turn_0001"},
        files={"audio_file": ("turn.wav", build_valid_wav_bytes(), "audio/wav")},
    )
    assert resp2.status_code == 200
    saved2 = (
        db2.collection(COLLECTION_USERS)
        .document("user_0001")
        .collection(COLLECTION_SESSIONS)
        .document("sess_error")
        .collection(COLLECTION_TURN_EVIDENCE)
        .document("turn_0001")
        .get()
        .to_dict()
    )
    parsed2 = TurnEvidenceDocumentSchema.model_validate(saved2)
    assert parsed2.audio_summary is not None
    assert parsed2.pronunciation_metrics is not None
    assert parsed2.pronunciation_metrics.status == "FAILED"
    assert "RuntimeError" in (parsed2.pronunciation_metrics.unavailable_reason or "")


def test_g2p_stress_preservation_and_real_audio_task_a_plus_b_smoke():
    from pathlib import Path
    from app.services.pronunciation_inference import OfflineSafeG2PResolver, TaskBPronunciationService

    lex_path = (
        Path(__file__).resolve().parents[2]
        / "pronunciation_research"
        / "datasets"
        / "speechocean762"
        / "extracted"
        / "speechocean762"
        / "resource"
        / "lexicon.txt"
    )
    valid_phones = {
        "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY",
        "F", "G", "HH", "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P",
        "R", "S", "SH", "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
    }
    g2p = OfflineSafeG2PResolver(valid_phones=valid_phones, lexicon_path=lex_path)
    stressed = g2p.word_to_phones_with_stress("BEAR")
    assert len(stressed) == 3
    assert stressed[0][0] == "B" and stressed[0][1] is None
    assert stressed[1][0] == "EH" and stressed[1][1] in (0, 1, 2)

    wav_path = (
        Path(__file__).resolve().parents[2]
        / "pronunciation_research"
        / "datasets"
        / "speechocean762"
        / "extracted"
        / "speechocean762"
        / "WAVE"
        / "SPEAKER0001"
        / "000010011.WAV"
    )
    svc = TaskBPronunciationService()
    res = svc.infer_wav_bytes(wav_path.read_bytes(), "WE CALL IT BEAR")
    assert res.status == "SCORED"
    assert res.task_a_accuracy_score is not None and 0.0 <= res.task_a_accuracy_score <= 100.0
    assert res.task_a_prosodic_score is not None and 0.0 <= res.task_a_prosodic_score <= 100.0
    assert res.task_a_total_score is not None and 0.0 <= res.task_a_total_score <= 100.0
    assert res.task_a_model_version == "task_a_a3_3seed_v1"
    assert "task_a_ensemble_ms" in res.timings_ms

