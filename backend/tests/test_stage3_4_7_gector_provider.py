"""
Focused unit tests for Mission 3.4.7A — Modular GECToR Provider Integration.

All tests in this module use deterministic mocked loaders/predictions so ordinary
backend tests never require PyTorch, Transformers, network access, or model downloads.
"""

import builtins
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from app.api.routes.assessment import (
    _get_cached_gector_provider,
    get_grammar_evaluator,
    get_grammar_provider,
)
from app.core.config import Settings
from app.schemas.turn_evidence import (
    AudioAnalysisSummarySchema,
    EvidenceQualitySchema,
    SanitizedWordTimestampSchema,
    TurnEvidenceDocumentSchema,
    TurnFluencyMetricsSchema,
    WhisperEvidenceSummarySchema,
)
from app.services.assessment_pipeline_runner import AssessmentPipelineRunner
from app.services.firestore_assessment_service import ClaimedAssessmentJob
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
from app.services.gector_grammar_backend import (
    DEFAULT_GECTOR_MODEL_ID,
    GectorGrammarBackend,
    _default_gector_loader,
)
from app.services.grammar_evaluator import GrammarEvaluator, GrammarProviderError
from app.services.grammar_provider_adapter import (
    GrammarProviderAdapter,
    UnconfiguredGrammarProvider,
)
from tests.conftest import FakeTransactionalFirestore


def _make_mock_loader(mapping: dict[str, str], call_counter: dict[str, int]):
    def _loader(*, model_source: str, vocab_path: Path, local_files_only: bool) -> dict[str, Any]:
        call_counter["loads"] += 1
        call_counter["last_model_source"] = model_source  # type: ignore[assignment]
        call_counter["last_local_files_only"] = local_files_only  # type: ignore[assignment]

        def _predict_step(text: str) -> str:
            call_counter["predict_steps"] += 1
            return mapping.get(text, text)

        return {"predict_step": _predict_step, "device": "cpu"}

    return _loader


# ---------------------------------------------------------------------------
# 1. Lazy Initialization, Single-Load Reuse & Honest Version Metadata
# ---------------------------------------------------------------------------


def test_gector_backend_lazy_loads_once_and_reports_version_only_after_init() -> None:
    counts: dict[str, int] = {"loads": 0, "predict_steps": 0}
    mapping = {
        "Yesterday I go to university.": "Yesterday I went to university.",
        "She walk to class every day.": "She walks to class every day.",
    }
    backend = GectorGrammarBackend(
        model_id=DEFAULT_GECTOR_MODEL_ID,
        model_path="/cached/gector-roberta-base-5k",
        vocab_path="/cached/verb-form-vocab.txt",
        local_files_only=True,
        loader=_make_mock_loader(mapping, counts),
    )
    adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
        timeout_seconds=10.0,
    )

    # Construction must NOT load the model or claim it is active
    assert counts["loads"] == 0
    assert backend.is_initialized is False
    assert adapter.provider_version == "uninitialized"

    # First inference triggers lazy load once
    res1 = adapter.correct_text("Yesterday I go to university.")
    assert counts["loads"] == 1
    assert backend.is_initialized is True
    assert backend.load_time_seconds is not None and backend.load_time_seconds >= 0.0
    assert adapter.provider_version == "gector-roberta-base-5k"
    assert res1.provider_version == "gector-roberta-base-5k"
    assert res1.corrected_text == "Yesterday I went to university."
    assert len(res1.edits) == 1
    assert res1.edits[0].original_text == "go"
    assert res1.edits[0].replacement_text == "went"

    # Second inference reuses the already-loaded model (no reload)
    res2 = adapter.correct_text("She walk to class every day.")
    assert counts["loads"] == 1
    assert res2.corrected_text == "She walks to class every day."
    assert len(res2.edits) == 1
    assert res2.edits[0].original_text == "walk"
    assert res2.edits[0].replacement_text == "walks"


# ---------------------------------------------------------------------------
# 2. Missing Optional Dependencies, Missing Cache & Init Failure
# ---------------------------------------------------------------------------


def test_gector_default_loader_handles_missing_optional_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        if name in ("torch", "transformers", "gector") or name.startswith("gector."):
            raise ImportError(f"Simulated missing optional dependency: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)

    backend = GectorGrammarBackend(
        model_path=str(tmp_path / "missing-model"),
        vocab_path=str(tmp_path / "verb-form-vocab.txt"),
        local_files_only=True,
    )
    adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
    )

    with pytest.raises(GrammarProviderError) as exc_info:
        adapter.correct_text("Yesterday I go home.")

    assert exc_info.value.error_code == "GECTOR_DEPENDENCIES_MISSING"
    assert backend.is_initialized is False
    assert adapter.provider_version == "uninitialized"


def test_gector_backend_init_failure_keeps_version_uninitialized() -> None:
    def _failing_loader(**_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("Corrupted safetensors header")

    backend = GectorGrammarBackend(loader=_failing_loader)
    adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
    )

    with pytest.raises(GrammarProviderError) as exc_info:
        adapter.correct_text("She walk to school.")

    assert exc_info.value.error_code == "GECTOR_INIT_FAILED"
    assert backend.is_initialized is False
    assert adapter.provider_version == "uninitialized"


def test_gector_missing_cached_model_rejected_without_download(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Simulate optional deps being importable while local cached directory is absent
    import types
    import sys

    fake_torch = types.ModuleType("torch")
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = object  # type: ignore[attr-defined]
    fake_gector = types.ModuleType("gector")
    fake_gector.GECToR = object  # type: ignore[attr-defined]
    fake_gector.load_verb_dict = lambda _p: ({}, {})  # type: ignore[attr-defined]
    fake_gector.predict = lambda **_kw: []  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "gector", fake_gector)

    with pytest.raises(GrammarProviderError) as exc_info:
        _default_gector_loader(
            model_source=str(tmp_path / "does-not-exist"),
            vocab_path=tmp_path / "verb-form-vocab.txt",
            local_files_only=True,
        )

    assert exc_info.value.error_code == "GECTOR_MODEL_NOT_CACHED"


# ---------------------------------------------------------------------------
# 3. No-Correction Input, Offset Conversion & Timeout / Error Handling
# ---------------------------------------------------------------------------


def test_gector_no_correction_preserves_input_and_emits_empty_edits() -> None:
    counts: dict[str, int] = {"loads": 0, "predict_steps": 0}
    sentence = "I usually drink warm coffee before class."
    backend = GectorGrammarBackend(loader=_make_mock_loader({}, counts))
    adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
    )

    res = adapter.correct_text(sentence)
    assert res.original_text == sentence
    assert res.corrected_text == sentence
    assert res.edits == []


def test_gector_edit_offset_conversion_handles_insert_delete_and_replace() -> None:
    counts: dict[str, int] = {"loads": 0, "predict_steps": 0}
    mapping = {
        "I bought new laptop yesterday.": "I bought a new laptop yesterday.",
        "She went to the home early.": "She went home early.",
    }
    backend = GectorGrammarBackend(loader=_make_mock_loader(mapping, counts))
    adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
    )

    ins = adapter.correct_text("I bought new laptop yesterday.")
    assert len(ins.edits) == 1
    assert ins.edits[0].original_text == ""
    assert ins.edits[0].replacement_text == "a"

    dele = adapter.correct_text("She went to the home early.")
    assert len(dele.edits) == 1
    assert dele.edits[0].original_text == "to the"
    assert dele.edits[0].replacement_text == ""


def test_gector_cooperative_timeout_maps_to_timeout_provider_error() -> None:
    def _slow_loader(**_kwargs: Any) -> dict[str, Any]:
        def _slow_predict(text: str) -> str:
            time.sleep(0.08)
            return text + " changed"

        return {"predict_step": _slow_predict, "device": "cpu"}

    backend = GectorGrammarBackend(loader=_slow_loader, max_iterations=3)
    adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
        timeout_seconds=0.02,
    )

    with pytest.raises(GrammarProviderError) as exc_info:
        adapter.correct_text("Yesterday I go home.")

    assert exc_info.value.is_timeout is True
    assert exc_info.value.error_code == "GRAMMAR_PROVIDER_TIMEOUT"


# ---------------------------------------------------------------------------
# 4. Configuration & DI Wiring (Disabled vs Enabled Singleton Reuse)
# ---------------------------------------------------------------------------


def test_di_returns_unconfigured_when_disabled_and_cached_gector_when_enabled() -> None:
    _get_cached_gector_provider.cache_clear()

    disabled_settings = Settings(grammar_provider_enabled=False, grammar_provider_name="gector")
    disabled_provider = get_grammar_provider(disabled_settings)
    assert isinstance(disabled_provider, UnconfiguredGrammarProvider)
    assert disabled_provider.provider_name == "unconfigured"
    assert disabled_provider.provider_version == "none"

    enabled_settings = Settings(
        grammar_provider_enabled=True,
        grammar_provider_name="gector",
        gector_model_id=DEFAULT_GECTOR_MODEL_ID,
        gector_local_files_only=True,
    )
    p1 = get_grammar_provider(enabled_settings)
    p2 = get_grammar_provider(enabled_settings)
    assert isinstance(p1, GrammarProviderAdapter)
    assert p1 is p2  # Single cached instance prevents loading multiple model copies
    assert p1.provider_name == "gector"
    assert p1.provider_version == "uninitialized"  # Lazy: not loaded during DI creation


# ---------------------------------------------------------------------------
# 5. End-to-End GrammarEvaluator & Fluency Isolation Under GECToR Failure
# ---------------------------------------------------------------------------


def _seed_session_with_audio_evidence(
    db: FakeTransactionalFirestore,
    *,
    uid: str,
    session_id: str,
    transcripts: list[str],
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
            "turnCount": len(transcripts),
            "startedAt": 1_700_000_000_000,
            "updatedAt": 1_700_000_010_000,
            "endedAt": 1_700_000_010_000,
        }
    )
    for idx, text in enumerate(transcripts, start=1):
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
        words = text.split()
        word_ts = [
            SanitizedWordTimestampSchema(
                word=w,
                start_sec=round(0.2 + i * 0.45, 2),
                end_sec=round(0.55 + i * 0.45, 2),
            )
            for i, w in enumerate(words)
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
                word_count=len(words),
                timestamped_word_count=len(word_ts),
                duration_sec=8.0,
                words=word_ts,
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


def test_grammar_evaluator_with_mocked_gector_preserves_negation_and_scores_session() -> None:
    db = FakeTransactionalFirestore()
    transcripts = [
        "Yesterday I go to the library and studied software engineering with friends.",
        "I do not enjoy waking up early on rainy winter mornings at all.",
        "She walk to the campus every morning before our first programming lecture.",
    ]
    _seed_session_with_audio_evidence(
        db, uid="uid_gector", session_id="sess_gector_1", transcripts=transcripts
    )
    counts: dict[str, int] = {"loads": 0, "predict_steps": 0}
    mapping = {
        transcripts[0]: "Yesterday I went to the library and studied software engineering with friends.",
        # Simulate a bad polarity flip on turn 2 -> SpeakWise core MUST reject it!
        transcripts[1]: "I enjoy waking up early on rainy winter mornings at all.",
        transcripts[2]: "She walks to the campus every morning before our first programming lecture.",
    }
    backend = GectorGrammarBackend(loader=_make_mock_loader(mapping, counts))
    adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
    )
    evidence_service = FirestoreEvidenceService(db)
    evaluator = GrammarEvaluator(
        provider=adapter,
        evidence_service=evidence_service,
        isolate_provider_errors=True,
    )

    result = evaluator.evaluate_session(verified_uid="uid_gector", session_id="sess_gector_1")
    assert result.status in ("SCORED", "LOW_CONFIDENCE")
    assert result.score is not None
    assert result.provider_name == "gector"
    assert result.provider_version == "gector-roberta-base-5k"
    assert counts["loads"] == 1
    # Turn 2 polarity flip must be rejected as REJECTED_MEANING_CHANGE
    turn2_dispositions = [e.disposition for e in result.turn_evaluations[1].edits]
    assert "REJECTED_MEANING_CHANGE" in turn2_dispositions


def test_gector_unavailable_failure_isolates_from_fluency_in_pipeline_runner() -> None:
    db = FakeTransactionalFirestore()
    transcripts = [
        "Yesterday I visited the university library and read several chapters about distributed systems.",
        "After lunch I met my teammates to review our Android architecture and unit test results.",
    ]
    _seed_session_with_audio_evidence(
        db, uid="uid_iso", session_id="sess_iso_1", transcripts=transcripts
    )

    def _missing_deps_loader(**_kwargs: Any) -> dict[str, Any]:
        raise GrammarProviderError(
            "Optional GECToR dependencies are not installed.",
            error_code="GECTOR_DEPENDENCIES_MISSING",
        )

    backend = GectorGrammarBackend(loader=_missing_deps_loader)
    adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
    )
    evidence_service = FirestoreEvidenceService(db)
    fluency_evaluator = FluencyEvaluator(evidence_service=evidence_service)
    grammar_evaluator = GrammarEvaluator(
        provider=adapter,
        evidence_service=evidence_service,
        isolate_provider_errors=True,
    )
    runner = AssessmentPipelineRunner(
        fluency_evaluator=fluency_evaluator,
        grammar_evaluator=grammar_evaluator,
        evidence_service=evidence_service,
    )

    claimed = ClaimedAssessmentJob(
        assessment_id="sess_iso_1",
        uid="uid_iso",
        session_id="sess_iso_1",
        attempt_count=1,
        lease_owner="worker-test",
        lease_expires_at=9_999_999_999_999,
        job_data={"dimensionResults": {}, "modelVersions": {}},
    )
    exec_result = runner.run(claimed, lambda _stage, _partial=None: None)
    dims = exec_result.report_payload["dimensionResults"]

    # Fluency must still succeed while grammar degrades safely to UNAVAILABLE
    assert dims["fluency"]["status"] in ("SCORED", "LOW_CONFIDENCE")
    assert dims["fluency"]["score"] is not None
    assert dims["grammar"]["status"] == "UNAVAILABLE"
    assert dims["grammar"]["score"] is None
    assert adapter.provider_version == "uninitialized"


# ---------------------------------------------------------------------------
# 6. Reliability Corrections: Bounded Lock, Budget Post-Load, Failure Caching,
#    Transient Retry Cooldown & Concurrent Single-Load Sharing
# ---------------------------------------------------------------------------


def test_gector_bounded_lock_acquisition_times_out_for_waiting_caller() -> None:
    loader_entered = threading.Event()
    release_loader = threading.Event()

    def _blocking_loader(**_kwargs: Any) -> dict[str, Any]:
        loader_entered.set()
        release_loader.wait(timeout=2.0)
        return {"predict_step": lambda text: text, "device": "cpu"}

    backend = GectorGrammarBackend(loader=_blocking_loader)
    slow_adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
        timeout_seconds=2.0,
    )
    fast_adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
        timeout_seconds=0.05,
    )

    t1 = threading.Thread(target=slow_adapter.correct_text, args=("Yesterday I went home.",))
    t1.start()
    assert loader_entered.wait(timeout=1.0)

    t0 = time.perf_counter()
    try:
        with pytest.raises(GrammarProviderError) as exc_info:
            fast_adapter.correct_text("She walks to school.")
        elapsed = time.perf_counter() - t0
        assert exc_info.value.is_timeout is True
        assert exc_info.value.error_code == "GRAMMAR_PROVIDER_TIMEOUT"
        assert elapsed < 0.5
    finally:
        release_loader.set()
        t1.join(timeout=2.0)


def test_gector_expired_budget_after_cold_load_skips_inference_but_keeps_loaded_runtime() -> None:
    counts = {"loads": 0, "predict_steps": 0}

    def _slow_cold_loader(**_kwargs: Any) -> dict[str, Any]:
        counts["loads"] += 1
        time.sleep(0.06)

        def _predict_step(text: str) -> str:
            counts["predict_steps"] += 1
            return text.replace(" go ", " went ")

        return {"predict_step": _predict_step, "device": "cpu"}

    backend = GectorGrammarBackend(loader=_slow_cold_loader)
    tight_adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
        timeout_seconds=0.02,
    )

    # First call expires during cold load -> must NOT proceed to inference
    with pytest.raises(GrammarProviderError) as exc_info:
        tight_adapter.correct_text("Yesterday I go home.")
    assert exc_info.value.is_timeout is True
    assert counts["loads"] == 1
    assert counts["predict_steps"] == 0
    assert backend.is_initialized is True

    # Subsequent call reuses the already-loaded runtime without reloading
    warm_adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
        timeout_seconds=2.0,
    )
    res = warm_adapter.correct_text("Yesterday I go home.")
    assert counts["loads"] == 1
    assert counts["predict_steps"] >= 1
    assert res.corrected_text == "Yesterday I went home."


def test_gector_permanent_init_failure_is_cached_and_fails_fast() -> None:
    load_attempts = 0

    def _missing_deps_loader(**_kwargs: Any) -> dict[str, Any]:
        nonlocal load_attempts
        load_attempts += 1
        raise GrammarProviderError(
            "Optional GECToR dependencies are not installed.",
            error_code="GECTOR_DEPENDENCIES_MISSING",
        )

    backend = GectorGrammarBackend(loader=_missing_deps_loader)
    adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
    )

    for _ in range(3):
        with pytest.raises(GrammarProviderError) as exc_info:
            adapter.correct_text("Yesterday I go home.")
        assert exc_info.value.error_code == "GECTOR_DEPENDENCIES_MISSING"

    # Permanent configuration error must only invoke loader once
    assert load_attempts == 1
    assert adapter.provider_version == "uninitialized"


def test_gector_transient_init_failure_respects_cooldown_and_retries_successfully() -> None:
    load_attempts = 0

    def _flaky_loader(**_kwargs: Any) -> dict[str, Any]:
        nonlocal load_attempts
        load_attempts += 1
        if load_attempts == 1:
            raise RuntimeError("Temporary memory allocation failure")
        return {
            "predict_step": lambda text: text.replace(" walk ", " walks "),
            "device": "cpu",
        }

    backend = GectorGrammarBackend(
        loader=_flaky_loader,
        transient_retry_cooldown_seconds=0.05,
    )
    adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
    )

    # First call fails transiently
    with pytest.raises(GrammarProviderError) as exc1:
        adapter.correct_text("She walk home.")
    assert exc1.value.error_code == "GECTOR_INIT_FAILED"
    assert load_attempts == 1

    # Immediate second call within cooldown fails fast without calling loader again
    with pytest.raises(GrammarProviderError) as exc2:
        adapter.correct_text("She walk home.")
    assert exc2.value.error_code == "GECTOR_INIT_FAILED"
    assert load_attempts == 1

    # After cooldown elapses, retry succeeds and activates version metadata
    time.sleep(0.06)
    res = adapter.correct_text("She walk home.")
    assert load_attempts == 2
    assert backend.is_initialized is True
    assert adapter.provider_version == "gector-roberta-base-5k"
    assert res.corrected_text == "She walks home."


def test_gector_concurrent_callers_share_single_model_initialization() -> None:
    counts = {"loads": 0}

    def _shared_loader(**_kwargs: Any) -> dict[str, Any]:
        counts["loads"] += 1
        time.sleep(0.05)
        return {
            "predict_step": lambda text: text.replace(" go ", " went "),
            "device": "cpu",
        }

    backend = GectorGrammarBackend(loader=_shared_loader)
    adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
        timeout_seconds=2.0,
    )

    results: list[str] = []
    errors: list[Exception] = []
    barrier = threading.Barrier(2)

    def _worker(sentence: str) -> None:
        try:
            barrier.wait(timeout=1.0)
            res = adapter.correct_text(sentence)
            results.append(res.corrected_text)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_worker, args=("Yesterday I go home.",))
    t2 = threading.Thread(target=_worker, args=("Last week I go out.",))
    t1.start()
    t2.start()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)

    assert errors == []
    assert counts["loads"] == 1
    assert sorted(results) == ["Last week I went out.", "Yesterday I went home."]
