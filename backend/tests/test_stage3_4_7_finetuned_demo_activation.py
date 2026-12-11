"""
Focused integration and configuration tests for Step 1G:
Full Fine-Tuned GECToR Activation & Config-Only Fallback.
"""

from __future__ import annotations

import os
from pathlib import Path

from app.api.routes.assessment import _get_cached_gector_provider, get_grammar_provider
from app.core.config import Settings
from app.services.gector_grammar_backend import GectorGrammarBackend
from app.services.grammar_provider_adapter import GrammarProviderAdapter


def test_di_wires_finetuned_gector_lazily_and_resolves_from_backend_cwd():
    _get_cached_gector_provider.cache_clear()
    settings = Settings(
        app_env="test",
        _env_file=None,
        grammar_provider_enabled=True,
        grammar_provider_name="gector",
        grammar_provider_version="speakwise-gector-full-ft",
        grammar_provider_timeout_seconds=20.0,
        gector_model_path="benchmarks/grammar_baseline/models/speakwise-gector-full-ft",
        gector_vocab_path="benchmarks/grammar_baseline/models/verb-form-vocab.txt",
        gector_local_files_only=True,
    )
    provider = get_grammar_provider(settings)
    assert isinstance(provider, GrammarProviderAdapter)
    assert provider.provider_name == "gector"
    assert isinstance(provider._backend, GectorGrammarBackend)
    # Lazy: not initialized at DI construction time
    assert provider._backend.is_initialized is False
    assert provider._backend.active_provider_version == "uninitialized"
    assert provider._backend._resolved_version == "speakwise-gector-full-ft"

    # Verify repo-relative paths resolve cleanly even when cwd is backend/
    orig_cwd = os.getcwd()
    try:
        os.chdir(Path(__file__).resolve().parents[1])
        resolved_model = Path(provider._backend._resolve_model_source())
        resolved_vocab = provider._backend._resolve_vocab_path()
        assert resolved_model.exists()
        assert resolved_model.name == "speakwise-gector-full-ft"
        assert resolved_vocab.exists()
        assert resolved_vocab.name == "verb-form-vocab.txt"
    finally:
        os.chdir(orig_cwd)


def test_config_only_fallback_to_original_pretrained_checkpoint():
    _get_cached_gector_provider.cache_clear()
    ft_settings = Settings(
        app_env="test",
        _env_file=None,
        grammar_provider_enabled=True,
        grammar_provider_name="gector",
        grammar_provider_version="speakwise-gector-full-ft",
        grammar_provider_timeout_seconds=20.0,
        gector_model_path="benchmarks/grammar_baseline/models/speakwise-gector-full-ft",
        gector_vocab_path="benchmarks/grammar_baseline/models/verb-form-vocab.txt",
        gector_local_files_only=True,
    )
    pretrained_settings = Settings(
        app_env="test",
        _env_file=None,
        grammar_provider_enabled=True,
        grammar_provider_name="gector",
        grammar_provider_version="gector-roberta-base-5k",
        grammar_provider_timeout_seconds=20.0,
        gector_model_path="benchmarks/grammar_baseline/models/gector-roberta-base-5k",
        gector_vocab_path="benchmarks/grammar_baseline/models/verb-form-vocab.txt",
        gector_local_files_only=True,
    )

    ft_provider = get_grammar_provider(ft_settings)
    pre_provider = get_grammar_provider(pretrained_settings)

    assert isinstance(ft_provider, GrammarProviderAdapter)
    assert isinstance(pre_provider, GrammarProviderAdapter)
    assert ft_provider is not pre_provider
    assert ft_provider._backend._resolved_version == "speakwise-gector-full-ft"
    assert pre_provider._backend._resolved_version == "gector-roberta-base-5k"
    assert Path(ft_provider._backend._resolve_model_source()).exists()
    assert Path(pre_provider._backend._resolve_model_source()).exists()


def _make_fake_session_evidence():
    from app.services.firestore_evidence_service import (
        CommittedTurnEvidence,
        SessionCommittedEvidenceResult,
    )

    turns = [
        CommittedTurnEvidence(
            turn_id=f"t{i}",
            turn_number=i,
            user_transcript=txt,
            audio_duration_sec=5.0,
            user_created_at=1_700_000_000_000 + i * 1000,
            ai_status="COMPLETED",
            evidence_state="MISSING",
            evidence=None,
        )
        for i, txt in enumerate(
            [
                "She go to university every morning by bus and studies hard.",
                "Two days ago I forget my charger at the library and walked home.",
            ],
            start=1,
        )
    ]
    return SessionCommittedEvidenceResult(
        uid="uid_demo",
        session_id="sess_demo_001",
        session_status="COMPLETED",
        committed_turns=turns,
        orphan_evidence_count=0,
        missing_evidence_count=len(turns),
        malformed_evidence_count=0,
    )


class _StubEvidenceService:
    def __init__(self, evidence):
        self._evidence = evidence

    def load_committed_turn_evidence(self, *, verified_uid: str, session_id: str):
        return self._evidence


class _StubFluencyEvaluator:
    def __init__(self, evidence_service):
        self._evidence_service = evidence_service

    def evaluate_session(self, *, verified_uid: str, session_id: str):
        from app.schemas.assessment import DimensionResultSchema

        class _Res:
            evaluator_version = "fluency-v0.1"

            def to_dimension_result(self):
                return DimensionResultSchema(
                    score=82.0,
                    confidence=0.85,
                    status="SCORED",
                    evidence_summary="Fluency evaluated.",
                    strengths=[],
                    areas_to_improve=[],
                    evaluator_version="fluency-v0.1",
                )

        return _Res()


def _make_claimed_job(job_data=None):
    from app.services.firestore_assessment_service import ClaimedAssessmentJob

    return ClaimedAssessmentJob(
        uid="uid_demo",
        session_id="sess_demo_001",
        assessment_id="sess_demo_001",
        lease_owner="worker_1",
        attempt_count=1,
        lease_expires_at=9_999_999_999_999,
        job_data=job_data or {},
    )


def _run_with_lazy_backend(*, model_id: str, fail_init: bool = False):
    from app.schemas.grammar_evaluation import GRAMMAR_EVALUATOR_VERSION
    from app.services.assessment_pipeline_runner import AssessmentPipelineRunner
    from app.services.grammar_evaluator import GrammarEvaluator, GrammarProviderError

    def _loader(**_kwargs):
        if fail_init:
            raise GrammarProviderError(
                "Dependencies missing",
                error_code="GECTOR_DEPENDENCIES_MISSING",
                is_timeout=False,
            )
        return {
            "predict_step": lambda text: text.replace("She go ", "She goes "),
            "device": "cpu",
        }

    backend = GectorGrammarBackend(
        model_id=model_id,
        local_files_only=True,
        loader=_loader,
    )
    # Confirm lazy before execution
    assert backend.active_provider_version == "uninitialized"
    adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version=model_id.split("/")[-1],
        timeout_seconds=20.0,
    )
    ev_svc = _StubEvidenceService(_make_fake_session_evidence())
    runner = AssessmentPipelineRunner(
        fluency_evaluator=_StubFluencyEvaluator(ev_svc),
        grammar_evaluator=GrammarEvaluator(provider=adapter, evidence_service=ev_svc),
        evidence_service=ev_svc,
        grammar_evaluator_version=GRAMMAR_EVALUATOR_VERSION,
    )
    return runner.run(_make_claimed_job(), lambda _stage, **_kw: {})


def test_runner_records_finetuned_model_version_after_lazy_init():
    from app.schemas.grammar_evaluation import GRAMMAR_EVALUATOR_VERSION

    res = _run_with_lazy_backend(model_id="speakwise/speakwise-gector-full-ft")
    payload = res.report_payload
    assert payload["dimensionResults"]["grammar"]["evaluatorVersion"] == GRAMMAR_EVALUATOR_VERSION
    assert payload["modelVersions"]["grammar"] == "speakwise-gector-full-ft"
    assert payload["modelVersions"]["grammar"] != "uninitialized"


def test_runner_records_pretrained_fallback_model_version():
    from app.schemas.grammar_evaluation import GRAMMAR_EVALUATOR_VERSION

    res = _run_with_lazy_backend(model_id="gotutiyan/gector-roberta-base-5k")
    payload = res.report_payload
    assert payload["dimensionResults"]["grammar"]["evaluatorVersion"] == GRAMMAR_EVALUATOR_VERSION
    assert payload["modelVersions"]["grammar"] == "gector-roberta-base-5k"


def test_runner_unconfigured_provider_falls_back_to_evaluator_version():
    from app.schemas.grammar_evaluation import GRAMMAR_EVALUATOR_VERSION
    from app.services.assessment_pipeline_runner import AssessmentPipelineRunner
    from app.services.grammar_evaluator import GrammarEvaluator
    from app.services.grammar_provider_adapter import UnconfiguredGrammarProvider

    ev_svc = _StubEvidenceService(_make_fake_session_evidence())
    runner = AssessmentPipelineRunner(
        fluency_evaluator=_StubFluencyEvaluator(ev_svc),
        grammar_evaluator=GrammarEvaluator(
            provider=UnconfiguredGrammarProvider(), evidence_service=ev_svc
        ),
        evidence_service=ev_svc,
    )
    payload = runner.run(_make_claimed_job(), lambda _stage, **_kw: {}).report_payload
    assert payload["dimensionResults"]["grammar"]["status"] == "UNAVAILABLE"
    assert payload["dimensionResults"]["grammar"]["evaluatorVersion"] == GRAMMAR_EVALUATOR_VERSION
    assert payload["modelVersions"]["grammar"] == GRAMMAR_EVALUATOR_VERSION
    assert payload["modelVersions"]["grammar"] not in ("none", "uninitialized")


def test_runner_failed_lazy_provider_isolates_failure_and_never_persists_uninitialized():
    from app.schemas.grammar_evaluation import GRAMMAR_EVALUATOR_VERSION

    res = _run_with_lazy_backend(
        model_id="speakwise/speakwise-gector-full-ft", fail_init=True
    )
    payload = res.report_payload
    assert payload["dimensionResults"]["fluency"]["status"] == "SCORED"
    assert payload["dimensionResults"]["grammar"]["status"] == "UNAVAILABLE"
    assert payload["dimensionResults"]["grammar"]["evaluatorVersion"] == GRAMMAR_EVALUATOR_VERSION
    assert payload["modelVersions"]["grammar"] == GRAMMAR_EVALUATOR_VERSION
    assert payload["modelVersions"]["grammar"] not in ("none", "uninitialized")


def test_runner_retry_reuse_preserves_existing_grammar_model_version():
    from app.schemas.grammar_evaluation import GRAMMAR_EVALUATOR_VERSION
    from app.services.assessment_pipeline_runner import AssessmentPipelineRunner
    from app.services.grammar_evaluator import GrammarEvaluator

    # Runner is now configured with fine-tuned model, but existing valid grammar
    # result was produced by the original pretrained model with matching evaluatorVersion.
    backend = GectorGrammarBackend(
        model_id="speakwise/speakwise-gector-full-ft",
        local_files_only=True,
        loader=lambda **_kw: (_ for _ in ()).throw(AssertionError("Should not re-evaluate")),
    )
    adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="speakwise-gector-full-ft",
        timeout_seconds=20.0,
    )
    ev_svc = _StubEvidenceService(_make_fake_session_evidence())
    runner = AssessmentPipelineRunner(
        fluency_evaluator=_StubFluencyEvaluator(ev_svc),
        grammar_evaluator=GrammarEvaluator(provider=adapter, evidence_service=ev_svc),
        evidence_service=ev_svc,
        grammar_evaluator_version=GRAMMAR_EVALUATOR_VERSION,
    )
    existing_job_data = {
        "dimensionResults": {
            "grammar": {
                "score": 88.0,
                "confidence": 0.80,
                "status": "SCORED",
                "evidenceSummary": "Previously evaluated grammar.",
                "strengths": [],
                "areasToImprove": [],
                "evaluatorVersion": GRAMMAR_EVALUATOR_VERSION,
            }
        },
        "modelVersions": {
            "grammar": "gector-roberta-base-5k",
        },
    }
    payload = runner.run(_make_claimed_job(existing_job_data), lambda _stage, **_kw: {}).report_payload
    # Reused without re-invoking backend; preserves original modelVersions.grammar!
    assert backend.is_initialized is False
    assert payload["dimensionResults"]["grammar"]["evaluatorVersion"] == GRAMMAR_EVALUATOR_VERSION
    assert payload["dimensionResults"]["grammar"]["score"] == 88.0
    assert payload["modelVersions"]["grammar"] == "gector-roberta-base-5k"
