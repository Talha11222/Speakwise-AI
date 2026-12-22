from typing import Any, Optional

import pytest

from app.schemas.conversation import WordTimestampSchema
from app.schemas.grammar_evaluation import GrammarEvaluationResultSchema
from app.schemas.turn_evidence import (
    AudioAnalysisSummarySchema,
    EvidenceQualitySchema,
    TurnEvidenceDocumentSchema,
    TurnFluencyMetricsSchema,
    TurnPronunciationMetricsSchema,
    WhisperEvidenceSummarySchema,
)
from app.services.assessment_pipeline_runner import AssessmentPipelineRunner
from app.services.coherence_evaluator import CoherenceEvaluator
from app.services.firestore_assessment_service import ClaimedAssessmentJob
from app.services.firestore_evidence_service import (
    CommittedTurnEvidence,
    SessionCommittedEvidenceResult,
)
from app.services.fluency_evaluator import FluencyEvaluator
from app.services.overall_scorecard import (
    compute_overall_scorecard,
    map_score_to_learning_tier,
)
from app.services.pronunciation_evaluator import PronunciationEvaluator
from app.services.vocabulary_evaluator import VocabularyEvaluator


def test_full_five_dimension_aggregation_and_synthesis() -> None:
    dims = {
        "fluency": {
            "score": 88.0,
            "confidence": 0.90,
            "status": "SCORED",
            "strengths": ["Smooth speech rate with few long pauses."],
            "areasToImprove": [],
        },
        "grammar": {
            "score": 68.0,
            "confidence": 0.80,
            "status": "SCORED",
            "strengths": [],
            "areasToImprove": ["Watch subject-verb agreement in past tense."],
        },
        "pronunciation": {
            "score": 82.0,
            "confidence": 0.85,
            "status": "SCORED",
            "strengths": ["Clear vowel articulation across most words."],
            "areasToImprove": ["Check stress on multisyllabic words."],
        },
        "vocabulary": {
            "score": 79.0,
            "confidence": 0.75,
            "status": "SCORED",
            "strengths": ["Used precise terms such as 'pragmatic', 'mitigating'."],
            "areasToImprove": [],
        },
        "coherence": {
            "score": 73.0,
            "confidence": 0.70,
            "status": "SCORED",
            "strengths": ["Connected ideas across turns."],
            "areasToImprove": ["Use a wider variety of contrast transitions."],
        },
    }

    res = compute_overall_scorecard(
        dims,
        expected_dimensions=["fluency", "grammar", "pronunciation", "vocabulary", "coherence"],
    )

    # (88 + 68 + 82 + 79 + 73) / 5 = 78.0
    assert res.overall_score == 78.0
    # (0.90 + 0.80 + 0.85 + 0.75 + 0.70) / 5 * (5 / 5) = 0.80
    assert res.overall_confidence == 0.80
    assert res.learning_tier_recommendation == "COMPETENT"
    assert len(res.strengths) == 3
    assert res.strengths[0].startswith("Fluency (88.0/100):")
    assert len(res.areas_to_improve) == 2
    assert res.areas_to_improve[0].startswith("Grammar (68.0/100):")
    assert res.areas_to_improve[1].startswith("Coherence (73.0/100):")


def test_partial_availability_excludes_unavailable_from_denominator() -> None:
    dims = {
        "fluency": {"score": 90.0, "confidence": 0.90, "status": "SCORED", "strengths": ["Steady pace."]},
        "grammar": {"score": None, "confidence": None, "status": "UNAVAILABLE"},
        "pronunciation": {"score": 80.0, "confidence": 0.80, "status": "SCORED"},
        "vocabulary": {"score": 70.0, "confidence": 0.70, "status": "LOW_CONFIDENCE", "areasToImprove": ["Expand synonyms."]},
        "coherence": {"score": 80.0, "confidence": 0.80, "status": "SCORED"},
    }

    res = compute_overall_scorecard(
        dims,
        expected_dimensions=["fluency", "grammar", "pronunciation", "vocabulary", "coherence"],
    )

    # (90 + 80 + 70 + 80) / 4 = 80.0 (grammar NOT treated as 0)
    assert res.overall_score == 80.0
    # mean_conf = (0.9 + 0.8 + 0.7 + 0.8)/4 = 0.80; coverage = 4/5 = 0.80 -> 0.64
    assert res.overall_confidence == 0.64
    assert res.learning_tier_recommendation == "COMPETENT"


def test_all_dimensions_unavailable_returns_null_score_and_zero_confidence() -> None:
    dims = {
        "fluency": {"score": None, "confidence": None, "status": "UNAVAILABLE"},
        "grammar": {"score": None, "confidence": None, "status": "UNAVAILABLE"},
        "pronunciation": {"score": None, "confidence": None, "status": "UNAVAILABLE"},
        "vocabulary": {"score": None, "confidence": 0.0, "status": "UNAVAILABLE"},
        "coherence": {"score": None, "confidence": 0.0, "status": "UNAVAILABLE"},
    }

    res = compute_overall_scorecard(dims)
    assert res.overall_score is None
    assert res.overall_confidence == 0.0
    assert res.learning_tier_recommendation is None
    assert res.strengths == []
    assert res.areas_to_improve == []


@pytest.mark.parametrize(
    ("score", "expected_tier"),
    [
        (0.0, "FOUNDATION"),
        (49.9, "FOUNDATION"),
        (50.0, "DEVELOPING"),
        (69.9, "DEVELOPING"),
        (70.0, "COMPETENT"),
        (84.9, "COMPETENT"),
        (85.0, "ADVANCED"),
        (100.0, "ADVANCED"),
    ],
)
def test_learning_tier_boundaries(score: float, expected_tier: str) -> None:
    assert map_score_to_learning_tier(score) == expected_tier


class _StubEvidenceService:
    def __init__(self, result: SessionCommittedEvidenceResult) -> None:
        self._result = result

    def load_committed_turn_evidence(
        self, *, verified_uid: str, session_id: str
    ) -> SessionCommittedEvidenceResult:
        return self._result


class _StubGrammarEvaluator:
    def evaluate_committed_evidence(
        self, session_evidence: SessionCommittedEvidenceResult
    ) -> GrammarEvaluationResultSchema:
        return GrammarEvaluationResultSchema(
            session_id=session_evidence.session_id,
            status="SCORED",
            score=84.0,
            confidence=0.82,
            evidence_summary="Stub grammar evaluation.",
            strengths=["Accurate verb tenses across turns."],
            areas_to_improve=[],
            provider_version="stub-gector-v1",
        )


def _make_turn(turn_id: str, turn_number: int, transcript: str) -> CommittedTurnEvidence:
    words = transcript.split()
    ts_words = [
        WordTimestampSchema(word=f"w{i}", start_sec=0.1 * i, end_sec=0.1 * i + 0.08)
        for i in range(len(words))
    ]
    ev = TurnEvidenceDocumentSchema(
        session_id="sess_scorecard_1",
        turn_id=turn_id,
        uid="user_scorecard_1",
        extraction_status="COMPLETED",
        created_at=1000,
        updated_at=1000,
        audio_summary=AudioAnalysisSummarySchema(
            sample_rate_hz=16000,
            channels=1,
            bits_per_sample=16,
            total_duration_sec=5.0,
            speech_duration_sec=4.2,
            silence_duration_sec=0.8,
            speech_ratio=0.84,
            speech_duration_reliable=True,
        ),
        whisper_summary=WhisperEvidenceSummarySchema(
            word_count=len(words),
            timestamped_word_count=len(words),
            duration_sec=5.0,
            words=[
                {"word": w.word, "start_sec": w.start_sec, "end_sec": w.end_sec}
                for w in ts_words
            ],
        ),
        fluency_metrics=TurnFluencyMetricsSchema(
            wpm=132.0,
            articulation_rate_wpm=150.0,
            pauses_per_minute=3.5,
            mean_pause_duration_sec=0.35,
            max_pause_duration_sec=0.45,
            long_pause_count=0,
            mean_length_of_run=8.0,
        ),
        quality=EvidenceQualitySchema(confidence=0.90),
        pronunciation_metrics=TurnPronunciationMetricsSchema(
            status="SCORED",
            phone_count=45,
            substitution_count=2,
            deletion_count=0,
            addition_count=0,
            flagged_word_count=1,
            provisional_accuracy_score=91.0,
            task_a_total_score=86.0,
            task_a_model_version="task-a-a3-3seed-v1",
            flagged_words=["pragmatic"],
        ),
    )
    return CommittedTurnEvidence(
        turn_id=turn_id,
        turn_number=turn_number,
        user_transcript=transcript,
        audio_duration_sec=5.0,
        user_created_at=1000 + turn_number,
        ai_status="COMPLETED",
        evidence_state="PRESENT",
        evidence=ev,
    )


def test_pipeline_runner_persists_overall_scorecard_for_five_dimensions() -> None:
    turns = [
        _make_turn(
            "turn_1",
            1,
            "Prudent urban planning encourages sustainable transit because commuters rely on punctual trains across growing metropolitan cities.",
        ),
        _make_turn(
            "turn_2",
            2,
            "However, local communities also benefit when policymakers prioritize walkable neighborhoods; for example, green parks improve civic life.",
        ),
        _make_turn(
            "turn_3",
            3,
            "Furthermore, collaborative transit initiatives help residents mitigate congestion and strengthen long-term neighborhood resilience.",
        ),
    ]
    session_ev = SessionCommittedEvidenceResult(
        session_id="sess_scorecard_1",
        uid="user_scorecard_1",
        session_status="COMPLETED",
        committed_turns=turns,
        orphan_evidence_count=0,
        missing_evidence_count=0,
        malformed_evidence_count=0,
    )
    ev_svc = _StubEvidenceService(session_ev)

    runner = AssessmentPipelineRunner(
        fluency_evaluator=FluencyEvaluator(evidence_service=ev_svc),  # type: ignore[arg-type]
        grammar_evaluator=_StubGrammarEvaluator(),  # type: ignore[arg-type]
        evidence_service=ev_svc,  # type: ignore[arg-type]
        pronunciation_evaluator=PronunciationEvaluator(evidence_service=ev_svc),  # type: ignore[arg-type]
        vocabulary_evaluator=VocabularyEvaluator(evidence_service=ev_svc),  # type: ignore[arg-type]
        coherence_evaluator=CoherenceEvaluator(evidence_service=ev_svc),  # type: ignore[arg-type]
    )
    job = ClaimedAssessmentJob(
        uid="user_scorecard_1",
        session_id="sess_scorecard_1",
        assessment_id="sess_scorecard_1",
        attempt_count=1,
        lease_owner="worker_1",
        lease_expires_at=9999999999,
        job_data={},
    )
    res = runner.run(job, lambda stage, **kw: {})
    payload = res.report_payload

    assert payload["overallScore"] is not None
    assert 0.0 <= payload["overallScore"] <= 100.0
    assert payload["overallConfidence"] is not None
    assert 0.0 < payload["overallConfidence"] <= 1.0
    assert payload["learningTierRecommendation"] in {
        "FOUNDATION",
        "DEVELOPING",
        "COMPETENT",
        "ADVANCED",
    }
    assert len(payload["strengths"]) >= 1
    assert isinstance(payload["areasToImprove"], list)


def test_app_lifespan_wires_all_five_evaluators_into_live_runner() -> None:
    from fastapi.testclient import TestClient

    from app.api.routes import assessment as assessment_routes
    from app.core.config import Settings, get_settings
    from app.main import create_app
    from tests.conftest import FakeTransactionalFirestore

    db = FakeTransactionalFirestore()
    settings = Settings(
        app_env="test",
        grammar_provider_enabled=True,
        pronunciation_provider_enabled=True,
        assessment_startup_recovery_enabled=False,
        assessment_periodic_recovery_enabled=True,
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[assessment_routes.get_assessment_service] = (
        lambda: assessment_routes.get_assessment_service(db=db)
    )
    app.dependency_overrides[assessment_routes.get_evidence_service] = (
        lambda: assessment_routes.get_evidence_service(db=db)
    )
    app.dependency_overrides[assessment_routes.get_grammar_provider] = (
        lambda: None
    )

    with TestClient(app):
        runner = app.state.periodic_recovery._job_manager._runner
        assert isinstance(runner, AssessmentPipelineRunner)
        assert runner._fluency_evaluator is not None
        assert runner._grammar_evaluator is not None
        assert runner._pronunciation_evaluator is not None
        assert runner._vocabulary_evaluator is not None
        assert runner._coherence_evaluator is not None
