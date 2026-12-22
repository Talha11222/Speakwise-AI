from typing import Any, Optional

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
from app.services.assessment_pipeline_runner import (
    DIMENSION_FLUENCY,
    DIMENSION_GRAMMAR,
    DIMENSION_PRONUNCIATION,
    DIMENSION_VOCABULARY,
    AssessmentPipelineRunner,
)
from app.services.firestore_assessment_service import ClaimedAssessmentJob
from app.services.firestore_evidence_service import (
    CommittedTurnEvidence,
    SessionCommittedEvidenceResult,
)
from app.services.fluency_evaluator import FluencyEvaluator
from app.services.pronunciation_evaluator import PronunciationEvaluator
from app.services.vocabulary_evaluator import (
    VOCABULARY_EVALUATOR_VERSION,
    VocabularyEvaluator,
    evaluate_committed_turn_evidence,
)


def _make_turn_evidence(
    *,
    turn_id: str,
    word_count: int,
    pron_metrics: Optional[TurnPronunciationMetricsSchema] = None,
) -> TurnEvidenceDocumentSchema:
    words = [
        WordTimestampSchema(word=f"w{i}", start_sec=0.1 * i, end_sec=0.1 * i + 0.08)
        for i in range(max(1, word_count))
    ]
    return TurnEvidenceDocumentSchema(
        session_id="sess_vocab_1",
        turn_id=turn_id,
        uid="user_vocab_1",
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
            word_count=word_count,
            timestamped_word_count=word_count,
            duration_sec=5.0,
            words=[
                {"word": w.word, "start_sec": w.start_sec, "end_sec": w.end_sec}
                for w in words[:word_count]
            ],
        ),
        fluency_metrics=TurnFluencyMetricsSchema(
            wpm=130.0,
            articulation_rate_wpm=150.0,
            pauses_per_minute=4.0,
            mean_pause_duration_sec=0.35,
            max_pause_duration_sec=0.45,
            long_pause_count=0,
            mean_length_of_run=7.0,
        ),
        quality=EvidenceQualitySchema(confidence=0.9),
        pronunciation_metrics=pron_metrics,
    )


def _committed_turn(
    turn_id: str,
    turn_number: int,
    transcript: str,
    *,
    pron_metrics: Optional[TurnPronunciationMetricsSchema] = None,
) -> CommittedTurnEvidence:
    word_count = max(1, len(transcript.split()))
    return CommittedTurnEvidence(
        turn_id=turn_id,
        turn_number=turn_number,
        user_transcript=transcript,
        audio_duration_sec=5.0,
        user_created_at=1000 + turn_number,
        ai_status="COMPLETED",
        evidence_state="PRESENT",
        evidence=_make_turn_evidence(
            turn_id=turn_id,
            word_count=word_count,
            pron_metrics=pron_metrics,
        ),
    )


def _session_evidence(turns: list[CommittedTurnEvidence]) -> SessionCommittedEvidenceResult:
    return SessionCommittedEvidenceResult(
        session_id="sess_vocab_1",
        uid="user_vocab_1",
        session_status="COMPLETED",
        committed_turns=turns,
        orphan_evidence_count=0,
        missing_evidence_count=0,
        malformed_evidence_count=0,
    )


def test_repetitive_basic_vs_rich_varied_transcript() -> None:
    basic_turns = [
        _committed_turn(
            "turn_1",
            1,
            "I think the city is very good and very nice. It has good food and good people.",
        ),
        _committed_turn(
            "turn_2",
            2,
            "I like good things and I do a lot of good things with my good friends a lot.",
        ),
        _committed_turn(
            "turn_3",
            3,
            "Everything is really good and very big and nice for me every day.",
        ),
    ]
    rich_turns = [
        _committed_turn(
            "turn_1",
            1,
            "Urban infrastructure requires pragmatic planning so commuters consistently experience reliable, punctual public transit across metropolitan corridors.",
        ),
        _committed_turn(
            "turn_2",
            2,
            "Sustainable neighborhoods foster civic engagement while mitigating traffic congestion, air pollution, and socioeconomic isolation.",
        ),
        _committed_turn(
            "turn_3",
            3,
            "Municipal policymakers should collaborate with local entrepreneurs to revitalize neglected districts and expand cultural amenities.",
        ),
    ]

    basic_res = evaluate_committed_turn_evidence(_session_evidence(basic_turns))
    rich_res = evaluate_committed_turn_evidence(_session_evidence(rich_turns))

    assert basic_res.status == "SCORED"
    assert rich_res.status == "SCORED"
    assert basic_res.score is not None and rich_res.score is not None
    assert rich_res.score - basic_res.score >= 25.0
    assert any("good" in area.lower() for area in basic_res.areas_to_improve)
    assert any(
        any(w in s.lower() for w in ("pragmatic", "commuters", "policymakers", "revitalize", "mitigating", "congestion"))
        for s in rich_res.strengths
    )


def test_asr_garble_does_not_inflate_sophistication() -> None:
    clean_turns = [
        _committed_turn("turn_1", 1, "I went to the park and saw a dog running near the big tree."),
        _committed_turn("turn_2", 2, "Then we sat down and had some cold water before going back home."),
    ]
    garble_turns = [
        _committed_turn("turn_1", 1, "I went to the park zqxvpt blarglefoo and saw a dog near the big tree."),
        _committed_turn("turn_2", 2, "Then we sat down krrtzwop and had some cold water before going back home."),
    ]

    clean_res = evaluate_committed_turn_evidence(_session_evidence(clean_turns))
    garble_res = evaluate_committed_turn_evidence(_session_evidence(garble_turns))

    assert clean_res.score is not None and garble_res.score is not None
    assert garble_res.advanced_word_count == clean_res.advanced_word_count
    assert garble_res.score <= clean_res.score + 5.0


def test_short_and_single_turn_confidence_gates() -> None:
    too_short = _session_evidence([
        _committed_turn("turn_1", 1, "Hello yes I like music today."),
        _committed_turn("turn_2", 2, "It is fun."),
    ])
    unavail = evaluate_committed_turn_evidence(too_short)
    assert unavail.status == "UNAVAILABLE"
    assert unavail.score is None
    assert unavail.confidence == 0.0

    single_turn = _session_evidence([
        _committed_turn(
            "turn_1",
            1,
            "Urban planners often design walkable neighborhoods to encourage community interaction and sustainable mobility across modern cities.",
        ),
    ])
    low_conf_single = evaluate_committed_turn_evidence(single_turn)
    assert low_conf_single.status == "LOW_CONFIDENCE"
    assert low_conf_single.score is not None
    assert low_conf_single.confidence is not None
    assert low_conf_single.confidence <= 0.55

    short_two_turns = _session_evidence([
        _committed_turn("turn_1", 1, "Today I studied English with my classmates at the library."),
        _committed_turn("turn_2", 2, "We practiced speaking about travel and technology."),
    ])
    low_conf_words = evaluate_committed_turn_evidence(short_two_turns)
    assert low_conf_words.status == "LOW_CONFIDENCE"
    assert low_conf_words.confidence is not None
    assert low_conf_words.confidence <= 0.55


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
            score=85.0,
            confidence=0.82,
            evidence_summary="Stub grammar evaluation.",
            strengths=["Consistent tense usage."],
            areas_to_improve=[],
            provider_version="stub-gector-v1",
        )


def test_assessment_pipeline_runner_produces_all_four_dimensions() -> None:
    pron_metrics = TurnPronunciationMetricsSchema(
        status="SCORED",
        phone_count=40,
        substitution_count=2,
        deletion_count=0,
        addition_count=0,
        flagged_word_count=1,
        provisional_accuracy_score=90.0,
        task_a_total_score=84.0,
        task_a_model_version="task-a-a3-3seed-v1",
        flagged_words=["prudent"],
    )
    turns = [
        _committed_turn(
            "turn_1",
            1,
            "Prudent urban planning encourages sustainable transit and reduces traffic congestion across growing metropolitan cities.",
            pron_metrics=pron_metrics,
        ),
        _committed_turn(
            "turn_2",
            2,
            "Local communities benefit when municipal policymakers prioritize accessible parks, walkable neighborhoods, and reliable public services.",
            pron_metrics=pron_metrics,
        ),
        _committed_turn(
            "turn_3",
            3,
            "Collaborative civic initiatives help residents share innovative ideas and strengthen long-term neighborhood resilience.",
            pron_metrics=pron_metrics,
        ),
    ]
    evidence = _session_evidence(turns)
    ev_svc = _StubEvidenceService(evidence)

    runner = AssessmentPipelineRunner(
        fluency_evaluator=FluencyEvaluator(evidence_service=ev_svc),  # type: ignore[arg-type]
        grammar_evaluator=_StubGrammarEvaluator(),  # type: ignore[arg-type]
        evidence_service=ev_svc,  # type: ignore[arg-type]
        pronunciation_evaluator=PronunciationEvaluator(evidence_service=ev_svc),  # type: ignore[arg-type]
        vocabulary_evaluator=VocabularyEvaluator(evidence_service=ev_svc),  # type: ignore[arg-type]
    )

    job = ClaimedAssessmentJob(
        uid="user_vocab_1",
        session_id="sess_vocab_1",
        assessment_id="sess_vocab_1",
        attempt_count=1,
        lease_owner="worker_1",
        lease_expires_at=9999999999,
        job_data={},
    )
    checkpoints: list[dict[str, Any]] = []

    def renew_lease(stage: str, **kwargs: Any) -> dict[str, Any]:
        checkpoints.append({"stage": stage, **kwargs})
        return {}

    result = runner.run(job, renew_lease)
    dims = result.report_payload["dimensionResults"]
    vers = result.report_payload["modelVersions"]

    assert DIMENSION_FLUENCY in dims
    assert DIMENSION_GRAMMAR in dims
    assert DIMENSION_PRONUNCIATION in dims
    assert DIMENSION_VOCABULARY in dims
    assert dims[DIMENSION_VOCABULARY]["status"] == "SCORED"
    assert dims[DIMENSION_VOCABULARY]["evaluatorVersion"] == VOCABULARY_EVALUATOR_VERSION
    assert vers[DIMENSION_VOCABULARY] == VOCABULARY_EVALUATOR_VERSION
