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
    DIMENSION_COHERENCE,
    DIMENSION_FLUENCY,
    DIMENSION_GRAMMAR,
    DIMENSION_PRONUNCIATION,
    DIMENSION_VOCABULARY,
    AssessmentPipelineRunner,
)
from app.services.coherence_evaluator import (
    COHERENCE_EVALUATOR_VERSION,
    CoherenceEvaluator,
    evaluate_committed_turn_evidence,
)
from app.services.firestore_assessment_service import ClaimedAssessmentJob
from app.services.firestore_evidence_service import (
    CommittedTurnEvidence,
    SessionCommittedEvidenceResult,
)
from app.services.fluency_evaluator import FluencyEvaluator
from app.services.pronunciation_evaluator import PronunciationEvaluator
from app.services.vocabulary_evaluator import VocabularyEvaluator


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
        session_id="sess_coh_1",
        turn_id=turn_id,
        uid="user_coh_1",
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
        session_id="sess_coh_1",
        uid="user_coh_1",
        session_status="COMPLETED",
        committed_turns=turns,
        orphan_evidence_count=0,
        missing_evidence_count=0,
        malformed_evidence_count=0,
    )


def test_fragmented_vs_cohesive_transcript() -> None:
    fragmented_turns = [
        _committed_turn("turn_1", 1, "Bananas are yellow."),
        _committed_turn("turn_2", 2, "My laptop broke."),
        _committed_turn("turn_3", 3, "Winter snow falls."),
        _committed_turn("turn_4", 4, "Soccer players run."),
        _committed_turn("turn_5", 5, "Coffee tastes bitter."),
        _committed_turn("turn_6", 6, "Subways arrive late."),
        _committed_turn("turn_7", 7, "Books have pages."),
        _committed_turn("turn_8", 8, "Mountains look tall."),
        _committed_turn("turn_9", 9, "Rainbows need sun."),
        _committed_turn("turn_10", 10, "Clocks measure time."),
        _committed_turn("turn_11", 11, "Oceans hold whales."),
        _committed_turn("turn_12", 12, "Pencils use graphite."),
        _committed_turn("turn_13", 13, "Trains carry cargo."),
        _committed_turn("turn_14", 14, "Music brings joy."),
    ]
    cohesive_turns = [
        _committed_turn(
            "turn_1",
            1,
            "Time management is essential for university students because coursework deadlines often overlap during midterms.",
        ),
        _committed_turn(
            "turn_2",
            2,
            "However, managing study schedules becomes easier when students break large assignments into smaller tasks. For example, setting daily study goals prevents last-minute stress.",
        ),
        _committed_turn(
            "turn_3",
            3,
            "Furthermore, consistent study habits improve long-term retention; therefore, students feel more confident during final exams.",
        ),
    ]

    frag_res = evaluate_committed_turn_evidence(_session_evidence(fragmented_turns))
    coh_res = evaluate_committed_turn_evidence(_session_evidence(cohesive_turns))

    assert frag_res.status == "SCORED"
    assert coh_res.status == "SCORED"
    assert frag_res.score is not None and coh_res.score is not None
    assert coh_res.score - frag_res.score >= 45.0
    assert coh_res.transition_categories_used >= 3
    assert any(
        any(m in s.lower() for m in ("because", "however", "for example", "furthermore", "therefore"))
        for s in coh_res.strengths
    )
    assert len(frag_res.areas_to_improve) >= 2


def test_repetitive_copy_paste_does_not_score_high_continuity() -> None:
    repeated_sentence = (
        "Public transportation reduces traffic congestion and helps commuters travel across the city quickly every morning."
    )
    copy_paste_turns = [
        _committed_turn("turn_1", 1, repeated_sentence),
        _committed_turn("turn_2", 2, repeated_sentence),
        _committed_turn("turn_3", 3, repeated_sentence),
    ]
    res = evaluate_committed_turn_evidence(_session_evidence(copy_paste_turns))

    assert res.status == "SCORED"
    assert res.continuity_overlap is not None and res.continuity_overlap > 0.9
    assert res.score is not None and res.score < 55.0
    assert any("repeated" in a.lower() for a in res.areas_to_improve)


def test_short_and_single_turn_confidence_gates() -> None:
    too_short = _session_evidence([
        _committed_turn("turn_1", 1, "I like reading books."),
        _committed_turn("turn_2", 2, "Reading is relaxing."),
    ])
    unavail = evaluate_committed_turn_evidence(too_short)
    assert unavail.status == "UNAVAILABLE"
    assert unavail.score is None
    assert unavail.confidence == 0.0

    single_turn = _session_evidence([
        _committed_turn(
            "turn_1",
            1,
            "Effective communication matters in teamwork because teammates must understand shared goals; however, misunderstandings still happen when schedules are rushed.",
        ),
    ])
    low_single = evaluate_committed_turn_evidence(single_turn)
    assert low_single.status == "LOW_CONFIDENCE"
    assert low_single.score is not None
    assert low_single.confidence is not None
    assert low_single.confidence <= 0.55

    short_two_turns = _session_evidence([
        _committed_turn("turn_1", 1, "I enjoy studying history because it explains modern events."),
        _committed_turn("turn_2", 2, "For example, economic shifts often shape political decisions."),
    ])
    low_words = evaluate_committed_turn_evidence(short_two_turns)
    assert low_words.status == "LOW_CONFIDENCE"
    assert low_words.confidence is not None
    assert low_words.confidence <= 0.55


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


def test_assessment_pipeline_runner_produces_all_five_dimensions() -> None:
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
            "Prudent urban planning encourages sustainable transit because commuters need reliable connections across growing metropolitan cities.",
            pron_metrics=pron_metrics,
        ),
        _committed_turn(
            "turn_2",
            2,
            "However, local communities also benefit when policymakers prioritize walkable neighborhoods; for example, parks improve civic life.",
            pron_metrics=pron_metrics,
        ),
        _committed_turn(
            "turn_3",
            3,
            "Furthermore, collaborative transit initiatives help residents reduce congestion and strengthen long-term neighborhood resilience.",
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
        coherence_evaluator=CoherenceEvaluator(evidence_service=ev_svc),  # type: ignore[arg-type]
    )

    job = ClaimedAssessmentJob(
        uid="user_coh_1",
        session_id="sess_coh_1",
        assessment_id="sess_coh_1",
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

    for key in (
        DIMENSION_FLUENCY,
        DIMENSION_GRAMMAR,
        DIMENSION_PRONUNCIATION,
        DIMENSION_VOCABULARY,
        DIMENSION_COHERENCE,
    ):
        assert key in dims
        assert dims[key]["status"] == "SCORED"

    assert dims[DIMENSION_COHERENCE]["evaluatorVersion"] == COHERENCE_EVALUATOR_VERSION
    assert vers[DIMENSION_COHERENCE] == COHERENCE_EVALUATOR_VERSION
