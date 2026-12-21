from typing import Any, Optional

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
from app.services.assessment_pipeline_runner import (
    DIMENSION_FLUENCY,
    DIMENSION_PRONUNCIATION,
    AssessmentPipelineRunner,
)
from app.services.firestore_assessment_service import ClaimedAssessmentJob
from app.services.firestore_evidence_service import (
    CommittedTurnEvidence,
    FirestoreEvidenceService,
    SessionCommittedEvidenceResult,
)
from app.services.fluency_evaluator import FluencyEvaluator
from app.services.pronunciation_evaluator import (
    PRONUNCIATION_EVALUATOR_VERSION,
    PRONUNCIATION_MODEL_VERSION,
    PronunciationEvaluator,
    evaluate_committed_pronunciation_evidence,
)
from tests.conftest import FakeTransactionalFirestore


def _make_turn_evidence(
    *,
    turn_id: str,
    word_count: int = 8,
    extraction_status: str = "COMPLETED",
    pron_metrics: Optional[TurnPronunciationMetricsSchema] = None,
) -> TurnEvidenceDocumentSchema:
    words = [
        WordTimestampSchema(word=f"w{i}", start_sec=0.1 * i, end_sec=0.1 * i + 0.08)
        for i in range(word_count)
    ]
    return TurnEvidenceDocumentSchema(
        session_id="sess_0001",
        turn_id=turn_id,
        uid="user_0001",
        extraction_status=extraction_status,  # type: ignore[arg-type]
        created_at=1000,
        updated_at=1000,
        audio_summary=AudioAnalysisSummarySchema(
            sample_rate_hz=16000,
            channels=1,
            bits_per_sample=16,
            total_duration_sec=2.5,
            speech_duration_sec=2.0,
            silence_duration_sec=0.5,
            speech_ratio=0.8,
            speech_duration_reliable=True,
        ),
        whisper_summary=WhisperEvidenceSummarySchema(
            word_count=word_count,
            timestamped_word_count=word_count,
            duration_sec=2.5,
            words=[{"word": w.word, "start_sec": w.start_sec, "end_sec": w.end_sec} for w in words],
        ),
        fluency_metrics=TurnFluencyMetricsSchema(
            wpm=120.0,
            articulation_rate_wpm=140.0,
            pauses_per_minute=4.0,
            mean_pause_duration_sec=0.35,
            max_pause_duration_sec=0.45,
            long_pause_count=0,
            mean_length_of_run=6.0,
        ),
        quality=EvidenceQualitySchema(confidence=0.9),
        pronunciation_metrics=pron_metrics,
    )


def _committed_turn(
    turn_id: str,
    turn_number: int,
    *,
    evidence_state: str = "PRESENT",
    evidence: Optional[TurnEvidenceDocumentSchema] = None,
) -> CommittedTurnEvidence:
    return CommittedTurnEvidence(
        turn_id=turn_id,
        turn_number=turn_number,
        user_transcript="We call it bear today.",
        audio_duration_sec=2.5,
        user_created_at=1000 + turn_number,
        ai_status="COMPLETED",
        evidence_state=evidence_state,  # type: ignore[arg-type]
        evidence=evidence,
    )


def test_pronunciation_evaluator_unavailable_when_no_usable_turns():
    session_ev = SessionCommittedEvidenceResult(
        session_id="sess_0001",
        uid="user_0001",
        session_status="COMPLETED",
        committed_turns=[
            _committed_turn("turn_0001", 1, evidence_state="MISSING", evidence=None),
            _committed_turn(
                "turn_0002",
                2,
                evidence=_make_turn_evidence(turn_id="turn_0002", pron_metrics=None),
            ),
            _committed_turn(
                "turn_0003",
                3,
                evidence=_make_turn_evidence(
                    turn_id="turn_0003",
                    pron_metrics=TurnPronunciationMetricsSchema(
                        status="FAILED", unavailable_reason="timeout"
                    ),
                ),
            ),
            _committed_turn(
                "turn_0004",
                4,
                evidence=_make_turn_evidence(
                    turn_id="turn_0004",
                    pron_metrics=TurnPronunciationMetricsSchema(
                        status="SCORED", phone_count=0
                    ),
                ),
            ),
        ],
        orphan_evidence_count=0,
        missing_evidence_count=1,
        malformed_evidence_count=0,
    )
    res = evaluate_committed_pronunciation_evidence(session_ev)
    assert res.status == "UNAVAILABLE"
    assert res.score is None
    assert res.confidence is None
    assert res.usable_turn_count == 0
    assert res.excluded_turn_count == 4
    assert res.strengths == []
    assert res.areas_to_improve == []
    dim = res.to_dimension_result()
    assert dim.status == "UNAVAILABLE" and dim.score is None


def test_pronunciation_evaluator_mixed_turns_and_low_confidence_cap():
    # Single-turn session -> capped at 0.55 -> LOW_CONFIDENCE
    single_turn = SessionCommittedEvidenceResult(
        session_id="sess_0001",
        uid="user_0001",
        session_status="COMPLETED",
        committed_turns=[
            _committed_turn(
                "turn_0001",
                1,
                evidence=_make_turn_evidence(
                    turn_id="turn_0001",
                    pron_metrics=TurnPronunciationMetricsSchema(
                        status="SCORED",
                        phone_count=30,
                        substitution_count=0,
                        deletion_count=0,
                        addition_count=0,
                    ),
                ),
            )
        ],
        orphan_evidence_count=0,
        missing_evidence_count=0,
        malformed_evidence_count=0,
    )
    res_single = evaluate_committed_pronunciation_evidence(single_turn)
    assert res_single.status == "LOW_CONFIDENCE"
    assert res_single.confidence == 0.55
    assert res_single.score == 100.0

    # Three usable turns with mixed clean + substitution/deletion/addition -> SCORED
    turns = [
        _committed_turn(
            "turn_0001",
            1,
            evidence=_make_turn_evidence(
                turn_id="turn_0001",
                pron_metrics=TurnPronunciationMetricsSchema(
                    status="SCORED",
                    phone_count=20,
                    substitution_count=0,
                    deletion_count=0,
                    addition_count=0,
                ),
            ),
        ),
        _committed_turn(
            "turn_0002",
            2,
            evidence=_make_turn_evidence(
                turn_id="turn_0002",
                pron_metrics=TurnPronunciationMetricsSchema(
                    status="SCORED",
                    phone_count=20,
                    substitution_count=2,
                    deletion_count=1,
                    addition_count=1,
                    phone_issues=[
                        PronunciationPhoneIssueSchema(
                            word_index=0,
                            word="bear",
                            phone="R",
                            start_sec=0.2,
                            end_sec=0.3,
                            error_type="substitution",
                            error_prob=0.81,
                            alt_phone="EH",
                        ),
                        PronunciationPhoneIssueSchema(
                            word_index=1,
                            word="think",
                            phone="TH",
                            start_sec=0.4,
                            end_sec=0.5,
                            error_type="substitution",
                            error_prob=0.77,
                            alt_phone="T",
                        ),
                    ],
                    boundary_issues=[
                        PronunciationBoundaryIssueSchema(
                            boundary_index=2, time_sec=0.35, addition_prob=0.70
                        )
                    ],
                    flagged_words=["bear", "think"],
                ),
            ),
        ),
        _committed_turn(
            "turn_0003",
            3,
            evidence=_make_turn_evidence(
                turn_id="turn_0003",
                pron_metrics=TurnPronunciationMetricsSchema(
                    status="SCORED",
                    phone_count=20,
                    substitution_count=1,
                    deletion_count=0,
                    addition_count=0,
                    phone_issues=[
                        PronunciationPhoneIssueSchema(
                            word_index=0,
                            word="bear",
                            phone="R",
                            start_sec=0.2,
                            end_sec=0.3,
                            error_type="substitution",
                            error_prob=0.75,
                            alt_phone="EH",
                        )
                    ],
                    flagged_words=["bear"],
                ),
            ),
        ),
    ]
    res_multi = evaluate_committed_pronunciation_evidence(
        SessionCommittedEvidenceResult(
            session_id="sess_0001",
            uid="user_0001",
            session_status="COMPLETED",
            committed_turns=turns,
            orphan_evidence_count=0,
            missing_evidence_count=0,
            malformed_evidence_count=0,
        )
    )
    assert res_multi.status == "SCORED"
    assert res_multi.total_phones == 60
    assert res_multi.total_substitutions == 3
    assert res_multi.total_deletions == 1
    assert res_multi.total_additions == 1
    # weighted = 3 + 1 + 0.5 = 4.5 / 60 = 0.075 -> score = 92.5
    assert res_multi.score == 92.5
    assert res_multi.confidence is not None and res_multi.confidence >= 0.60
    assert len(res_multi.areas_to_improve) >= 2
    assert any("bear" in a for a in res_multi.areas_to_improve)
    dim = res_multi.to_dimension_result()
    assert dim.status == "SCORED" and dim.score == 92.5 and dim.evaluator_version == PRONUNCIATION_EVALUATOR_VERSION


class _FakeEvidenceService(FirestoreEvidenceService):
    def __init__(self, session_ev: SessionCommittedEvidenceResult) -> None:
        super().__init__(FakeTransactionalFirestore())
        self._session_ev = session_ev
        self.load_calls = 0

    def load_committed_turn_evidence(self, *, verified_uid: str, session_id: str):
        self.load_calls += 1
        return self._session_ev


def _make_claimed_job(job_data: Optional[dict[str, Any]] = None) -> ClaimedAssessmentJob:
    return ClaimedAssessmentJob(
        assessment_id="assess_0001",
        session_id="sess_0001",
        uid="user_0001",
        attempt_count=1,
        lease_owner="worker_0001",
        lease_expires_at=999999,
        job_data=job_data or {},
    )


def test_runner_populates_checkpoints_reuses_and_isolates_pronunciation():
    turns = [
        _committed_turn(
            f"turn_000{i}",
            i,
            evidence=_make_turn_evidence(
                turn_id=f"turn_000{i}",
                pron_metrics=TurnPronunciationMetricsSchema(
                    status="SCORED",
                    phone_count=20,
                    substitution_count=1 if i == 1 else 0,
                    deletion_count=0,
                    addition_count=0,
                ),
            ),
        )
        for i in (1, 2, 3)
    ]
    session_ev = SessionCommittedEvidenceResult(
        session_id="sess_0001",
        uid="user_0001",
        session_status="COMPLETED",
        committed_turns=turns,
        orphan_evidence_count=0,
        missing_evidence_count=0,
        malformed_evidence_count=0,
    )
    ev_svc = _FakeEvidenceService(session_ev)
    runner = AssessmentPipelineRunner(
        fluency_evaluator=FluencyEvaluator(ev_svc),
        evidence_service=ev_svc,
        pronunciation_evaluator=PronunciationEvaluator(ev_svc),
    )

    lease_calls: list[dict[str, Any]] = []

    def _renew(stage, *, partial_dimension_results=None, partial_model_versions=None):
        lease_calls.append({
            "stage": stage,
            "partial_dims": partial_dimension_results,
            "partial_vers": partial_model_versions,
        })
        return {}

    result = runner.run(_make_claimed_job(), _renew)
    assert ev_svc.load_calls == 1
    dims = result.report_payload["dimensionResults"]
    vers = result.report_payload["modelVersions"]
    assert dims[DIMENSION_FLUENCY]["status"] == "SCORED"
    assert dims[DIMENSION_PRONUNCIATION]["status"] == "SCORED"
    assert vers[DIMENSION_PRONUNCIATION] == PRONUNCIATION_MODEL_VERSION
    # Verify fluency was checkpointed before running pronunciation
    assert any(
        c["partial_dims"] and DIMENSION_FLUENCY in c["partial_dims"]
        for c in lease_calls
    )

    # 2. Reuse existing valid pronunciation result without calling evaluator
    class _BoomPronEvaluator(PronunciationEvaluator):
        def evaluate_committed_evidence(self, session_evidence):
            raise AssertionError("Should have reused existing matching-version pronunciation result!")

    runner_reuse = AssessmentPipelineRunner(
        fluency_evaluator=FluencyEvaluator(ev_svc),
        evidence_service=ev_svc,
        pronunciation_evaluator=_BoomPronEvaluator(ev_svc),
    )
    reuse_job = _make_claimed_job({
        "dimensionResults": {
            DIMENSION_FLUENCY: dims[DIMENSION_FLUENCY],
            DIMENSION_PRONUNCIATION: dims[DIMENSION_PRONUNCIATION],
        },
        "modelVersions": dict(vers),
    })
    res_reuse = runner_reuse.run(reuse_job, _renew)
    assert res_reuse.report_payload["dimensionResults"][DIMENSION_PRONUNCIATION] == dims[DIMENSION_PRONUNCIATION]

    # 3. Isolate evaluator error into UNAVAILABLE without failing job or losing fluency
    class _ErrPronEvaluator(PronunciationEvaluator):
        def evaluate_committed_evidence(self, session_evidence):
            raise RuntimeError("pronunciation broken")

    runner_err = AssessmentPipelineRunner(
        fluency_evaluator=FluencyEvaluator(ev_svc),
        evidence_service=ev_svc,
        pronunciation_evaluator=_ErrPronEvaluator(ev_svc),
    )
    res_err = runner_err.run(_make_claimed_job(), _renew)
    assert res_err.report_payload["dimensionResults"][DIMENSION_FLUENCY]["status"] == "SCORED"
    assert res_err.report_payload["dimensionResults"][DIMENSION_PRONUNCIATION]["status"] == "UNAVAILABLE"
    assert res_err.report_payload["dimensionResults"][DIMENSION_PRONUNCIATION]["score"] is None


def test_pronunciation_evaluator_task_a_plus_task_b_aggregation():
    turns = [
        _committed_turn(
            "turn_0001",
            1,
            evidence=_make_turn_evidence(
                turn_id="turn_0001",
                pron_metrics=TurnPronunciationMetricsSchema(
                    status="SCORED",
                    phone_count=20,
                    substitution_count=1,
                    deletion_count=0,
                    addition_count=0,
                    task_a_accuracy_score=80.0,
                    task_a_prosodic_score=85.0,
                    task_a_total_score=82.0,
                    task_a_model_version="task_a_a3_3seed_v1",
                ),
            ),
        ),
        _committed_turn(
            "turn_0002",
            2,
            evidence=_make_turn_evidence(
                turn_id="turn_0002",
                pron_metrics=TurnPronunciationMetricsSchema(
                    status="SCORED",
                    phone_count=40,
                    substitution_count=1,
                    deletion_count=1,
                    addition_count=0,
                    task_a_accuracy_score=74.0,
                    task_a_prosodic_score=62.0,
                    task_a_total_score=70.0,
                    task_a_model_version="task_a_a3_3seed_v1",
                    flagged_words=["world"],
                ),
            ),
        ),
    ]
    res = evaluate_committed_pronunciation_evidence(
        SessionCommittedEvidenceResult(
            session_id="sess_0001",
            uid="user_0001",
            session_status="COMPLETED",
            committed_turns=turns,
            orphan_evidence_count=0,
            missing_evidence_count=0,
            malformed_evidence_count=0,
        )
    )
    assert res.status == "SCORED"
    # Phone-weighted total = (20*82 + 40*70) / 60 = 74.0
    assert res.score == 74.0
    # Phone-weighted prosody = (20*85 + 40*62) / 60 = 69.7 (< 70 -> triggers prosody area_to_improve)
    assert "Holistic accuracy 76.0/100, prosody 69.7/100" in res.evidence_summary
    assert any("prosody 69.7/100" in a for a in res.areas_to_improve)
    assert "task_a_a3_3seed_v1" in res.model_version

