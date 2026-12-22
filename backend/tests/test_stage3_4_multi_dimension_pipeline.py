from typing import Any, Callable, Optional

from app.api.routes.assessment import (
    get_assessment_job_manager,
    get_assessment_runner,
    get_assessment_service,
    get_evidence_service,
    get_fluency_evaluator,
    get_grammar_evaluator,
    get_grammar_provider,
)
from app.core.config import Settings
from app.schemas.fluency_evaluation import FLUENCY_EVALUATOR_VERSION
from app.schemas.grammar_evaluation import GRAMMAR_EVALUATOR_VERSION
from app.schemas.turn_evidence import (
    AudioAnalysisSummarySchema,
    EvidenceQualitySchema,
    SanitizedWordTimestampSchema,
    TurnEvidenceDocumentSchema,
    TurnFluencyMetricsSchema,
    WhisperEvidenceSummarySchema,
)
from app.services.assessment_dispatcher import SingleWorkerAssessmentDispatcher
from app.services.assessment_job_manager import (
    AssessmentJobManager,
    DeferredJobDispatcher,
)
from app.services.assessment_pipeline_runner import AssessmentPipelineRunner
from app.services.firestore_assessment_service import (
    COLLECTION_REPORTS,
    FirestoreAssessmentService,
    report_dict_to_report_schema,
)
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
from app.services.grammar_evaluator import GrammarEvaluator
from app.services.grammar_provider_adapter import (
    GrammarProviderAdapter,
    UnconfiguredGrammarProvider,
)
from tests.conftest import FakeTransactionalFirestore


class _TestOnlyGrammarBackend:
    """Strictly test-only deterministic fake backend; never used in production DI."""

    def __init__(self, fn: Callable[[str, float], Any]) -> None:
        self._fn = fn
        self.calls: list[str] = []

    def correct(self, text: str, timeout_seconds: float) -> Any:
        self.calls.append(text)
        return self._fn(text, timeout_seconds)


class _CountingEvidenceService(FirestoreEvidenceService):
    def __init__(self, db: Any, raise_error: Optional[Exception] = None) -> None:
        super().__init__(db)
        self.load_calls = 0
        self._raise_error = raise_error

    def load_committed_turn_evidence(self, *, verified_uid: str, session_id: str):
        self.load_calls += 1
        if self._raise_error is not None:
            raise self._raise_error
        return super().load_committed_turn_evidence(
            verified_uid=verified_uid, session_id=session_id
        )


def _seed_completed_session(
    db: FakeTransactionalFirestore,
    *,
    uid: str = "uid_alice",
    session_id: str = "sess_multi_001",
    transcripts: list[str],
    seed_acoustic_evidence: bool = True,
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
        if seed_acoustic_evidence:
            words = [
                SanitizedWordTimestampSchema(
                    word=w,
                    start_sec=round(i * 0.3, 3),
                    end_sec=round(i * 0.3 + 0.2, 3),
                )
                for i, w in enumerate(text.split()[:5])
            ]
            ev_doc = TurnEvidenceDocumentSchema(
                session_id=session_id,
                turn_id=tid,
                uid=uid,
                extraction_status="COMPLETED",
                created_at=1_700_000_001_000,
                updated_at=1_700_000_001_000,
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
                    word_count=len(text.split()),
                    timestamped_word_count=len(text.split()),
                    duration_sec=8.0,
                    words=words,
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
                ev_doc.model_dump(mode="json")
            )


DEFAULT_TRANSCRIPTS = [
    "I usually wake up early and prepare breakfast for my family.",
    "After breakfast I commute to university and attend my morning lectures.",
    "In the evening I review my notes and practice speaking English.",
]


# ---------------------------------------------------------------------------
# 1. Production DI & Normal Multi-Dimension Execution
# ---------------------------------------------------------------------------


def test_production_di_uses_unconfigured_grammar_provider_and_preserves_fluency() -> None:
    db = FakeTransactionalFirestore()
    settings = Settings(app_env="test", _env_file=None)
    _seed_completed_session(db, session_id="sess_di_001", transcripts=DEFAULT_TRANSCRIPTS)

    assessment_service = get_assessment_service(db=db, settings=settings)
    evidence_service = get_evidence_service(db=db)
    fluency_eval = get_fluency_evaluator(evidence_service=evidence_service)
    grammar_provider = get_grammar_provider(settings=settings)
    grammar_eval = get_grammar_evaluator(
        settings=settings,
        evidence_service=evidence_service,
        grammar_provider=grammar_provider,
    )
    runner = get_assessment_runner(
        fluency_evaluator=fluency_eval,
        grammar_evaluator=grammar_eval,
        evidence_service=evidence_service,
    )
    manager = get_assessment_job_manager(
        assessment_service=assessment_service, runner=runner
    )

    assert isinstance(grammar_provider, UnconfiguredGrammarProvider)
    assert isinstance(manager._dispatcher, SingleWorkerAssessmentDispatcher)

    assessment_service.request_or_reuse_assessment(
        verified_uid="uid_alice", session_id="sess_di_001"
    )
    completed = manager.execute_job(
        verified_uid="uid_alice", session_id="sess_di_001", worker_id="w_di"
    )
    assert completed is not None
    assert completed["status"] == "COMPLETED"

    report = report_dict_to_report_schema(completed)
    assert report.dimension_results["fluency"].status == "SCORED"
    assert report.dimension_results["grammar"].status == "UNAVAILABLE"
    assert report.dimension_results["grammar"].score is None
    assert report.dimension_results["grammar"].confidence is None
    assert report.overall_score == report.dimension_results["fluency"].score
    assert report.overall_confidence is not None
    assert report.learning_tier_recommendation is not None


def test_both_fluency_and_grammar_succeed_with_single_evidence_load_and_camelcase() -> None:
    db = FakeTransactionalFirestore()
    _seed_completed_session(db, session_id="sess_both_ok", transcripts=DEFAULT_TRANSCRIPTS)

    counting_evidence = _CountingEvidenceService(db)
    assessment_service = FirestoreAssessmentService(db=db)
    fluency_eval = FluencyEvaluator(evidence_service=counting_evidence)
    grammar_adapter = GrammarProviderAdapter(
        backend=_TestOnlyGrammarBackend(
            lambda txt, _t: {"original_text": txt, "corrected_text": txt, "edits": []}
        ),
        provider_name="test-only-fake",
        provider_version="test-1.0",
    )
    grammar_eval = GrammarEvaluator(
        provider=grammar_adapter,
        evidence_service=counting_evidence,
        isolate_provider_errors=True,
    )
    runner = AssessmentPipelineRunner(
        fluency_evaluator=fluency_eval,
        grammar_evaluator=grammar_eval,
        evidence_service=counting_evidence,
    )
    manager = AssessmentJobManager(assessment_service=assessment_service, runner=runner)

    assessment_service.request_or_reuse_assessment(
        verified_uid="uid_alice", session_id="sess_both_ok"
    )
    completed = manager.execute_job(
        verified_uid="uid_alice", session_id="sess_both_ok", worker_id="w_both"
    )
    assert completed is not None
    assert completed["status"] == "COMPLETED"
    # Shared Firestore evidence load: queried ONCE for both fluency & grammar!
    assert counting_evidence.load_calls == 1

    # Verify camelCase Firestore persistence keys
    for dim_key in ("fluency", "grammar"):
        raw_dim = completed["dimensionResults"][dim_key]
        assert set(raw_dim.keys()) == {
            "score",
            "confidence",
            "status",
            "evidenceSummary",
            "strengths",
            "areasToImprove",
            "evaluatorVersion",
        }

    report = report_dict_to_report_schema(completed)
    assert report.dimension_results["fluency"].status == "SCORED"
    assert report.dimension_results["grammar"].status == "SCORED"
    assert report.dimension_results["grammar"].evaluator_version == GRAMMAR_EVALUATOR_VERSION
    assert report.model_versions == {
        "fluency": FLUENCY_EVALUATOR_VERSION,
        "grammar": "test-1.0",
    }
    assert report.overall_score is not None
    assert report.overall_confidence is not None
    assert report.learning_tier_recommendation is not None


# ---------------------------------------------------------------------------
# 2. Independent Dimension Failures
# ---------------------------------------------------------------------------


def test_grammar_timeout_and_malformed_response_isolated_while_fluency_succeeds() -> None:
    for mode in ("timeout", "malformed"):
        db = FakeTransactionalFirestore()
        sid = f"sess_gram_{mode}"
        _seed_completed_session(db, session_id=sid, transcripts=DEFAULT_TRANSCRIPTS)

        def _failing_backend(txt: str, _t: float, m: str = mode) -> Any:
            if m == "timeout":
                raise TimeoutError("Simulated cooperative timeout")
            return {"bad": "schema"}

        evidence_svc = FirestoreEvidenceService(db)
        assessment_svc = FirestoreAssessmentService(db=db)
        adapter = GrammarProviderAdapter(
            backend=_TestOnlyGrammarBackend(_failing_backend),
            provider_name="failing-test-fake",
            provider_version="1.0",
        )
        # Test both runner-level GrammarProviderError isolation (isolate_provider_errors=False)
        grammar_eval = GrammarEvaluator(
            provider=adapter,
            evidence_service=evidence_svc,
            isolate_provider_errors=False,
        )
        runner = AssessmentPipelineRunner(
            fluency_evaluator=FluencyEvaluator(evidence_service=evidence_svc),
            grammar_evaluator=grammar_eval,
            evidence_service=evidence_svc,
        )
        manager = AssessmentJobManager(assessment_service=assessment_svc, runner=runner)
        assessment_svc.request_or_reuse_assessment(verified_uid="uid_alice", session_id=sid)

        completed = manager.execute_job(
            verified_uid="uid_alice", session_id=sid, worker_id=f"w_{mode}"
        )
        assert completed is not None
        assert completed["status"] == "COMPLETED"
        report = report_dict_to_report_schema(completed)
        assert report.dimension_results["fluency"].status == "SCORED"
        assert report.dimension_results["grammar"].status == "UNAVAILABLE"
        assert report.dimension_results["grammar"].score is None


def test_fluency_unavailable_while_grammar_succeeds_and_both_unavailable() -> None:
    # Case A: No acoustic turn_evidence -> fluency UNAVAILABLE, grammar SCORED
    db_a = FakeTransactionalFirestore()
    _seed_completed_session(
        db_a,
        session_id="sess_flu_unavail",
        transcripts=DEFAULT_TRANSCRIPTS,
        seed_acoustic_evidence=False,
    )
    ev_a = FirestoreEvidenceService(db_a)
    assess_a = FirestoreAssessmentService(db=db_a)
    adapter_a = GrammarProviderAdapter(
        backend=_TestOnlyGrammarBackend(
            lambda txt, _t: {"original_text": txt, "corrected_text": txt, "edits": []}
        ),
        provider_name="test-only-fake",
        provider_version="1.0",
    )
    runner_a = AssessmentPipelineRunner(
        fluency_evaluator=FluencyEvaluator(evidence_service=ev_a),
        grammar_evaluator=GrammarEvaluator(
            provider=adapter_a, evidence_service=ev_a, isolate_provider_errors=True
        ),
        evidence_service=ev_a,
    )
    mgr_a = AssessmentJobManager(assessment_service=assess_a, runner=runner_a)
    assess_a.request_or_reuse_assessment(verified_uid="uid_alice", session_id="sess_flu_unavail")
    doc_a = mgr_a.execute_job(
        verified_uid="uid_alice", session_id="sess_flu_unavail", worker_id="w_a"
    )
    assert doc_a is not None
    rep_a = report_dict_to_report_schema(doc_a)
    assert rep_a.dimension_results["fluency"].status == "UNAVAILABLE"
    assert rep_a.dimension_results["grammar"].status == "SCORED"

    # Case B: Both dimensions unavailable (no acoustic evidence + very short transcript)
    db_b = FakeTransactionalFirestore()
    _seed_completed_session(
        db_b,
        session_id="sess_both_unavail",
        transcripts=["Yes okay."],
        seed_acoustic_evidence=False,
    )
    ev_b = FirestoreEvidenceService(db_b)
    assess_b = FirestoreAssessmentService(db=db_b)
    runner_b = AssessmentPipelineRunner(
        fluency_evaluator=FluencyEvaluator(evidence_service=ev_b),
        grammar_evaluator=GrammarEvaluator(
            provider=UnconfiguredGrammarProvider(),
            evidence_service=ev_b,
            isolate_provider_errors=True,
        ),
        evidence_service=ev_b,
    )
    mgr_b = AssessmentJobManager(assessment_service=assess_b, runner=runner_b)
    assess_b.request_or_reuse_assessment(verified_uid="uid_alice", session_id="sess_both_unavail")
    doc_b = mgr_b.execute_job(
        verified_uid="uid_alice", session_id="sess_both_unavail", worker_id="w_b"
    )
    assert doc_b is not None
    rep_b = report_dict_to_report_schema(doc_b)
    assert rep_b.dimension_results["fluency"].status == "UNAVAILABLE"
    assert rep_b.dimension_results["grammar"].status == "UNAVAILABLE"
    assert rep_b.dimension_results["fluency"].score is None
    assert rep_b.dimension_results["grammar"].score is None


# ---------------------------------------------------------------------------
# 3. Version-Scoped Reuse, Unrelated Preservation & Partial Recovery
# ---------------------------------------------------------------------------


def test_version_scoped_reuse_does_not_invalidate_other_dimensions() -> None:
    db = FakeTransactionalFirestore()
    sid = "sess_reuse_001"
    _seed_completed_session(db, session_id=sid, transcripts=DEFAULT_TRANSCRIPTS)

    ev_svc = _CountingEvidenceService(db)
    assess_svc = FirestoreAssessmentService(db=db)
    assess_svc.request_or_reuse_assessment(verified_uid="uid_alice", session_id=sid)

    # Pre-seed valid current-version fluency, outdated grammar, and unrelated vocabulary
    existing_fluency = {
        "score": 88.8,
        "confidence": 0.90,
        "status": "SCORED",
        "evidenceSummary": "Previously checkpointed fluency.",
        "strengths": ["Smooth phrasing."],
        "areasToImprove": [],
        "evaluatorVersion": FLUENCY_EVALUATOR_VERSION,
    }
    outdated_grammar = {
        "score": 60.0,
        "confidence": 0.70,
        "status": "SCORED",
        "evidenceSummary": "Old grammar version.",
        "strengths": [],
        "areasToImprove": [],
        "evaluatorVersion": "grammar-evaluator-v0.9",
    }
    unrelated_vocab = {
        "score": 81.5,
        "confidence": 0.82,
        "status": "SCORED",
        "evidenceSummary": "Vocabulary summary.",
        "strengths": [],
        "areasToImprove": [],
        "evaluatorVersion": "vocab-v1.0",
    }
    (
        db.collection(COLLECTION_USERS)
        .document("uid_alice")
        .collection(COLLECTION_REPORTS)
        .document(sid)
        .update(
            {
                "dimensionResults": {
                    "fluency": existing_fluency,
                    "grammar": outdated_grammar,
                    "vocabulary": unrelated_vocab,
                },
                "modelVersions": {
                    "fluency": FLUENCY_EVALUATOR_VERSION,
                    "grammar": "grammar-evaluator-v0.9",
                    "vocabulary": "vocab-v1.0",
                },
            }
        )
    )

    backend = _TestOnlyGrammarBackend(
        lambda txt, _t: {"original_text": txt, "corrected_text": txt, "edits": []}
    )
    adapter = GrammarProviderAdapter(
        backend=backend, provider_name="test-only-fake", provider_version="1.0"
    )
    runner = AssessmentPipelineRunner(
        fluency_evaluator=FluencyEvaluator(evidence_service=ev_svc),
        grammar_evaluator=GrammarEvaluator(
            provider=adapter, evidence_service=ev_svc, isolate_provider_errors=True
        ),
        evidence_service=ev_svc,
    )
    mgr = AssessmentJobManager(assessment_service=assess_svc, runner=runner)
    completed = mgr.execute_job(verified_uid="uid_alice", session_id=sid, worker_id="w_reuse")
    assert completed is not None

    # Fluency was reused verbatim (88.8); outdated grammar was re-evaluated; vocabulary preserved
    assert completed["dimensionResults"]["fluency"] == existing_fluency
    assert completed["dimensionResults"]["vocabulary"] == unrelated_vocab
    assert completed["dimensionResults"]["grammar"]["evaluatorVersion"] == GRAMMAR_EVALUATOR_VERSION
    assert completed["dimensionResults"]["grammar"]["score"] >= 95.0
    assert len(backend.calls) == 3


def test_partial_checkpoint_survives_crash_and_is_reused_on_retry() -> None:
    db = FakeTransactionalFirestore()
    sid = "sess_partial_recovery"
    _seed_completed_session(db, session_id=sid, transcripts=DEFAULT_TRANSCRIPTS)

    ev_svc = FirestoreEvidenceService(db)
    assess_svc = FirestoreAssessmentService(db=db)
    assess_svc.request_or_reuse_assessment(verified_uid="uid_alice", session_id=sid)

    class _CrashingGrammarEvaluator:
        def evaluate_committed_evidence(self, _ev):
            # Non-provider unexpected crash (e.g., process/runtime error) -> fails job
            raise RuntimeError("Simulated mid-job crash after fluency checkpoint")

    # Attempt 1: fluency succeeds & is durably checkpointed via renew_job_lease before crash
    runner_1 = AssessmentPipelineRunner(
        fluency_evaluator=FluencyEvaluator(evidence_service=ev_svc),
        grammar_evaluator=_CrashingGrammarEvaluator(),  # type: ignore[arg-type]
        evidence_service=ev_svc,
    )
    mgr_1 = AssessmentJobManager(assessment_service=assess_svc, runner=runner_1)
    failed_doc = mgr_1.execute_job(verified_uid="uid_alice", session_id=sid, worker_id="w1")
    assert failed_doc is not None
    assert failed_doc["status"] == "FAILED"
    assert "fluency" in failed_doc["dimensionResults"]
    assert failed_doc["dimensionResults"]["fluency"]["status"] == "SCORED"
    checkpointed_fluency = failed_doc["dimensionResults"]["fluency"]

    # Retry: request_or_reuse_assessment re-queues FAILED job -> worker 2 reuses checkpointed fluency!
    assess_svc.request_or_reuse_assessment(verified_uid="uid_alice", session_id=sid)

    class _ShouldNotRunFluencyEvaluator:
        def evaluate_session(self, **_kwargs):
            raise AssertionError("Fluency should have been reused from checkpoint!")

    adapter_2 = GrammarProviderAdapter(
        backend=_TestOnlyGrammarBackend(
            lambda txt, _t: {"original_text": txt, "corrected_text": txt, "edits": []}
        ),
        provider_name="test-only-fake",
        provider_version="1.0",
    )
    runner_2 = AssessmentPipelineRunner(
        fluency_evaluator=_ShouldNotRunFluencyEvaluator(),  # type: ignore[arg-type]
        grammar_evaluator=GrammarEvaluator(
            provider=adapter_2, evidence_service=ev_svc, isolate_provider_errors=True
        ),
        evidence_service=ev_svc,
    )
    mgr_2 = AssessmentJobManager(assessment_service=assess_svc, runner=runner_2)
    completed = mgr_2.execute_job(verified_uid="uid_alice", session_id=sid, worker_id="w2")
    assert completed is not None
    assert completed["status"] == "COMPLETED"
    assert completed["dimensionResults"]["fluency"] == checkpointed_fluency
    assert completed["dimensionResults"]["grammar"]["status"] == "SCORED"


# ---------------------------------------------------------------------------
# 4. Security, Ownership, Firestore Failure & Lease Fencing
# ---------------------------------------------------------------------------


def test_ownership_and_firestore_failures_propagate_and_fail_job() -> None:
    # 1. Ownership failure (missing session_owners doc) -> FAILED
    db1 = FakeTransactionalFirestore()
    _seed_completed_session(db1, session_id="sess_own_err", transcripts=DEFAULT_TRANSCRIPTS)
    assess1 = FirestoreAssessmentService(db=db1)
    assess1.request_or_reuse_assessment(verified_uid="uid_alice", session_id="sess_own_err")
    db1.collection(COLLECTION_SESSION_OWNERS).document("sess_own_err").delete()

    ev1 = FirestoreEvidenceService(db1)
    runner1 = AssessmentPipelineRunner(
        fluency_evaluator=FluencyEvaluator(evidence_service=ev1),
        grammar_evaluator=GrammarEvaluator(
            provider=UnconfiguredGrammarProvider(), evidence_service=ev1, isolate_provider_errors=True
        ),
        evidence_service=ev1,
    )
    mgr1 = AssessmentJobManager(assessment_service=assess1, runner=runner1)
    doc1 = mgr1.execute_job(verified_uid="uid_alice", session_id="sess_own_err", worker_id="w1")
    assert doc1 is not None
    assert doc1["status"] == "FAILED"
    assert doc1["lastErrorCode"] == "RUNNER_SESSIONOWNERSHIPERROR"

    # 2. Firestore failure during evidence retrieval -> FAILED (never swallowed)
    db2 = FakeTransactionalFirestore()
    _seed_completed_session(db2, session_id="sess_fs_err", transcripts=DEFAULT_TRANSCRIPTS)
    assess2 = FirestoreAssessmentService(db=db2)
    assess2.request_or_reuse_assessment(verified_uid="uid_alice", session_id="sess_fs_err")
    broken_ev = _CountingEvidenceService(db2, raise_error=RuntimeError("Firestore unavailable"))
    runner2 = AssessmentPipelineRunner(
        fluency_evaluator=FluencyEvaluator(evidence_service=broken_ev),
        grammar_evaluator=GrammarEvaluator(
            provider=UnconfiguredGrammarProvider(),
            evidence_service=broken_ev,
            isolate_provider_errors=True,
        ),
        evidence_service=broken_ev,
    )
    mgr2 = AssessmentJobManager(assessment_service=assess2, runner=runner2)
    doc2 = mgr2.execute_job(verified_uid="uid_alice", session_id="sess_fs_err", worker_id="w2")
    assert doc2 is not None
    assert doc2["status"] == "FAILED"
    assert doc2["lastErrorCode"] == "RUNNER_RUNTIMEERROR"


def test_lease_conflict_between_dimensions_fences_out_stale_worker() -> None:
    db = FakeTransactionalFirestore()
    sid = "sess_fence_between_dims"
    _seed_completed_session(db, session_id=sid, transcripts=DEFAULT_TRANSCRIPTS)

    now_box = [1_700_000_000_000]
    settings = Settings(app_env="test")
    assess_svc = FirestoreAssessmentService.from_settings(
        db=db, settings=settings, clock_ms_fn=lambda: now_box[0]
    )
    assess_svc.request_or_reuse_assessment(verified_uid="uid_alice", session_id=sid)

    ev_svc = FirestoreEvidenceService(db)
    adapter_w2 = GrammarProviderAdapter(
        backend=_TestOnlyGrammarBackend(
            lambda txt, _t: {"original_text": txt, "corrected_text": txt, "edits": []}
        ),
        provider_name="test-only-fake",
        provider_version="1.0",
    )
    mgr_w2 = AssessmentJobManager(
        assessment_service=assess_svc,
        runner=AssessmentPipelineRunner(
            fluency_evaluator=FluencyEvaluator(evidence_service=ev_svc),
            grammar_evaluator=GrammarEvaluator(
                provider=adapter_w2, evidence_service=ev_svc, isolate_provider_errors=True
            ),
            evidence_service=ev_svc,
        ),
    )

    class _SlowFluencyTriggeringTakeover:
        def evaluate_session(self, *, verified_uid: str, session_id: str):
            # Advance clock past worker 1's lease expiry and let worker 2 complete the job
            now_box[0] += (settings.assessment_lease_seconds + 10) * 1000
            w2_doc = mgr_w2.execute_job(
                verified_uid=verified_uid, session_id=session_id, worker_id="worker_2"
            )
            assert w2_doc is not None and w2_doc["status"] == "COMPLETED"
            return FluencyEvaluator(evidence_service=ev_svc).evaluate_session(
                verified_uid=verified_uid, session_id=session_id
            )

    grammar_should_not_run = _TestOnlyGrammarBackend(
        lambda txt, _t: (_ for _ in ()).throw(
            AssertionError("Stale worker must stop at lease renewal before grammar runs!")
        )
    )
    mgr_w1 = AssessmentJobManager(
        assessment_service=assess_svc,
        runner=AssessmentPipelineRunner(
            fluency_evaluator=_SlowFluencyTriggeringTakeover(),  # type: ignore[arg-type]
            grammar_evaluator=GrammarEvaluator(
                provider=GrammarProviderAdapter(
                    backend=grammar_should_not_run,
                    provider_name="test-only-fake",
                    provider_version="1.0",
                ),
                evidence_service=ev_svc,
                isolate_provider_errors=True,
            ),
            evidence_service=ev_svc,
        ),
    )

    # Worker 1 must be fenced out at the inter-dimension lease renewal before grammar runs
    w1_res = mgr_w1.execute_job(
        verified_uid="uid_alice", session_id=sid, worker_id="worker_1"
    )
    assert w1_res is None
    assert grammar_should_not_run.calls == []

    stored = assess_svc.get_assessment_job(verified_uid="uid_alice", session_id=sid)
    assert stored["status"] == "COMPLETED"
    assert stored["attemptCount"] == 2
    assert stored["dimensionResults"]["fluency"]["status"] == "SCORED"
    assert stored["dimensionResults"]["grammar"]["status"] == "SCORED"
