from typing import Optional

from app.schemas.fluency_evaluation import (
    FLUENCY_EVALUATOR_SCHEMA_VERSION,
    FLUENCY_EVALUATOR_VERSION,
)
from app.schemas.turn_evidence import (
    AudioAnalysisSummarySchema,
    EvidenceQualityFlag,
    EvidenceQualitySchema,
    ExtractionStatus,
    SanitizedWordTimestampSchema,
    TurnEvidenceDocumentSchema,
    TurnFluencyMetricsSchema,
    WhisperEvidenceSummarySchema,
)
from app.services.firestore_evidence_service import (
    COLLECTION_TURN_EVIDENCE,
    CommittedTurnEvidence,
    FirestoreEvidenceService,
    SessionCommittedEvidenceResult,
)
from app.services.firestore_session_service import (
    COLLECTION_SESSION_OWNERS,
    COLLECTION_SESSIONS,
    COLLECTION_TURNS,
    COLLECTION_USERS,
)
from app.services.fluency_evaluator import (
    FluencyEvaluator,
    evaluate_committed_turn_evidence,
)
from tests.conftest import FakeTransactionalFirestore


def _make_evidence(
    *,
    session_id: str = "sess_fluency_001",
    turn_id: str = "turn_1",
    uid: str = "uid_alice",
    status: ExtractionStatus = "COMPLETED",
    word_count: int = 18,
    timestamped_word_count: Optional[int] = None,
    wpm: Optional[float] = 132.0,
    articulation_rate_wpm: Optional[float] = 148.0,
    speech_duration_reliable: bool = True,
    pauses_per_minute: Optional[float] = 6.0,
    mean_pause_duration_sec: Optional[float] = 0.35,
    max_pause_duration_sec: Optional[float] = 0.45,
    long_pause_count: Optional[int] = 0,
    mean_length_of_run: Optional[float] = 8.5,
    filler_count: int = 0,
    immediate_repetition_count: int = 0,
    confidence: float = 0.92,
    flags: Optional[list[EvidenceQualityFlag]] = None,
) -> TurnEvidenceDocumentSchema:
    ts_count = word_count if timestamped_word_count is None else timestamped_word_count
    words = [
        SanitizedWordTimestampSchema(
            word=f"w{i}",
            start_sec=round(i * 0.3, 3),
            end_sec=round(i * 0.3 + 0.2, 3),
        )
        for i in range(min(ts_count, 5))
    ]
    return TurnEvidenceDocumentSchema(
        session_id=session_id,
        turn_id=turn_id,
        uid=uid,
        extraction_status=status,
        created_at=1_700_000_001_000,
        updated_at=1_700_000_001_000,
        audio_summary=AudioAnalysisSummarySchema(
            sample_rate_hz=16000,
            channels=1,
            bits_per_sample=16,
            total_duration_sec=8.0,
            speech_duration_sec=6.8 if speech_duration_reliable else 0.3,
            silence_duration_sec=1.2 if speech_duration_reliable else 7.7,
            speech_ratio=0.85 if speech_duration_reliable else 0.04,
            speech_duration_reliable=speech_duration_reliable,
            rms_db=-16.0,
            noise_floor_db=-45.0,
            estimated_snr_db=29.0,
            clipping_ratio=0.0,
            acoustic_pause_count=1,
        ),
        whisper_summary=WhisperEvidenceSummarySchema(
            word_count=word_count,
            timestamped_word_count=ts_count,
            duration_sec=8.0,
            words=words,
        ),
        fluency_metrics=TurnFluencyMetricsSchema(
            wpm=wpm,
            lexical_pause_count=1 if pauses_per_minute is not None else None,
            pauses_per_minute=pauses_per_minute,
            mean_pause_duration_sec=mean_pause_duration_sec,
            max_pause_duration_sec=max_pause_duration_sec,
            long_pause_count=long_pause_count,
            mean_length_of_run=mean_length_of_run,
            filler_count=filler_count,
            filler_rate_per_100_words=(
                round((filler_count / word_count) * 100.0, 2) if word_count > 0 else None
            ),
            immediate_repetition_count=immediate_repetition_count,
            articulation_rate_wpm=articulation_rate_wpm if speech_duration_reliable else None,
        ),
        quality=EvidenceQualitySchema(
            confidence=confidence,
            flags=flags or [],
        ),
    )


def _make_committed_turn(
    turn_id: str,
    turn_number: int,
    *,
    evidence_state: str = "PRESENT",
    evidence: Optional[TurnEvidenceDocumentSchema] = None,
) -> CommittedTurnEvidence:
    return CommittedTurnEvidence(
        turn_id=turn_id,
        turn_number=turn_number,
        user_transcript=f"Committed spoken turn {turn_number}",
        audio_duration_sec=8.0,
        user_created_at=1_700_000_000_000 + turn_number * 1000,
        ai_status="COMPLETED",
        evidence_state=evidence_state,  # type: ignore[arg-type]
        evidence=evidence,
    )


def _make_session_result(
    turns: list[CommittedTurnEvidence],
    *,
    session_id: str = "sess_fluency_001",
    orphan_count: int = 0,
) -> SessionCommittedEvidenceResult:
    missing = sum(1 for t in turns if t.evidence_state == "MISSING")
    malformed = sum(1 for t in turns if t.evidence_state == "MALFORMED")
    return SessionCommittedEvidenceResult(
        session_id=session_id,
        uid="uid_alice",
        session_status="COMPLETED",
        committed_turns=turns,
        orphan_evidence_count=orphan_count,
        missing_evidence_count=missing,
        malformed_evidence_count=malformed,
    )


def test_multiple_valid_committed_turns_produces_scored_result_and_dimension_schema() -> None:
    turns = [
        _make_committed_turn("turn_1", 1, evidence=_make_evidence(turn_id="turn_1", wpm=128.0, articulation_rate_wpm=145.0)),
        _make_committed_turn("turn_2", 2, evidence=_make_evidence(turn_id="turn_2", wpm=134.0, articulation_rate_wpm=150.0)),
        _make_committed_turn("turn_3", 3, evidence=_make_evidence(turn_id="turn_3", wpm=130.0, articulation_rate_wpm=147.0)),
    ]
    result = evaluate_committed_turn_evidence(_make_session_result(turns))

    assert result.dimension == "fluency"
    assert result.schema_version == FLUENCY_EVALUATOR_SCHEMA_VERSION
    assert result.evaluator_version == FLUENCY_EVALUATOR_VERSION
    assert result.status == "SCORED"
    assert result.score is not None and 85.0 <= result.score <= 100.0
    assert result.confidence is not None and result.confidence >= 0.85
    assert result.committed_turn_count == 3
    assert result.usable_turn_count == 3
    assert result.excluded_turn_count == 0
    assert result.metrics.wpm_mean == 130.7
    assert result.metrics.wpm_std is not None
    assert result.metrics.consistency_cv is not None
    assert result.metrics.articulation_rate_turn_count == 3
    assert result.metrics.articulation_rate_wpm_mean == 147.3
    assert len(result.strengths) >= 2

    # Ensure Mission 3.2 DimensionResultSchema compatibility & no prohibited claims
    dim = result.to_dimension_result()
    assert dim.status == "SCORED"
    assert dim.score == result.score
    assert dim.confidence == result.confidence
    combined_text = (
        result.evidence_summary
        + " "
        + " ".join(result.strengths)
        + " "
        + " ".join(result.areas_to_improve)
    ).lower()
    for forbidden in ("cefr", "ielts", "pronunciation", "foundation", "competent"):
        assert forbidden not in combined_text


def test_single_usable_turn_yields_low_confidence_and_omits_consistency_metrics() -> None:
    turns = [_make_committed_turn("turn_1", 1, evidence=_make_evidence(turn_id="turn_1"))]
    result = evaluate_committed_turn_evidence(_make_session_result(turns))

    assert result.status == "LOW_CONFIDENCE"
    assert result.score is not None
    assert result.confidence is not None and result.confidence <= 0.55
    assert result.usable_turn_count == 1
    assert result.metrics.wpm_std is None
    assert result.metrics.consistency_cv is None
    assert "wpm_std" in result.metrics.unavailable_metrics
    assert "consistency_cv" in result.metrics.unavailable_metrics


def test_slow_continuous_speech_scores_higher_than_interrupted_speech() -> None:
    # Slow, deliberate, continuous speaker (~85 WPM, long runs, rare short pauses, no fillers)
    slow_continuous_turns = [
        _make_committed_turn(
            f"turn_s{i}",
            i,
            evidence=_make_evidence(
                turn_id=f"turn_s{i}",
                word_count=20,
                wpm=85.0,
                articulation_rate_wpm=92.0,
                pauses_per_minute=4.0,
                mean_pause_duration_sec=0.30,
                max_pause_duration_sec=0.35,
                long_pause_count=0,
                mean_length_of_run=9.5,
                filler_count=0,
                immediate_repetition_count=0,
            ),
        )
        for i in (1, 2, 3)
    ]

    # Faster WPM (~115 WPM) but heavily interrupted with pauses, fillers, and repetitions
    interrupted_turns = [
        _make_committed_turn(
            f"turn_i{i}",
            i,
            evidence=_make_evidence(
                turn_id=f"turn_i{i}",
                word_count=20,
                wpm=115.0,
                articulation_rate_wpm=130.0,
                pauses_per_minute=30.0,
                mean_pause_duration_sec=1.15,
                max_pause_duration_sec=1.80,
                long_pause_count=3,
                mean_length_of_run=2.2,
                filler_count=4,
                immediate_repetition_count=3,
            ),
        )
        for i in (1, 2, 3)
    ]

    slow_res = evaluate_committed_turn_evidence(_make_session_result(slow_continuous_turns))
    interrupted_res = evaluate_committed_turn_evidence(_make_session_result(interrupted_turns))

    assert slow_res.status == "SCORED"
    assert interrupted_res.status == "SCORED"
    assert slow_res.score is not None and interrupted_res.score is not None
    assert slow_res.score >= 82.0
    assert interrupted_res.score <= 60.0
    assert slow_res.score - interrupted_res.score >= 25.0


def test_missing_malformed_failed_and_empty_turns_excluded_explicitly() -> None:
    turns = [
        _make_committed_turn("turn_1", 1, evidence=_make_evidence(turn_id="turn_1")),
        _make_committed_turn("turn_2", 2, evidence_state="MISSING", evidence=None),
        _make_committed_turn("turn_3", 3, evidence_state="MALFORMED", evidence=None),
        _make_committed_turn(
            "turn_4",
            4,
            evidence=_make_evidence(turn_id="turn_4", status="FAILED", confidence=0.0),
        ),
        _make_committed_turn(
            "turn_5",
            5,
            evidence=_make_evidence(
                turn_id="turn_5",
                status="PARTIAL",
                word_count=0,
                timestamped_word_count=0,
                wpm=None,
                pauses_per_minute=None,
                mean_length_of_run=None,
                confidence=0.1,
                flags=["EMPTY_TRANSCRIPT"],
            ),
        ),
    ]
    result = evaluate_committed_turn_evidence(_make_session_result(turns))

    assert result.committed_turn_count == 5
    assert result.usable_turn_count == 1
    assert result.excluded_turn_count == 4
    assert result.exclusion_reasons == {
        "MISSING_EVIDENCE": 1,
        "MALFORMED_EVIDENCE": 1,
        "EXTRACTION_FAILED": 1,
        "EMPTY_TRANSCRIPT": 1,
    }
    # Low coverage + single usable turn forces LOW_CONFIDENCE
    assert result.status == "LOW_CONFIDENCE"
    assert result.confidence is not None and result.confidence < 0.60


def test_partial_evidence_reduces_confidence_and_excludes_unreliable_articulation_rate() -> None:
    turns = [
        _make_committed_turn(
            f"turn_p{i}",
            i,
            evidence=_make_evidence(
                turn_id=f"turn_p{i}",
                status="PARTIAL",
                speech_duration_reliable=False,
                articulation_rate_wpm=None,
                confidence=0.65,
                flags=["LOW_SNR", "INSUFFICIENT_SPEECH_DURATION"],
            ),
        )
        for i in (1, 2, 3)
    ]
    result = evaluate_committed_turn_evidence(_make_session_result(turns))

    assert result.partial_turn_count == 3
    assert result.metrics.articulation_rate_wpm_mean is None
    assert result.metrics.articulation_rate_turn_count == 0
    assert "articulation_rate_wpm_mean" in result.metrics.unavailable_metrics
    assert result.confidence is not None and result.confidence <= 0.60
    assert result.status == "LOW_CONFIDENCE"


def test_missing_or_invalid_timestamps_returns_unavailable_never_scoring_wpm_alone() -> None:
    turns = [
        _make_committed_turn(
            f"turn_nots{i}",
            i,
            evidence=_make_evidence(
                turn_id=f"turn_nots{i}",
                status="PARTIAL",
                word_count=15,
                timestamped_word_count=0,
                wpm=120.0,
                pauses_per_minute=None,
                mean_pause_duration_sec=None,
                max_pause_duration_sec=None,
                long_pause_count=None,
                mean_length_of_run=None,
                confidence=0.55,
                flags=["MISSING_WORD_TIMESTAMPS"],
            ),
        )
        for i in (1, 2)
    ]
    result = evaluate_committed_turn_evidence(_make_session_result(turns))

    assert result.status == "UNAVAILABLE"
    assert result.score is None
    assert result.confidence is None
    assert result.metrics.pauses_per_minute_mean is None
    assert result.metrics.mean_length_of_run_mean is None
    assert result.metrics.total_long_pauses is None
    assert "pauses_per_minute_mean" in result.metrics.unavailable_metrics
    assert "mean_length_of_run_mean" in result.metrics.unavailable_metrics


def test_insufficient_speech_duration_with_unusable_timing_excluded_to_unavailable() -> None:
    turns = [
        _make_committed_turn(
            "turn_short",
            1,
            evidence=_make_evidence(
                turn_id="turn_short",
                status="PARTIAL",
                word_count=2,
                timestamped_word_count=2,
                speech_duration_reliable=False,
                confidence=0.35,
                flags=["INSUFFICIENT_SPEECH_DURATION", "TOO_FEW_WORDS"],
            ),
        )
    ]
    result = evaluate_committed_turn_evidence(_make_session_result(turns))

    assert result.status == "UNAVAILABLE"
    assert result.score is None
    assert result.confidence is None
    assert result.usable_turn_count == 0
    assert result.exclusion_reasons == {"INSUFFICIENT_SPEECH_DURATION": 1}


def test_no_usable_evidence_and_empty_session_return_unavailable() -> None:
    empty_res = evaluate_committed_turn_evidence(_make_session_result([]))
    assert empty_res.status == "UNAVAILABLE"
    assert empty_res.score is None
    assert empty_res.confidence is None

    all_missing_res = evaluate_committed_turn_evidence(
        _make_session_result(
            [
                _make_committed_turn("turn_1", 1, evidence_state="MISSING", evidence=None),
                _make_committed_turn("turn_2", 2, evidence_state="MISSING", evidence=None),
            ]
        )
    )
    assert all_missing_res.status == "UNAVAILABLE"
    assert all_missing_res.score is None
    assert all_missing_res.confidence is None
    assert all_missing_res.exclusion_reasons == {"MISSING_EVIDENCE": 2}


def test_fluency_evaluator_service_uses_firestore_boundary_and_excludes_orphans() -> None:
    db = FakeTransactionalFirestore()
    session_id = "sess_service_001"
    uid = "uid_alice"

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
            "status": "COMPLETED",
            "turnCount": 2,
        }
    )

    # Seed 2 committed turns with valid evidence
    for idx in (1, 2):
        tid = f"turn_{idx}"
        session_ref.collection(COLLECTION_TURNS).document(tid).set(
            {
                "turnId": tid,
                "turnNumber": idx,
                "userTranscript": f"This is committed turn number {idx} with clear flow.",
                "audioDurationSec": 8.0,
                "userCreatedAt": 1_700_000_000_000 + idx * 1000,
                "aiStatus": "COMPLETED",
            }
        )
        session_ref.collection(COLLECTION_TURN_EVIDENCE).document(tid).set(
            _make_evidence(
                session_id=session_id,
                turn_id=tid,
                uid=uid,
                wpm=130.0,
            ).model_dump(mode="json")
        )

    # Seed an ORPHAN evidence doc with terrible metrics (must NEVER affect score!)
    session_ref.collection(COLLECTION_TURN_EVIDENCE).document("turn_orphan_bad").set(
        _make_evidence(
            session_id=session_id,
            turn_id="turn_orphan_bad",
            uid=uid,
            wpm=40.0,
            pauses_per_minute=45.0,
            mean_length_of_run=1.0,
            long_pause_count=6,
            filler_count=10,
            immediate_repetition_count=8,
        ).model_dump(mode="json")
    )

    evidence_service = FirestoreEvidenceService(db)
    evaluator = FluencyEvaluator(evidence_service=evidence_service)
    result = evaluator.evaluate_session(verified_uid=uid, session_id=session_id)

    assert result.status == "SCORED"
    assert result.committed_turn_count == 2
    assert result.usable_turn_count == 2
    assert result.orphan_evidence_count == 1
    assert result.metrics.wpm_mean == 130.0
    assert result.metrics.total_long_pauses == 0
    assert result.score is not None and result.score >= 85.0


def test_deterministic_output_for_identical_input() -> None:
    turns = [
        _make_committed_turn("turn_1", 1, evidence=_make_evidence(turn_id="turn_1", wpm=120.0)),
        _make_committed_turn("turn_2", 2, evidence=_make_evidence(turn_id="turn_2", wpm=140.0)),
    ]
    session_ev = _make_session_result(turns)

    res1 = evaluate_committed_turn_evidence(session_ev)
    res2 = evaluate_committed_turn_evidence(session_ev)

    assert res1.model_dump() == res2.model_dump()
