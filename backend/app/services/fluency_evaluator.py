"""
Deterministic FluencyEvaluator for SpeakWise AI (Checkpoint 3.3.5).

Evaluates speaking fluency strictly from committed conversation turns and their
associated `turn_evidence` documents retrieved through
`FirestoreEvidenceService.load_committed_turn_evidence()`.

IMPORTANT — PROVISIONAL ENGINEERING HEURISTICS:
All numeric scoring curves, component weights, and confidence caps in this module
are provisional engineering heuristics designed for transparent, multi-indicator
fluency feedback. They are NOT statistically calibrated psychometric scores and
must NOT be interpreted as CEFR, IELTS, TOEFL, or other certified proficiency
equivalents. Pronunciation quality is intentionally excluded (separate dimension),
and SpeakWise's internal learning-tier system is kept completely separate.
"""

import math
from typing import Optional

from app.schemas.assessment import DimensionStatus
from app.schemas.fluency_evaluation import (
    FLUENCY_EVALUATOR_SCHEMA_VERSION,
    FLUENCY_EVALUATOR_VERSION,
    FluencyEvaluationResultSchema,
    FluencySessionMetricsSummarySchema,
    FluencyTurnExclusionReason,
)
from app.schemas.turn_evidence import TurnEvidenceDocumentSchema
from app.services.firestore_evidence_service import (
    CommittedTurnEvidence,
    FirestoreEvidenceService,
    SessionCommittedEvidenceResult,
)

# Provisional minimum evidence thresholds
MIN_SESSION_WORDS_FOR_SCORE = 5
LOW_WORD_VOLUME_THRESHOLD = 15
LOW_CONFIDENCE_STATUS_THRESHOLD = 0.60

# Provisional confidence ceilings
SINGLE_TURN_CONFIDENCE_CAP = 0.55
TWO_TURN_CONFIDENCE_CAP = 0.80
LOW_WORD_VOLUME_CONFIDENCE_CAP = 0.55
ALL_PARTIAL_CONFIDENCE_CAP = 0.65
NO_RELIABLE_ARTICULATION_CONFIDENCE_PENALTY = 0.08

# Provisional multi-indicator component weights (re-normalized across available components)
WEIGHT_CONTINUITY_AND_PAUSES = 0.45
WEIGHT_DISFLUENCY_CONTROL = 0.25
WEIGHT_SPEAKING_PACE = 0.15
WEIGHT_TURN_CONSISTENCY = 0.15


def _piecewise_linear(value: float, points: list[tuple[float, float]]) -> float:
    """Deterministic piecewise-linear interpolation clamped to endpoint values."""
    if value <= points[0][0]:
        return points[0][1]
    for idx in range(1, len(points)):
        x0, y0 = points[idx - 1]
        x1, y1 = points[idx]
        if value <= x1:
            if x1 == x0:
                return y1
            ratio = (value - x0) / (x1 - x0)
            return y0 + ratio * (y1 - y0)
    return points[-1][1]


def _classify_turn_exclusion(
    turn: CommittedTurnEvidence,
) -> Optional[FluencyTurnExclusionReason]:
    """
    Determines whether a committed turn must be excluded from fluency evaluation.
    Returns `None` if the turn has usable fluency evidence.
    """
    if turn.evidence_state == "MALFORMED":
        return "MALFORMED_EVIDENCE"
    if turn.evidence_state == "MISSING" or turn.evidence is None:
        return "MISSING_EVIDENCE"

    ev = turn.evidence
    if ev.extraction_status == "FAILED":
        return "EXTRACTION_FAILED"

    flags = set(ev.quality.flags)
    ws = ev.whisper_summary
    if ws.word_count <= 0 or "EMPTY_TRANSCRIPT" in flags or "ALL_SILENCE" in flags:
        return "EMPTY_TRANSCRIPT"

    # If VAD detected insufficient speech duration AND Whisper timestamps are absent or
    # word count is too small to establish timing, exclude the turn explicitly.
    if "INSUFFICIENT_SPEECH_DURATION" in flags and (
        ws.timestamped_word_count == 0 or ws.word_count < 3
    ):
        return "INSUFFICIENT_SPEECH_DURATION"

    fm = ev.fluency_metrics
    if (
        fm.wpm is None
        and fm.pauses_per_minute is None
        and fm.mean_length_of_run is None
    ):
        return "NO_TIMING_METRICS"

    return None


def _aggregate_session_metrics(
    usable_evidence: list[TurnEvidenceDocumentSchema],
) -> FluencySessionMetricsSummarySchema:
    """Aggregates session-level fluency metrics without coercing missing values to zero."""
    wpms: list[float] = []
    articulation_rates: list[float] = []
    pauses_per_min: list[float] = []
    mean_pauses: list[float] = []
    max_pauses: list[float] = []
    long_pauses: list[int] = []
    mlrs: list[float] = []

    total_words = 0
    total_fillers = 0
    total_repetitions = 0

    for ev in usable_evidence:
        ws = ev.whisper_summary
        fm = ev.fluency_metrics
        total_words += ws.word_count
        total_fillers += fm.filler_count
        total_repetitions += fm.immediate_repetition_count

        if fm.wpm is not None:
            wpms.append(fm.wpm)

        # Articulation rate is ONLY used when VAD speech duration was marked reliable
        if (
            ev.audio_summary is not None
            and ev.audio_summary.speech_duration_reliable
            and fm.articulation_rate_wpm is not None
        ):
            articulation_rates.append(fm.articulation_rate_wpm)

        if ws.timestamped_word_count > 0:
            if fm.pauses_per_minute is not None:
                pauses_per_min.append(fm.pauses_per_minute)
            if fm.mean_pause_duration_sec is not None:
                mean_pauses.append(fm.mean_pause_duration_sec)
            if fm.max_pause_duration_sec is not None:
                max_pauses.append(fm.max_pause_duration_sec)
            if fm.long_pause_count is not None:
                long_pauses.append(fm.long_pause_count)
            if fm.mean_length_of_run is not None:
                mlrs.append(fm.mean_length_of_run)

    unavailable: list[str] = []

    wpm_mean: Optional[float] = None
    wpm_std: Optional[float] = None
    consistency_cv: Optional[float] = None
    if wpms:
        wpm_mean = round(sum(wpms) / len(wpms), 1)
        if len(wpms) >= 2:
            raw_mean = sum(wpms) / len(wpms)
            variance = sum((x - raw_mean) ** 2 for x in wpms) / len(wpms)
            raw_std = math.sqrt(variance)
            wpm_std = round(raw_std, 1)
            if raw_mean > 0.0:
                consistency_cv = round(raw_std / raw_mean, 3)
        else:
            unavailable.extend(["wpm_std", "consistency_cv"])
    else:
        unavailable.extend(["wpm_mean", "wpm_std", "consistency_cv"])

    articulation_mean: Optional[float] = None
    if articulation_rates:
        articulation_mean = round(sum(articulation_rates) / len(articulation_rates), 1)
    else:
        unavailable.append("articulation_rate_wpm_mean")

    ppm_mean: Optional[float] = None
    if pauses_per_min:
        ppm_mean = round(sum(pauses_per_min) / len(pauses_per_min), 1)
    else:
        unavailable.append("pauses_per_minute_mean")

    mean_pause_sec: Optional[float] = None
    if mean_pauses:
        mean_pause_sec = round(sum(mean_pauses) / len(mean_pauses), 2)
    else:
        unavailable.append("mean_pause_duration_sec")

    max_pause_sec: Optional[float] = None
    if max_pauses:
        max_pause_sec = round(max(max_pauses), 2)
    else:
        unavailable.append("max_pause_duration_sec")

    total_long_pauses: Optional[int] = None
    if long_pauses:
        total_long_pauses = sum(long_pauses)
    else:
        unavailable.append("total_long_pauses")

    mlr_mean: Optional[float] = None
    if mlrs:
        mlr_mean = round(sum(mlrs) / len(mlrs), 1)
    else:
        unavailable.append("mean_length_of_run_mean")

    filler_rate: Optional[float] = None
    repetition_rate: Optional[float] = None
    if total_words > 0:
        filler_rate = round((total_fillers / total_words) * 100.0, 1)
        repetition_rate = round((total_repetitions / total_words) * 100.0, 1)
    else:
        unavailable.extend(["filler_rate_per_100_words", "repetition_rate_per_100_words"])

    return FluencySessionMetricsSummarySchema(
        wpm_mean=wpm_mean,
        wpm_std=wpm_std,
        articulation_rate_wpm_mean=articulation_mean,
        articulation_rate_turn_count=len(articulation_rates),
        pauses_per_minute_mean=ppm_mean,
        mean_pause_duration_sec=mean_pause_sec,
        max_pause_duration_sec=max_pause_sec,
        total_long_pauses=total_long_pauses,
        mean_length_of_run_mean=mlr_mean,
        total_words=total_words,
        total_fillers=total_fillers,
        filler_rate_per_100_words=filler_rate,
        total_immediate_repetitions=total_repetitions,
        repetition_rate_per_100_words=repetition_rate,
        consistency_cv=consistency_cv,
        unavailable_metrics=unavailable,
    )


def _score_continuity_and_pauses(
    metrics: FluencySessionMetricsSummarySchema,
    usable_turn_count: int,
) -> Optional[float]:
    """
    Provisional heuristic sub-score (0–100) for phrase continuity and pause control.
    Rewards sustained runs (MLR) and controlled pauses regardless of whether the
    speaker talks slowly or quickly.
    """
    parts: list[tuple[float, float]] = []

    if metrics.mean_length_of_run_mean is not None:
        mlr_score = _piecewise_linear(
            metrics.mean_length_of_run_mean,
            [(1.0, 20.0), (2.5, 45.0), (4.5, 68.0), (7.0, 88.0), (10.0, 98.0)],
        )
        parts.append((mlr_score, 0.40))

    if metrics.pauses_per_minute_mean is not None:
        ppm_score = _piecewise_linear(
            metrics.pauses_per_minute_mean,
            [(4.0, 98.0), (10.0, 88.0), (18.0, 70.0), (28.0, 45.0), (40.0, 20.0)],
        )
        parts.append((ppm_score, 0.30))

    if metrics.mean_pause_duration_sec is not None:
        pause_dur_score = _piecewise_linear(
            metrics.mean_pause_duration_sec,
            [(0.0, 98.0), (0.40, 92.0), (0.70, 74.0), (1.10, 48.0), (1.80, 22.0)],
        )
        parts.append((pause_dur_score, 0.15))

    if metrics.total_long_pauses is not None and usable_turn_count > 0:
        long_pauses_per_turn = metrics.total_long_pauses / usable_turn_count
        long_pause_score = _piecewise_linear(
            long_pauses_per_turn,
            [(0.0, 98.0), (0.5, 86.0), (1.5, 65.0), (3.0, 38.0), (5.0, 18.0)],
        )
        parts.append((long_pause_score, 0.15))

    if not parts:
        return None

    total_w = sum(w for _, w in parts)
    return sum(s * w for s, w in parts) / total_w


def _score_disfluency_control(
    metrics: FluencySessionMetricsSummarySchema,
) -> Optional[float]:
    """Provisional heuristic sub-score (0–100) for filler and repetition control."""
    if (
        metrics.filler_rate_per_100_words is None
        or metrics.repetition_rate_per_100_words is None
    ):
        return None

    filler_score = _piecewise_linear(
        metrics.filler_rate_per_100_words,
        [(0.0, 100.0), (3.0, 90.0), (7.0, 74.0), (14.0, 48.0), (25.0, 20.0)],
    )
    rep_score = _piecewise_linear(
        metrics.repetition_rate_per_100_words,
        [(0.0, 100.0), (2.0, 88.0), (5.0, 70.0), (10.0, 45.0), (18.0, 20.0)],
    )
    return 0.55 * filler_score + 0.45 * rep_score


def _score_speaking_pace(
    metrics: FluencySessionMetricsSummarySchema,
) -> Optional[float]:
    """
    Provisional heuristic sub-score (0–100) for speaking pace comfort.
    Intentionally gentle for deliberate, slower speakers (75–100 WPM stays high)
    so slow continuous speech is never harshly penalized.
    """
    effective_wpm: Optional[float] = None
    if metrics.articulation_rate_wpm_mean is not None and metrics.wpm_mean is not None:
        effective_wpm = 0.60 * metrics.articulation_rate_wpm_mean + 0.40 * metrics.wpm_mean
    elif metrics.articulation_rate_wpm_mean is not None:
        effective_wpm = metrics.articulation_rate_wpm_mean
    elif metrics.wpm_mean is not None:
        effective_wpm = metrics.wpm_mean

    if effective_wpm is None:
        return None

    return _piecewise_linear(
        effective_wpm,
        [
            (35.0, 45.0),
            (60.0, 68.0),
            (85.0, 84.0),
            (105.0, 94.0),
            (165.0, 96.0),
            (195.0, 84.0),
            (230.0, 68.0),
        ],
    )


def _score_turn_consistency(
    metrics: FluencySessionMetricsSummarySchema,
) -> Optional[float]:
    """Provisional heuristic sub-score (0–100) for across-turn speaking pace stability."""
    if metrics.consistency_cv is None:
        return None
    return _piecewise_linear(
        metrics.consistency_cv,
        [(0.05, 98.0), (0.15, 90.0), (0.28, 74.0), (0.45, 50.0), (0.65, 30.0)],
    )


def _compute_provisional_confidence(
    *,
    usable_evidence: list[TurnEvidenceDocumentSchema],
    committed_turn_count: int,
    partial_turn_count: int,
    metrics: FluencySessionMetricsSummarySchema,
) -> float:
    """
    Computes a provisional confidence value in [0.0, 1.0] reflecting evidence quality,
    turn coverage, word volume, and timing-signal completeness.
    """
    usable_count = len(usable_evidence)
    mean_turn_conf = sum(ev.quality.confidence for ev in usable_evidence) / usable_count
    coverage_ratio = usable_count / max(1, committed_turn_count)

    # Penalize missing/excluded committed turns proportionally
    confidence = mean_turn_conf * (0.50 + 0.50 * coverage_ratio)

    if metrics.articulation_rate_turn_count == 0:
        confidence -= NO_RELIABLE_ARTICULATION_CONFIDENCE_PENALTY

    if usable_count == 1:
        confidence = min(confidence, SINGLE_TURN_CONFIDENCE_CAP)
    elif usable_count == 2:
        confidence = min(confidence, TWO_TURN_CONFIDENCE_CAP)

    if metrics.total_words < LOW_WORD_VOLUME_THRESHOLD:
        confidence = min(confidence, LOW_WORD_VOLUME_CONFIDENCE_CAP)

    if partial_turn_count == usable_count:
        confidence = min(confidence, ALL_PARTIAL_CONFIDENCE_CAP)

    return round(max(0.0, min(1.0, confidence)), 2)


def _build_feedback(
    *,
    metrics: FluencySessionMetricsSummarySchema,
    usable_turn_count: int,
    partial_turn_count: int,
    status: DimensionStatus,
) -> tuple[list[str], list[str]]:
    """Generates deterministic, fluency-specific strengths and areas for improvement."""
    strengths: list[str] = []
    areas: list[str] = []

    if metrics.mean_length_of_run_mean is not None:
        if metrics.mean_length_of_run_mean >= 6.0:
            strengths.append(
                f"Maintained connected phrasing with an average run length of {metrics.mean_length_of_run_mean:.1f} words between pauses."
            )
        elif metrics.mean_length_of_run_mean < 3.5:
            areas.append(
                f"Short phrase runs (mean {metrics.mean_length_of_run_mean:.1f} words between pauses); practice linking ideas into longer clauses."
            )

    if metrics.pauses_per_minute_mean is not None:
        if metrics.pauses_per_minute_mean <= 10.0 and (
            metrics.total_long_pauses is None or metrics.total_long_pauses <= usable_turn_count
        ):
            strengths.append(
                f"Controlled pausing throughout responses ({metrics.pauses_per_minute_mean:.1f} pauses/min)."
            )
        elif metrics.pauses_per_minute_mean >= 20.0:
            areas.append(
                f"Frequent mid-utterance pauses ({metrics.pauses_per_minute_mean:.1f} pauses/min) interrupted speech flow."
            )

    if metrics.total_long_pauses is not None and usable_turn_count > 0:
        if (metrics.total_long_pauses / usable_turn_count) >= 1.5:
            areas.append(
                f"Observed {metrics.total_long_pauses} long pauses (>=0.75s); reducing extended hesitations will improve smoothness."
            )

    if metrics.filler_rate_per_100_words is not None:
        if metrics.filler_rate_per_100_words <= 3.0:
            strengths.append("Minimal use of filler words.")
        elif metrics.filler_rate_per_100_words >= 8.0:
            areas.append(
                f"Elevated filler word usage ({metrics.filler_rate_per_100_words:.1f} per 100 words); try brief silent breaths instead of fillers."
            )

    if metrics.repetition_rate_per_100_words is not None:
        if metrics.repetition_rate_per_100_words <= 2.0 and metrics.total_words >= 15:
            strengths.append("Low rate of immediate word repetitions.")
        elif metrics.repetition_rate_per_100_words >= 6.0:
            areas.append(
                f"Frequent immediate word repetitions ({metrics.repetition_rate_per_100_words:.1f} per 100 words)."
            )

    if metrics.consistency_cv is not None:
        if metrics.consistency_cv <= 0.18:
            strengths.append("Consistent speaking pace across turns.")
        elif metrics.consistency_cv >= 0.35:
            areas.append("Speaking pace varied noticeably across turns; aim for a steadier rhythm.")

    if status == "LOW_CONFIDENCE":
        if usable_turn_count == 1:
            areas.append(
                "Only one usable spoken turn was available; completing more turns enables a more reliable fluency estimate."
            )
        elif partial_turn_count == usable_turn_count:
            areas.append(
                "Audio or timing evidence was only partially available across turns; clearer recordings will improve evaluation confidence."
            )

    return strengths, areas


def _build_evidence_summary(
    *,
    usable_turn_count: int,
    committed_turn_count: int,
    excluded_turn_count: int,
    orphan_evidence_count: int,
    metrics: FluencySessionMetricsSummarySchema,
    status: DimensionStatus,
    unavailable_reason: Optional[str] = None,
) -> str:
    if status == "UNAVAILABLE":
        reason = unavailable_reason or "Insufficient usable fluency evidence."
        return (
            f"Fluency evaluation unavailable ({usable_turn_count}/{committed_turn_count} committed turns usable"
            f", {excluded_turn_count} excluded, {orphan_evidence_count} orphan ignored). {reason}"
        )

    metric_parts: list[str] = []
    if metrics.wpm_mean is not None:
        metric_parts.append(f"mean pace {metrics.wpm_mean:.1f} WPM")
    if metrics.articulation_rate_wpm_mean is not None:
        metric_parts.append(
            f"articulation rate {metrics.articulation_rate_wpm_mean:.1f} WPM ({metrics.articulation_rate_turn_count} turn(s))"
        )
    if metrics.mean_length_of_run_mean is not None:
        metric_parts.append(f"mean length of run {metrics.mean_length_of_run_mean:.1f} words")
    if metrics.pauses_per_minute_mean is not None:
        metric_parts.append(f"{metrics.pauses_per_minute_mean:.1f} pauses/min")

    metrics_clause = "; ".join(metric_parts) if metric_parts else "limited timing indicators"
    return (
        f"Evaluated {usable_turn_count}/{committed_turn_count} committed turn(s) "
        f"({excluded_turn_count} excluded, {orphan_evidence_count} orphan ignored): {metrics_clause}."
    )


def evaluate_committed_turn_evidence(
    session_evidence: SessionCommittedEvidenceResult,
) -> FluencyEvaluationResultSchema:
    """
    Pure, deterministic fluency evaluation operating on committed-turn evidence
    already verified and joined by `FirestoreEvidenceService.load_committed_turn_evidence()`.
    """
    committed_turns = session_evidence.committed_turns
    committed_count = len(committed_turns)

    usable_evidence: list[TurnEvidenceDocumentSchema] = []
    exclusion_reasons: dict[str, int] = {}
    observed_flags: set[str] = set()
    partial_turn_count = 0

    for turn in committed_turns:
        reason = _classify_turn_exclusion(turn)
        if reason is not None:
            exclusion_reasons[reason] = exclusion_reasons.get(reason, 0) + 1
            continue
        assert turn.evidence is not None
        usable_evidence.append(turn.evidence)
        observed_flags.update(turn.evidence.quality.flags)
        if turn.evidence.extraction_status == "PARTIAL":
            partial_turn_count += 1

    usable_count = len(usable_evidence)
    excluded_count = committed_count - usable_count
    metrics = _aggregate_session_metrics(usable_evidence)

    # Multi-indicator sufficiency gate: never fabricate a fluency score when evidence
    # is missing, too brief, or lacks any timestamp-derived pause/continuity indicator.
    has_continuity_or_pause_evidence = (
        metrics.mean_length_of_run_mean is not None
        or metrics.pauses_per_minute_mean is not None
    )

    if usable_count == 0:
        return FluencyEvaluationResultSchema(
            session_id=session_evidence.session_id,
            status="UNAVAILABLE",
            score=None,
            confidence=None,
            evidence_summary=_build_evidence_summary(
                usable_turn_count=0,
                committed_turn_count=committed_count,
                excluded_turn_count=excluded_count,
                orphan_evidence_count=session_evidence.orphan_evidence_count,
                metrics=metrics,
                status="UNAVAILABLE",
                unavailable_reason="No committed turns had usable fluency evidence.",
            ),
            committed_turn_count=committed_count,
            usable_turn_count=0,
            excluded_turn_count=excluded_count,
            partial_turn_count=0,
            orphan_evidence_count=session_evidence.orphan_evidence_count,
            exclusion_reasons=exclusion_reasons,
            quality_flags_observed=sorted(observed_flags),
            metrics=metrics,
        )

    if metrics.total_words < MIN_SESSION_WORDS_FOR_SCORE:
        return FluencyEvaluationResultSchema(
            session_id=session_evidence.session_id,
            status="UNAVAILABLE",
            score=None,
            confidence=None,
            evidence_summary=_build_evidence_summary(
                usable_turn_count=usable_count,
                committed_turn_count=committed_count,
                excluded_turn_count=excluded_count,
                orphan_evidence_count=session_evidence.orphan_evidence_count,
                metrics=metrics,
                status="UNAVAILABLE",
                unavailable_reason=f"Fewer than {MIN_SESSION_WORDS_FOR_SCORE} spoken words across usable turns.",
            ),
            committed_turn_count=committed_count,
            usable_turn_count=usable_count,
            excluded_turn_count=excluded_count,
            partial_turn_count=partial_turn_count,
            orphan_evidence_count=session_evidence.orphan_evidence_count,
            exclusion_reasons=exclusion_reasons,
            quality_flags_observed=sorted(observed_flags),
            metrics=metrics,
        )

    if not has_continuity_or_pause_evidence:
        return FluencyEvaluationResultSchema(
            session_id=session_evidence.session_id,
            status="UNAVAILABLE",
            score=None,
            confidence=None,
            evidence_summary=_build_evidence_summary(
                usable_turn_count=usable_count,
                committed_turn_count=committed_count,
                excluded_turn_count=excluded_count,
                orphan_evidence_count=session_evidence.orphan_evidence_count,
                metrics=metrics,
                status="UNAVAILABLE",
                unavailable_reason="Valid word timestamps for pause and run-length analysis were unavailable.",
            ),
            committed_turn_count=committed_count,
            usable_turn_count=usable_count,
            excluded_turn_count=excluded_count,
            partial_turn_count=partial_turn_count,
            orphan_evidence_count=session_evidence.orphan_evidence_count,
            exclusion_reasons=exclusion_reasons,
            quality_flags_observed=sorted(observed_flags),
            metrics=metrics,
        )

    # Combine available multi-indicator sub-scores with proportional weight re-normalization
    weighted_components: list[tuple[float, float]] = []

    continuity_score = _score_continuity_and_pauses(metrics, usable_count)
    if continuity_score is not None:
        weighted_components.append((continuity_score, WEIGHT_CONTINUITY_AND_PAUSES))

    disfluency_score = _score_disfluency_control(metrics)
    if disfluency_score is not None:
        weighted_components.append((disfluency_score, WEIGHT_DISFLUENCY_CONTROL))

    pace_score = _score_speaking_pace(metrics)
    if pace_score is not None:
        weighted_components.append((pace_score, WEIGHT_SPEAKING_PACE))

    consistency_score = _score_turn_consistency(metrics)
    if consistency_score is not None:
        weighted_components.append((consistency_score, WEIGHT_TURN_CONSISTENCY))

    total_weight = sum(w for _, w in weighted_components)
    raw_score = sum(s * w for s, w in weighted_components) / total_weight
    final_score = round(max(0.0, min(100.0, raw_score)), 1)

    confidence = _compute_provisional_confidence(
        usable_evidence=usable_evidence,
        committed_turn_count=committed_count,
        partial_turn_count=partial_turn_count,
        metrics=metrics,
    )
    eval_status: DimensionStatus = (
        "LOW_CONFIDENCE" if confidence < LOW_CONFIDENCE_STATUS_THRESHOLD else "SCORED"
    )

    strengths, areas = _build_feedback(
        metrics=metrics,
        usable_turn_count=usable_count,
        partial_turn_count=partial_turn_count,
        status=eval_status,
    )

    return FluencyEvaluationResultSchema(
        schema_version=FLUENCY_EVALUATOR_SCHEMA_VERSION,
        evaluator_version=FLUENCY_EVALUATOR_VERSION,
        session_id=session_evidence.session_id,
        status=eval_status,
        score=final_score,
        confidence=confidence,
        evidence_summary=_build_evidence_summary(
            usable_turn_count=usable_count,
            committed_turn_count=committed_count,
            excluded_turn_count=excluded_count,
            orphan_evidence_count=session_evidence.orphan_evidence_count,
            metrics=metrics,
            status=eval_status,
        ),
        strengths=strengths,
        areas_to_improve=areas,
        committed_turn_count=committed_count,
        usable_turn_count=usable_count,
        excluded_turn_count=excluded_count,
        partial_turn_count=partial_turn_count,
        orphan_evidence_count=session_evidence.orphan_evidence_count,
        exclusion_reasons=exclusion_reasons,
        quality_flags_observed=sorted(observed_flags),
        metrics=metrics,
    )


class FluencyEvaluator:
    """
    Service wrapper around `evaluate_committed_turn_evidence()` that retrieves
    committed turns and joined evidence strictly through `FirestoreEvidenceService`.
    """

    def __init__(self, evidence_service: FirestoreEvidenceService) -> None:
        self._evidence_service = evidence_service

    def evaluate_session(
        self,
        *,
        verified_uid: str,
        session_id: str,
    ) -> FluencyEvaluationResultSchema:
        session_evidence = self._evidence_service.load_committed_turn_evidence(
            verified_uid=verified_uid,
            session_id=session_id,
        )
        return evaluate_committed_turn_evidence(session_evidence)
