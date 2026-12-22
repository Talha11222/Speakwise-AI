"""
Deterministic 5-Dimension Overall Scorecard Aggregator for SpeakWise AI (Milestone 3A).

Aggregates scored dimension results (`fluency`, `grammar`, `pronunciation`,
`vocabulary`, `coherence`) into an overall score, coverage-adjusted overall
confidence, `LearningTierRecommendation`, and top-level strengths / areas to improve.

IMPORTANT — PROVISIONAL ENGINEERING HEURISTICS:
Score bands and equal 20% weights are transparent engineering heuristics for
educational feedback and must NOT be interpreted as certified CEFR/IELTS/TOEFL grades.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from app.schemas.assessment import LearningTierRecommendation

DIMENSION_WEIGHTS: dict[str, float] = {
    "fluency": 0.20,
    "grammar": 0.20,
    "pronunciation": 0.20,
    "vocabulary": 0.20,
    "coherence": 0.20,
}

_DIMENSION_LABELS: dict[str, str] = {
    "fluency": "Fluency",
    "grammar": "Grammar",
    "pronunciation": "Pronunciation",
    "vocabulary": "Vocabulary",
    "coherence": "Coherence",
}

_SCORED_STATUSES = frozenset({"SCORED", "LOW_CONFIDENCE"})


@dataclass(frozen=True)
class OverallScorecardResult:
    overall_score: Optional[float]
    overall_confidence: float
    learning_tier_recommendation: Optional[LearningTierRecommendation]
    strengths: list[str] = field(default_factory=list)
    areas_to_improve: list[str] = field(default_factory=list)


def map_score_to_learning_tier(score: float) -> LearningTierRecommendation:
    """
    Maps a 0–100 overall speaking score onto SpeakWise's 4-tier learning scale:
      - < 50.0  : FOUNDATION
      - 50–69.9 : DEVELOPING
      - 70–84.9 : COMPETENT
      - >= 85.0 : ADVANCED
    """
    if score < 50.0:
        return "FOUNDATION"
    if score < 70.0:
        return "DEVELOPING"
    if score < 85.0:
        return "COMPETENT"
    return "ADVANCED"


def _read_dim_field(entry: Any, camel: str, snake: str, default: Any = None) -> Any:
    if isinstance(entry, Mapping):
        if camel in entry:
            return entry[camel]
        return entry.get(snake, default)
    if hasattr(entry, snake):
        return getattr(entry, snake)
    if hasattr(entry, camel):
        return getattr(entry, camel)
    return default


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def compute_overall_scorecard(
    dimension_results: Mapping[str, Any],
    expected_dimensions: Optional[Sequence[str]] = None,
) -> OverallScorecardResult:
    """
    Computes the overall 5-dimension scorecard from `dimension_results`.
    `UNAVAILABLE` or non-numeric dimensions are excluded from the score denominator
    and reduce `overall_confidence` via the coverage factor.
    """
    scored_entries: list[tuple[str, float, float, float, list[str], list[str]]] = []

    for key, raw_entry in dimension_results.items():
        status = str(_read_dim_field(raw_entry, "status", "status", "UNAVAILABLE")).upper()
        raw_score = _read_dim_field(raw_entry, "score", "score", None)
        if status not in _SCORED_STATUSES or not _is_finite_number(raw_score):
            continue

        score = max(0.0, min(100.0, float(raw_score)))
        raw_conf = _read_dim_field(raw_entry, "confidence", "confidence", None)
        conf = (
            max(0.0, min(1.0, float(raw_conf)))
            if _is_finite_number(raw_conf)
            else 0.50
        )
        weight = DIMENSION_WEIGHTS.get(key, 0.20)
        dim_strengths = [
            str(s).strip()
            for s in (_read_dim_field(raw_entry, "strengths", "strengths", []) or [])
            if str(s).strip()
        ]
        dim_areas = [
            str(a).strip()
            for a in (
                _read_dim_field(raw_entry, "areasToImprove", "areas_to_improve", [])
                or []
            )
            if str(a).strip()
        ]
        scored_entries.append((key, score, conf, weight, dim_strengths, dim_areas))

    if not scored_entries:
        return OverallScorecardResult(
            overall_score=None,
            overall_confidence=0.0,
            learning_tier_recommendation=None,
            strengths=[],
            areas_to_improve=[],
        )

    total_weight = sum(item[3] for item in scored_entries)
    weighted_score = sum(item[1] * item[3] for item in scored_entries) / total_weight
    overall_score = round(max(0.0, min(100.0, weighted_score)), 1)

    weighted_conf = sum(item[2] * item[3] for item in scored_entries) / total_weight
    expected_count = max(
        len(set(expected_dimensions)) if expected_dimensions else 0,
        len(dimension_results),
        len(scored_entries),
        1,
    )
    coverage_factor = min(1.0, len(scored_entries) / expected_count)
    overall_confidence = round(max(0.0, min(1.0, weighted_conf * coverage_factor)), 2)

    tier = map_score_to_learning_tier(overall_score)

    # Top strengths (up to 3) from highest-scoring dimensions >= 75
    strengths: list[str] = []
    by_score_desc = sorted(scored_entries, key=lambda x: (-x[1], x[0]))
    for key, score, _, _, dim_strengths, _ in by_score_desc:
        if score < 75.0 or len(strengths) >= 3:
            continue
        label = _DIMENSION_LABELS.get(key, key.title())
        if dim_strengths:
            strengths.append(f"{label} ({score:.1f}/100): {dim_strengths[0]}")
        else:
            strengths.append(f"Strong {label.lower()} performance ({score:.1f}/100).")

    # Top areas to improve (up to 3) from dimensions < 75, or weakest if all >= 75 and < 90
    areas_to_improve: list[str] = []
    by_score_asc = sorted(scored_entries, key=lambda x: (x[1], x[0]))
    low_dims = [item for item in by_score_asc if item[1] < 75.0]
    if low_dims:
        targets = low_dims[:3]
    else:
        weakest = by_score_asc[0]
        targets = [weakest] if weakest[1] < 90.0 else []

    for key, score, _, _, _, dim_areas in targets:
        label = _DIMENSION_LABELS.get(key, key.title())
        if dim_areas:
            areas_to_improve.append(f"{label} ({score:.1f}/100): {dim_areas[0]}")
        else:
            areas_to_improve.append(
                f"Focus on {label.lower()} ({score:.1f}/100) to raise your overall balance."
            )

    return OverallScorecardResult(
        overall_score=overall_score,
        overall_confidence=overall_confidence,
        learning_tier_recommendation=tier,
        strengths=strengths,
        areas_to_improve=areas_to_improve,
    )
