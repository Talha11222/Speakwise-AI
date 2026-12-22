"""
Deterministic, zero-training CoherenceEvaluator for SpeakWise AI (Milestone 2).

Evaluates discourse markers & transitions, topical continuity & progression,
and turn/idea development strictly from committed conversation turns retrieved
through `FirestoreEvidenceService`. Uses Python standard library only.

IMPORTANT — PROVISIONAL ENGINEERING HEURISTICS:
All numeric scoring curves, sub-metric weights, and confidence caps in this module
are transparent engineering heuristics for educational feedback. They are NOT
psychometrically calibrated CEFR, IELTS, or TOEFL scores.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from app.schemas.assessment import DimensionResultSchema, DimensionStatus
from app.services.firestore_evidence_service import (
    FirestoreEvidenceService,
    SessionCommittedEvidenceResult,
)

COHERENCE_EVALUATOR_VERSION = "coherence_discourse_v1"

MIN_TOTAL_WORDS_FOR_SCORE = 15
SCORED_MIN_WORDS = 40
SCORED_MIN_TURNS = 2
LOW_CONFIDENCE_CAP = 0.55

WEIGHT_DISCOURSE_MARKERS = 0.35
WEIGHT_TOPIC_CONTINUITY = 0.35
WEIGHT_IDEA_DEVELOPMENT = 0.30

_WORD_RE = re.compile(r"[a-zA-Z]+")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")

_FILLER_WORDS: frozenset[str] = frozenset({
    "um", "uh", "umm", "uhh", "er", "erm", "ah", "ahh", "hmm", "hm", "mm", "mhm",
})

_STOPWORDS: frozenset[str] = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "couldn", "d", "did", "didn",
    "do", "does", "doesn", "doing", "don", "down", "during", "each", "few", "for",
    "from", "further", "had", "hadn", "has", "hasn", "have", "haven", "having",
    "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i",
    "if", "in", "into", "is", "isn", "it", "its", "itself", "just", "ll", "m",
    "me", "more", "most", "mustn", "my", "myself", "no", "nor", "not", "now",
    "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
    "out", "over", "own", "re", "s", "same", "shan", "she", "should", "shouldn",
    "so", "some", "such", "t", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "ve", "was", "wasn", "we", "were",
    "weren", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "won", "would", "wouldn", "y", "you", "your", "yours",
    "yourself", "yourselves", "also", "could", "get", "got", "know", "like",
    "make", "may", "might", "much", "one", "say", "said", "see", "think", "two",
    "use", "want", "way", "well", "yes", "yeah", "okay", "ok", "really", "very",
    "good", "nice", "bad", "thing", "things",
})

_BASIC_CHAINING_MARKERS: frozenset[str] = frozenset({"and", "so", "but", "then"})

# Ordered longest-phrase-first within each category for clean regex matching.
_DISCOURSE_MARKER_CATEGORIES: dict[str, tuple[str, ...]] = {
    "causal": (
        "for this reason",
        "as a result",
        "because of",
        "consequently",
        "therefore",
        "because",
        "due to",
        "since",
        "hence",
        "thus",
    ),
    "contrast": (
        "on the other hand",
        "at the same time",
        "nevertheless",
        "nonetheless",
        "even though",
        "in contrast",
        "although",
        "however",
        "whereas",
        "instead",
        "despite",
        "though",
        "yet",
    ),
    "example_sequence": (
        "in conclusion",
        "first of all",
        "for example",
        "for instance",
        "in summary",
        "specifically",
        "especially",
        "to sum up",
        "finally",
        "overall",
        "second",
        "third",
        "first",
    ),
    "addition": (
        "in addition",
        "as well as",
        "additionally",
        "furthermore",
        "moreover",
        "not only",
        "besides",
        "also",
    ),
}

_COMPILED_MARKER_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (category, phrase, re.compile(rf"\b{re.escape(phrase)}\b"))
    for category, phrases in _DISCOURSE_MARKER_CATEGORIES.items()
    for phrase in phrases
]


@dataclass(frozen=True)
class CoherenceEvaluationResult:
    session_id: str
    status: DimensionStatus
    score: Optional[float]
    confidence: Optional[float]
    evidence_summary: str
    strengths: list[str] = field(default_factory=list)
    areas_to_improve: list[str] = field(default_factory=list)
    evaluator_version: str = COHERENCE_EVALUATOR_VERSION
    committed_turn_count: int = 0
    usable_turn_count: int = 0
    total_words: int = 0
    avg_words_per_turn: float = 0.0
    transition_count: int = 0
    transition_categories_used: int = 0
    continuity_overlap: Optional[float] = None

    def to_dimension_result(self) -> DimensionResultSchema:
        return DimensionResultSchema(
            score=self.score,
            confidence=self.confidence,
            status=self.status,
            evidence_summary=self.evidence_summary,
            strengths=list(self.strengths),
            areas_to_improve=list(self.areas_to_improve),
            evaluator_version=self.evaluator_version,
        )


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


def _content_stems(text: str) -> set[str]:
    """Extracts normalized content-word stems for lightweight topical overlap."""
    tokens = _WORD_RE.findall(text.lower())
    stems: set[str] = set()
    for tok in tokens:
        if len(tok) < 3 or tok in _STOPWORDS or tok in _FILLER_WORDS:
            continue
        stems.add(tok[:5] if len(tok) >= 5 else tok)
    return stems


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _extract_discourse_markers(texts: list[str]) -> tuple[list[tuple[str, str]], int]:
    """
    Returns (list of (category, phrase) matches, basic_connector_count).
    Avoids overlapping span double-counts within a single turn.
    """
    matches: list[tuple[str, str]] = []
    basic_count = 0

    for text in texts:
        lower = text.lower()
        tokens = _WORD_RE.findall(lower)
        basic_count += sum(1 for tok in tokens if tok in _BASIC_CHAINING_MARKERS)

        used_spans: list[tuple[int, int]] = []
        for category, phrase, pattern in _COMPILED_MARKER_PATTERNS:
            for m in pattern.finditer(lower):
                start, end = m.span()
                if any(not (end <= s or start >= e) for s, e in used_spans):
                    continue
                used_spans.append((start, end))
                matches.append((category, phrase))

    return matches, basic_count


def evaluate_committed_turn_evidence(
    session_evidence: SessionCommittedEvidenceResult,
) -> CoherenceEvaluationResult:
    """
    Evaluates discourse markers, topical continuity, and idea development across
    all committed turns with non-empty transcripts.
    """
    committed_turns = session_evidence.committed_turns
    committed_count = len(committed_turns)

    turn_texts: list[str] = []
    turn_word_counts: list[int] = []
    all_tokens: list[str] = []

    for turn in committed_turns:
        transcript = (turn.user_transcript or "").strip()
        tokens = _WORD_RE.findall(transcript.lower())
        if tokens:
            turn_texts.append(transcript)
            turn_word_counts.append(len(tokens))
            all_tokens.extend(tokens)

    usable_turn_count = len(turn_texts)
    total_words = len(all_tokens)

    if usable_turn_count == 0 or total_words < MIN_TOTAL_WORDS_FOR_SCORE:
        reason = (
            "No committed turns contained spoken text."
            if usable_turn_count == 0
            else (
                f"Fewer than {MIN_TOTAL_WORDS_FOR_SCORE} spoken words "
                f"({total_words} words across {usable_turn_count} turn(s))."
            )
        )
        return CoherenceEvaluationResult(
            session_id=session_evidence.session_id,
            status="UNAVAILABLE",
            score=None,
            confidence=0.0,
            evidence_summary=f"Coherence evaluation unavailable: {reason}",
            strengths=[],
            areas_to_improve=[],
            committed_turn_count=committed_count,
            usable_turn_count=usable_turn_count,
            total_words=total_words,
        )

    avg_wpt = total_words / usable_turn_count

    # 1. Discourse Markers & Transitions (35%)
    marker_matches, basic_connector_count = _extract_discourse_markers(turn_texts)
    transition_count = len(marker_matches)
    categories_used = {cat for cat, _ in marker_matches}
    num_categories = len(categories_used)

    markers_per_100 = (transition_count / total_words) * 100.0
    # Cap density benefit around 8 markers per 100 words so spamming doesn't help.
    density_score = _piecewise_linear(
        markers_per_100,
        [(0.0, 10.0), (2.0, 45.0), (4.5, 78.0), (7.5, 100.0)],
    )
    diversity_score = {0: 0.0, 1: 35.0, 2: 75.0, 3: 92.0, 4: 100.0}.get(
        num_categories, 100.0
    )
    marker_score = 0.55 * density_score + 0.45 * diversity_score

    # 2. Topic Continuity & Progression (35%)
    turn_stems = [_content_stems(t) for t in turn_texts]
    pair_overlaps: list[float] = []
    for idx in range(len(turn_stems) - 1):
        pair_overlaps.append(_jaccard(turn_stems[idx], turn_stems[idx + 1]))

    # Also include adjacent sentence overlap within multi-sentence turns.
    for text in turn_texts:
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if len(sentences) >= 2:
            sent_stems = [_content_stems(s) for s in sentences]
            for idx in range(len(sent_stems) - 1):
                if sent_stems[idx] and sent_stems[idx + 1]:
                    pair_overlaps.append(_jaccard(sent_stems[idx], sent_stems[idx + 1]))

    if pair_overlaps:
        continuity_overlap = sum(pair_overlaps) / len(pair_overlaps)
        # Sweet spot: 0.08 to 0.45; penalize both random topic-jumping (~0.0)
        # and copy-paste repetition (> 0.65).
        continuity_score = _piecewise_linear(
            continuity_overlap,
            [
                (0.00, 15.0),
                (0.05, 45.0),
                (0.10, 82.0),
                (0.25, 100.0),
                (0.45, 92.0),
                (0.65, 50.0),
                (0.85, 15.0),
            ],
        )
    else:
        continuity_overlap = None
        continuity_score = 50.0

    # 3. Turn & Idea Development (30%)
    dev_base = _piecewise_linear(
        avg_wpt,
        [(3.0, 10.0), (6.0, 25.0), (12.0, 58.0), (18.0, 82.0), (26.0, 96.0), (35.0, 100.0)],
    )
    fragmented_turns = sum(1 for wc in turn_word_counts if wc < 6)
    fragmented_ratio = fragmented_turns / usable_turn_count
    dev_penalty = 30.0 * max(0.0, fragmented_ratio - 0.25)
    development_score = max(0.0, min(100.0, dev_base - dev_penalty))

    raw_score = (
        WEIGHT_DISCOURSE_MARKERS * marker_score
        + WEIGHT_TOPIC_CONTINUITY * continuity_score
        + WEIGHT_IDEA_DEVELOPMENT * development_score
    )
    final_score = round(max(0.0, min(100.0, raw_score)), 1)

    # Confidence & Status
    if total_words < SCORED_MIN_WORDS or usable_turn_count < SCORED_MIN_TURNS:
        status: DimensionStatus = "LOW_CONFIDENCE"
        confidence = round(min(LOW_CONFIDENCE_CAP, 0.35 + 0.005 * total_words), 2)
    else:
        status = "SCORED"
        word_factor = min(1.0, (total_words - SCORED_MIN_WORDS) / 160.0)
        turn_factor = min(1.0, (usable_turn_count - SCORED_MIN_TURNS) / 4.0)
        confidence = round(
            min(0.95, 0.65 + 0.30 * (0.65 * word_factor + 0.35 * turn_factor)),
            2,
        )

    # Grounded summary, strengths, and areas_to_improve
    continuity_str = (
        f"{continuity_overlap:.2f}" if continuity_overlap is not None else "n/a"
    )
    evidence_summary = (
        f"Evaluated {usable_turn_count}/{committed_count} committed turn(s) "
        f"(avg {avg_wpt:.1f} words/turn); {transition_count} transition marker(s) "
        f"across {num_categories}/4 discourse categories; "
        f"topical continuity overlap={continuity_str}."
    )
    if status == "LOW_CONFIDENCE":
        evidence_summary += (
            " Confidence is limited by short sample length or single-turn evidence."
        )

    unique_phrases_in_order: list[str] = []
    for _, phrase in marker_matches:
        if phrase not in unique_phrases_in_order:
            unique_phrases_in_order.append(phrase)

    strengths: list[str] = []
    if unique_phrases_in_order and num_categories >= 2:
        quoted = ", ".join(f"'{p}'" for p in unique_phrases_in_order[:3])
        strengths.append(
            f"Used varied linking expressions ({quoted}) to connect ideas."
        )
    elif unique_phrases_in_order:
        quoted = ", ".join(f"'{p}'" for p in unique_phrases_in_order[:2])
        strengths.append(f"Included linking phrases such as {quoted}.")

    if continuity_overlap is not None and 0.08 <= continuity_overlap <= 0.55:
        strengths.append(
            "Maintained steady topical continuity while progressing across turns."
        )
    if avg_wpt >= 15.0 and fragmented_ratio <= 0.25:
        strengths.append(
            f"Developed ideas in full multi-clause turns (averaging {avg_wpt:.1f} words/turn)."
        )

    areas_to_improve: list[str] = []
    if transition_count == 0:
        if basic_connector_count >= 2:
            areas_to_improve.append(
                "Relied on basic chaining ('and', 'so', 'but'); add explicit transitions like 'because', 'however', or 'for example'."
            )
        else:
            areas_to_improve.append(
                "Add linking expressions such as 'because', 'however', or 'for example' to show how ideas connect."
            )
    elif num_categories == 1:
        areas_to_improve.append(
            "Use a wider variety of transitions (e.g., contrast with 'however' or examples with 'for instance')."
        )

    if continuity_overlap is not None:
        if continuity_overlap < 0.06:
            areas_to_improve.append(
                "Ideas shifted abruptly between turns; connect each new point back to the main topic."
            )
        elif continuity_overlap > 0.65:
            areas_to_improve.append(
                "Turns repeated very similar phrasing; build on your point with new details or examples."
            )

    if avg_wpt < 10.0:
        areas_to_improve.append(
            f"Turns were brief (avg {avg_wpt:.1f} words/turn); expand responses with a reason or concrete example."
        )

    return CoherenceEvaluationResult(
        session_id=session_evidence.session_id,
        status=status,
        score=final_score,
        confidence=confidence,
        evidence_summary=evidence_summary,
        strengths=strengths,
        areas_to_improve=areas_to_improve,
        committed_turn_count=committed_count,
        usable_turn_count=usable_turn_count,
        total_words=total_words,
        avg_words_per_turn=round(avg_wpt, 2),
        transition_count=transition_count,
        transition_categories_used=num_categories,
        continuity_overlap=(
            round(continuity_overlap, 4) if continuity_overlap is not None else None
        ),
    )


class CoherenceEvaluator:
    """
    Service wrapper around `evaluate_committed_turn_evidence()` for session-level
    coherence and discourse assessment.
    """

    def __init__(self, evidence_service: Optional[FirestoreEvidenceService] = None) -> None:
        self._evidence_service = evidence_service

    def evaluate_committed_evidence(
        self,
        session_evidence: SessionCommittedEvidenceResult,
    ) -> CoherenceEvaluationResult:
        return evaluate_committed_turn_evidence(session_evidence)

    def evaluate_session(
        self,
        *,
        verified_uid: str,
        session_id: str,
    ) -> CoherenceEvaluationResult:
        if self._evidence_service is None:
            raise RuntimeError(
                "CoherenceEvaluator.evaluate_session requires an evidence_service."
            )
        session_evidence = self._evidence_service.load_committed_turn_evidence(
            verified_uid=verified_uid,
            session_id=session_id,
        )
        return evaluate_committed_turn_evidence(session_evidence)
