"""
Deterministic, zero-training VocabularyEvaluator for SpeakWise AI (Milestone 1).

Evaluates lexical diversity, lexical sophistication (via offline `wordfreq` Zipf
frequencies), and repetition / generic-word control strictly from committed
conversation turns retrieved through `FirestoreEvidenceService`.

IMPORTANT — PROVISIONAL ENGINEERING HEURISTICS:
All numeric scoring curves, sub-metric weights, and confidence caps in this module
are transparent engineering heuristics for educational feedback. They are NOT
psychometrically calibrated CEFR, IELTS, or TOEFL scores.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from wordfreq import zipf_frequency

from app.schemas.assessment import DimensionResultSchema, DimensionStatus
from app.services.firestore_evidence_service import (
    FirestoreEvidenceService,
    SessionCommittedEvidenceResult,
)

VOCABULARY_EVALUATOR_VERSION = "vocabulary_lexical_v1"

MIN_TOTAL_WORDS_FOR_SCORE = 15
SCORED_MIN_WORDS = 40
SCORED_MIN_TURNS = 2
LOW_CONFIDENCE_CAP = 0.55

MATTR_WINDOW = 25

WEIGHT_LEXICAL_DIVERSITY = 0.40
WEIGHT_LEXICAL_SOPHISTICATION = 0.40
WEIGHT_REPETITION_CONTROL = 0.20

_WORD_RE = re.compile(r"[a-zA-Z]+")

_FILLER_WORDS: frozenset[str] = frozenset({
    "um",
    "uh",
    "umm",
    "uhh",
    "er",
    "erm",
    "ah",
    "ahh",
    "hmm",
    "hm",
    "mm",
    "mhm",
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
    "yourself", "yourselves",
    # Common high-frequency conversational auxiliaries / particles
    "also", "could", "get", "got", "know", "like", "make", "may", "might",
    "much", "one", "say", "said", "see", "think", "two", "use", "want", "way",
    "well", "yes", "yeah", "okay", "ok",
})

# Generic / overused words tracked directly on the raw token stream (before
# stopword filtering so words like "very" and "really" are still caught).
_GENERIC_SINGLE_WORDS: frozenset[str] = frozenset({
    "good",
    "very",
    "nice",
    "bad",
    "thing",
    "things",
    "stuff",
    "really",
    "big",
})


@dataclass(frozen=True)
class VocabularyEvaluationResult:
    session_id: str
    status: DimensionStatus
    score: Optional[float]
    confidence: Optional[float]
    evidence_summary: str
    strengths: list[str] = field(default_factory=list)
    areas_to_improve: list[str] = field(default_factory=list)
    evaluator_version: str = VOCABULARY_EVALUATOR_VERSION
    committed_turn_count: int = 0
    usable_turn_count: int = 0
    total_words: int = 0
    unique_words: int = 0
    content_word_count: int = 0
    unique_content_words: int = 0
    mattr: Optional[float] = None
    advanced_word_count: int = 0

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


def _compute_mattr(tokens: list[str], window: int = MATTR_WINDOW) -> float:
    """Moving-Average Type-Token Ratio; falls back to plain TTR when len < window."""
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(tokens)) / n
    total_ttr = 0.0
    windows = n - window + 1
    for start in range(windows):
        slice_tokens = tokens[start : start + window]
        total_ttr += len(set(slice_tokens)) / window
    return total_ttr / windows


def _extract_generic_counts(tokens: list[str]) -> Counter[str]:
    """Counts generic single words and the 'a lot' bigram."""
    counts: Counter[str] = Counter()
    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok == "a" and idx + 1 < n and tokens[idx + 1] == "lot":
            counts["a lot"] += 1
            idx += 2
            continue
        if tok in _GENERIC_SINGLE_WORDS:
            counts[tok] += 1
        idx += 1
    return counts


def evaluate_committed_turn_evidence(
    session_evidence: SessionCommittedEvidenceResult,
) -> VocabularyEvaluationResult:
    """
    Evaluates lexical diversity, sophistication, and repetition/generic-word
    control across all committed turns with non-empty transcripts.
    """
    committed_turns = session_evidence.committed_turns
    committed_count = len(committed_turns)

    all_tokens: list[str] = []
    usable_turn_count = 0

    for turn in committed_turns:
        transcript = (turn.user_transcript or "").strip()
        turn_tokens = _WORD_RE.findall(transcript.lower())
        if turn_tokens:
            usable_turn_count += 1
            all_tokens.extend(turn_tokens)

    total_words = len(all_tokens)
    unique_words = len(set(all_tokens))

    if usable_turn_count == 0 or total_words < MIN_TOTAL_WORDS_FOR_SCORE:
        reason = (
            "No committed turns contained spoken text."
            if usable_turn_count == 0
            else (
                f"Fewer than {MIN_TOTAL_WORDS_FOR_SCORE} spoken words "
                f"({total_words} words across {usable_turn_count} turn(s))."
            )
        )
        return VocabularyEvaluationResult(
            session_id=session_evidence.session_id,
            status="UNAVAILABLE",
            score=None,
            confidence=0.0,
            evidence_summary=f"Vocabulary evaluation unavailable: {reason}",
            strengths=[],
            areas_to_improve=[],
            committed_turn_count=committed_count,
            usable_turn_count=usable_turn_count,
            total_words=total_words,
            unique_words=unique_words,
        )

    # Separate content words from stopwords and fillers.
    content_words = [
        tok
        for tok in all_tokens
        if tok not in _STOPWORDS and tok not in _FILLER_WORDS and len(tok) >= 2
    ]
    content_counts = Counter(content_words)
    unique_content = sorted(content_counts.keys())

    # 1. Lexical Diversity (40%) — MATTR (window=25)
    mattr = _compute_mattr(all_tokens, window=MATTR_WINDOW)
    diversity_score = _piecewise_linear(
        mattr,
        [
            (0.25, 0.0),
            (0.45, 30.0),
            (0.65, 65.0),
            (0.80, 88.0),
            (0.92, 100.0),
        ],
    )

    # 2. Lexical Sophistication (40%) — offline wordfreq Zipf frequencies
    # Ignore zipf == 0.0 so ASR typos / garble never inflate sophistication.
    valid_zipf_pairs: list[tuple[str, float]] = []
    for word in unique_content:
        z = float(zipf_frequency(word, "en"))
        if z > 0.0:
            valid_zipf_pairs.append((word, z))

    advanced_pairs = [
        (word, z) for word, z in valid_zipf_pairs if 1.5 < z <= 4.8
    ]
    # Sort rarest/most precise first (lowest Zipf > 1.5, then alphabetical)
    advanced_pairs_sorted = sorted(advanced_pairs, key=lambda item: (item[1], item[0]))
    advanced_word_count = len(advanced_pairs)

    if valid_zipf_pairs:
        adv_ratio = advanced_word_count / len(valid_zipf_pairs)
        mean_zipf = sum(z for _, z in valid_zipf_pairs) / len(valid_zipf_pairs)
        adv_ratio_score = _piecewise_linear(
            adv_ratio,
            [
                (0.0, 10.0),
                (0.15, 40.0),
                (0.35, 72.0),
                (0.55, 92.0),
                (0.75, 100.0),
            ],
        )
        # Lower mean Zipf = rarer/more sophisticated vocabulary.
        # Map via negative mean_zipf so piecewise_linear stays monotonically increasing.
        inv_zipf_score = _piecewise_linear(
            -mean_zipf,
            [
                (-6.0, 10.0),
                (-5.3, 35.0),
                (-4.7, 65.0),
                (-4.0, 90.0),
                (-3.2, 100.0),
            ],
        )
        sophistication_score = 0.55 * adv_ratio_score + 0.45 * inv_zipf_score
    else:
        sophistication_score = 0.0

    # 3. Repetition & Generic-Word Control (20%)
    generic_counts = _extract_generic_counts(all_tokens)
    total_generic_uses = sum(generic_counts.values())
    generic_ratio = total_generic_uses / total_words

    if content_words:
        excess_repeats = sum(max(0, count - 2) for count in content_counts.values())
        repetition_ratio = excess_repeats / len(content_words)
    else:
        repetition_ratio = 0.0

    generic_penalty = min(65.0, generic_ratio * 380.0)
    repetition_penalty = min(55.0, repetition_ratio * 160.0)
    repetition_control_score = max(0.0, min(100.0, 100.0 - generic_penalty - repetition_penalty))

    raw_score = (
        WEIGHT_LEXICAL_DIVERSITY * diversity_score
        + WEIGHT_LEXICAL_SOPHISTICATION * sophistication_score
        + WEIGHT_REPETITION_CONTROL * repetition_control_score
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

    # Grounded feedback
    top_generic: Optional[tuple[str, int]] = (
        generic_counts.most_common(1)[0] if generic_counts else None
    )
    top_repeated_content: Optional[tuple[str, int]] = (
        content_counts.most_common(1)[0] if content_counts else None
    )

    summary_parts = [
        f"Evaluated {total_words} spoken words ({unique_words} unique) across {usable_turn_count}/{committed_count} committed turn(s)",
        f"MATTR={mattr:.2f}",
        f"{advanced_word_count} intermediate/advanced content word(s)",
    ]
    if top_generic is not None and top_generic[1] >= 2:
        summary_parts.append(
            f"top generic expression '{top_generic[0]}' ({top_generic[1]}x)"
        )
    evidence_summary = "; ".join(summary_parts) + "."
    if status == "LOW_CONFIDENCE":
        evidence_summary += " Confidence is limited by short sample length or single-turn evidence."

    strengths: list[str] = []
    if mattr >= 0.78:
        strengths.append(
            f"Strong lexical variety across the session (MATTR {mattr:.2f})."
        )
    if advanced_pairs_sorted:
        quoted = ", ".join(f"'{w}'" for w, _ in advanced_pairs_sorted[:3])
        strengths.append(
            f"Used precise, higher-level vocabulary such as {quoted}."
        )
    if total_generic_uses <= 1 and total_words >= 30:
        strengths.append(
            "Avoided over-relying on generic filler adjectives like 'good' or 'very'."
        )

    areas_to_improve: list[str] = []
    overused_generic = [
        (word, count) for word, count in generic_counts.most_common() if count >= 2
    ]
    if overused_generic:
        word, count = overused_generic[0]
        areas_to_improve.append(
            f"Overused generic word '{word}' ({count} times); try more specific alternatives."
        )
    if top_repeated_content is not None and top_repeated_content[1] >= 4:
        word, count = top_repeated_content
        if not overused_generic or overused_generic[0][0] != word:
            areas_to_improve.append(
                f"Repeated content word '{word}' ({count} times); vary phrasing across turns."
            )
    if mattr < 0.60:
        areas_to_improve.append(
            f"Limited lexical diversity (MATTR {mattr:.2f}); introduce broader synonyms and descriptors."
        )
    elif advanced_word_count <= 1 and total_words >= 30:
        areas_to_improve.append(
            "Vocabulary relied mostly on basic high-frequency words; incorporate more topic-specific terms."
        )

    return VocabularyEvaluationResult(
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
        unique_words=unique_words,
        content_word_count=len(content_words),
        unique_content_words=len(unique_content),
        mattr=round(mattr, 4),
        advanced_word_count=advanced_word_count,
    )


class VocabularyEvaluator:
    """
    Service wrapper around `evaluate_committed_turn_evidence()` for session-level
    lexical assessment.
    """

    def __init__(self, evidence_service: Optional[FirestoreEvidenceService] = None) -> None:
        self._evidence_service = evidence_service

    def evaluate_committed_evidence(
        self,
        session_evidence: SessionCommittedEvidenceResult,
    ) -> VocabularyEvaluationResult:
        return evaluate_committed_turn_evidence(session_evidence)

    def evaluate_session(
        self,
        *,
        verified_uid: str,
        session_id: str,
    ) -> VocabularyEvaluationResult:
        if self._evidence_service is None:
            raise RuntimeError(
                "VocabularyEvaluator.evaluate_session requires an evidence_service."
            )
        session_evidence = self._evidence_service.load_committed_turn_evidence(
            verified_uid=verified_uid,
            session_id=session_id,
        )
        return evaluate_committed_turn_evidence(session_evidence)
