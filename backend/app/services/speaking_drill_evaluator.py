"""
Deterministic, zero-training evaluator for mic-recorded speaking drills (Option 2 Phase 1).
"""

from __future__ import annotations

import re
from typing import Sequence

from app.schemas.exercises import SpeakingDrillEvaluationResponseSchema

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:'[a-zA-Z0-9]+)?")


def _normalize_text_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _target_matches(target: str, normalized_text: str, token_set: set[str]) -> bool:
    clean_target = " ".join(_normalize_text_tokens(target))
    if not clean_target:
        return False
    if " " not in clean_target:
        return clean_target in token_set
    # Multi-word phrase match on normalized space-joined tokens
    return f" {clean_target} " in f" {normalized_text} "


def evaluate_speaking_drill(
    *,
    exercise_id: str,
    target_dimension: str,
    transcript: str,
    practice_targets: Sequence[str],
    min_words: int = 8,
) -> SpeakingDrillEvaluationResponseSchema:
    """
    Evaluates a spoken drill transcript against `min_words` and `practice_targets`.
    """
    clean_transcript = (transcript or "").strip()
    tokens = _normalize_text_tokens(clean_transcript)
    word_count = len(tokens)
    clean_targets = [t.strip() for t in practice_targets if t and t.strip()]
    safe_min_words = max(1, int(min_words))

    if word_count == 0:
        return SpeakingDrillEvaluationResponseSchema(
            exercise_id=exercise_id,
            target_dimension=target_dimension,
            transcript="",
            word_count=0,
            passed=False,
            score=0.0,
            targets_hit=[],
            targets_missed=clean_targets,
            feedback=(
                "No speech was detected in your recording. "
                "Please try recording again closer to the microphone."
            ),
        )

    normalized_joined = " ".join(tokens)
    token_set = set(tokens)

    targets_hit: list[str] = []
    targets_missed: list[str] = []
    for target in clean_targets:
        if _target_matches(target, normalized_joined, token_set):
            targets_hit.append(target)
        else:
            targets_missed.append(target)

    length_ratio = min(1.0, word_count / safe_min_words)
    if clean_targets:
        target_ratio = len(targets_hit) / len(clean_targets)
        score = round((0.70 * target_ratio + 0.30 * length_ratio) * 100.0, 1)
        passed = (word_count >= safe_min_words) and (target_ratio >= 0.50)
    else:
        score = round(length_ratio * 100.0, 1)
        passed = word_count >= safe_min_words

    if passed:
        if targets_hit and targets_missed:
            hit_str = ", ".join(f"'{t}'" for t in targets_hit)
            missed_str = ", ".join(f"'{t}'" for t in targets_missed)
            feedback = (
                f"Nice job! You spoke {word_count} words and used {hit_str}. "
                f"Next time, try adding {missed_str} too."
            )
        elif targets_hit:
            hit_str = ", ".join(f"'{t}'" for t in targets_hit)
            feedback = (
                f"Great work! You spoke {word_count} words and hit all target expressions: {hit_str}."
            )
        else:
            feedback = (
                f"Great work! You spoke a clear {word_count}-word response."
            )
    else:
        reasons: list[str] = []
        if word_count < safe_min_words:
            reasons.append(
                f"speak at least {safe_min_words} words (you spoke {word_count})"
            )
        if targets_missed:
            missed_str = ", ".join(f"'{t}'" for t in targets_missed[:3])
            reasons.append(f"include {missed_str}")
        joined_reasons = " and ".join(reasons) if reasons else "add a fuller response"
        feedback = f"Almost there—try again and {joined_reasons}."

    return SpeakingDrillEvaluationResponseSchema(
        exercise_id=exercise_id,
        target_dimension=target_dimension,
        transcript=clean_transcript,
        word_count=word_count,
        passed=passed,
        score=score,
        targets_hit=targets_hit,
        targets_missed=targets_missed,
        feedback=feedback,
    )
