"""
Deterministic PronunciationEvaluator for SpeakWise AI (Integration Step B).

Aggregates per-turn Task B pronunciation evidence (`TurnPronunciationMetricsSchema`)
stored in committed `turn_evidence` documents into a session-level `pronunciation`
dimension result. Never fabricates CEFR/IELTS/TOEFL labels or scores when usable
evidence is absent.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from app.schemas.assessment import DimensionResultSchema, DimensionStatus
from app.schemas.turn_evidence import TurnEvidenceDocumentSchema
from app.services.firestore_evidence_service import (
    CommittedTurnEvidence,
    FirestoreEvidenceService,
    SessionCommittedEvidenceResult,
)

PRONUNCIATION_EVALUATOR_VERSION = "pronunciation-v0.1"
PRONUNCIATION_MODEL_VERSION = "task-b-bilstm-3seed-v1"

LOW_CONFIDENCE_STATUS_THRESHOLD = 0.60
SINGLE_TURN_CONFIDENCE_CAP = 0.55
TWO_TURN_CONFIDENCE_CAP = 0.80
LOW_PHONE_VOLUME_THRESHOLD = 25
LOW_PHONE_VOLUME_CONFIDENCE_CAP = 0.55
EXCLUDED_TURN_CONFIDENCE_PENALTY = 0.05


@dataclass(frozen=True)
class PronunciationEvaluationResult:
    session_id: str
    status: DimensionStatus
    score: Optional[float]
    confidence: Optional[float]
    evidence_summary: str
    strengths: list[str] = field(default_factory=list)
    areas_to_improve: list[str] = field(default_factory=list)
    evaluator_version: str = PRONUNCIATION_EVALUATOR_VERSION
    model_version: str = PRONUNCIATION_MODEL_VERSION
    committed_turn_count: int = 0
    usable_turn_count: int = 0
    excluded_turn_count: int = 0
    total_phones: int = 0
    total_substitutions: int = 0
    total_deletions: int = 0
    total_additions: int = 0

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


def _is_usable_pronunciation_turn(turn: CommittedTurnEvidence) -> bool:
    if turn.evidence_state != "PRESENT" or turn.evidence is None:
        return False
    ev = turn.evidence
    if ev.extraction_status == "FAILED":
        return False
    pm = ev.pronunciation_metrics
    if pm is None or pm.status != "SCORED" or pm.phone_count <= 0:
        return False
    return True


def _compute_confidence(
    *,
    usable_count: int,
    excluded_count: int,
    total_phones: int,
) -> float:
    base = 0.50 + 0.12 * usable_count + 0.002 * min(total_phones, 100)
    if excluded_count > 0:
        base -= EXCLUDED_TURN_CONFIDENCE_PENALTY
    if usable_count == 1 or total_phones < LOW_PHONE_VOLUME_THRESHOLD:
        base = min(base, SINGLE_TURN_CONFIDENCE_CAP, LOW_PHONE_VOLUME_CONFIDENCE_CAP)
    elif usable_count == 2:
        base = min(base, TWO_TURN_CONFIDENCE_CAP)
    return round(max(0.10, min(0.95, base)), 2)


def evaluate_committed_pronunciation_evidence(
    session_evidence: SessionCommittedEvidenceResult,
) -> PronunciationEvaluationResult:
    """Deterministically aggregates per-turn Task B pronunciation metrics."""
    committed_count = len(session_evidence.committed_turns)
    usable_evidence: list[TurnEvidenceDocumentSchema] = []
    for turn in session_evidence.committed_turns:
        if _is_usable_pronunciation_turn(turn):
            assert turn.evidence is not None
            usable_evidence.append(turn.evidence)

    usable_count = len(usable_evidence)
    excluded_count = committed_count - usable_count

    if usable_count == 0:
        return PronunciationEvaluationResult(
            session_id=session_evidence.session_id,
            status="UNAVAILABLE",
            score=None,
            confidence=None,
            evidence_summary=(
                "Pronunciation evaluation unavailable: no committed turns contained "
                "scored phoneme-level pronunciation evidence."
            ),
            strengths=[],
            areas_to_improve=[],
            committed_turn_count=committed_count,
            usable_turn_count=0,
            excluded_turn_count=excluded_count,
        )

    total_phones = 0
    total_subs = 0
    total_dels = 0
    total_adds = 0
    task_a_phone_weight = 0
    task_a_acc_weighted = 0.0
    task_a_pros_weighted = 0.0
    task_a_tot_weighted = 0.0
    task_a_version: Optional[str] = None
    phone_error_counter: Counter[str] = Counter()
    word_error_counter: Counter[str] = Counter()
    model_version = PRONUNCIATION_MODEL_VERSION

    for ev in usable_evidence:
        pm = ev.pronunciation_metrics
        assert pm is not None
        if pm.model_version:
            model_version = pm.model_version
        total_phones += pm.phone_count
        total_subs += pm.substitution_count
        total_dels += pm.deletion_count
        total_adds += pm.addition_count
        if (
            pm.task_a_total_score is not None
            and pm.task_a_accuracy_score is not None
            and pm.task_a_prosodic_score is not None
        ):
            w = pm.phone_count
            task_a_phone_weight += w
            task_a_acc_weighted += w * pm.task_a_accuracy_score
            task_a_pros_weighted += w * pm.task_a_prosodic_score
            task_a_tot_weighted += w * pm.task_a_total_score
            if pm.task_a_model_version:
                task_a_version = pm.task_a_model_version
        for issue in pm.phone_issues:
            phone_error_counter[issue.phone] += 1
        for w in pm.flagged_words:
            word_error_counter[w.lower()] += 1

    weighted_errors = total_subs + total_dels + 0.5 * total_adds
    weighted_rate = weighted_errors / float(max(total_phones, 1))
    has_task_a = task_a_phone_weight > 0

    if has_task_a:
        task_a_acc = round(max(0.0, min(100.0, task_a_acc_weighted / task_a_phone_weight)), 1)
        task_a_pros = round(max(0.0, min(100.0, task_a_pros_weighted / task_a_phone_weight)), 1)
        score = round(max(0.0, min(100.0, task_a_tot_weighted / task_a_phone_weight)), 1)
        if task_a_version:
            model_version = f"{model_version}+{task_a_version}"
    else:
        task_a_acc = None
        task_a_pros = None
        score = round(max(0.0, min(100.0, 100.0 * (1.0 - weighted_rate))), 1)

    confidence = _compute_confidence(
        usable_count=usable_count,
        excluded_count=excluded_count,
        total_phones=total_phones,
    )
    status: DimensionStatus = (
        "LOW_CONFIDENCE" if confidence < LOW_CONFIDENCE_STATUS_THRESHOLD else "SCORED"
    )

    strengths: list[str] = []
    areas: list[str] = []

    if total_subs + total_dels == 0:
        strengths.append(
            f"Clear phoneme articulation across all {total_phones} evaluated phonemes."
        )
    elif weighted_rate <= 0.10:
        strengths.append(
            f"Strong overall segmental accuracy across {usable_count} evaluated turn(s)."
        )

    if task_a_pros is not None:
        if task_a_pros >= 80.0:
            strengths.append("Natural speech rhythm, stress, and intonation across turns.")
        elif task_a_pros < 70.0:
            areas.append(
                f"Work on natural rhythm, word stress, and intonation (prosody {task_a_pros:.1f}/100)."
            )

    if total_adds == 0:
        strengths.append("No extra inserted sounds detected between phonemes.")
    elif total_adds > 0:
        areas.append(
            f"Reduce extra inserted sounds ({total_adds} boundary addition(s) detected)."
        )

    if total_subs > 0:
        top_phones = ", ".join(p for p, _ in phone_error_counter.most_common(3))
        top_words = ", ".join(w for w, _ in word_error_counter.most_common(3))
        detail = f"Focus on target sounds ({top_phones})" if top_phones else "Focus on phoneme accuracy"
        if top_words:
            detail += f" in words such as: {top_words}."
        else:
            detail += "."
        areas.append(detail)

    if total_dels > 0:
        areas.append(
            f"Articulate word endings and unstressed consonants clearly ({total_dels} deletion(s) detected)."
        )

    if has_task_a:
        summary = (
            f"Holistic accuracy {task_a_acc:.1f}/100, prosody {task_a_pros:.1f}/100; "
            f"evaluated {total_phones} phonemes across {usable_count}/{committed_count} committed turn(s): "
            f"{total_subs} substitution(s), {total_dels} deletion(s), {total_adds} addition(s)."
        )
    else:
        summary = (
            f"Evaluated {total_phones} phonemes across {usable_count}/{committed_count} committed turn(s): "
            f"{total_subs} substitution(s), {total_dels} deletion(s), {total_adds} addition(s)."
        )
    if status == "LOW_CONFIDENCE":
        summary += " Confidence is limited due to brief speaking evidence."

    return PronunciationEvaluationResult(
        session_id=session_evidence.session_id,
        status=status,
        score=score,
        confidence=confidence,
        evidence_summary=summary,
        strengths=strengths,
        areas_to_improve=areas,
        model_version=model_version,
        committed_turn_count=committed_count,
        usable_turn_count=usable_count,
        excluded_turn_count=excluded_count,
        total_phones=total_phones,
        total_substitutions=total_subs,
        total_deletions=total_dels,
        total_additions=total_adds,
    )


class PronunciationEvaluator:
    """Session-level pronunciation evaluator backed by FirestoreEvidenceService."""

    def __init__(self, evidence_service: FirestoreEvidenceService) -> None:
        self._evidence_service = evidence_service

    def evaluate_committed_evidence(
        self,
        session_evidence: SessionCommittedEvidenceResult,
    ) -> PronunciationEvaluationResult:
        return evaluate_committed_pronunciation_evidence(session_evidence)

    def evaluate_session(
        self,
        *,
        verified_uid: str,
        session_id: str,
    ) -> PronunciationEvaluationResult:
        session_evidence = self._evidence_service.load_committed_turn_evidence(
            verified_uid=verified_uid,
            session_id=session_id,
        )
        return evaluate_committed_pronunciation_evidence(session_evidence)
