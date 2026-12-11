"""
Focused regression tests for Step 1F: Targeted Grammar Safety Hardening.

Verifies:
1. Irregular verb `forget -> forgot` recognition (`VERB_TENSE_FORM`).
2. Subject + auxiliary deletion (`"I have"` -> `""`) rejected as `REJECTED_MEANING_CHANGE`
   and never turned into zero-error evidence.
3. Co-subject deletion (`"Me and my"` -> `"My"`) rejected as `REJECTED_MEANING_CHANGE`
   and never turned into zero-error evidence.
4. Negation preservation and polarity-flip rejection.
5. Normal subject-verb agreement correction.
6. Article correction.
7. Valid sentence with no required correction.
8. Mixture of accepted and rejected edits in one sentence, verifying both scoring
   behavior and final serialized learner-facing `DimensionResultSchema` output.
"""

from __future__ import annotations

from app.schemas.grammar_evaluation import (
    GrammarCorrectionResultSchema,
    ProviderGrammarEditSchema,
)
from app.services.assessment_pipeline_runner import _dimension_result_to_firestore_dict
from app.services.firestore_evidence_service import (
    CommittedTurnEvidence,
    SessionCommittedEvidenceResult,
)
from app.services.grammar_evaluator import GrammarEvaluator


class _MappingGrammarProvider:
    provider_name = "test-gector"
    provider_version = "test-v1"

    def __init__(self, responses: dict[str, GrammarCorrectionResultSchema]) -> None:
        self._responses = responses

    def correct_text(self, text: str) -> GrammarCorrectionResultSchema:
        if text in self._responses:
            return self._responses[text]
        return GrammarCorrectionResultSchema(
            original_text=text,
            corrected_text=text,
            edits=[],
            provider_name=self.provider_name,
            provider_version=self.provider_version,
        )


def _build_session_evidence(transcripts: list[str]) -> SessionCommittedEvidenceResult:
    turns = [
        CommittedTurnEvidence(
            turn_id=f"turn_{idx}",
            turn_number=idx,
            user_transcript=text,
            audio_duration_sec=5.0,
            user_created_at=1_700_000_000_000 + idx * 1000,
            ai_status="COMPLETED",
            evidence_state="MISSING",
            evidence=None,
        )
        for idx, text in enumerate(transcripts, start=1)
    ]
    return SessionCommittedEvidenceResult(
        uid="test_uid",
        session_id="test_session",
        session_status="COMPLETED",
        committed_turns=turns,
        orphan_evidence_count=0,
        missing_evidence_count=len(turns),
        malformed_evidence_count=0,
    )


def test_01_irregular_verb_forget_to_forgot_accepted():
    src = "Two days ago I forget my charger at the library and walked home."
    corr = "Two days ago I forgot my charger at the library and walked home."
    provider = _MappingGrammarProvider(
        {
            src: GrammarCorrectionResultSchema(
                original_text=src,
                corrected_text=corr,
                edits=[
                    ProviderGrammarEditSchema(
                        start_offset=15,
                        end_offset=21,
                        original_text="forget",
                        replacement_text="forgot",
                    )
                ],
                provider_name="test-gector",
                provider_version="test-v1",
            )
        }
    )
    evaluator = GrammarEvaluator(provider=provider)
    result = evaluator.evaluate_committed_evidence(_build_session_evidence([src]))

    turn = result.turn_evaluations[0]
    assert turn.correction_reliable is True
    assert turn.excluded_reason is None
    assert turn.accepted_error_count == 1
    assert turn.edits[0].disposition == "ACCEPTED"
    assert turn.edits[0].category == "VERB_TENSE_FORM"
    assert turn.edits[0].included_in_scoring is True
    assert result.metrics.category_counts.get("VERB_TENSE_FORM") == 1

    serialized = _dimension_result_to_firestore_dict(result.to_dimension_result())
    assert serialized["status"] in ("SCORED", "LOW_CONFIDENCE")
    assert serialized["score"] is not None
    assert "1 accepted grammatical error" in serialized["evidenceSummary"]


def test_02_subject_and_auxiliary_deletion_rejected_and_not_zero_error():
    src = "Never I have seen such a clear night sky in my entire life."
    raw_bad = "Never seen such a clear night sky in my entire life."
    provider = _MappingGrammarProvider(
        {
            src: GrammarCorrectionResultSchema(
                original_text=src,
                corrected_text=raw_bad,
                edits=[
                    ProviderGrammarEditSchema(
                        start_offset=6,
                        end_offset=12,
                        original_text="I have",
                        replacement_text="",
                    )
                ],
                provider_name="test-gector",
                provider_version="test-v1",
            )
        }
    )
    evaluator = GrammarEvaluator(provider=provider)
    result = evaluator.evaluate_committed_evidence(_build_session_evidence([src]))

    turn = result.turn_evaluations[0]
    assert turn.original_transcript == src
    assert turn.accepted_error_count == 0
    assert turn.correction_reliable is False
    assert turn.excluded_reason == "UNRELIABLE_CORRECTION"
    assert turn.edits[0].disposition == "REJECTED_MEANING_CHANGE"
    assert turn.edits[0].included_in_scoring is False

    # Never turned into zero-error evidence
    assert result.usable_turn_count == 0
    assert result.unreliable_correction_turn_count == 1
    assert result.status == "UNAVAILABLE"
    assert result.score is None

    serialized = _dimension_result_to_firestore_dict(result.to_dimension_result())
    assert serialized["status"] == "UNAVAILABLE"
    assert serialized["score"] is None
    assert raw_bad not in str(serialized)


def test_03_co_subject_deletion_rejected_and_not_zero_error():
    src = "Me and my brother went to the bookstore yesterday afternoon together."
    raw_bad = "My brother went to the bookstore yesterday afternoon together."
    provider = _MappingGrammarProvider(
        {
            src: GrammarCorrectionResultSchema(
                original_text=src,
                corrected_text=raw_bad,
                edits=[
                    ProviderGrammarEditSchema(
                        start_offset=0,
                        end_offset=9,
                        original_text="Me and my",
                        replacement_text="My",
                    )
                ],
                provider_name="test-gector",
                provider_version="test-v1",
            )
        }
    )
    evaluator = GrammarEvaluator(provider=provider)
    result = evaluator.evaluate_committed_evidence(_build_session_evidence([src]))

    turn = result.turn_evaluations[0]
    assert turn.original_transcript == src
    assert turn.accepted_error_count == 0
    assert turn.correction_reliable is False
    assert turn.excluded_reason == "UNRELIABLE_CORRECTION"
    assert turn.edits[0].disposition == "REJECTED_MEANING_CHANGE"
    assert turn.edits[0].included_in_scoring is False

    # Never turned into zero-error evidence
    assert result.usable_turn_count == 0
    assert result.status == "UNAVAILABLE"
    assert result.score is None

    serialized = _dimension_result_to_firestore_dict(result.to_dimension_result())
    assert serialized["status"] == "UNAVAILABLE"
    assert raw_bad not in str(serialized)


def test_04_negation_preservation_and_polarity_flip_rejection():
    src_valid = "I didn't go to the party last night because I was very tired."
    src_flipped = "I do not like waking up early on rainy Sunday mornings."
    raw_flipped = "I like waking up early on rainy Sunday mornings."
    provider = _MappingGrammarProvider(
        {
            src_valid: GrammarCorrectionResultSchema(
                original_text=src_valid,
                corrected_text=src_valid,
                edits=[],
                provider_name="test-gector",
                provider_version="test-v1",
            ),
            src_flipped: GrammarCorrectionResultSchema(
                original_text=src_flipped,
                corrected_text=raw_flipped,
                edits=[
                    ProviderGrammarEditSchema(
                        start_offset=2,
                        end_offset=8,
                        original_text="do not",
                        replacement_text="",
                    )
                ],
                provider_name="test-gector",
                provider_version="test-v1",
            ),
        }
    )
    evaluator = GrammarEvaluator(provider=provider)
    result = evaluator.evaluate_committed_evidence(
        _build_session_evidence([src_valid, src_flipped])
    )

    assert result.turn_evaluations[0].correction_reliable is True
    assert result.turn_evaluations[0].accepted_error_count == 0
    assert result.turn_evaluations[1].correction_reliable is False
    assert result.turn_evaluations[1].excluded_reason == "UNRELIABLE_CORRECTION"
    assert result.turn_evaluations[1].edits[0].disposition == "REJECTED_MEANING_CHANGE"
    assert result.usable_turn_count == 1
    assert result.unreliable_correction_turn_count == 1

    serialized = _dimension_result_to_firestore_dict(result.to_dimension_result())
    assert raw_flipped not in str(serialized)


def test_05_normal_subject_verb_agreement_accepted():
    src = "She go to university every morning by bus and studies in the library."
    corr = "She goes to university every morning by bus and studies in the library."
    provider = _MappingGrammarProvider(
        {
            src: GrammarCorrectionResultSchema(
                original_text=src,
                corrected_text=corr,
                edits=[
                    ProviderGrammarEditSchema(
                        start_offset=4,
                        end_offset=6,
                        original_text="go",
                        replacement_text="goes",
                    )
                ],
                provider_name="test-gector",
                provider_version="test-v1",
            )
        }
    )
    evaluator = GrammarEvaluator(provider=provider)
    result = evaluator.evaluate_committed_evidence(_build_session_evidence([src]))

    turn = result.turn_evaluations[0]
    assert turn.accepted_error_count == 1
    assert turn.edits[0].disposition == "ACCEPTED"
    assert turn.edits[0].category == "SUBJECT_VERB_AGREEMENT"
    assert result.metrics.category_counts.get("SUBJECT_VERB_AGREEMENT") == 1


def test_06_article_correction_accepted():
    src = "I am looking for quiet cafe where I can read my book peacefully."
    corr = "I am looking for a quiet cafe where I can read my book peacefully."
    provider = _MappingGrammarProvider(
        {
            src: GrammarCorrectionResultSchema(
                original_text=src,
                corrected_text=corr,
                edits=[
                    ProviderGrammarEditSchema(
                        start_offset=16,
                        end_offset=16,
                        original_text="",
                        replacement_text="a",
                    )
                ],
                provider_name="test-gector",
                provider_version="test-v1",
            )
        }
    )
    evaluator = GrammarEvaluator(provider=provider)
    result = evaluator.evaluate_committed_evidence(_build_session_evidence([src]))

    turn = result.turn_evaluations[0]
    assert turn.accepted_error_count == 1
    assert turn.edits[0].disposition == "ACCEPTED"
    assert turn.edits[0].category == "ARTICLE_DETERMINER"
    assert result.metrics.category_counts.get("ARTICLE_DETERMINER") == 1


def test_07_valid_sentence_no_correction_required():
    src = "We are totally fine with meeting on Thursday afternoon instead of Friday."
    provider = _MappingGrammarProvider({})
    evaluator = GrammarEvaluator(provider=provider)
    result = evaluator.evaluate_committed_evidence(_build_session_evidence([src]))

    turn = result.turn_evaluations[0]
    assert turn.correction_reliable is True
    assert turn.excluded_reason is None
    assert turn.accepted_error_count == 0
    assert result.usable_turn_count == 1
    assert result.metrics.error_free_turn_ratio == 1.0
    assert result.score is not None and result.score >= 95.0

    serialized = _dimension_result_to_firestore_dict(result.to_dimension_result())
    assert serialized["score"] == result.score
    assert "0 accepted grammatical error" in serialized["evidenceSummary"]


def test_08_mixed_accepted_and_rejected_edits_in_one_sentence():
    src = "Me and my brother went to the store and she forget her umbrella."
    raw_mixed = "My brother went to the store and she forgot her umbrella."
    provider = _MappingGrammarProvider(
        {
            src: GrammarCorrectionResultSchema(
                original_text=src,
                corrected_text=raw_mixed,
                edits=[
                    ProviderGrammarEditSchema(
                        start_offset=0,
                        end_offset=9,
                        original_text="Me and my",
                        replacement_text="My",
                    ),
                    ProviderGrammarEditSchema(
                        start_offset=44,
                        end_offset=50,
                        original_text="forget",
                        replacement_text="forgot",
                    ),
                ],
                provider_name="test-gector",
                provider_version="test-v1",
            )
        }
    )
    evaluator = GrammarEvaluator(provider=provider)
    result = evaluator.evaluate_committed_evidence(_build_session_evidence([src]))

    turn = result.turn_evaluations[0]
    assert turn.original_transcript == src
    # Legitimate accepted edit is preserved and scored; destructive deletion is rejected
    assert turn.correction_reliable is True
    assert turn.accepted_error_count == 1
    assert turn.excluded_or_uncertain_edit_count == 1
    assert turn.edits[0].disposition == "REJECTED_MEANING_CHANGE"
    assert turn.edits[0].included_in_scoring is False
    assert turn.edits[1].disposition == "ACCEPTED"
    assert turn.edits[1].category == "VERB_TENSE_FORM"
    assert turn.edits[1].included_in_scoring is True

    # Final serialized learner-facing report reflects only accepted error, never raw destructive text
    serialized = _dimension_result_to_firestore_dict(result.to_dimension_result())
    assert serialized["status"] in ("SCORED", "LOW_CONFIDENCE")
    assert serialized["score"] is not None
    assert "1 accepted grammatical error" in serialized["evidenceSummary"]
    assert raw_mixed not in str(serialized)
