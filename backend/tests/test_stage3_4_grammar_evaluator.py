from typing import Any, Callable, Optional

import pytest

from app.schemas.grammar_evaluation import (
    GRAMMAR_EVALUATOR_SCHEMA_VERSION,
    GRAMMAR_EVALUATOR_VERSION,
    GrammarCorrectionResultSchema,
    ProviderGrammarEditSchema,
)
from app.services.firestore_evidence_service import (
    CommittedTurnEvidence,
    SessionCommittedEvidenceResult,
)
from app.services.grammar_evaluator import (
    GrammarEvaluationConfig,
    GrammarEvaluator,
    GrammarProviderError,
    analyze_turn_correction,
    preprocess_spoken_transcript,
)


class _MockGrammarProvider:
    def __init__(
        self,
        handler: Callable[[str], Any],
        *,
        name: str = "mock-gec",
        version: str = "mock-1.0",
    ) -> None:
        self._handler = handler
        self._name = name
        self._version = version
        self.calls: list[str] = []

    @property
    def provider_name(self) -> str:
        return self._name

    @property
    def provider_version(self) -> str:
        return self._version

    def correct_text(self, text: str) -> Any:
        self.calls.append(text)
        return self._handler(text)


def _make_turn(
    turn_id: str,
    turn_number: int,
    transcript: str,
    *,
    evidence_state: str = "MISSING",
) -> CommittedTurnEvidence:
    return CommittedTurnEvidence(
        turn_id=turn_id,
        turn_number=turn_number,
        user_transcript=transcript,
        audio_duration_sec=5.0,
        user_created_at=1_700_000_000_000 + turn_number * 1000,
        ai_status="COMPLETED",
        evidence_state=evidence_state,  # type: ignore[arg-type]
        evidence=None,
    )


def _make_session(
    turns: list[CommittedTurnEvidence],
    session_id: str = "sess_gram_001",
) -> SessionCommittedEvidenceResult:
    return SessionCommittedEvidenceResult(
        session_id=session_id,
        uid="uid_alice",
        session_status="COMPLETED",
        committed_turns=turns,
        orphan_evidence_count=0,
        missing_evidence_count=len(turns),
        malformed_evidence_count=0,
    )


# ---------------------------------------------------------------------------
# 1. Preprocessing Tests
# ---------------------------------------------------------------------------


def test_preprocess_empty_and_whitespace_transcripts() -> None:
    empty = preprocess_spoken_transcript("")
    assert empty.original_text == ""
    assert empty.normalized_text == ""
    assert empty.removed_spans == []

    ws = preprocess_spoken_transcript("   \t\n  ")
    assert ws.original_text == "   \t\n  "
    assert ws.normalized_text == ""
    assert ws.removed_spans == []


def test_preprocess_normal_sentence_contractions_and_meaningful_expressions_untouched() -> None:
    text = "I'm sure I like this book, and you know I don't usually read fiction."
    res = preprocess_spoken_transcript(text)

    assert res.original_text == text
    assert res.normalized_text == text
    assert res.filler_removals_count == 0
    assert res.disfluency_repeat_removals_count == 0
    assert "like" in res.normalized_text
    assert "you know" in res.normalized_text
    assert "I'm" in res.normalized_text
    assert "don't" in res.normalized_text


def test_preprocess_removes_isolated_fillers_and_preserves_original_verbatim() -> None:
    raw = "I, uh, went to university yesterday, um, and hmm met my friend."
    res = preprocess_spoken_transcript(raw)

    assert res.original_text == raw
    assert res.filler_removals_count == 3
    assert "uh" not in res.normalized_text.lower().split()
    assert "um" not in res.normalized_text.lower().split()
    assert "hmm" not in res.normalized_text.lower().split()
    assert "went to university yesterday" in res.normalized_text
    assert "met my friend." in res.normalized_text
    assert len(res.removed_spans) >= 3


def test_preprocess_handles_punctuated_repeats_conservatively_and_preserves_valid_repeats() -> None:
    # Punctuated disfluency repeats collapsed conservatively
    stutter = "I, I went there and... and then I left."
    res_stutter = preprocess_spoken_transcript(stutter)
    assert res_stutter.original_text == stutter
    assert res_stutter.disfluency_repeat_removals_count == 2
    assert res_stutter.normalized_text == "I went there and then I left."

    # Valid grammatical repeated words preserved untouched
    had_had = "I had had enough before the meeting started."
    res_had = preprocess_spoken_transcript(had_had)
    assert res_had.normalized_text == had_had
    assert res_had.disfluency_repeat_removals_count == 0
    assert res_had.uncertain_repetitions_preserved == 1

    that_that = "I believe that that was my mistake."
    res_that = preprocess_spoken_transcript(that_that)
    assert res_that.normalized_text == that_that
    assert res_that.disfluency_repeat_removals_count == 0
    assert res_that.uncertain_repetitions_preserved == 1

    # Uncertain unpunctuated repeat left unchanged rather than blindly deleted
    uncertain = "We need to go go now."
    res_uncertain = preprocess_spoken_transcript(uncertain)
    assert res_uncertain.normalized_text == uncertain
    assert res_uncertain.uncertain_repetitions_preserved == 1


def test_preprocess_normalizes_repeated_pause_punctuation_and_handles_missing_punctuation() -> None:
    repeated = "Well,, I think... maybe we should try again"
    res = preprocess_spoken_transcript(repeated)
    assert res.original_text == repeated
    assert res.pause_normalizations_count >= 2
    assert ",," not in res.normalized_text
    assert "..." not in res.normalized_text
    assert res.normalized_text == "Well I think maybe we should try again"


# ---------------------------------------------------------------------------
# 2. Edit Filtering & Categorization Tests
# ---------------------------------------------------------------------------


def _run_single_edit_check(
    original: str,
    corrected: str,
    *,
    edits: Optional[list[ProviderGrammarEditSchema]] = None,
    config: GrammarEvaluationConfig = GrammarEvaluationConfig(),
):
    pre = preprocess_spoken_transcript(original)
    prov = GrammarCorrectionResultSchema(
        provider_name="mock",
        provider_version="1.0",
        original_text=pre.normalized_text,
        corrected_text=corrected,
        edits=edits or [],
    )
    return analyze_turn_correction(
        turn_id="turn_1",
        turn_number=1,
        preprocessed=pre,
        provider_result=prov,
        config=config,
    )


def test_edit_filtering_accepts_and_categorizes_genuine_grammatical_errors() -> None:
    # Verb tense
    tense = _run_single_edit_check(
        "Yesterday I go to the library with my classmates.",
        "Yesterday I went to the library with my classmates.",
    )
    assert tense.accepted_error_count == 1
    assert tense.edits[0].category == "VERB_TENSE_FORM"
    assert tense.edits[0].included_in_scoring is True

    # Subject-verb agreement
    sva = _run_single_edit_check(
        "She walk to the university every morning.",
        "She walks to the university every morning.",
    )
    assert sva.accepted_error_count == 1
    assert sva.edits[0].category == "SUBJECT_VERB_AGREEMENT"

    # Missing article
    art = _run_single_edit_check(
        "I bought new laptop for my programming class.",
        "I bought a new laptop for my programming class.",
    )
    assert art.accepted_error_count == 1
    assert art.edits[0].category == "ARTICLE_DETERMINER"

    # Incorrect preposition
    prep = _run_single_edit_check(
        "I am very interested on learning spoken English.",
        "I am very interested in learning spoken English.",
    )
    assert prep.accepted_error_count == 1
    assert prep.edits[0].category == "PREPOSITION"

    # Noun plurality
    noun = _run_single_edit_check(
        "I read two book about software architecture last week.",
        "I read two books about software architecture last week.",
    )
    assert noun.accepted_error_count == 1
    assert noun.edits[0].category == "NOUN_NUMBER"

    # Word order
    order = _run_single_edit_check(
        "Usually always I wake up early in the morning.",
        "Usually I always wake up early in the morning.",
    )
    assert order.accepted_error_count == 1
    assert order.edits[0].category == "WORD_ORDER"


def test_edit_filtering_ignores_punctuation_capitalization_and_valid_contractions() -> None:
    punct = _run_single_edit_check(
        "I went to the market and bought some fruit",
        "I went to the market, and bought some fruit.",
    )
    assert punct.accepted_error_count == 0
    assert all(e.disposition == "IGNORED_PUNCTUATION" for e in punct.edits)

    caps = _run_single_edit_check(
        "i live in lahore with my family.",
        "I live in Lahore with my family.",
    )
    assert caps.accepted_error_count == 0
    assert all(e.disposition == "IGNORED_CAPITALIZATION" for e in caps.edits)

    contraction = _run_single_edit_check(
        "I'm gonna study tonight because I don't want to fall behind.",
        "I am going to study tonight because I do not want to fall behind.",
    )
    assert contraction.accepted_error_count == 0
    assert all(e.disposition == "IGNORED_CONTRACTION" for e in contraction.edits)


def test_edit_filtering_rejects_stylistic_synonyms_meaning_change_excessive_and_ambiguous() -> None:
    # Synonym / stylistic substitution
    syn = _run_single_edit_check(
        "We saw a very big building near the central station.",
        "We saw a very enormous building near the central station.",
    )
    assert syn.accepted_error_count == 0
    assert syn.edits[0].disposition == "REJECTED_STYLISTIC_OR_SYNONYM"

    # Meaning-changing polarity flip
    neg = _run_single_edit_check(
        "I really enjoy drinking hot coffee in the morning.",
        "I do not really enjoy drinking hot coffee in the morning.",
    )
    assert neg.accepted_error_count == 0
    assert neg.edits[0].disposition == "REJECTED_MEANING_CHANGE"

    # Excessive rewrite (> provisional 40% threshold)
    excessive = _run_single_edit_check(
        "My weekend was nice and I stayed home.",
        "During the entire Saturday and Sunday I remained indoors resting quietly.",
    )
    assert excessive.correction_reliable is False
    assert excessive.excluded_reason == "UNRELIABLE_CORRECTION"
    assert excessive.accepted_error_count == 0
    assert excessive.edits[0].disposition == "REJECTED_EXCESSIVE_REWRITE"

    # Ambiguous multi-word rewrite (below excessive threshold)
    ambig = _run_single_edit_check(
        "I think my friend is super cool and helpful in class every single day.",
        "I think my friend is quite remarkable and helpful in class every single day.",
    )
    assert ambig.accepted_error_count == 0
    assert ambig.edits[0].disposition == "EXCLUDED_AMBIGUOUS"


def test_structured_provider_edits_reject_invalid_offsets_and_prevent_overlap_double_counting() -> None:
    text = "Yesterday I go to university."
    # Valid edit at [12:14] "go" -> "went", overlapping edit [11:15], invalid out-of-bounds [0:999]
    edits = [
        ProviderGrammarEditSchema(
            start_offset=12,
            end_offset=14,
            original_text="go",
            replacement_text="went",
        ),
        ProviderGrammarEditSchema(
            start_offset=10,
            end_offset=15,
            original_text="I go ",
            replacement_text="I went ",
        ),
        ProviderGrammarEditSchema(
            start_offset=0,
            end_offset=999,
            original_text="bad",
            replacement_text="worse",
        ),
    ]
    turn_eval = _run_single_edit_check(text, "Yesterday I went to university.", edits=edits)

    # Larger overlapping span [10:15] is processed first (or one accepted, overlap rejected -> never 2!)
    assert turn_eval.accepted_error_count <= 1
    dispositions = [e.disposition for e in turn_eval.edits]
    assert "REJECTED_INVALID_SPAN" in dispositions
    assert "REJECTED_OVERLAPPING" in dispositions


# ---------------------------------------------------------------------------
# 3. Scoring, Confidence & Status Tests
# ---------------------------------------------------------------------------


def test_scoring_sufficient_evidence_with_no_errors_and_acoustic_independence() -> None:
    turns = [
        _make_turn("t1", 1, "I usually wake up early and prepare breakfast for my family."),
        _make_turn("t2", 2, "After breakfast, I commute to university and attend my morning lectures."),
        _make_turn("t3", 3, "In the evening, I review my notes and practice speaking English."),
    ]
    provider = _MockGrammarProvider(
        lambda txt: GrammarCorrectionResultSchema(
            provider_name="mock-gec",
            provider_version="1.0",
            original_text=txt,
            corrected_text=txt,
        )
    )
    evaluator = GrammarEvaluator(provider=provider)
    result = evaluator.evaluate_committed_evidence(_make_session(turns))

    assert result.dimension == "grammar"
    assert result.schema_version == GRAMMAR_EVALUATOR_SCHEMA_VERSION
    assert result.evaluator_version == GRAMMAR_EVALUATOR_VERSION
    assert result.status == "SCORED"
    assert result.score is not None and result.score >= 95.0
    assert result.confidence is not None and result.confidence >= 0.85
    assert result.metrics.accepted_error_count == 0
    assert result.metrics.error_rate_per_100_words == 0.0
    assert result.metrics.error_free_turn_ratio == 1.0
    assert len(result.strengths) >= 1
    assert result.areas_to_improve == []

    # Verify DimensionResultSchema compatibility and absence of prohibited claims
    dim = result.to_dimension_result()
    assert dim.status == "SCORED"
    assert dim.score == result.score
    assert dim.confidence == result.confidence
    combined = (
        result.evidence_summary + " " + " ".join(result.strengths) + " " + " ".join(result.areas_to_improve)
    ).lower()
    for forbidden in ("cefr", "ielts", "pronunciation", "foundation", "competent"):
        assert forbidden not in combined


def test_scoring_genuine_multiple_categories_and_recurring_feedback_only() -> None:
    corrections = {
        "Yesterday I go to the store and buy new jacket.": "Yesterday I went to the store and bought a new jacket.",
        "Last week she go to market and buy two book.": "Last week she went to market and bought two books.",
        "He walk to work every day and enjoy his job.": "He walks to work every day and enjoys his job.",
    }
    turns = [
        _make_turn("t1", 1, "Yesterday I go to the store and buy new jacket."),
        _make_turn("t2", 2, "Last week she go to market and buy two book."),
        _make_turn("t3", 3, "He walk to work every day and enjoy his job."),
    ]
    provider = _MockGrammarProvider(
        lambda txt: GrammarCorrectionResultSchema(
            provider_name="mock-gec",
            provider_version="1.0",
            original_text=txt,
            corrected_text=corrections[txt],
        )
    )
    evaluator = GrammarEvaluator(provider=provider)
    result = evaluator.evaluate_committed_evidence(_make_session(turns))

    assert result.status == "SCORED"
    assert result.score is not None and result.score < 80.0
    assert result.metrics.accepted_error_count == 8
    assert result.metrics.category_counts["VERB_TENSE_FORM"] == 4
    assert result.metrics.category_counts["SUBJECT_VERB_AGREEMENT"] == 2
    assert result.metrics.category_counts["ARTICLE_DETERMINER"] == 1
    assert result.metrics.category_counts["NOUN_NUMBER"] == 1

    # Recurring categories (>=2) appear in areas_to_improve; singletons (==1) do not
    areas_text = " ".join(result.areas_to_improve).lower()
    assert "verb tense" in areas_text
    assert "subject-verb agreement" in areas_text
    assert "singular and plural noun" not in areas_text


def test_scoring_short_empty_and_missing_transcripts_produce_unavailable() -> None:
    provider = _MockGrammarProvider(
        lambda txt: GrammarCorrectionResultSchema(
            provider_name="mock-gec",
            provider_version="1.0",
            original_text=txt,
            corrected_text=txt,
        )
    )
    evaluator = GrammarEvaluator(provider=provider)

    # 1. Missing / zero committed turns
    empty_session = evaluator.evaluate_committed_evidence(_make_session([]))
    assert empty_session.status == "UNAVAILABLE"
    assert empty_session.score is None
    assert empty_session.confidence is None

    # 2. Empty transcript only
    empty_turn = evaluator.evaluate_committed_evidence(
        _make_session([_make_turn("t1", 1, "   ")])
    )
    assert empty_turn.status == "UNAVAILABLE"
    assert empty_turn.exclusion_reasons == {"EMPTY_TRANSCRIPT": 1}

    # 3. Very short transcript (<12 eligible words) -> UNAVAILABLE, never misleading high score
    short_turn = evaluator.evaluate_committed_evidence(
        _make_session([_make_turn("t1", 1, "Yes I agree with that.")])
    )
    assert short_turn.status == "UNAVAILABLE"
    assert short_turn.score is None
    assert short_turn.confidence is None


def test_confidence_decreases_with_low_coverage_single_turn_and_ambiguous_edits() -> None:
    # Single usable turn out of 3 committed turns (2 empty/unreliable) -> LOW_CONFIDENCE
    def _handler(txt: str) -> GrammarCorrectionResultSchema:
        if "unreliable" in txt:
            return GrammarCorrectionResultSchema(
                provider_name="mock-gec",
                provider_version="1.0",
                original_text=txt,
                corrected_text="Completely different rewritten output sentence with unrelated words.",
            )
        return GrammarCorrectionResultSchema(
            provider_name="mock-gec",
            provider_version="1.0",
            original_text=txt,
            corrected_text=txt.replace("cool", "remarkable"),  # stylistic/ambiguous rejected edit
        )

    turns = [
        _make_turn(
            "t1",
            1,
            "I think learning English with daily speaking practice is cool and helpful for students.",
        ),
        _make_turn("t2", 2, "This turn has an unreliable correction response from provider."),
        _make_turn("t3", 3, "   "),
    ]
    evaluator = GrammarEvaluator(provider=_MockGrammarProvider(_handler))
    result = evaluator.evaluate_committed_evidence(_make_session(turns))

    assert result.usable_turn_count == 1
    assert result.excluded_turn_count == 2
    assert result.status == "LOW_CONFIDENCE"
    assert result.confidence is not None and result.confidence < 0.60


# ---------------------------------------------------------------------------
# 4. Provider Protocol & Error Handling Tests
# ---------------------------------------------------------------------------


def test_provider_empty_and_malformed_results_excluded_safely() -> None:
    turns = [_make_turn("t1", 1, "I enjoy practicing English every morning with my friends.")]

    # Empty corrected_text for non-empty input -> MALFORMED_PROVIDER_RESULT -> UNAVAILABLE
    empty_corr_eval = GrammarEvaluator(
        provider=_MockGrammarProvider(
            lambda txt: GrammarCorrectionResultSchema(
                provider_name="mock-gec",
                provider_version="1.0",
                original_text=txt,
                corrected_text="   ",
            )
        )
    )
    res_empty = empty_corr_eval.evaluate_committed_evidence(_make_session(turns))
    assert res_empty.status == "UNAVAILABLE"
    assert res_empty.exclusion_reasons == {"MALFORMED_PROVIDER_RESULT": 1}

    # Malformed non-schema return value -> MALFORMED_PROVIDER_RESULT -> UNAVAILABLE
    malformed_eval = GrammarEvaluator(provider=_MockGrammarProvider(lambda _txt: {"bad": 123}))
    res_malformed = malformed_eval.evaluate_committed_evidence(_make_session(turns))
    assert res_malformed.status == "UNAVAILABLE"
    assert res_malformed.exclusion_reasons == {"MALFORMED_PROVIDER_RESULT": 1}


def test_provider_exception_and_timeout_raise_grammar_provider_error() -> None:
    turns = [_make_turn("t1", 1, "I practice speaking English every day after classes.")]

    def _raise_runtime(_txt: str):
        raise RuntimeError("Model inference failure")

    eval_runtime = GrammarEvaluator(provider=_MockGrammarProvider(_raise_runtime))
    with pytest.raises(GrammarProviderError) as exc_info:
        eval_runtime.evaluate_committed_evidence(_make_session(turns))
    assert exc_info.value.is_timeout is False
    assert "RUNTIMEERROR" in exc_info.value.error_code

    def _raise_timeout(_txt: str):
        raise TimeoutError("Provider request timed out")

    eval_timeout = GrammarEvaluator(provider=_MockGrammarProvider(_raise_timeout))
    with pytest.raises(GrammarProviderError) as timeout_exc:
        eval_timeout.evaluate_committed_evidence(_make_session(turns))
    assert timeout_exc.value.is_timeout is True
    assert timeout_exc.value.error_code == "GRAMMAR_PROVIDER_TIMEOUT"
