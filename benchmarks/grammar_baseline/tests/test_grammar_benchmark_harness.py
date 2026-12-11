import json
from pathlib import Path
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_BACKEND_DIR = _REPO_ROOT / "backend"
for p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.services.grammar_provider_adapter import GrammarProviderAdapter
from benchmarks.grammar_baseline.annotation_quality import (
    build_frozen_test_manifest,
    compute_cohens_kappa,
    compute_inter_annotator_agreement,
    compute_span_level_f1,
    load_frozen_test_manifest,
    save_frozen_test_manifest,
    validate_annotation_completeness,
    validate_source_manifest,
    verify_frozen_test_manifest,
)
from benchmarks.grammar_baseline.dataset_ingestion import (
    ingest_authorized_jsonl,
    prepare_and_verify_frozen_test,
)
from benchmarks.grammar_baseline.dataset_schema import (
    ALLOWED_GRAMMAR_CATEGORIES,
    GoldGrammarError,
    SpokenBenchmarkExample,
    load_benchmark_jsonl,
    validate_no_split_leakage,
)
from benchmarks.grammar_baseline.evaluate_benchmark import (
    evaluate_provider_on_benchmark,
)
from benchmarks.grammar_baseline.offset_converter import (
    apply_converted_edits_to_text,
    convert_corrected_text_to_offsets,
)

SAMPLE_JSONL = (
    Path(__file__).resolve().parents[1] / "data" / "sample_synthetic_format.jsonl"
)


class _AdapterTestBackend:
    def __init__(self, mapping: dict[str, str]) -> None:
        self._mapping = mapping

    def correct(self, text: str, timeout_seconds: float):
        corrected = self._mapping.get(text, text)
        conv = convert_corrected_text_to_offsets(text, corrected)
        return {
            "original_text": text,
            "corrected_text": corrected,
            "edits": [e.to_provider_edit_dict() for e in conv.edits],
        }


# ---------------------------------------------------------------------------
# 1. Offset Converter Tests
# ---------------------------------------------------------------------------


def test_offset_converter_substitution_insertion_deletion_and_adapter_compatibility() -> None:
    cases = [
        # Substitution
        (
            "Yesterday I go to university.",
            "Yesterday I went to university.",
            "replace",
        ),
        # Insertion at start
        (
            "am going to the library.",
            "I am going to the library.",
            "insert",
        ),
        # Insertion in middle
        (
            "I bought new laptop yesterday.",
            "I bought a new laptop yesterday.",
            "insert",
        ),
        # Insertion at end
        (
            "I want to study",
            "I want to study English",
            "insert",
        ),
        # Deletion
        (
            "She went to the home early.",
            "She went home early.",
            "delete",
        ),
    ]

    for src, corr, expected_type in cases:
        res = convert_corrected_text_to_offsets(src, corr)
        assert len(res.edits) >= 1
        assert any(e.edit_type == expected_type for e in res.edits)
        assert apply_converted_edits_to_text(src, res.edits) == corr

        # Every converted edit must pass GrammarProviderAdapter validation cleanly
        adapter = GrammarProviderAdapter(
            backend=_AdapterTestBackend({src: corr}),
            provider_name="offset-test-adapter",
            provider_version="test-1.0",
        )
        prov_res = adapter.correct_text(src)
        assert prov_res.corrected_text == corr
        for e in prov_res.edits:
            assert 0 <= e.start_offset <= e.end_offset <= len(src)
            assert src[e.start_offset : e.end_offset] == e.original_text


def test_offset_converter_repeated_words_and_ambiguous_alignments() -> None:
    # Deleting one duplicate adjacent word -> flagged ambiguous but still valid non-overlapping offset
    src_dup = "I read the the book yesterday."
    corr_dup = "I read the book yesterday."
    res_dup = convert_corrected_text_to_offsets(src_dup, corr_dup)
    assert res_dup.has_ambiguous_alignment is True
    assert len(res_dup.edits) == 1
    assert res_dup.edits[0].is_ambiguous is True
    assert res_dup.edits[0].ambiguity_reason == "REPEATED_ADJACENT_TOKEN"
    assert apply_converted_edits_to_text(src_dup, res_dup.edits) == corr_dup

    # Broad multi-token replacement -> flagged ambiguous (MULTI_TOKEN_REPLACE)
    src_broad = "The quick brown fox jumped over."
    corr_broad = "A very fast red wolf jumped over."
    res_broad = convert_corrected_text_to_offsets(src_broad, corr_broad)
    assert res_broad.has_ambiguous_alignment is True
    assert any(e.ambiguity_reason == "MULTI_TOKEN_REPLACE" for e in res_broad.edits)
    assert apply_converted_edits_to_text(src_broad, res_broad.edits) == corr_broad


# ---------------------------------------------------------------------------
# 2. Dataset Schema & Leakage Guard Tests
# ---------------------------------------------------------------------------


def test_dataset_loader_rejects_synthetic_by_default_and_allows_when_explicit() -> None:
    with pytest.raises(ValueError, match="synthetic example rejected"):
        load_benchmark_jsonl(SAMPLE_JSONL, allow_synthetic=False)

    loaded = load_benchmark_jsonl(SAMPLE_JSONL, allow_synthetic=True)
    assert len(loaded) == 2
    assert all(ex.data_origin == "SYNTHETIC_FORMAT_EXAMPLE" for ex in loaded)


def test_split_leakage_validator_detects_speaker_topic_and_text_overlap() -> None:
    base_train = SpokenBenchmarkExample(
        example_id="tr_1",
        split="train",
        data_origin="GENUINE_SPOKEN_LEARNER",
        human_verified=True,
        speaker_id="spk_1",
        topic_id="topic_travel",
        data_source="PILOT_CONSENTED",
        license_info="Consented academic research only",
        raw_transcript="I went to the beach last summer.",
        reference_corrected_text="I went to the beach last summer.",
        contains_grammar_error=False,
    )

    # Speaker leakage across train & test
    leak_speaker = SpokenBenchmarkExample(
        example_id="te_1",
        split="test",
        data_origin="GENUINE_SPOKEN_LEARNER",
        human_verified=True,
        speaker_id="spk_1",
        topic_id="topic_food",
        data_source="PILOT_CONSENTED",
        license_info="Consented academic research only",
        raw_transcript="I enjoy cooking pasta at home.",
        reference_corrected_text="I enjoy cooking pasta at home.",
        contains_grammar_error=False,
    )
    with pytest.raises(ValueError, match="Speaker leakage"):
        validate_no_split_leakage([base_train, leak_speaker])

    # Topic leakage across train & test
    leak_topic = SpokenBenchmarkExample(
        example_id="te_2",
        split="test",
        data_origin="GENUINE_SPOKEN_LEARNER",
        human_verified=True,
        speaker_id="spk_2",
        topic_id="topic_travel",
        data_source="PILOT_CONSENTED",
        license_info="Consented academic research only",
        raw_transcript="My favorite city is Istanbul.",
        reference_corrected_text="My favorite city is Istanbul.",
        contains_grammar_error=False,
    )
    with pytest.raises(ValueError, match="Topic leakage"):
        validate_no_split_leakage([base_train, leak_topic])

    # Clean disjoint splits pass
    clean_test = SpokenBenchmarkExample(
        example_id="te_3",
        split="test",
        data_origin="GENUINE_SPOKEN_LEARNER",
        human_verified=True,
        speaker_id="spk_2",
        topic_id="topic_food",
        data_source="PILOT_CONSENTED",
        license_info="Consented academic research only",
        raw_transcript="I enjoy cooking pasta at home.",
        reference_corrected_text="I enjoy cooking pasta at home.",
        contains_grammar_error=False,
    )
    validate_no_split_leakage([base_train, clean_test])


# ---------------------------------------------------------------------------
# 3. Benchmark Evaluation Harness Tests
# ---------------------------------------------------------------------------


def test_evaluate_provider_on_benchmark_computes_fpr_prf_category_and_resources() -> None:
    examples = load_benchmark_jsonl(SAMPLE_JSONL, allow_synthetic=True)
    # Add a third synthetic example testing negation flip detection
    examples.append(
        SpokenBenchmarkExample(
            example_id="syn_003",
            split="test",
            data_origin="SYNTHETIC_FORMAT_EXAMPLE",
            human_verified=False,
            speaker_id="syn_spk_02",
            topic_id="syn_topic_coffee",
            data_source="SYNTHETIC_FORMAT_ILLUSTRATION",
            license_info="Internal synthetic fixture",
            raw_transcript="I really like drinking hot coffee every morning.",
            reference_corrected_text="I really like drinking hot coffee every morning.",
            contains_grammar_error=False,
        )
    )
    # Add a fourth example flagged ambiguous (must be excluded from primary scoring)
    examples.append(
        SpokenBenchmarkExample(
            example_id="syn_004_ambig",
            split="test",
            data_origin="SYNTHETIC_FORMAT_EXAMPLE",
            human_verified=False,
            speaker_id="syn_spk_03",
            topic_id="syn_topic_asr",
            data_source="SYNTHETIC_FORMAT_ILLUSTRATION",
            license_info="Internal synthetic fixture",
            raw_transcript="I want to bye a ticket for the concert.",
            reference_corrected_text="I want to buy a ticket for the concert.",
            contains_grammar_error=False,
            ambiguous=True,
            adjudication_status="FLAGGED_AMBIGUOUS",
            notes="ASR homophone ambiguity (bye vs buy)",
        )
    )

    mapping = {
        # syn_001 preprocessed -> unchanged (valid casual speech, 0 FP)
        "I usually wake up at seven and I'm gonna grab coffee before class": (
            "I usually wake up at seven and I'm gonna grab coffee before class"
        ),
        # syn_002 -> corrects both gold errors (2 TP)
        "Yesterday I go to the library and read two book about history.": (
            "Yesterday I went to the library and read two books about history."
        ),
        # syn_003 -> simulates a bad polarity flip (meaning preservation fails, rejected by core!)
        "I really like drinking hot coffee every morning.": (
            "I do not really like drinking hot coffee every morning."
        ),
    }
    adapter = GrammarProviderAdapter(
        backend=_AdapterTestBackend(mapping),
        provider_name="synthetic-harness-check",
        provider_version="0.1",
    )

    report = evaluate_provider_on_benchmark(provider=adapter, examples=examples)
    assert report.total_examples == 4
    assert report.evaluated_examples == 3
    assert report.ambiguous_examples_excluded == 1
    assert report.valid_casual_examples == 2
    assert report.valid_casual_false_positives == 0
    assert report.false_positive_rate_on_valid_speech == 0.0
    assert report.true_positives == 2
    assert report.false_positives == 0
    assert report.false_negatives == 0
    assert report.precision == 1.0
    assert report.recall == 1.0
    assert report.f0_5 == 1.0
    assert report.meaning_and_negation_preserved_count == 2
    assert report.meaning_and_negation_preservation_rate == round(2 / 3, 4)
    assert "VERB_TENSE_FORM" in report.per_category
    assert "NOUN_NUMBER" in report.per_category
    assert report.latency_p50_ms >= 0.0
    assert report.peak_memory_mb >= 0.0


def test_ambiguous_edit_conversion_cannot_silently_count_as_true_positive() -> None:
    ex = SpokenBenchmarkExample(
        example_id="syn_ambig_conv",
        split="test",
        data_origin="SYNTHETIC_FORMAT_EXAMPLE",
        human_verified=False,
        speaker_id="syn_spk_04",
        topic_id="syn_topic_dup",
        data_source="SYNTHETIC_FORMAT_ILLUSTRATION",
        license_info="Internal synthetic fixture",
        raw_transcript="I read the the book yesterday.",
        reference_corrected_text="I read the book yesterday.",
        contains_grammar_error=True,
        gold_errors=[
            GoldGrammarError(
                original_span="the",
                corrected_span="",
                category="ARTICLE_DETERMINER",
            )
        ],
    )
    adapter = GrammarProviderAdapter(
        backend=_AdapterTestBackend(
            {"I read the the book yesterday.": "I read the book yesterday."}
        ),
        provider_name="synthetic-ambig-check",
        provider_version="0.1",
    )
    report = evaluate_provider_on_benchmark(provider=adapter, examples=[ex])
    assert report.ambiguous_conversion_edits_excluded == 1
    assert report.true_positives == 0
    assert report.false_negatives == 1


# ---------------------------------------------------------------------------
# 4. Mission 3.4.6D Annotation Quality, Agreement & Frozen Test-Set Tests
# ---------------------------------------------------------------------------


def test_cohens_kappa_and_span_level_f1_calculations() -> None:
    # Perfect agreement -> kappa = 1.0
    assert compute_cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0

    # Hand-verified partial agreement:
    # A = [T, T, T, F, F, F, F, F, F, F] (3 T, 7 F)
    # B = [T, T, F, T, F, F, F, F, F, F] (3 T, 7 F)
    # p_o = 8/10 = 0.80; p_e = 0.3*0.3 + 0.7*0.7 = 0.58; kappa = 0.22 / 0.42 = 0.5238
    assert (
        compute_cohens_kappa(
            [True, True, True, False, False, False, False, False, False, False],
            [True, True, False, True, False, False, False, False, False, False],
        )
        == 0.5238
    )

    # Constant-label edge case (p_e == 1.0)
    assert compute_cohens_kappa([False, False, False], [False, False, False]) == 1.0

    with pytest.raises(ValueError, match="non-empty and of equal length"):
        compute_cohens_kappa([], [])

    # Span-level F1 with exact match + one mismatch
    err1 = GoldGrammarError("go", "went", "VERB_TENSE_FORM")
    err2 = GoldGrammarError("book", "books", "NOUN_NUMBER")
    err3 = GoldGrammarError("in", "at", "PREPOSITION")
    span_res = compute_span_level_f1([err1, err2], [err1, err3])
    assert span_res.matched_spans == 1
    assert span_res.precision == 0.5
    assert span_res.recall == 0.5
    assert span_res.f1 == 0.5


def test_inter_annotator_agreement_and_independent_annotator_enforcement() -> None:
    def _make_pair(ex_id: str, has_err_a: bool, has_err_b: bool, ann_b: str = "ann_2"):
        err_a = [GoldGrammarError("go", "went", "VERB_TENSE_FORM")] if has_err_a else []
        err_b = [GoldGrammarError("go", "went", "VERB_TENSE_FORM")] if has_err_b else []
        ex_a = SpokenBenchmarkExample(
            example_id=ex_id,
            split="test",
            data_origin="GENUINE_SPOKEN_LEARNER",
            human_verified=True,
            speaker_id=f"spk_{ex_id}",
            topic_id=f"top_{ex_id}",
            data_source="UNIT_TEST_FIXTURE",
            license_info="Test only",
            raw_transcript=f"Utterance {ex_id} text.",
            reference_corrected_text=f"Utterance {ex_id} corrected.",
            contains_grammar_error=has_err_a,
            gold_errors=err_a,
            annotator_id="ann_1",
        )
        ex_b = SpokenBenchmarkExample(
            example_id=ex_id,
            split="test",
            data_origin="GENUINE_SPOKEN_LEARNER",
            human_verified=True,
            speaker_id=f"spk_{ex_id}",
            topic_id=f"top_{ex_id}",
            data_source="UNIT_TEST_FIXTURE",
            license_info="Test only",
            raw_transcript=f"Utterance {ex_id} text.",
            reference_corrected_text=f"Utterance {ex_id} corrected.",
            contains_grammar_error=has_err_b,
            gold_errors=err_b,
            annotator_id=ann_b,
        )
        return ex_a, ex_b

    p1 = _make_pair("e1", True, True)
    p2 = _make_pair("e2", False, False)
    p3 = _make_pair("e3", True, False)
    p4 = _make_pair("e4", False, False)

    report = compute_inter_annotator_agreement(
        [p1[0], p2[0], p3[0], p4[0]],
        [p1[1], p2[1], p3[1], p4[1]],
    )
    assert report.paired_examples == 4
    assert report.exact_agreement_count == 3
    assert report.disagreement_example_ids == ["e3"]
    assert report.binary_error_cohens_kappa == 0.5
    assert report.span_level_f1 == round(2 / 3, 4)

    # Identical annotator_id on both sides must be rejected
    bad_a, bad_b = _make_pair("e5", True, True, ann_b="ann_1")
    with pytest.raises(ValueError, match="independent double annotation"):
        compute_inter_annotator_agreement([bad_a], [bad_b])


def test_annotation_completeness_validator_enforces_60_15_25_controls_categories_and_double_annotation() -> None:
    # Build a clean 20-example fixture: 12 train (60%), 3 val (15%), 5 test (25%)
    # 7 error-free controls (35%), 13 error-bearing covering all 9 categories, 4 double-annotated (20%)
    categories = sorted(ALLOWED_GRAMMAR_CATEGORIES)
    splits = ["train"] * 12 + ["validation"] * 3 + ["test"] * 5

    valid_examples: list[SpokenBenchmarkExample] = []
    for idx, split in enumerate(splits):
        is_error_free = idx < 7
        is_double = idx in (0, 6, 12, 15)
        cat = categories[(idx - 7) % len(categories)] if not is_error_free else None
        valid_examples.append(
            SpokenBenchmarkExample(
                example_id=f"ex_{idx:03d}",
                split=split,  # type: ignore[arg-type]
                data_origin="GENUINE_SPOKEN_LEARNER",
                human_verified=True,
                speaker_id=f"spk_{split}_{idx}",
                topic_id=f"topic_{split}_{idx}",
                data_source="UNIT_TEST_FIXTURE",
                license_info="Test only",
                raw_transcript=f"Unique spoken utterance number {idx}.",
                reference_corrected_text=f"Unique spoken utterance number {idx}.",
                contains_grammar_error=not is_error_free,
                gold_errors=(
                    []
                    if is_error_free
                    else [GoldGrammarError("a", "b", cat)]  # type: ignore[arg-type]
                ),
                annotator_id="ann_1",
                secondary_annotator_id="ann_2" if is_double else None,
                adjudication_status="DOUBLE_AGREED" if is_double else "SINGLE_ANNOTATED",
            )
        )

    ok_report = validate_annotation_completeness(valid_examples, min_examples=20, max_examples=300)
    assert ok_report.is_ready is True
    assert ok_report.issues == []
    assert ok_report.split_counts == {"train": 12, "validation": 3, "test": 5}
    assert ok_report.error_free_control_ratio == 0.35
    assert ok_report.double_annotated_ratio == 0.2
    assert ok_report.missing_categories == []

    # Default min_examples=150 flags undersized dataset honestly
    undersized = validate_annotation_completeness(valid_examples)
    assert undersized.is_ready is False
    assert any("minimum target is 150" in issue for issue in undersized.issues)


def test_frozen_test_manifest_detects_tampering_and_split_reuse(tmp_path: Path) -> None:
    train_ex = SpokenBenchmarkExample(
        example_id="tr_001",
        split="train",
        data_origin="GENUINE_SPOKEN_LEARNER",
        human_verified=True,
        speaker_id="spk_tr_1",
        topic_id="topic_tr_1",
        data_source="UNIT_TEST_FIXTURE",
        license_info="Test only",
        raw_transcript="I usually study in the evening.",
        reference_corrected_text="I usually study in the evening.",
        contains_grammar_error=False,
        annotator_id="ann_1",
    )
    test_ex = SpokenBenchmarkExample(
        example_id="te_001",
        split="test",
        data_origin="GENUINE_SPOKEN_LEARNER",
        human_verified=True,
        speaker_id="spk_te_1",
        topic_id="topic_te_1",
        data_source="UNIT_TEST_FIXTURE",
        license_info="Test only",
        raw_transcript="Yesterday she go to the market.",
        reference_corrected_text="Yesterday she went to the market.",
        contains_grammar_error=True,
        gold_errors=[GoldGrammarError("go", "went", "VERB_TENSE_FORM")],
        annotator_id="ann_1",
        secondary_annotator_id="ann_2",
        adjudication_status="DOUBLE_AGREED",
    )

    manifest = build_frozen_test_manifest([train_ex, test_ex])
    manifest_path = tmp_path / "frozen_test_manifest.json"
    save_frozen_test_manifest(manifest, manifest_path)
    reloaded = load_frozen_test_manifest(manifest_path)

    # Intact dataset passes verification
    verify_frozen_test_manifest([train_ex, test_ex], reloaded)

    # Silent modification to test example fails verification
    tampered_test = SpokenBenchmarkExample(
        example_id="te_001",
        split="test",
        data_origin="GENUINE_SPOKEN_LEARNER",
        human_verified=True,
        speaker_id="spk_te_1",
        topic_id="topic_te_1",
        data_source="UNIT_TEST_FIXTURE",
        license_info="Test only",
        raw_transcript="Yesterday she go to the market.",
        reference_corrected_text="Yesterday she goes to the market.",
        contains_grammar_error=True,
        gold_errors=[GoldGrammarError("go", "goes", "VERB_TENSE_FORM")],
        annotator_id="ann_1",
        secondary_annotator_id="ann_2",
        adjudication_status="DOUBLE_AGREED",
    )
    with pytest.raises(ValueError, match="modified example_ids"):
        verify_frozen_test_manifest([train_ex, tampered_test], reloaded)

    # Reusing a frozen test transcript in validation fails verification
    leaked_val = SpokenBenchmarkExample(
        example_id="val_999",
        split="validation",
        data_origin="GENUINE_SPOKEN_LEARNER",
        human_verified=True,
        speaker_id="spk_val_9",
        topic_id="topic_val_9",
        data_source="UNIT_TEST_FIXTURE",
        license_info="Test only",
        raw_transcript="  yesterday SHE go to the market.  ",
        reference_corrected_text="Yesterday she went to the market.",
        contains_grammar_error=True,
        gold_errors=[GoldGrammarError("go", "went", "VERB_TENSE_FORM")],
        annotator_id="ann_1",
    )
    with pytest.raises(ValueError, match="Frozen test transcript leaked"):
        verify_frozen_test_manifest([train_ex, leaked_val, test_ex], reloaded)


def test_multilabel_per_category_agreement_prevalence_warning_and_ambiguous_exclusion() -> None:
    def _ex(
        ex_id: str,
        ann: str,
        errors: list[GoldGrammarError],
        ambiguous: bool = False,
    ) -> SpokenBenchmarkExample:
        return SpokenBenchmarkExample(
            example_id=ex_id,
            split="test",
            data_origin="GENUINE_SPOKEN_LEARNER",
            human_verified=True,
            speaker_id=f"spk_{ex_id}",
            topic_id=f"top_{ex_id}",
            data_source="UNIT_TEST_FIXTURE",
            license_info="Test only",
            raw_transcript=f"Sample spoken turn {ex_id}.",
            reference_corrected_text=f"Sample spoken turn {ex_id}.",
            contains_grammar_error=bool(errors),
            ambiguous=ambiguous,
            adjudication_status="FLAGGED_AMBIGUOUS" if ambiguous else "SINGLE_ANNOTATED",
            gold_errors=errors,
            annotator_id=ann,
        )

    e_tense = GoldGrammarError("go", "went", "VERB_TENSE_FORM")
    e_num = GoldGrammarError("book", "books", "NOUN_NUMBER")

    # 5 non-ambiguous pairs + 1 ambiguous pair (excluded from primary agreement)
    primary = [
        _ex("m1", "ann_1", [e_tense, e_num]),  # multi-label utterance
        _ex("m2", "ann_1", [e_tense]),
        _ex("m3", "ann_1", []),
        _ex("m4", "ann_1", []),
        _ex("m5", "ann_1", []),
        _ex("m6_ambig", "ann_1", [], ambiguous=True),
    ]
    secondary = [
        _ex("m1", "ann_2", [e_tense, e_num]),
        _ex("m2", "ann_2", [e_tense]),
        _ex("m3", "ann_2", []),
        _ex("m4", "ann_2", []),
        _ex("m5", "ann_2", []),
        _ex("m6_ambig", "ann_2", [], ambiguous=True),
    ]

    report = compute_inter_annotator_agreement(primary, secondary)
    assert report.paired_examples == 6
    assert report.non_ambiguous_paired_examples == 5
    assert report.ambiguous_examples_excluded == 1
    assert report.ambiguity_flag_agreement_count == 1
    assert report.category_kappa_method == "MULTI_LABEL_UTTERANCE_SIGNATURE"
    assert report.binary_error_cohens_kappa == 1.0
    assert report.binary_prevalence_primary == 0.4
    assert report.binary_prevalence_imbalance_warning is False
    assert "VERB_TENSE_FORM" in report.per_category_agreement
    assert "NOUN_NUMBER" in report.per_category_agreement
    assert report.per_category_agreement["VERB_TENSE_FORM"].utterance_cohens_kappa == 1.0
    assert report.per_category_agreement["NOUN_NUMBER"].span_f1 == 1.0


def test_source_manifest_template_and_pii_eligibility_guards() -> None:
    template_path = (
        Path(__file__).resolve().parents[1] / "manifests" / "source_manifest.template.json"
    )
    template_data = json.loads(template_path.read_text(encoding="utf-8"))
    # Unedited template must fail validation because of <PLACEHOLDER> values
    template_issues = validate_source_manifest(template_data)
    assert any("placeholder" in issue.lower() for issue in template_issues)

    # Clean populated manifest passes
    clean_manifest = {
        "sources": [
            {
                "source_type": "PUBLIC_LICENSED_LEARNER",
                "corpus_or_pilot_name": "TEST_CORPUS",
                "source_version": "v1.0",
                "access_approval_reference": "TEST-REF-001",
                "licence_or_consent_basis": "Academic research only",
                "acquisition_date_utc": "2026-12-09",
            }
        ],
        "utterance_provenance_records": [
            {
                "example_id": "ex_001",
                "source_type": "PUBLIC_LICENSED_LEARNER",
                "speaker_id": "spk_001",
                "topic_id": "topic_001",
                "task_id": "task_001",
                "eligibility_review_status": "APPROVED_LEARNER_L2",
                "eligible_for_english_grammar_benchmark": True,
            }
        ],
    }
    assert validate_source_manifest(clean_manifest) == []

    # Prohibited PII key + interviewer marked eligible must both be rejected
    bad_manifest = {
        "sources": clean_manifest["sources"],
        "utterance_provenance_records": [
            {
                "example_id": "ex_002",
                "source_type": "PUBLIC_LICENSED_LEARNER",
                "speaker_id": "spk_002",
                "topic_id": "topic_002",
                "task_id": "task_002",
                "email": "leak@example.com",
                "eligibility_review_status": "EXCLUDED_INTERVIEWER_OR_EXAMINER",
                "eligible_for_english_grammar_benchmark": True,
            }
        ],
    }
    bad_issues = validate_source_manifest(bad_manifest)
    assert any("Prohibited PII" in issue for issue in bad_issues)
    assert any("APPROVED_LEARNER_L2" in issue for issue in bad_issues)


# ---------------------------------------------------------------------------
# 5. Mission 3.4.6F Authorized Local Ingestion & Gated Freeze Tests
#    (Strictly synthetic unit-test fixtures; never real learner data)
# ---------------------------------------------------------------------------


def _write_synthetic_manifest_and_jsonl(
    tmp_path: Path,
    rows: list[dict],
    provenance_records: list[dict],
) -> tuple[Path, Path]:
    manifest = {
        "manifest_schema_version": "3.4.6E-v1",
        "sources": [
            {
                "source_type": "PUBLIC_LICENSED_LEARNER",
                "corpus_or_pilot_name": "SYNTHETIC_UNIT_TEST_SOURCE",
                "source_version": "unit-test-1.0",
                "access_approval_reference": "UNIT-TEST-ONLY",
                "licence_or_consent_basis": "Synthetic unit test fixture only",
                "redistribution_permitted": False,
                "acquisition_date_utc": "2026-12-09",
            }
        ],
        "utterance_provenance_records": provenance_records,
    }
    manifest_path = tmp_path / "source_manifest.json"
    jsonl_path = tmp_path / "dataset.jsonl"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return jsonl_path, manifest_path


def test_ingestion_rejects_interviewer_l1_pii_synthetic_unverified_meaning_change_and_misaligned(
    tmp_path: Path,
) -> None:
    secret_transcript = "SECRET_UNIQUE_TRANSCRIPT_SHOULD_NOT_APPEAR_IN_LOGS"
    secret_uid = "SECRET_FIREBASE_UID_999"

    def _base_row(ex_id: str, **overrides) -> dict:
        row = {
            "example_id": ex_id,
            "split": "train",
            "data_origin": "PUBLIC_LICENSED_LEARNER",
            "human_verified": True,
            "speaker_id": f"spk_{ex_id}",
            "topic_id": f"top_{ex_id}",
            "data_source": "SYNTHETIC_UNIT_TEST_SOURCE",
            "license_info": "Synthetic unit test fixture only",
            "raw_transcript": f"{secret_transcript} {ex_id}",
            "reference_corrected_text": f"{secret_transcript} {ex_id}",
            "contains_grammar_error": False,
            "meaning_change_acceptable": False,
            "gold_errors": [],
            "annotator_id": "ann_1",
        }
        row.update(overrides)
        return row

    def _prov(ex_id: str, status: str = "APPROVED_LEARNER_L2", eligible: bool = True) -> dict:
        return {
            "example_id": ex_id,
            "source_type": "PUBLIC_LICENSED_LEARNER",
            "corpus_or_pilot_name": "SYNTHETIC_UNIT_TEST_SOURCE",
            "speaker_id": f"spk_{ex_id}",
            "topic_id": f"top_{ex_id}",
            "task_id": "task_1",
            "eligibility_review_status": status,
            "eligible_for_english_grammar_benchmark": eligible,
        }

    rows = [
        _base_row("ok_1", raw_transcript="I enjoy walking in the morning.", reference_corrected_text="I enjoy walking in the morning."),
        _base_row("rej_interviewer"),
        _base_row("rej_l1"),
        _base_row("rej_pii", firebase_uid=secret_uid),
        _base_row("rej_synth", data_origin="SYNTHETIC_FORMAT_EXAMPLE"),
        _base_row("rej_unverified", human_verified=False),
        _base_row("rej_meaning", meaning_change_acceptable=True),
        _base_row(
            "rej_misaligned",
            raw_transcript="Yesterday I went home.",
            reference_corrected_text="Yesterday I went home.",
            contains_grammar_error=True,
            gold_errors=[{"original_span": "nonexistent_word", "corrected_span": "went", "category": "VERB_TENSE_FORM"}],
        ),
        _base_row("rej_dup_text", raw_transcript="  i enjoy walking in the morning. ", reference_corrected_text="I enjoy walking in the morning."),
    ]
    provenance = [
        _prov("ok_1"),
        _prov("rej_interviewer", status="EXCLUDED_INTERVIEWER_OR_EXAMINER", eligible=False),
        _prov("rej_l1", status="EXCLUDED_L1_NON_ENGLISH", eligible=False),
        _prov("rej_pii"),
        _prov("rej_synth"),
        _prov("rej_unverified"),
        _prov("rej_meaning"),
        _prov("rej_misaligned"),
        _prov("rej_dup_text"),
    ]

    jsonl_path, manifest_path = _write_synthetic_manifest_and_jsonl(tmp_path, rows, provenance)
    report = ingest_authorized_jsonl(jsonl_path=jsonl_path, manifest_path=manifest_path)

    assert [ex.example_id for ex in report.accepted_examples] == ["ok_1"]
    assert set(report.rejected_example_ids) == {
        "rej_interviewer",
        "rej_l1",
        "rej_pii",
        "rej_synth",
        "rej_unverified",
        "rej_meaning",
        "rej_misaligned",
        "rej_dup_text",
    }
    assert report.is_ready_for_freeze is False

    # Privacy guarantee: neither raw transcript text nor PII values appear in errors
    joined_errors = "\n".join(report.errors)
    assert secret_transcript not in joined_errors
    assert secret_uid not in joined_errors

    # Gated frozen-test helper refuses to generate a fake manifest
    with pytest.raises(ValueError, match="prerequisites are not satisfied"):
        prepare_and_verify_frozen_test(report, tmp_path / "frozen_manifest.json")


def test_ingestion_flags_near_duplicates_and_reports_shortfalls_without_auto_moving(
    tmp_path: Path,
) -> None:
    rows = [
        {
            "example_id": "tr_1",
            "split": "train",
            "data_origin": "PUBLIC_LICENSED_LEARNER",
            "human_verified": True,
            "speaker_id": "spk_1",
            "topic_id": "top_1",
            "data_source": "SYNTHETIC_UNIT_TEST_SOURCE",
            "license_info": "Synthetic unit test fixture only",
            "raw_transcript": "I usually drink warm coffee every single morning before work",
            "reference_corrected_text": "I usually drink warm coffee every single morning before work",
            "contains_grammar_error": False,
            "gold_errors": [],
            "annotator_id": "ann_1",
        },
        {
            "example_id": "tr_2",
            "split": "train",
            "data_origin": "PUBLIC_LICENSED_LEARNER",
            "human_verified": True,
            "speaker_id": "spk_2",
            "topic_id": "top_2",
            "data_source": "SYNTHETIC_UNIT_TEST_SOURCE",
            "license_info": "Synthetic unit test fixture only",
            "raw_transcript": "I usually drink warm coffee every single morning before work today",
            "reference_corrected_text": "I usually drink warm coffee every single morning before work today",
            "contains_grammar_error": False,
            "gold_errors": [],
            "annotator_id": "ann_1",
        },
    ]
    provenance = [
        {
            "example_id": r["example_id"],
            "source_type": "PUBLIC_LICENSED_LEARNER",
            "corpus_or_pilot_name": "SYNTHETIC_UNIT_TEST_SOURCE",
            "speaker_id": r["speaker_id"],
            "topic_id": r["topic_id"],
            "task_id": "task_1",
            "eligibility_review_status": "APPROVED_LEARNER_L2",
            "eligible_for_english_grammar_benchmark": True,
        }
        for r in rows
    ]
    jsonl_path, manifest_path = _write_synthetic_manifest_and_jsonl(tmp_path, rows, provenance)
    report = ingest_authorized_jsonl(jsonl_path=jsonl_path, manifest_path=manifest_path)

    assert report.split_counts == {"train": 2, "validation": 0, "test": 0}
    assert report.shortfalls["split_train_total_shortfall"] == 118
    assert report.shortfalls["split_validation_total_shortfall"] == 30
    assert report.shortfalls["split_test_total_shortfall"] == 50
    assert report.shortfalls["double_annotated_shortfall"] == 40
    assert len(report.near_duplicate_pairs) == 1
    assert report.near_duplicate_pairs[0][0] == "tr_1"
    assert report.near_duplicate_pairs[0][1] == "tr_2"


def test_ingestion_and_gated_frozen_test_succeed_on_complete_200_item_synthetic_fixture(
    tmp_path: Path,
) -> None:
    categories = sorted(ALLOWED_GRAMMAR_CATEGORIES)
    plan = [
        ("train", 42, 78),
        ("validation", 11, 19),
        ("test", 17, 33),
    ]
    rows: list[dict] = []
    provenance: list[dict] = []
    counter = 0
    err_idx = 0

    for split_name, n_ctrl, n_err in plan:
        for i in range(n_ctrl + n_err):
            ex_id = f"{split_name}_{counter:03d}"
            is_err = i >= n_ctrl
            is_double = counter < 40  # exactly 40 independently double-annotated
            raw_text = (
                f"Yesterday speaker {counter} go to building number {counter} quickly."
                if is_err
                else f"Today speaker {counter} enjoys reading chapter number {counter} calmly."
            )
            ref_text = (
                f"Yesterday speaker {counter} went to building number {counter} quickly."
                if is_err
                else raw_text
            )
            gold_errors = (
                [
                    {
                        "original_span": "go",
                        "corrected_span": "went",
                        "category": categories[err_idx % len(categories)],
                    }
                ]
                if is_err
                else []
            )
            if is_err:
                err_idx += 1

            rows.append(
                {
                    "example_id": ex_id,
                    "split": split_name,
                    "data_origin": "PUBLIC_LICENSED_LEARNER",
                    "human_verified": True,
                    "speaker_id": f"spk_{split_name}_{counter}",
                    "topic_id": f"top_{split_name}_{counter}",
                    "data_source": "SYNTHETIC_UNIT_TEST_SOURCE",
                    "license_info": "Synthetic unit test fixture only",
                    "raw_transcript": raw_text,
                    "reference_corrected_text": ref_text,
                    "contains_grammar_error": is_err,
                    "gold_errors": gold_errors,
                    "annotator_id": "ann_1",
                    "secondary_annotator_id": "ann_2" if is_double else None,
                    "adjudication_status": "DOUBLE_AGREED" if is_double else "SINGLE_ANNOTATED",
                }
            )
            provenance.append(
                {
                    "example_id": ex_id,
                    "source_type": "PUBLIC_LICENSED_LEARNER",
                    "corpus_or_pilot_name": "SYNTHETIC_UNIT_TEST_SOURCE",
                    "speaker_id": f"spk_{split_name}_{counter}",
                    "topic_id": f"top_{split_name}_{counter}",
                    "task_id": f"task_{counter}",
                    "eligibility_review_status": "APPROVED_LEARNER_L2",
                    "eligible_for_english_grammar_benchmark": True,
                }
            )
            counter += 1

    jsonl_path, manifest_path = _write_synthetic_manifest_and_jsonl(tmp_path, rows, provenance)
    report = ingest_authorized_jsonl(jsonl_path=jsonl_path, manifest_path=manifest_path)

    assert report.errors == []
    assert report.shortfalls == {}
    assert report.split_counts == {"train": 120, "validation": 30, "test": 50}
    assert report.control_counts_by_split == {"train": 42, "validation": 11, "test": 17}
    assert report.error_bearing_counts_by_split == {"train": 78, "validation": 19, "test": 33}
    assert report.double_annotated_count == 40
    assert report.is_ready_for_freeze is True

    frozen_path = tmp_path / "frozen_test_manifest.json"
    frozen = prepare_and_verify_frozen_test(report, frozen_path)
    assert frozen.test_example_count == 50

    # Frozen manifest must contain hashes only, never raw transcript text
    manifest_raw = frozen_path.read_text(encoding="utf-8")
    assert "Yesterday speaker" not in manifest_raw
    assert "Today speaker" not in manifest_raw
