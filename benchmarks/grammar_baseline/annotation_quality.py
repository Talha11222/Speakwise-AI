"""
Annotation completeness, inter-annotator agreement, adjudication tracking, and
frozen test-set protection for the Spoken-English Grammar Benchmark (Mission 3.4.6D).

Strictly standard-library Python. Does not claim real inter-annotator agreement
until actual independent human annotations are supplied.
"""

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Optional, Sequence

from benchmarks.grammar_baseline.dataset_schema import (
    ALLOWED_GRAMMAR_CATEGORIES,
    GoldGrammarError,
    SpokenBenchmarkExample,
    validate_no_split_leakage,
)

TARGET_SPLIT_RATIOS: dict[str, float] = {
    "train": 0.60,
    "validation": 0.15,
    "test": 0.25,
}


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _canonical_error_tuple(err: GoldGrammarError) -> tuple[str, str, str]:
    return (
        _normalize_text(err.original_span),
        _normalize_text(err.corrected_span),
        err.category,
    )


def _hash_sha256(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical_example_hash(ex: SpokenBenchmarkExample) -> str:
    canonical_payload = {
        "example_id": ex.example_id,
        "split": ex.split,
        "data_origin": ex.data_origin,
        "human_verified": ex.human_verified,
        "speaker_id": ex.speaker_id,
        "topic_id": ex.topic_id,
        "data_source": ex.data_source,
        "license_info": ex.license_info,
        "raw_transcript": ex.raw_transcript,
        "reference_corrected_text": ex.reference_corrected_text,
        "contains_grammar_error": ex.contains_grammar_error,
        "conversationally_acceptable": ex.conversationally_acceptable,
        "meaning_change_acceptable": ex.meaning_change_acceptable,
        "annotation_confidence": ex.annotation_confidence,
        "ambiguous": ex.ambiguous,
        "gold_errors": [
            {
                "original_span": e.original_span,
                "corrected_span": e.corrected_span,
                "category": e.category,
            }
            for e in ex.gold_errors
        ],
        "adjudication_status": ex.adjudication_status,
    }
    encoded = json.dumps(canonical_payload, sort_keys=True, ensure_ascii=False)
    return _hash_sha256(encoded)


# ---------------------------------------------------------------------------
# 1. Inter-Annotator Agreement (Cohen's Kappa & Span-Level F1)
# ---------------------------------------------------------------------------


def compute_cohens_kappa(labels_a: Sequence[Any], labels_b: Sequence[Any]) -> float:
    """
    Computes unweighted Cohen's kappa: kappa = (p_o - p_e) / (1 - p_e).

    Raises ValueError if sequences are empty or have unequal lengths.
    When chance agreement p_e == 1.0, returns 1.0 if p_o == 1.0 else 0.0.
    """
    if not labels_a or len(labels_a) != len(labels_b):
        raise ValueError("labels_a and labels_b must be non-empty and of equal length.")

    n = len(labels_a)
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n

    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    all_labels = set(counts_a.keys()) | set(counts_b.keys())
    expected = sum((counts_a[lbl] / n) * (counts_b[lbl] / n) for lbl in all_labels)

    if abs(1.0 - expected) < 1e-12:
        return 1.0 if abs(1.0 - observed) < 1e-12 else 0.0

    return round((observed - expected) / (1.0 - expected), 4)


@dataclass(frozen=True)
class SpanAgreementMetrics:
    matched_spans: int
    annotator_a_spans: int
    annotator_b_spans: int
    precision: float
    recall: float
    f1: float


def compute_span_level_f1(
    errors_a: Sequence[GoldGrammarError],
    errors_b: Sequence[GoldGrammarError],
) -> SpanAgreementMetrics:
    """
    Computes exact multiset span-level precision, recall, and F1 on normalized
    (original_span, corrected_span, category) tuples.
    """
    counter_a = Counter(_canonical_error_tuple(e) for e in errors_a)
    counter_b = Counter(_canonical_error_tuple(e) for e in errors_b)

    total_a = sum(counter_a.values())
    total_b = sum(counter_b.values())
    matched = sum((counter_a & counter_b).values())

    if total_a == 0 and total_b == 0:
        return SpanAgreementMetrics(
            matched_spans=0,
            annotator_a_spans=0,
            annotator_b_spans=0,
            precision=1.0,
            recall=1.0,
            f1=1.0,
        )

    precision = matched / total_b if total_b > 0 else 0.0
    recall = matched / total_a if total_a > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return SpanAgreementMetrics(
        matched_spans=matched,
        annotator_a_spans=total_a,
        annotator_b_spans=total_b,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
    )


def _utterance_category_signature(ex: SpokenBenchmarkExample) -> str:
    if ex.ambiguous:
        return "AMBIGUOUS"
    if not ex.contains_grammar_error or not ex.gold_errors:
        return "NO_ERROR"
    categories = sorted({e.category for e in ex.gold_errors})
    return "+".join(categories)


@dataclass(frozen=True)
class PerCategoryAgreement:
    """Per-category agreement over non-ambiguous paired utterances."""

    category: str
    paired_utterances: int
    positive_primary: int
    positive_secondary: int
    both_positive: int
    utterance_cohens_kappa: Optional[float]
    span_f1: float
    prevalence_imbalance_warning: bool


@dataclass(frozen=True)
class InterAnnotatorAgreementReport:
    """
    Inter-annotator agreement summary.

    Notes:
    - `category_cohens_kappa` measures multi-label utterance category-signature
      agreement (`category_kappa_method == "MULTI_LABEL_UTTERANCE_SIGNATURE"`),
      not single-label classification agreement.
    - Examples flagged `ambiguous=True` by either annotator are excluded from
      primary binary/category/span agreement and tracked separately.
    - Always interpret Cohen's kappa alongside `binary_prevalence_primary`,
      `binary_prevalence_secondary`, and `binary_prevalence_imbalance_warning`.
    """

    paired_examples: int
    non_ambiguous_paired_examples: int
    ambiguous_examples_excluded: int
    ambiguity_flag_agreement_count: int
    binary_error_cohens_kappa: Optional[float]
    binary_prevalence_primary: float
    binary_prevalence_secondary: float
    binary_prevalence_imbalance_warning: bool
    category_cohens_kappa: Optional[float]
    category_kappa_method: str
    per_category_agreement: dict[str, PerCategoryAgreement]
    span_level_precision: float
    span_level_recall: float
    span_level_f1: float
    exact_agreement_count: int
    disagreement_example_ids: list[str]


def _has_prevalence_imbalance(rate_a: float, rate_b: float) -> bool:
    return min(rate_a, rate_b) < 0.15 or max(rate_a, rate_b) > 0.85


def compute_inter_annotator_agreement(
    primary_examples: Sequence[SpokenBenchmarkExample],
    secondary_examples: Sequence[SpokenBenchmarkExample],
    *,
    min_samples_for_category_kappa: int = 5,
) -> InterAnnotatorAgreementReport:
    """
    Computes binary Cohen's kappa, multi-label utterance category-signature
    Cohen's kappa, per-category agreement, and micro-averaged span-level F1
    across independently annotated pairs matched by `example_id`.

    Ambiguous examples (where either annotator set `ambiguous=True`) are
    excluded from primary binary/category/span agreement so they are never
    silently counted as correct or incorrect.
    """
    primary_by_id = {ex.example_id: ex for ex in primary_examples}
    secondary_by_id = {ex.example_id: ex for ex in secondary_examples}

    shared_ids = sorted(set(primary_by_id.keys()) & set(secondary_by_id.keys()))
    if not shared_ids:
        raise ValueError("No overlapping example_id values between primary and secondary annotations.")

    binary_a: list[bool] = []
    binary_b: list[bool] = []
    cat_a: list[str] = []
    cat_b: list[str] = []
    non_ambig_pairs: list[tuple[SpokenBenchmarkExample, SpokenBenchmarkExample]] = []

    all_errors_a: list[GoldGrammarError] = []
    all_errors_b: list[GoldGrammarError] = []
    exact_agree = 0
    ambiguous_excluded = 0
    ambiguity_flag_agree = 0
    disagreements: list[str] = []

    for ex_id in shared_ids:
        ex_a = primary_by_id[ex_id]
        ex_b = secondary_by_id[ex_id]

        if ex_a.annotator_id and ex_b.annotator_id and ex_a.annotator_id == ex_b.annotator_id:
            raise ValueError(
                f"Example '{ex_id}' has identical primary and secondary annotator_id "
                f"('{ex_a.annotator_id}'); independent double annotation is required."
            )

        if ex_a.ambiguous or ex_b.ambiguous:
            ambiguous_excluded += 1
            if ex_a.ambiguous and ex_b.ambiguous:
                ambiguity_flag_agree += 1
                exact_agree += 1
            else:
                disagreements.append(ex_id)
            continue

        non_ambig_pairs.append((ex_a, ex_b))
        binary_a.append(ex_a.contains_grammar_error)
        binary_b.append(ex_b.contains_grammar_error)
        cat_a.append(_utterance_category_signature(ex_a))
        cat_b.append(_utterance_category_signature(ex_b))

        all_errors_a.extend(ex_a.gold_errors)
        all_errors_b.extend(ex_b.gold_errors)

        spans_a = Counter(_canonical_error_tuple(e) for e in ex_a.gold_errors)
        spans_b = Counter(_canonical_error_tuple(e) for e in ex_b.gold_errors)
        if ex_a.contains_grammar_error == ex_b.contains_grammar_error and spans_a == spans_b:
            exact_agree += 1
        else:
            disagreements.append(ex_id)

    n_non_ambig = len(non_ambig_pairs)
    if n_non_ambig == 0:
        return InterAnnotatorAgreementReport(
            paired_examples=len(shared_ids),
            non_ambiguous_paired_examples=0,
            ambiguous_examples_excluded=ambiguous_excluded,
            ambiguity_flag_agreement_count=ambiguity_flag_agree,
            binary_error_cohens_kappa=None,
            binary_prevalence_primary=0.0,
            binary_prevalence_secondary=0.0,
            binary_prevalence_imbalance_warning=True,
            category_cohens_kappa=None,
            category_kappa_method="MULTI_LABEL_UTTERANCE_SIGNATURE",
            per_category_agreement={},
            span_level_precision=0.0,
            span_level_recall=0.0,
            span_level_f1=0.0,
            exact_agreement_count=exact_agree,
            disagreement_example_ids=disagreements,
        )

    prev_a = round(sum(1 for v in binary_a if v) / n_non_ambig, 4)
    prev_b = round(sum(1 for v in binary_b if v) / n_non_ambig, 4)
    span_metrics = compute_span_level_f1(all_errors_a, all_errors_b)

    # Per-category breakdown across categories observed in either annotator's labels
    observed_categories = sorted(
        {e.category for e in all_errors_a} | {e.category for e in all_errors_b}
    )
    per_category: dict[str, PerCategoryAgreement] = {}
    for cat in observed_categories:
        cat_bin_a = [any(e.category == cat for e in ex_a.gold_errors) for ex_a, _ in non_ambig_pairs]
        cat_bin_b = [any(e.category == cat for e in ex_b.gold_errors) for _, ex_b in non_ambig_pairs]
        pos_a = sum(1 for v in cat_bin_a if v)
        pos_b = sum(1 for v in cat_bin_b if v)
        both_pos = sum(1 for a, b in zip(cat_bin_a, cat_bin_b) if a and b)
        cat_prev_a = pos_a / n_non_ambig
        cat_prev_b = pos_b / n_non_ambig
        cat_kappa = (
            compute_cohens_kappa(cat_bin_a, cat_bin_b)
            if n_non_ambig >= min_samples_for_category_kappa
            else None
        )
        cat_spans_a = [e for e in all_errors_a if e.category == cat]
        cat_spans_b = [e for e in all_errors_b if e.category == cat]
        cat_span_f1 = compute_span_level_f1(cat_spans_a, cat_spans_b).f1
        per_category[cat] = PerCategoryAgreement(
            category=cat,
            paired_utterances=n_non_ambig,
            positive_primary=pos_a,
            positive_secondary=pos_b,
            both_positive=both_pos,
            utterance_cohens_kappa=cat_kappa,
            span_f1=cat_span_f1,
            prevalence_imbalance_warning=_has_prevalence_imbalance(cat_prev_a, cat_prev_b),
        )

    return InterAnnotatorAgreementReport(
        paired_examples=len(shared_ids),
        non_ambiguous_paired_examples=n_non_ambig,
        ambiguous_examples_excluded=ambiguous_excluded,
        ambiguity_flag_agreement_count=ambiguity_flag_agree,
        binary_error_cohens_kappa=compute_cohens_kappa(binary_a, binary_b),
        binary_prevalence_primary=prev_a,
        binary_prevalence_secondary=prev_b,
        binary_prevalence_imbalance_warning=_has_prevalence_imbalance(prev_a, prev_b),
        category_cohens_kappa=compute_cohens_kappa(cat_a, cat_b),
        category_kappa_method="MULTI_LABEL_UTTERANCE_SIGNATURE",
        per_category_agreement=per_category,
        span_level_precision=span_metrics.precision,
        span_level_recall=span_metrics.recall,
        span_level_f1=span_metrics.f1,
        exact_agreement_count=exact_agree,
        disagreement_example_ids=disagreements,
    )


# ---------------------------------------------------------------------------
# 2. Completeness, Allocation & Adjudication Validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetQualityReport:
    total_examples: int
    split_counts: dict[str, int]
    split_ratios: dict[str, float]
    unique_speakers: int
    unique_topics: int
    error_free_control_count: int
    error_free_control_ratio: float
    double_annotated_count: int
    double_annotated_ratio: float
    category_counts: dict[str, int]
    missing_categories: list[str]
    adjudication_counts: dict[str, int]
    issues: list[str]
    is_ready: bool


def validate_annotation_completeness(
    examples: Sequence[SpokenBenchmarkExample],
    *,
    min_examples: int = 150,
    max_examples: int = 300,
    min_error_free_ratio: float = 0.35,
    min_double_annotated_ratio: float = 0.20,
    split_ratio_tolerance: float = 0.05,
) -> DatasetQualityReport:
    """
    Validates dataset readiness against Mission 3.4.6D criteria:
    - Speaker, topic, and normalized-text non-overlap across splits.
    - Target dataset size (150-300) and 60% / 15% / 25% split allocation.
    - At least 35% error-free conversational controls.
    - At least 20% independent double annotation.
    - Coverage across all 9 SpeakWise grammar categories.
    - Metadata integrity for annotator_id, secondary_annotator_id, and adjudication_status.
    """
    issues: list[str] = []
    total = len(examples)

    if total == 0:
        return DatasetQualityReport(
            total_examples=0,
            split_counts={"train": 0, "validation": 0, "test": 0},
            split_ratios={"train": 0.0, "validation": 0.0, "test": 0.0},
            unique_speakers=0,
            unique_topics=0,
            error_free_control_count=0,
            error_free_control_ratio=0.0,
            double_annotated_count=0,
            double_annotated_ratio=0.0,
            category_counts={},
            missing_categories=sorted(ALLOWED_GRAMMAR_CATEGORIES),
            adjudication_counts={},
            issues=["Dataset is empty."],
            is_ready=False,
        )

    # 1. Split leakage check
    try:
        validate_no_split_leakage(list(examples))
    except ValueError as exc:
        issues.append(str(exc))

    # 2. Size check
    if total < min_examples:
        issues.append(f"Dataset has {total} examples; minimum target is {min_examples}.")
    if total > max_examples:
        issues.append(f"Dataset has {total} examples; maximum target is {max_examples}.")

    # 3. Split counts & ratios
    split_counts = {"train": 0, "validation": 0, "test": 0}
    speakers: set[str] = set()
    topics: set[str] = set()
    error_free_controls = 0
    double_annotated = 0
    category_counts: Counter[str] = Counter()
    adjudication_counts: Counter[str] = Counter()

    for ex in examples:
        split_counts[ex.split] += 1
        speakers.add(ex.speaker_id.strip().lower())
        topics.add(ex.topic_id.strip().lower())
        adjudication_counts[ex.adjudication_status] += 1

        if ex.data_origin == "SYNTHETIC_FORMAT_EXAMPLE":
            issues.append(f"Synthetic example '{ex.example_id}' cannot be included in real benchmark.")

        if not ex.annotator_id or not ex.annotator_id.strip():
            issues.append(f"Example '{ex.example_id}' is missing annotator_id.")

        has_secondary = bool(ex.secondary_annotator_id and ex.secondary_annotator_id.strip())
        if has_secondary:
            if ex.annotator_id and ex.secondary_annotator_id == ex.annotator_id:
                issues.append(
                    f"Example '{ex.example_id}' has identical annotator_id and secondary_annotator_id."
                )
            else:
                double_annotated += 1
        elif ex.adjudication_status in ("DOUBLE_AGREED", "ADJUDICATED"):
            issues.append(
                f"Example '{ex.example_id}' has adjudication_status='{ex.adjudication_status}' "
                "but is missing secondary_annotator_id."
            )

        if not ex.contains_grammar_error and not ex.ambiguous:
            error_free_controls += 1

        for err in ex.gold_errors:
            category_counts[err.category] += 1

    split_ratios = {k: round(v / total, 4) for k, v in split_counts.items()}
    for split_name, target_ratio in TARGET_SPLIT_RATIOS.items():
        actual_ratio = split_ratios[split_name]
        if abs(actual_ratio - target_ratio) > split_ratio_tolerance:
            issues.append(
                f"Split '{split_name}' ratio is {actual_ratio:.2%}; expected "
                f"{target_ratio:.0%} +/- {split_ratio_tolerance:.0%}."
            )

    error_free_ratio = round(error_free_controls / total, 4)
    if error_free_ratio < min_error_free_ratio:
        issues.append(
            f"Error-free conversational control ratio is {error_free_ratio:.2%}; "
            f"minimum required is {min_error_free_ratio:.0%}."
        )

    double_ratio = round(double_annotated / total, 4)
    if double_ratio < min_double_annotated_ratio:
        issues.append(
            f"Double-annotated ratio is {double_ratio:.2%}; "
            f"minimum required is {min_double_annotated_ratio:.0%}."
        )

    missing_categories = sorted(ALLOWED_GRAMMAR_CATEGORIES - set(category_counts.keys()))
    if missing_categories:
        issues.append(f"Missing required grammar categories: {missing_categories}")

    return DatasetQualityReport(
        total_examples=total,
        split_counts=split_counts,
        split_ratios=split_ratios,
        unique_speakers=len(speakers),
        unique_topics=len(topics),
        error_free_control_count=error_free_controls,
        error_free_control_ratio=error_free_ratio,
        double_annotated_count=double_annotated,
        double_annotated_ratio=double_ratio,
        category_counts=dict(sorted(category_counts.items())),
        missing_categories=missing_categories,
        adjudication_counts=dict(sorted(adjudication_counts.items())),
        issues=issues,
        is_ready=len(issues) == 0,
    )


# ---------------------------------------------------------------------------
# 3. Frozen Test-Set Protection (SHA-256 Manifest)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrozenTestManifest:
    schema_version: str
    test_example_count: int
    manifest_sha256: str
    example_hashes: dict[str, str]
    normalized_text_hashes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_frozen_test_manifest(examples: Sequence[SpokenBenchmarkExample]) -> FrozenTestManifest:
    """
    Creates a cryptographic SHA-256 manifest locking all `split == 'test'` examples.
    Raw transcript text is never stored in the manifest; only SHA-256 digests are stored.
    """
    test_examples = sorted(
        (ex for ex in examples if ex.split == "test"),
        key=lambda ex: ex.example_id,
    )
    if not test_examples:
        raise ValueError("Cannot build frozen test manifest: no examples with split='test' found.")

    example_hashes: dict[str, str] = {}
    text_hashes: set[str] = set()
    for ex in test_examples:
        example_hashes[ex.example_id] = _canonical_example_hash(ex)
        text_hashes.add(_hash_sha256(_normalize_text(ex.raw_transcript)))

    aggregate_input = json.dumps(example_hashes, sort_keys=True)
    return FrozenTestManifest(
        schema_version="3.4.6D-v1",
        test_example_count=len(test_examples),
        manifest_sha256=_hash_sha256(aggregate_input),
        example_hashes=example_hashes,
        normalized_text_hashes=sorted(text_hashes),
    )


def save_frozen_test_manifest(manifest: FrozenTestManifest, path: Path) -> None:
    path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def load_frozen_test_manifest(path: Path) -> FrozenTestManifest:
    data = json.loads(path.read_text(encoding="utf-8"))
    return FrozenTestManifest(
        schema_version=str(data["schema_version"]),
        test_example_count=int(data["test_example_count"]),
        manifest_sha256=str(data["manifest_sha256"]),
        example_hashes=dict(data["example_hashes"]),
        normalized_text_hashes=list(data["normalized_text_hashes"]),
    )


def verify_frozen_test_manifest(
    examples: Sequence[SpokenBenchmarkExample],
    manifest: FrozenTestManifest,
) -> None:
    """
    Verifies that:
    1. The `test` split matches the frozen SHA-256 manifest exactly (no edits, additions, or deletions).
    2. No frozen test `example_id` has been reused in `train` or `validation`.
    3. No frozen test normalized transcript appears in `train` or `validation`.
    """
    frozen_ids = set(manifest.example_hashes.keys())
    frozen_text_hashes = set(manifest.normalized_text_hashes)

    current_test_hashes: dict[str, str] = {}
    for ex in examples:
        if ex.split == "test":
            current_test_hashes[ex.example_id] = _canonical_example_hash(ex)
        else:
            if ex.example_id in frozen_ids:
                raise ValueError(
                    f"Frozen test example_id '{ex.example_id}' was reused in split '{ex.split}'."
                )
            norm_hash = _hash_sha256(_normalize_text(ex.raw_transcript))
            if norm_hash in frozen_text_hashes:
                raise ValueError(
                    f"Frozen test transcript leaked into split '{ex.split}' "
                    f"(example_id='{ex.example_id}')."
                )

    current_ids = set(current_test_hashes.keys())
    missing_ids = sorted(frozen_ids - current_ids)
    added_ids = sorted(current_ids - frozen_ids)
    if missing_ids:
        raise ValueError(f"Frozen test set tampered: missing example_ids {missing_ids}.")
    if added_ids:
        raise ValueError(f"Frozen test set tampered: unexpected test example_ids {added_ids}.")

    modified_ids = sorted(
        ex_id
        for ex_id in frozen_ids
        if current_test_hashes[ex_id] != manifest.example_hashes[ex_id]
    )
    if modified_ids:
        raise ValueError(f"Frozen test set tampered: modified example_ids {modified_ids}.")

    aggregate_hash = _hash_sha256(json.dumps(current_test_hashes, sort_keys=True))
    if aggregate_hash != manifest.manifest_sha256:
        raise ValueError("Frozen test set aggregate SHA-256 digest mismatch.")


# ---------------------------------------------------------------------------
# 4. Source Manifest Provenance & PII Guard (Mission 3.4.6E)
# ---------------------------------------------------------------------------

PROHIBITED_MANIFEST_PII_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "full_name",
        "email",
        "phone",
        "phone_number",
        "firebase_uid",
        "uid",
        "device_id",
        "ip_address",
        "raw_audio_path",
        "audio_url",
    }
)

ALLOWED_MANIFEST_SOURCE_TYPES: frozenset[str] = frozenset(
    {"GENUINE_SPOKEN_LEARNER", "PUBLIC_LICENSED_LEARNER"}
)

ALLOWED_ELIGIBILITY_STATUSES: frozenset[str] = frozenset(
    {
        "PENDING",
        "APPROVED_LEARNER_L2",
        "EXCLUDED_INTERVIEWER_OR_EXAMINER",
        "EXCLUDED_L1_NON_ENGLISH",
        "EXCLUDED_OTHER",
    }
)


def _find_prohibited_keys(obj: Any, path: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "prohibited_pii_fields":
                continue
            key_lower = str(key).strip().lower()
            child_path = f"{path}.{key}"
            if key_lower in PROHIBITED_MANIFEST_PII_KEYS:
                hits.append(child_path)
            hits.extend(_find_prohibited_keys(value, child_path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_find_prohibited_keys(item, f"{path}[{idx}]"))
    return hits


def validate_source_manifest(manifest: dict[str, Any]) -> list[str]:
    """
    Validates a local source manifest dictionary for provenance completeness,
    strict exclusion of prohibited PII fields, and learner-turn eligibility rules.

    Returns a list of validation issues (empty list means valid).
    """
    issues: list[str] = []

    pii_hits = _find_prohibited_keys(manifest)
    if pii_hits:
        issues.append(f"Prohibited PII or raw-audio fields found in source manifest: {pii_hits}")

    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        issues.append("Source manifest must contain a non-empty 'sources' list.")
    else:
        for idx, src in enumerate(sources):
            if not isinstance(src, dict):
                issues.append(f"sources[{idx}] must be an object.")
                continue
            if src.get("source_type") not in ALLOWED_MANIFEST_SOURCE_TYPES:
                issues.append(
                    f"sources[{idx}].source_type must be one of {sorted(ALLOWED_MANIFEST_SOURCE_TYPES)}."
                )
            for req in (
                "corpus_or_pilot_name",
                "source_version",
                "access_approval_reference",
                "licence_or_consent_basis",
                "acquisition_date_utc",
            ):
                val = str(src.get(req, "")).strip()
                if not val or val.startswith("<"):
                    issues.append(f"sources[{idx}].{req} is missing or still contains a template placeholder.")

    records = manifest.get("utterance_provenance_records")
    if not isinstance(records, list):
        issues.append("Source manifest must contain an 'utterance_provenance_records' list.")
    else:
        for idx, rec in enumerate(records):
            if not isinstance(rec, dict):
                issues.append(f"utterance_provenance_records[{idx}] must be an object.")
                continue
            if rec.get("source_type") not in ALLOWED_MANIFEST_SOURCE_TYPES:
                issues.append(
                    f"utterance_provenance_records[{idx}].source_type is invalid."
                )
            status = rec.get("eligibility_review_status")
            if status not in ALLOWED_ELIGIBILITY_STATUSES:
                issues.append(
                    f"utterance_provenance_records[{idx}].eligibility_review_status '{status}' is invalid."
                )
            eligible = bool(rec.get("eligible_for_english_grammar_benchmark", False))
            if eligible and status != "APPROVED_LEARNER_L2":
                issues.append(
                    f"utterance_provenance_records[{idx}] cannot be marked eligible unless "
                    "eligibility_review_status == 'APPROVED_LEARNER_L2'."
                )
            for req in ("example_id", "speaker_id", "topic_id", "task_id"):
                val = str(rec.get(req, "")).strip()
                if not val or val.startswith("<"):
                    issues.append(
                        f"utterance_provenance_records[{idx}].{req} is missing or still a placeholder."
                    )

    return issues
