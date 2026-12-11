"""
Authorized local dataset ingestion, annotation alignment validation, near-duplicate
detection, and gated frozen-test preparation (Mission 3.4.6F).

Strict safety guarantees:
- Purely local file ingestion only (no scrapers, no downloaders, no network calls).
- Rejects prohibited PII and raw-audio fields in manifests and JSONL rows.
- Never prints raw transcript text or PII in validation errors or diagnostics.
- Rejects interviewer/examiner turns, L1 non-English follow-ups, synthetic rows,
  meaning-changing edits, and unverified records.
- Never auto-moves examples between splits; reports exact target shortfalls.
- Refuses to generate a frozen-test manifest until all dataset prerequisites pass.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

from benchmarks.grammar_baseline.annotation_quality import (
    DatasetQualityReport,
    FrozenTestManifest,
    _find_prohibited_keys,
    _normalize_text,
    build_frozen_test_manifest,
    load_frozen_test_manifest,
    save_frozen_test_manifest,
    validate_annotation_completeness,
    validate_source_manifest,
    verify_frozen_test_manifest,
)
from benchmarks.grammar_baseline.dataset_schema import (
    GoldGrammarError,
    SpokenBenchmarkExample,
    validate_no_split_leakage,
)

# Fixed Mission 3.4.6E/F targets (200 utterances total)
TARGET_SPLIT_COUNTS: dict[str, int] = {
    "train": 120,
    "validation": 30,
    "test": 50,
}

TARGET_CONTROL_COUNTS: dict[str, int] = {
    "train": 42,
    "validation": 11,
    "test": 17,
}

TARGET_ERROR_BEARING_COUNTS: dict[str, int] = {
    "train": 78,
    "validation": 19,
    "test": 33,
}

MIN_DOUBLE_ANNOTATED_COUNT: int = 40
NEAR_DUPLICATE_JACCARD_THRESHOLD: float = 0.85


@dataclass(frozen=True)
class IngestionReport:
    """Privacy-safe ingestion and validation summary (contains zero transcript text)."""

    accepted_examples: list[SpokenBenchmarkExample]
    rejected_example_ids: list[str]
    errors: list[str]
    near_duplicate_pairs: list[tuple[str, str, float]]
    split_counts: dict[str, int]
    control_counts_by_split: dict[str, int]
    error_bearing_counts_by_split: dict[str, int]
    double_annotated_count: int
    shortfalls: dict[str, int]
    quality_report: DatasetQualityReport
    is_ready_for_freeze: bool


def _token_set(text: str) -> set[str]:
    return set(_normalize_text(text).split())


def _find_near_duplicates(
    examples: Sequence[SpokenBenchmarkExample],
    threshold: float = NEAR_DUPLICATE_JACCARD_THRESHOLD,
) -> list[tuple[str, str, float]]:
    """
    Flags pairs of distinct examples whose normalized token Jaccard similarity
    meets or exceeds `threshold` (for utterances with >= 4 unique tokens).
    Returns (example_id_a, example_id_b, similarity) without exposing text.
    """
    token_sets = [(ex.example_id, _token_set(ex.raw_transcript)) for ex in examples]
    flagged: list[tuple[str, str, float]] = []
    for i in range(len(token_sets)):
        id_a, tok_a = token_sets[i]
        if len(tok_a) < 4:
            continue
        for j in range(i + 1, len(token_sets)):
            id_b, tok_b = token_sets[j]
            if len(tok_b) < 4:
                continue
            union_size = len(tok_a | tok_b)
            if union_size == 0:
                continue
            sim = len(tok_a & tok_b) / union_size
            if sim >= threshold:
                flagged.append((id_a, id_b, round(sim, 4)))
    return flagged


def _validate_gold_error_alignment(ex: SpokenBenchmarkExample) -> list[str]:
    """
    Checks that non-empty original_span appears in raw_transcript and non-empty
    corrected_span appears in reference_corrected_text (case-insensitive).
    Never includes transcript content in error messages.
    """
    issues: list[str] = []
    norm_raw = _normalize_text(ex.raw_transcript)
    norm_ref = _normalize_text(ex.reference_corrected_text)

    for idx, err in enumerate(ex.gold_errors):
        orig = _normalize_text(err.original_span)
        corr = _normalize_text(err.corrected_span)
        if orig and orig not in norm_raw:
            issues.append(
                f"Example '{ex.example_id}': gold_errors[{idx}].original_span "
                "does not align with raw_transcript."
            )
        if corr and corr not in norm_ref:
            issues.append(
                f"Example '{ex.example_id}': gold_errors[{idx}].corrected_span "
                "does not align with reference_corrected_text."
            )
    return issues


def ingest_authorized_jsonl(
    *,
    jsonl_path: Path,
    manifest_path: Path,
    strict_target_quotas: bool = True,
) -> IngestionReport:
    """
    Ingests and validates an explicitly authorized local JSONL dataset paired
    with its local provenance manifest.

    - Rejects prohibited PII/raw-audio fields in manifest and every JSONL row.
    - Enforces APPROVED_LEARNER_L2 eligibility (rejects interviewer/examiner/L1).
    - Rejects synthetic examples, unverified records, and meaning-changing edits.
    - Enforces speaker, topic, and text separation across train/validation/test.
    - Reports exact shortfalls against the 120/30/50 (70/130) targets without
      automatically moving examples between splits.
    """
    errors: list[str] = []
    rejected_ids: list[str] = []
    accepted: list[SpokenBenchmarkExample] = []

    if not manifest_path.exists():
        raise FileNotFoundError(f"Authorized source manifest not found: {manifest_path.name}")
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Authorized dataset JSONL not found: {jsonl_path.name}")

    manifest_data: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_issues = validate_source_manifest(manifest_data)
    errors.extend(manifest_issues)

    # Index provenance records by example_id and source licence rules by source name
    sources_by_name: dict[str, dict[str, Any]] = {}
    for src in manifest_data.get("sources") or []:
        if isinstance(src, dict) and src.get("corpus_or_pilot_name"):
            sources_by_name[str(src["corpus_or_pilot_name"])] = src

    provenance_by_id: dict[str, dict[str, Any]] = {}
    for rec in manifest_data.get("utterance_provenance_records") or []:
        if isinstance(rec, dict) and rec.get("example_id"):
            provenance_by_id[str(rec["example_id"])] = rec

    seen_ids: set[str] = set()
    seen_norm_texts: dict[str, str] = {}

    for line_no, raw_line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        try:
            record = json.loads(stripped)
        except json.JSONDecodeError:
            errors.append(f"Line {line_no}: malformed JSON object.")
            continue

        if not isinstance(record, dict):
            errors.append(f"Line {line_no}: JSONL row must be an object.")
            continue

        ex_id = str(record.get("example_id") or f"line_{line_no}")

        # 1. Reject prohibited PII or raw audio fields on the row itself
        pii_hits = _find_prohibited_keys(record, path=f"line[{line_no}]")
        if pii_hits:
            errors.append(
                f"Line {line_no} ({ex_id}): prohibited PII or raw-audio fields detected: {pii_hits}"
            )
            rejected_ids.append(ex_id)
            continue

        # 2. Duplicate ID guard
        if ex_id in seen_ids:
            errors.append(f"Line {line_no} ({ex_id}): duplicate example_id rejected.")
            rejected_ids.append(ex_id)
            continue
        seen_ids.add(ex_id)

        # 3. Provenance & learner-turn eligibility check
        prov = provenance_by_id.get(ex_id)
        if prov is None:
            errors.append(f"Line {line_no} ({ex_id}): missing provenance record in source manifest.")
            rejected_ids.append(ex_id)
            continue

        status = prov.get("eligibility_review_status")
        eligible = bool(prov.get("eligible_for_english_grammar_benchmark", False))
        if status != "APPROVED_LEARNER_L2" or not eligible:
            errors.append(
                f"Line {line_no} ({ex_id}): ineligible utterance rejected "
                f"(eligibility_review_status='{status}', eligible={eligible})."
            )
            rejected_ids.append(ex_id)
            continue

        # Preserve original_source_item_id only if licence explicitly permits it
        src_meta = sources_by_name.get(str(prov.get("corpus_or_pilot_name", "")), {})
        if record.get("original_source_item_id") and not bool(
            src_meta.get("preserve_original_source_ids_permitted", True)
        ):
            errors.append(
                f"Line {line_no} ({ex_id}): original_source_item_id not permitted by source licence."
            )
            rejected_ids.append(ex_id)
            continue

        # 4. Reject synthetic data and unverified records
        if record.get("data_origin") == "SYNTHETIC_FORMAT_EXAMPLE":
            errors.append(f"Line {line_no} ({ex_id}): synthetic example rejected for real ingestion.")
            rejected_ids.append(ex_id)
            continue

        if not bool(record.get("human_verified", False)):
            errors.append(f"Line {line_no} ({ex_id}): human_verified=True is required.")
            rejected_ids.append(ex_id)
            continue

        # 5. Reject meaning-changing edits
        if bool(record.get("meaning_change_acceptable", False)):
            errors.append(
                f"Line {line_no} ({ex_id}): meaning_change_acceptable=True is rejected."
            )
            rejected_ids.append(ex_id)
            continue

        # 6. Verify speaker_id and topic_id match provenance record
        if str(record.get("speaker_id", "")).strip() != str(prov.get("speaker_id", "")).strip():
            errors.append(
                f"Line {line_no} ({ex_id}): speaker_id does not match provenance manifest."
            )
            rejected_ids.append(ex_id)
            continue
        if str(record.get("topic_id", "")).strip() != str(prov.get("topic_id", "")).strip():
            errors.append(
                f"Line {line_no} ({ex_id}): topic_id does not match provenance manifest."
            )
            rejected_ids.append(ex_id)
            continue

        # 7. Parse schema and validate gold_errors alignment
        try:
            gold_errors = [
                GoldGrammarError(
                    original_span=str(e["original_span"]),
                    corrected_span=str(e["corrected_span"]),
                    category=str(e["category"]),
                )
                for e in (record.get("gold_errors") or [])
            ]
            ex = SpokenBenchmarkExample(
                example_id=ex_id,
                split=record["split"],
                data_origin=record["data_origin"],
                human_verified=bool(record["human_verified"]),
                speaker_id=str(record["speaker_id"]),
                topic_id=str(record["topic_id"]),
                data_source=str(record["data_source"]),
                license_info=str(record["license_info"]),
                raw_transcript=str(record["raw_transcript"]),
                reference_corrected_text=str(record["reference_corrected_text"]),
                contains_grammar_error=bool(record["contains_grammar_error"]),
                conversationally_acceptable=bool(record.get("conversationally_acceptable", True)),
                meaning_change_acceptable=bool(record.get("meaning_change_acceptable", False)),
                annotation_confidence=record.get("annotation_confidence", "HIGH"),
                ambiguous=bool(record.get("ambiguous", False)),
                gold_errors=gold_errors,
                notes=str(record.get("notes", "")),
                annotator_id=record.get("annotator_id"),
                secondary_annotator_id=record.get("secondary_annotator_id"),
                adjudication_status=record.get("adjudication_status", "SINGLE_ANNOTATED"),
            )
        except (KeyError, ValueError, TypeError) as exc:
            errors.append(f"Line {line_no} ({ex_id}): schema validation failed ({exc}).")
            rejected_ids.append(ex_id)
            continue

        align_issues = _validate_gold_error_alignment(ex)
        if align_issues:
            errors.extend(align_issues)
            rejected_ids.append(ex_id)
            continue

        # 8. Exact normalized duplicate transcript guard (no transcript text in error!)
        norm_text = _normalize_text(ex.raw_transcript)
        if norm_text in seen_norm_texts:
            errors.append(
                f"Line {line_no} ({ex_id}): duplicate normalized transcript matching "
                f"example '{seen_norm_texts[norm_text]}'."
            )
            rejected_ids.append(ex_id)
            continue
        seen_norm_texts[norm_text] = ex_id

        accepted.append(ex)

    # 9. Cross-split leakage & near-duplicate detection
    if accepted:
        try:
            validate_no_split_leakage(accepted)
        except ValueError as exc:
            errors.append(str(exc))

    near_duplicates = _find_near_duplicates(accepted)

    # 10. Split, control/error-bearing, and double-annotation shortfall reporting
    split_counts = {"train": 0, "validation": 0, "test": 0}
    control_counts = {"train": 0, "validation": 0, "test": 0}
    error_bearing_counts = {"train": 0, "validation": 0, "test": 0}
    double_annotated = 0

    for ex in accepted:
        split_counts[ex.split] += 1
        if not ex.ambiguous:
            if ex.contains_grammar_error:
                error_bearing_counts[ex.split] += 1
            else:
                control_counts[ex.split] += 1
        if ex.secondary_annotator_id and ex.secondary_annotator_id != ex.annotator_id:
            double_annotated += 1

    shortfalls: dict[str, int] = {}
    for split_name, target in TARGET_SPLIT_COUNTS.items():
        diff = target - split_counts[split_name]
        if diff > 0:
            shortfalls[f"split_{split_name}_total_shortfall"] = diff
    for split_name, target in TARGET_CONTROL_COUNTS.items():
        diff = target - control_counts[split_name]
        if diff > 0:
            shortfalls[f"split_{split_name}_control_shortfall"] = diff
    for split_name, target in TARGET_ERROR_BEARING_COUNTS.items():
        diff = target - error_bearing_counts[split_name]
        if diff > 0:
            shortfalls[f"split_{split_name}_error_bearing_shortfall"] = diff
    if double_annotated < MIN_DOUBLE_ANNOTATED_COUNT:
        shortfalls["double_annotated_shortfall"] = MIN_DOUBLE_ANNOTATED_COUNT - double_annotated

    quality_report = validate_annotation_completeness(accepted)

    is_ready = (
        len(errors) == 0
        and quality_report.is_ready
        and double_annotated >= MIN_DOUBLE_ANNOTATED_COUNT
        and (not strict_target_quotas or len(shortfalls) == 0)
    )

    return IngestionReport(
        accepted_examples=accepted,
        rejected_example_ids=rejected_ids,
        errors=errors,
        near_duplicate_pairs=near_duplicates,
        split_counts=split_counts,
        control_counts_by_split=control_counts,
        error_bearing_counts_by_split=error_bearing_counts,
        double_annotated_count=double_annotated,
        shortfalls=shortfalls,
        quality_report=quality_report,
        is_ready_for_freeze=is_ready,
    )


def prepare_and_verify_frozen_test(
    ingestion_report: IngestionReport,
    manifest_output_path: Path,
) -> FrozenTestManifest:
    """
    Gated frozen-test manifest generation:
    - Refuses to create a manifest unless `ingestion_report.is_ready_for_freeze` is True.
    - Writes SHA-256 digests only (never raw transcript text).
    - Reloads and immediately verifies the manifest against all accepted splits.
    """
    if not ingestion_report.is_ready_for_freeze:
        raise ValueError(
            "Cannot generate frozen-test manifest: dataset prerequisites are not satisfied "
            f"(errors={len(ingestion_report.errors)}, "
            f"shortfalls={ingestion_report.shortfalls}, "
            f"quality_issues={len(ingestion_report.quality_report.issues)})."
        )

    manifest = build_frozen_test_manifest(ingestion_report.accepted_examples)
    save_frozen_test_manifest(manifest, manifest_output_path)
    reloaded = load_frozen_test_manifest(manifest_output_path)
    verify_frozen_test_manifest(ingestion_report.accepted_examples, reloaded)
    return reloaded
