"""
Isolated Grammar Baseline Benchmark Evaluation Script (Mission 3.4.6A).

Evaluates any `GrammarCorrectionProvider` against a human-verified spoken-English
benchmark dataset through SpeakWise AI's unchanged `preprocess_spoken_transcript()`
and `analyze_turn_correction()` core.

Measures:
- False-positive rate (FPR) on grammatically valid casual/disfluent speech.
- Precision, Recall, and F0.5 on accepted grammatical corrections vs. gold edits.
- Meaning and negation preservation rate.
- Per-category Precision, Recall, and F0.5.
- Latency (P50 / P95 ms per utterance) and peak Python memory (MB via tracemalloc).
"""

from collections import Counter
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Optional

# Allow importing existing backend modules strictly in read-only mode when run standalone
_REPO_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.services.grammar_evaluator import (  # noqa: E402
    DEFAULT_GRAMMAR_CONFIG,
    GrammarCorrectionProvider,
    GrammarEvaluationConfig,
    GrammarProviderError,
    analyze_turn_correction,
    preprocess_spoken_transcript,
)

from benchmarks.grammar_baseline.dataset_schema import (  # noqa: E402
    GoldGrammarError,
    SpokenBenchmarkExample,
)
from benchmarks.grammar_baseline.offset_converter import (  # noqa: E402
    convert_corrected_text_to_offsets,
)


@dataclass(frozen=True)
class CategoryMetrics:
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f0_5: float


@dataclass(frozen=True)
class BenchmarkReport:
    provider_name: str
    provider_version: str
    total_examples: int
    evaluated_examples: int
    ambiguous_examples_excluded: int
    ambiguous_conversion_edits_excluded: int
    valid_casual_examples: int
    valid_casual_false_positives: int
    false_positive_rate_on_valid_speech: Optional[float]
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f0_5: float
    meaning_and_negation_preserved_count: int
    meaning_and_negation_preservation_rate: float
    provider_error_count: int
    latency_p50_ms: float
    latency_p95_ms: float
    peak_memory_mb: float
    per_category: dict[str, CategoryMetrics] = field(default_factory=dict)


def _compute_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0 if fn == 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0 if fp == 0 else 0.0
    denom = (0.25 * precision) + recall
    f0_5 = (1.25 * precision * recall) / denom if denom > 0.0 else 0.0
    return round(precision, 4), round(recall, 4), round(f0_5, 4)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil((pct / 100.0) * len(sorted_vals)) - 1))
    return round(sorted_vals[idx], 2)


def _norm_span(s: str) -> str:
    return " ".join((s or "").lower().strip(" .,!?;:\"'").split())


def evaluate_provider_on_benchmark(
    *,
    provider: GrammarCorrectionProvider,
    examples: list[SpokenBenchmarkExample],
    config: GrammarEvaluationConfig = DEFAULT_GRAMMAR_CONFIG,
) -> BenchmarkReport:
    """
    Runs `provider` over `examples` through SpeakWise's unchanged preprocessing and
    deterministic edit filtering core, returning a structured `BenchmarkReport`.
    """
    tp = 0
    fp = 0
    fn = 0
    cat_tp: Counter[str] = Counter()
    cat_fp: Counter[str] = Counter()
    cat_fn: Counter[str] = Counter()

    valid_casual_total = 0
    valid_casual_fp = 0
    meaning_preserved = 0
    provider_errors = 0
    ambiguous_examples_excluded = 0
    ambiguous_conversion_edits_excluded = 0
    evaluated_examples = 0
    latencies_ms: list[float] = []

    tracemalloc.start()
    try:
        for idx, ex in enumerate(examples, start=1):
            if ex.ambiguous:
                ambiguous_examples_excluded += 1
                continue
            evaluated_examples += 1

            pre = preprocess_spoken_transcript(ex.raw_transcript)
            t0 = time.perf_counter()
            try:
                prov_res = provider.correct_text(pre.normalized_text)
            except GrammarProviderError:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)
                provider_errors += 1
                fn += len(ex.gold_errors)
                for ge in ex.gold_errors:
                    cat_fn[ge.category] += 1
                continue
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            # Detect ambiguous offset conversions so they can NEVER silently count as TP
            conv_check = convert_corrected_text_to_offsets(
                pre.normalized_text, prov_res.corrected_text
            )
            ambiguous_pairs = {
                (_norm_span(ce.original_text), _norm_span(ce.replacement_text))
                for ce in conv_check.edits
                if ce.is_ambiguous
            }

            turn_eval = analyze_turn_correction(
                turn_id=ex.example_id,
                turn_number=idx,
                preprocessed=pre,
                provider_result=prov_res,
                config=config,
            )

            # Meaning & negation preservation check
            has_meaning_violation = (not turn_eval.correction_reliable) or any(
                e.disposition in ("REJECTED_MEANING_CHANGE", "REJECTED_EXCESSIVE_REWRITE")
                for e in turn_eval.edits
            )
            if not has_meaning_violation:
                meaning_preserved += 1

            accepted_edits = [e for e in turn_eval.edits if e.included_in_scoring]

            if not ex.contains_grammar_error:
                valid_casual_total += 1
                if accepted_edits:
                    valid_casual_fp += 1

            # Match accepted edits against gold errors by normalized (original, corrected, category)
            remaining_gold: list[GoldGrammarError] = list(ex.gold_errors)
            for pred in accepted_edits:
                p_orig = _norm_span(pred.original_span)
                p_corr = _norm_span(pred.corrected_span)
                p_cat = pred.category or "UNKNOWN"

                # Block ambiguous edit conversions from silently counting as successful TPs
                if (p_orig, p_corr) in ambiguous_pairs:
                    ambiguous_conversion_edits_excluded += 1
                    continue

                matched_idx: Optional[int] = None
                for g_idx, g in enumerate(remaining_gold):
                    if (
                        _norm_span(g.original_span) == p_orig
                        and _norm_span(g.corrected_span) == p_corr
                        and g.category == p_cat
                    ):
                        matched_idx = g_idx
                        break
                if matched_idx is not None:
                    tp += 1
                    cat_tp[p_cat] += 1
                    remaining_gold.pop(matched_idx)
                else:
                    fp += 1
                    cat_fp[p_cat] += 1

            for unmatched_gold in remaining_gold:
                fn += 1
                cat_fn[unmatched_gold.category] += 1

        _current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    precision, recall, f0_5 = _compute_prf(tp, fp, fn)
    fpr_valid = (
        round(valid_casual_fp / valid_casual_total, 4)
        if valid_casual_total > 0
        else None
    )
    meaning_rate = (
        round(meaning_preserved / evaluated_examples, 4) if evaluated_examples > 0 else 1.0
    )

    all_cats = sorted(set(cat_tp.keys()) | set(cat_fp.keys()) | set(cat_fn.keys()))
    per_category: dict[str, CategoryMetrics] = {}
    for cat in all_cats:
        cp, cr, cf = _compute_prf(cat_tp[cat], cat_fp[cat], cat_fn[cat])
        per_category[cat] = CategoryMetrics(
            true_positives=cat_tp[cat],
            false_positives=cat_fp[cat],
            false_negatives=cat_fn[cat],
            precision=cp,
            recall=cr,
            f0_5=cf,
        )

    latencies_ms.sort()
    return BenchmarkReport(
        provider_name=provider.provider_name,
        provider_version=provider.provider_version,
        total_examples=len(examples),
        evaluated_examples=evaluated_examples,
        ambiguous_examples_excluded=ambiguous_examples_excluded,
        ambiguous_conversion_edits_excluded=ambiguous_conversion_edits_excluded,
        valid_casual_examples=valid_casual_total,
        valid_casual_false_positives=valid_casual_fp,
        false_positive_rate_on_valid_speech=fpr_valid,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f0_5=f0_5,
        meaning_and_negation_preserved_count=meaning_preserved,
        meaning_and_negation_preservation_rate=meaning_rate,
        provider_error_count=provider_errors,
        latency_p50_ms=_percentile(latencies_ms, 50.0),
        latency_p95_ms=_percentile(latencies_ms, 95.0),
        peak_memory_mb=round(peak_bytes / (1024.0 * 1024.0), 3),
        per_category=per_category,
    )
