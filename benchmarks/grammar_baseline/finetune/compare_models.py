"""
Before-vs-after GECToR model comparison evaluation harness (Step 1C).

Evaluates 1 to 3 GECToR checkpoints side-by-side (e.g., original pretrained,
Mode A head-only fine-tuned, Mode B full-backbone fine-tuned) on:
  1. Held-out 20-example test set (`data/finetuning/test_20.jsonl`)
  2. Existing 45-example synthetic regression set (`data/synthetic_functional_eval.jsonl`)

Uses the exact PTB tokenization/detokenization convention established in Step 1B
(`tokenize_for_gector` -> `gector.predict` -> `detokenize_from_gector`) so
training and evaluation tokenization remain 100% consistent.

Strictly read-only evaluation: never modifies model weights or tunes against
the held-out test set.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Optional, Sequence

_SCRIPT_DIR = Path(__file__).resolve().parent
_BENCHMARK_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _BENCHMARK_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.grammar_baseline.finetune.prepare_gector_tags import (
    DEFAULT_MODEL_DIR,
    DEFAULT_TEST_JSONL,
    DEFAULT_VOCAB_PATH,
    detokenize_from_gector,
    load_finetuning_jsonl,
    tokenize_for_gector,
)

DEFAULT_REGRESSION_JSONL = _BENCHMARK_DIR / "data" / "synthetic_functional_eval.jsonl"
DEFAULT_REPORT_PATH = _BENCHMARK_DIR / "reports" / "gector_finetune_comparison.json"

_NEGATION_WORDS = frozenset(
    {
        "not",
        "no",
        "never",
        "neither",
        "nor",
        "none",
        "nothing",
        "nobody",
        "nowhere",
    }
)


@dataclass(frozen=True)
class EvalItem:
    id: str
    source_text: str
    target_text: str
    category: str
    is_control: bool


def load_eval_items_from_test20(path: Path = DEFAULT_TEST_JSONL) -> list[EvalItem]:
    records, errors = load_finetuning_jsonl(path, expected_split="test")
    if errors:
        raise ValueError(f"Errors loading {path}: {errors}")
    return [
        EvalItem(
            id=r.id,
            source_text=r.source_text,
            target_text=r.target_text,
            category=r.category,
            is_control=r.is_control,
        )
        for r in records
    ]


def load_eval_items_from_regression45(path: Path = DEFAULT_REGRESSION_JSONL) -> list[EvalItem]:
    items: list[EvalItem] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            src = (obj.get("original_sentence") or obj.get("original_transcript") or "").strip()
            tgt = (
                obj.get("expected_minimal_correction")
                or obj.get("reference_corrected_transcript")
                or ""
            ).strip()
            if "correction_expected" in obj:
                is_ctrl = not bool(obj["correction_expected"])
            else:
                is_ctrl = not bool(obj.get("has_grammar_error", src != tgt))
            cat = str(
                obj.get("test_category")
                or obj.get("expected_error_category")
                or ("conversational_control" if is_ctrl else "other")
            ).lower()
            items.append(
                EvalItem(
                    id=str(obj["example_id"]),
                    source_text=src,
                    target_text=tgt,
                    category=cat,
                    is_control=is_ctrl,
                )
            )
    return items


def _has_negation(text: str) -> bool:
    tokens = re.findall(r"[A-Za-z']+", text.lower())
    return any(t in _NEGATION_WORDS or t.endswith("n't") for t in tokens)


def _extract_word_edits(source: str, target: str) -> set[tuple[str, int, int, tuple[str, ...]]]:
    src_toks = tokenize_for_gector(source)
    tgt_toks = tokenize_for_gector(target)
    edits: set[tuple[str, int, int, tuple[str, ...]]] = set()
    sm = SequenceMatcher(None, src_toks, tgt_toks, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        edits.add((op, i1, i2, tuple(tgt_toks[j1:j2])))
    return edits


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil((pct / 100.0) * len(sorted_vals)) - 1))
    return round(float(sorted_vals[idx]), 2)


def compute_f_beta(precision: float, recall: float, beta: float = 0.5) -> float:
    if precision <= 0.0 and recall <= 0.0:
        return 0.0
    b2 = beta * beta
    denom = b2 * precision + recall
    return ((1.0 + b2) * precision * recall / denom) if denom > 0.0 else 0.0


def evaluate_predictor_on_items(
    predictor: Callable[[str], str],
    items: Sequence[EvalItem],
) -> dict[str, Any]:
    tp = fp = fn = 0
    exact_all = 0
    exact_err = 0
    exact_ctrl = 0
    n_err = 0
    n_ctrl = 0
    ctrl_fp = 0
    negation_preserved = 0
    latencies_ms: list[float] = []
    per_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "exact_match": 0})
    predictions: list[dict[str, Any]] = []

    for item in items:
        t0 = time.perf_counter()
        pred_text = predictor(item.source_text).strip()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        is_exact = pred_text == item.target_text
        if is_exact:
            exact_all += 1

        per_cat[item.category]["total"] += 1
        if is_exact:
            per_cat[item.category]["exact_match"] += 1

        if item.is_control:
            n_ctrl += 1
            if is_exact:
                exact_ctrl += 1
            else:
                ctrl_fp += 1
        else:
            n_err += 1
            if is_exact:
                exact_err += 1

        gold_edits = _extract_word_edits(item.source_text, item.target_text)
        pred_edits = _extract_word_edits(item.source_text, pred_text)
        tp += len(gold_edits & pred_edits)
        fp += len(pred_edits - gold_edits)
        fn += len(gold_edits - pred_edits)

        neg_ok = _has_negation(item.target_text) == _has_negation(pred_text)
        if neg_ok:
            negation_preserved += 1

        predictions.append(
            {
                "id": item.id,
                "category": item.category,
                "is_control": item.is_control,
                "source_text": item.source_text,
                "target_text": item.target_text,
                "predicted_text": pred_text,
                "exact_match": is_exact,
                "negation_preserved": neg_ok,
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f05 = compute_f_beta(precision, recall, beta=0.5)
    fpr = (ctrl_fp / n_ctrl) if n_ctrl > 0 else 0.0
    sorted_lat = sorted(latencies_ms)

    return {
        "total_examples": len(items),
        "error_bearing_count": n_err,
        "control_count": n_ctrl,
        "exact_match_all": exact_all,
        "exact_match_all_rate": round(exact_all / max(1, len(items)), 4),
        "exact_match_error_bearing": exact_err,
        "exact_match_error_bearing_rate": round(exact_err / max(1, n_err), 4),
        "control_false_positives": ctrl_fp,
        "control_false_positive_rate": round(fpr, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f0_5": round(f05, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "negation_preserved_count": negation_preserved,
        "negation_preservation_rate": round(negation_preserved / max(1, len(items)), 4),
        "latency_ms": {
            "mean": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
            "p50": _percentile(sorted_lat, 50),
            "p95": _percentile(sorted_lat, 95),
        },
        "per_category": {
            cat: {
                "total": stats["total"],
                "exact_match": stats["exact_match"],
                "exact_match_rate": round(stats["exact_match"] / max(1, stats["total"]), 4),
            }
            for cat, stats in sorted(per_cat.items())
        },
        "predictions": predictions,
    }


def make_gector_predictor(
    model_dir: Path,
    vocab_path: Path = DEFAULT_VOCAB_PATH,
    *,
    local_files_only: bool = True,
    n_iteration: int = 5,
    keep_confidence: float = 0.0,
    min_error_prob: float = 0.0,
    use_ptb_tokenization: bool = True,
) -> tuple[Callable[[str], str], dict[str, Any]]:
    if local_files_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import torch
    from transformers import AutoTokenizer
    from gector import GECToR, load_verb_dict, predict

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=local_files_only)
    model = GECToR.from_pretrained(
        str(model_dir), local_files_only=local_files_only, low_cpu_mem_usage=False
    ).to(device)
    model.eval()
    encode, decode = load_verb_dict(str(vocab_path))
    load_sec = round(time.perf_counter() - t0, 3)

    def _predict_one(text: str) -> str:
        if use_ptb_tokenization:
            pre_tok = " ".join(tokenize_for_gector(text))
        else:
            pre_tok = text.strip()
        with torch.inference_mode():
            preds = predict(
                model=model,
                tokenizer=tokenizer,
                srcs=[pre_tok],
                encode=encode,
                decode=decode,
                keep_confidence=keep_confidence,
                min_error_prob=min_error_prob,
                batch_size=1,
                n_iteration=n_iteration,
            )
        raw_out = preds[0] if preds else pre_tok
        if use_ptb_tokenization:
            return detokenize_from_gector(raw_out.split())
        return raw_out

    info = {
        "model_dir": str(model_dir),
        "device": str(device),
        "load_time_seconds": load_sec,
        "use_ptb_tokenization": use_ptb_tokenization,
        "n_iteration": n_iteration,
    }
    return _predict_one, info


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare pretrained vs. head-only vs. full fine-tuned GECToR checkpoints."
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model spec as `label=path/to/checkpoint_dir`. Repeat for multiple models.",
    )
    parser.add_argument("--test20", type=Path, default=DEFAULT_TEST_JSONL)
    parser.add_argument("--regression45", type=Path, default=DEFAULT_REGRESSION_JSONL)
    parser.add_argument("--vocab-path", type=Path, default=DEFAULT_VOCAB_PATH)
    parser.add_argument("--output-report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--n-iteration", type=int, default=5)
    parser.add_argument("--no-ptb-tokenization", action="store_true")
    args = parser.parse_args(argv)

    test20_items = load_eval_items_from_test20(args.test20)
    reg45_items = load_eval_items_from_regression45(args.regression45)

    results: dict[str, Any] = {"models": {}}
    for spec in args.model:
        if "=" not in spec:
            raise ValueError(f"--model must be 'label=path', got '{spec}'")
        label, raw_path = spec.split("=", 1)
        model_path = Path(raw_path)
        if not model_path.is_absolute():
            model_path = (_REPO_ROOT / model_path).resolve()

        predictor, info = make_gector_predictor(
            model_path,
            vocab_path=args.vocab_path,
            n_iteration=args.n_iteration,
            use_ptb_tokenization=not args.no_ptb_tokenization,
        )
        results["models"][label] = {
            "info": info,
            "held_out_test_20": evaluate_predictor_on_items(predictor, test20_items),
            "regression_synthetic_45": evaluate_predictor_on_items(predictor, reg45_items),
        }

    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    with args.output_report.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)

    print(f"Comparison report written to: {args.output_report}")
    for label, entry in results["models"].items():
        t20 = entry["held_out_test_20"]
        r45 = entry["regression_synthetic_45"]
        print(
            f"[{label}] test_20: exact={t20['exact_match_all']}/20 F0.5={t20['f0_5']:.4f} "
            f"FPR={t20['control_false_positive_rate']:.4f} | "
            f"reg_45: exact={r45['exact_match_all']}/45 F0.5={r45['f0_5']:.4f} "
            f"FPR={r45['control_false_positive_rate']:.4f} "
            f"p50={r45['latency_ms']['p50']}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
