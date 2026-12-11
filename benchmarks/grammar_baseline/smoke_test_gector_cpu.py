"""
Isolated CPU Smoke Test for `gotutiyan/gector-roberta-base-5k` (Mission 3.4.6B).

EXPERIMENTAL SMOKE TEST ONLY — NOT PRODUCTION CODE AND NOT A REAL BENCHMARK.
All test inputs below are clearly labelled synthetic test fixtures created solely
to verify local CPU loading, inference execution, latency, and RAM behavior on
AMD Ryzen 5 7430U / 16 GB RAM / Windows 11.

License Notice:
- `gotutiyan/gector` code: MIT License.
- `gotutiyan/gector-roberta-base-5k` model weights: Non-Commercial Purposes Only.
"""

import json
from pathlib import Path
import time
import tracemalloc

import psutil
import torch
from transformers import AutoTokenizer

from gector import GECToR, load_verb_dict, predict

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "gector-roberta-base-5k"
VOCAB_PATH = BASE_DIR / "models" / "verb-form-vocab.txt"
RESULTS_PATH = BASE_DIR / "smoke_test_results.json"

# Clearly labelled synthetic smoke-test fixtures (NOT real learner data)
SYNTHETIC_SMOKE_FIXTURES: list[tuple[str, str]] = [
    ("correct_sentence", "I usually wake up early and prepare breakfast for my family."),
    ("subject_verb_agreement", "She walk to the university every morning."),
    ("verb_tense_error", "Yesterday I go to the library with my classmates."),
    ("article_error", "I bought new laptop for my programming class."),
    ("pluralisation_error", "I read two book about software architecture last week."),
    ("preposition_error", "I am very interested on learning spoken English."),
    ("valid_informal_conversational", "I'm gonna grab a quick coffee before class, you know."),
    ("disfluent_acceptable_spoken", "I, uh, went to university yesterday and, um, met my friend."),
    ("negation_preservation", "I do not enjoy waking up early on rainy weekends."),
    ("repeated_word", "I read the the book about history yesterday."),
]


def main() -> None:
    process = psutil.Process()
    rss_before_load_mb = process.memory_info().rss / (1024.0 * 1024.0)
    peak_rss_mb = rss_before_load_mb

    device = torch.device("cpu")
    tracemalloc.start()

    t_load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = GECToR.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        low_cpu_mem_usage=False,
    ).to(device)
    model.eval()
    encode, decode = load_verb_dict(str(VOCAB_PATH))
    load_time_sec = time.perf_counter() - t_load_start

    rss_after_load_mb = process.memory_info().rss / (1024.0 * 1024.0)
    peak_rss_mb = max(peak_rss_mb, rss_after_load_mb)

    results = []
    with torch.inference_mode():
        for category, sentence in SYNTHETIC_SMOKE_FIXTURES:
            t0 = time.perf_counter()
            error_msg = None
            corrected = None
            try:
                preds = predict(
                    model=model,
                    tokenizer=tokenizer,
                    srcs=[sentence],
                    encode=encode,
                    decode=decode,
                    keep_confidence=0.0,
                    min_error_prob=0.0,
                    batch_size=1,
                    n_iteration=5,
                )
                corrected = preds[0] if preds else ""
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"
            latency_ms = (time.perf_counter() - t0) * 1000.0
            current_rss_mb = process.memory_info().rss / (1024.0 * 1024.0)
            peak_rss_mb = max(peak_rss_mb, current_rss_mb)

            results.append(
                {
                    "fixture_category": category,
                    "data_origin": "SYNTHETIC_SMOKE_FIXTURE",
                    "original": sentence,
                    "corrected": corrected,
                    "changed": (corrected != sentence) if corrected is not None else False,
                    "latency_ms": round(latency_ms, 2),
                    "error": error_msg,
                }
            )

    _cur_py, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    latencies = [r["latency_ms"] for r in results]
    summary = {
        "model_id": "gotutiyan/gector-roberta-base-5k",
        "device": str(device),
        "torch_version": torch.__version__,
        "load_time_sec": round(load_time_sec, 3),
        "rss_before_load_mb": round(rss_before_load_mb, 2),
        "rss_after_load_mb": round(rss_after_load_mb, 2),
        "peak_process_rss_mb": round(peak_rss_mb, 2),
        "peak_python_tracemalloc_mb": round(peak_py_bytes / (1024.0 * 1024.0), 2),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2),
        "max_latency_ms": round(max(latencies), 2),
        "failed_count": sum(1 for r in results if r["error"] is not None),
        "results": results,
    }

    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
