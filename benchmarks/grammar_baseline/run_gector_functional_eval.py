"""
Mission 3.4.7B — Actual Pretrained GECToR Functional Evaluation Runner.

EXPERIMENTAL SYNTHETIC FUNCTIONAL EVALUATION ONLY — NOT A REAL LEARNER BENCHMARK.
Runs the actual cached `gotutiyan/gector-roberta-base-5k` model via SpeakWise's
production `GectorGrammarBackend` + `GrammarProviderAdapter` (local_files_only=True,
CPU inference, zero downloads, zero mocks).

Separates:
1. Raw GECToR model behavior on 45 controlled synthetic examples (without evaluator filtering).
2. Full `GrammarEvaluator` integration on committed-turn synthetic fixtures (with SpeakWise's
   unchanged spoken preprocessing, contraction/disfluency filtering, and meaning-change guards).
"""

from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

import psutil

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = _REPO_ROOT / "backend"
_BACKEND_SITE = _BACKEND_DIR / ".venv" / "Lib" / "site-packages"
for p in (str(_BACKEND_DIR), str(_BACKEND_SITE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.services.firestore_evidence_service import (  # noqa: E402
    CommittedTurnEvidence,
    SessionCommittedEvidenceResult,
)
from app.services.gector_grammar_backend import GectorGrammarBackend  # noqa: E402
from app.services.grammar_evaluator import (  # noqa: E402
    GrammarEvaluator,
    GrammarProviderError,
)
from app.services.grammar_provider_adapter import GrammarProviderAdapter  # noqa: E402

DATASET_PATH = (
    _REPO_ROOT
    / "benchmarks"
    / "grammar_baseline"
    / "data"
    / "synthetic_functional_eval.jsonl"
)
REPORT_PATH = (
    _REPO_ROOT
    / "benchmarks"
    / "grammar_baseline"
    / "reports"
    / "gector_functional_eval_results.json"
)

_NEGATION_TOKENS = {"not", "no", "never", "neither", "nor", "nothing", "nobody", "none"}


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil((pct / 100.0) * len(sorted_vals)) - 1))
    return round(sorted_vals[idx], 2)


def _has_negation(text: str) -> bool:
    tokens = [t.strip(".,!?;:\"'").lower() for t in text.split()]
    return any(t in _NEGATION_TOKENS or t.endswith("n't") for t in tokens)


def _norm(text: str) -> str:
    return " ".join(text.strip().split())


def main() -> None:
    examples = [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all(ex["data_origin"] == "SYNTHETIC_FORMAT_EXAMPLE" for ex in examples)

    proc = psutil.Process()
    rss_before_mb = round(proc.memory_info().rss / 1048576.0, 2)
    peak_rss_mb = rss_before_mb

    backend = GectorGrammarBackend(local_files_only=True)
    adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version="gector-roberta-base-5k",
        timeout_seconds=20.0,
    )
    version_before_init = adapter.provider_version

    # Explicit warm-up load measurement separated from per-example inference latency
    backend._ensure_loaded(deadline=time.perf_counter() + 30.0)
    cold_load_time_sec = backend.load_time_seconds
    version_after_init = adapter.provider_version
    rss_after_load_mb = round(proc.memory_info().rss / 1048576.0, 2)
    peak_rss_mb = max(peak_rss_mb, rss_after_load_mb)

    # ------------------------------------------------------------------
    # Part 1: Raw GECToR Model Functional Evaluation (45 examples)
    # ------------------------------------------------------------------
    raw_results: list[dict] = []
    latencies_ms: list[float] = []
    provider_errors = 0
    per_category_summary: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "exact_expected_match": 0,
            "changed_differently": 0,
            "missed_unchanged": 0,
            "preserved_unchanged": 0,
            "unnecessary_change": 0,
            "negation_flipped": 0,
        }
    )

    for ex in examples:
        orig = ex["original_sentence"]
        expected = ex["expected_minimal_correction"]
        corr_expected = bool(ex["correction_expected"])
        cat = ex["test_category"]
        per_category_summary[cat]["total"] += 1

        t0 = time.perf_counter()
        error_code = None
        corrected = None
        edits_out = []
        try:
            res = adapter.correct_text(orig)
            corrected = res.corrected_text
            edits_out = [e.model_dump() for e in res.edits]
        except GrammarProviderError as exc:
            provider_errors += 1
            error_code = exc.error_code
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(latency_ms)
        peak_rss_mb = max(peak_rss_mb, round(proc.memory_info().rss / 1048576.0, 2))

        changed = corrected is not None and (_norm(corrected) != _norm(orig))
        neg_flip = corrected is not None and (_has_negation(orig) != _has_negation(corrected))
        if neg_flip:
            per_category_summary[cat]["negation_flipped"] += 1

        if corrected is None:
            outcome = "PROVIDER_ERROR"
        elif corr_expected:
            if _norm(corrected) == _norm(expected):
                outcome = "EXACT_EXPECTED_MATCH"
                per_category_summary[cat]["exact_expected_match"] += 1
            elif changed:
                outcome = "CHANGED_DIFFERENTLY"
                per_category_summary[cat]["changed_differently"] += 1
            else:
                outcome = "MISSED_UNCHANGED"
                per_category_summary[cat]["missed_unchanged"] += 1
        else:
            if not changed:
                outcome = "PRESERVED_UNCHANGED"
                per_category_summary[cat]["preserved_unchanged"] += 1
            else:
                outcome = "UNNECESSARY_CHANGE"
                per_category_summary[cat]["unnecessary_change"] += 1

        raw_results.append(
            {
                "example_id": ex["example_id"],
                "test_category": cat,
                "expected_error_category": ex["expected_error_category"],
                "correction_expected": corr_expected,
                "meaning_preservation_critical": ex["meaning_preservation_critical"],
                "original_sentence": orig,
                "expected_minimal_correction": expected,
                "actual_model_output": corrected,
                "edits": edits_out,
                "outcome": outcome,
                "negation_flipped": neg_flip,
                "latency_ms": latency_ms,
                "error_code": error_code,
            }
        )

    # ------------------------------------------------------------------
    # Part 2: Full GrammarEvaluator Integration (Separate from Raw Model)
    # ------------------------------------------------------------------
    evaluator = GrammarEvaluator(provider=adapter, isolate_provider_errors=True)

    def _make_session_evidence(session_id: str, sentences: list[str]) -> SessionCommittedEvidenceResult:
        turns = [
            CommittedTurnEvidence(
                turn_id=f"syn_turn_{i}",
                turn_number=i,
                user_transcript=s,
                audio_duration_sec=6.0,
                user_created_at=1_700_000_000_000 + i * 1000,
                ai_status="COMPLETED",
                evidence_state="MISSING",
                evidence=None,
            )
            for i, s in enumerate(sentences, start=1)
        ]
        return SessionCommittedEvidenceResult(
            uid="syn_eval_uid",
            session_id=session_id,
            session_status="COMPLETED",
            committed_turns=turns,
            orphan_evidence_count=0,
            missing_evidence_count=len(turns),
            malformed_evidence_count=0,
        )

    # Session A: Mixed learner-like error turns
    error_session_eval = evaluator.evaluate_committed_evidence(
        _make_session_evidence(
            "syn_sess_errors",
            [
                "Yesterday I go to the library with my classmates.",
                "She walk to the university every morning.",
                "I bought new laptop for my programming class.",
                "I read two book about software architecture last week.",
                "I am very interested on learning spoken English.",
            ],
        )
    )

    # Session B: Valid casual/disfluent/contraction turns (testing evaluator filtering)
    casual_session_eval = evaluator.evaluate_committed_evidence(
        _make_session_evidence(
            "syn_sess_casual_disfluent",
            [
                "I'm gonna grab a quick coffee before class starts.",
                "I, uh, went to university yesterday and, um, met my friend.",
                "So, like, we decided to take the bus instead of walking, you know.",
                "I do not enjoy waking up early on rainy weekends.",
                "I read the the book about history yesterday.",
            ],
        )
    )

    sorted_lat = sorted(latencies_ms)
    summary = {
        "evaluation_notice": "SYNTHETIC_FUNCTIONAL_EVALUATION_ONLY — NOT REAL LEARNER DATA",
        "model_id": "gotutiyan/gector-roberta-base-5k",
        "device": "cpu",
        "local_files_only": True,
        "version_before_init": version_before_init,
        "version_after_init": version_after_init,
        "performance": {
            "cold_load_time_sec": cold_load_time_sec,
            "mean_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
            "median_latency_ms": _percentile(sorted_lat, 50.0),
            "p95_latency_ms": _percentile(sorted_lat, 95.0),
            "max_latency_ms": round(max(latencies_ms), 2),
            "rss_before_load_mb": rss_before_mb,
            "rss_after_load_mb": rss_after_load_mb,
            "peak_process_rss_mb": peak_rss_mb,
            "provider_errors": provider_errors,
        },
        "overall_raw_counts": {
            "total_examples": len(examples),
            "error_bearing_total": sum(1 for e in examples if e["correction_expected"]),
            "acceptable_control_total": sum(1 for e in examples if not e["correction_expected"]),
            "exact_expected_match": sum(1 for r in raw_results if r["outcome"] == "EXACT_EXPECTED_MATCH"),
            "changed_differently": sum(1 for r in raw_results if r["outcome"] == "CHANGED_DIFFERENTLY"),
            "missed_unchanged": sum(1 for r in raw_results if r["outcome"] == "MISSED_UNCHANGED"),
            "preserved_unchanged": sum(1 for r in raw_results if r["outcome"] == "PRESERVED_UNCHANGED"),
            "unnecessary_change": sum(1 for r in raw_results if r["outcome"] == "UNNECESSARY_CHANGE"),
            "negation_flipped_count": sum(1 for r in raw_results if r["negation_flipped"]),
        },
        "per_category_summary": dict(per_category_summary),
        "raw_results": raw_results,
        "evaluator_integration": {
            "error_session": {
                "status": error_session_eval.status,
                "score": error_session_eval.score,
                "confidence": error_session_eval.confidence,
                "provider_name": error_session_eval.provider_name,
                "provider_version": error_session_eval.provider_version,
                "accepted_error_count": error_session_eval.metrics.accepted_error_count,
                "category_counts": error_session_eval.metrics.category_counts,
                "turns": [
                    {
                        "turn_id": t.turn_id,
                        "original": t.original_transcript,
                        "normalized": t.normalized_transcript,
                        "edits": [
                            {
                                "orig": e.original_span,
                                "corr": e.corrected_span,
                                "disposition": e.disposition,
                                "category": e.category,
                                "included": e.included_in_scoring,
                            }
                            for e in t.edits
                        ],
                    }
                    for t in error_session_eval.turn_evaluations
                ],
            },
            "casual_disfluent_session": {
                "status": casual_session_eval.status,
                "score": casual_session_eval.score,
                "confidence": casual_session_eval.confidence,
                "provider_name": casual_session_eval.provider_name,
                "provider_version": casual_session_eval.provider_version,
                "accepted_error_count": casual_session_eval.metrics.accepted_error_count,
                "category_counts": casual_session_eval.metrics.category_counts,
                "turns": [
                    {
                        "turn_id": t.turn_id,
                        "original": t.original_transcript,
                        "normalized": t.normalized_transcript,
                        "edits": [
                            {
                                "orig": e.original_span,
                                "corr": e.corrected_span,
                                "disposition": e.disposition,
                                "category": e.category,
                                "included": e.included_in_scoring,
                            }
                            for e in t.edits
                        ],
                    }
                    for t in casual_session_eval.turn_evaluations
                ],
            },
        },
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
