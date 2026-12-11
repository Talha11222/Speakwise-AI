# SpeakWise AI — Isolated Grammar Baseline Benchmark Harness (Mission 3.4.6A)

> **EXPERIMENTAL BENCHMARK HARNESS ONLY — NOT PRODUCTION CODE.**
> This directory lives outside `backend/app/` and is never imported by the FastAPI backend.
> No model weights or external datasets have been downloaded, and no benchmark results are claimed until an actual run is authorized and executed.

## 1. Directory Structure

```text
benchmarks/grammar_baseline/
├── README.md                          # Methodology, licensing, leakage rules, annotation guidelines
├── requirements-benchmark.txt         # Isolated optional deps (NOT installed into backend/.venv)
├── dataset_schema.py                  # Strict schema for human-verified spoken JSONL & leakage checks
├── offset_converter.py                # Deterministic corrected_text -> 0-based char-offset edits
├── evaluate_benchmark.py              # Reproducible metric & latency/memory evaluation runner
├── data/
│   └── sample_synthetic_format.jsonl  # SYNTHETIC format illustration only (NOT real learner data)
└── tests/
    └── test_grammar_benchmark_harness.py
```

## 2. Dataset Leakage & Split Hygiene

1. **BEA-2019 dev MUST NOT be used as an independent test set for `gotutiyan/gector-roberta-base-5k`:**
   - GECToR checkpoints use BEA-2019 dev for model selection / early stopping. Reporting BEA-2019 dev as an independent test score causes selection bias.
2. **NUCLE vs. CoNLL-2014 topical overlap:**
   - The CoNLL-2014 test set (50 essays, 1,312 sentences) has **zero sentence or author overlap** with NUCLE train, **but** Prompt 1 (half of the test essays) reuses the exact same essay prompt from NUCLE train, whereas Prompt 2 is an unseen prompt.
   - Therefore, CoNLL-2014 may be used only as a **written-English reference benchmark** with this prompt-overlap caveat explicitly noted (and stratified by Prompt 1 vs. Prompt 2 where prompt IDs are available).
3. **Spoken Learner-English Benchmark (Primary Evaluation Set):**
   - Must contain **human-verified reference corrections** (`human_verified=true`).
   - Synthetic examples MUST be explicitly labelled `data_origin="SYNTHETIC_FORMAT_EXAMPLE"` and are **rejected** by `validate_benchmark_split(..., allow_synthetic=False)` for real benchmark runs.
   - All examples MUST include `speaker_id` and `topic_id`. `validate_no_split_leakage()` enforces **zero overlap of `speaker_id`, `topic_id`, or normalized text** across `train`, `validation`, and `test` splits.

## 3. Annotation Guidelines (Human-Verified Spoken Benchmark)

1. **Preserve original Whisper-like transcript verbatim** in `raw_transcript` (including fillers, repetitions, missing punctuation, and lowercase starts).
2. **Valid casual/disfluent speech (`contains_grammar_error=false`):**
   - Do **not** mark informal contractions (`I'm`, `don't`, `gonna`), discourse markers (`like`, `you know`), fillers (`um`, `uh`), or missing ASR commas as grammar errors.
   - Set `reference_corrected_text` to the grammatically clean equivalent of the preprocessed utterance with **zero** `gold_errors`.
3. **Genuine grammatical errors (`contains_grammar_error=true`):**
   - Apply **minimal grammatical edits only** — preserve the learner's vocabulary, register, and intended meaning/polarity.
   - Annotate each genuine error with its category from SpeakWise's 9 internal categories (`SUBJECT_VERB_AGREEMENT`, `VERB_TENSE_FORM`, `ARTICLE_DETERMINER`, `PREPOSITION`, `NOUN_NUMBER`, `PRONOUN`, `WORD_ORDER`, `MISSING_FUNCTION_WORD`, `MORPHOLOGY`).
   - Include a secondary `annotator_id` / `human_verified: true` marker before freezing the test split.

## 4. Licensing & Legal Restrictions (Verified)

| Asset | Code License | Weights / Data License | Commercial Use? |
| :--- | :--- | :--- | :--- |
| `gotutiyan/gector` + `gector-roberta-base-5k` | MIT | **Non-Commercial Purposes Only** | **No** (academic/research only) |
| `vennify/t5-base-grammar-correction` | — | **CC BY-NC-SA 4.0** | **No** |
| BEA-2019 (W&I+LOCNESS) | — | Cambridge Non-Commercial Research License | **No** |
| JFLEG | — | **CC BY-NC-SA 4.0** | **No** |
| CoNLL-2014 / NUCLE | — | NUS Non-Commercial Research License | **No** |
| Self-hosted LanguageTool *(future commercial option)* | LGPL v2.1+ | LGPL v2.1+ (unmodified self-hosted) | **Yes** |

## 5. Evaluation Methodology

`evaluate_benchmark.py` runs each example through SpeakWise's **unchanged** `preprocess_spoken_transcript()` → candidate provider → `GrammarProviderAdapter` → `analyze_turn_correction()` and reports:
- **False-Positive Rate (FPR)** on valid casual/disfluent utterances (`contains_grammar_error=false`).
- **Precision, Recall, and $F_{0.5}$** (precision weighted 2× over recall) on accepted grammatical edits vs. `gold_errors`.
- **Meaning & Negation Preservation Rate:** Percentage of utterances with zero polarity flips and rewrite ratio within `max_rewrite_ratio`.
- **Per-Category Precision / Recall / $F_{0.5}$** across all 9 grammar categories.
- **Latency (P50 / P95 ms per utterance)** and **Peak Python Memory (MB via `tracemalloc`)**.
