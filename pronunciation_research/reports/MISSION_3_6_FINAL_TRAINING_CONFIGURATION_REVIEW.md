# SpeakWise AI — Mission 3.6: Final CTC Training-Configuration & Feasibility Review

**Date:** 2026-12-11  
**Stage:** Consolidated Review & Training Configuration (No training launched, no weights/datasets downloaded, no backend/Android code modified)  
**Machine-Readable Config:** `pronunciation_research/configs/mission_3_6_ctc_training_config.json`

---

## 1. Executive Summary

This review audits the prepared L2-ARCTIC v5.0 Task B datasets, reconciles the `1,112` vs. `1,113` accented-deviation count, establishes the 42-token (`39` ARPAbet + `3` special tokens) CTC vocabulary, checks local LibriSpeech/CMUdict/G2P availability, and finalizes the `facebook/wav2vec2-base` + 39-phone CTC training configuration for Google Colab and eventual SpeakWise backend CPU deployment.

**Key verdicts:**
- **1,112 vs. 1,113 Discrepancy:** **Resolved (`1,113` is exact and correct).** The `+1` comes from approved override `OVR-04` (`SVBI/annotation/arctic_a0365.TextGrid`, interval `12`, `V,V8,s` → `V,V*,s`), which converted an unmapped keyboard typo into a valid same-phone accented substitution after the earlier audit ran.
- **Task B Dataset Integrity:** **PASS.** Spot-checking 18 records across `scenario_a`, `scenario_b`, and `suitcase` confirmed 100% exact interval traceability to the source TextGrids; all 8 overrides, 2 unresolved exclusions, 12/6/6 & 10/6/6 splits, and dual evaluation views are intact.
- **Pronunciation-Target Coverage (LibriSpeech `train-clean-100`):** **NOT YET MEASURED.** Neither LibriSpeech `train-clean-100` nor `cmudict`/`g2p_en`/`torch`/`transformers` are present in the local Python environment. Coverage measurement is gated as the mandatory first step in Colab Stage 1 before CTC optimization starts.
- **Colab Training & Backend Deployment Feasibility:** **FEASIBLE (Colab GPU for training; backend CPU inference requires latency/concurrency validation).**
- **Final Recommendation:** **CONDITIONAL GO** — ready to begin **Stage 1 in Google Colab** (LibriSpeech `train-clean-100` empirical G2P target-coverage audit + `wav2vec2-base` 39-phone CTC backbone training), subject to explicit user authorization.

---

## 2. Discrepancy Reconciliation (`1,112` vs. `1,113`)

Direct inspection of `pronunciation_research/datasets/l2_arctic/processed/scenario_a/*.jsonl`, `override_and_exclusion_audit.json`, and the source TextGrids establishes **why `1,113` is exact**:

1. **Earlier audit (`1,112`):** Counted same-phone `*` substitutions *before* applying the 8 keyboard-anomaly overrides. At that time, `SVBI/annotation/arctic_a0365.TextGrid` interval `12` had raw label `V,V8,s` (`8` instead of Shift+`8` `*`), so it was counted among the 10 unmapped anomalies rather than among same-phone `*` deviations.
2. **Prepared Scenario A (`1,113`):** Applied approved override **`OVR-04`**:
   - **Speaker / L1 / Partition:** `SVBI` (Hindi, Female, **Train**)
   - **Utterance / Interval:** `arctic_a0365` (`SVBI/annotation/arctic_a0365.TextGrid`), interval index **`12`** (`[0.97, 1.00]` s, word `even`, `IPA` tier `v,v*,s`)
   - **Raw label:** `V,V8,s` → **Interpreted:** `V,V*,s`
   - **Normalized record:** `norm_cpl="V"`, `norm_ppl="V"`, `is_accented=True`, `is_same_phone_after_norm=True`, `is_accent_only_deviation=True`, `error_type="substitution"`, `phonemic_only_error_type="correct"`.
3. **Exact partition breakdown:**
   - **Train:** `859` (pre-override) `+ 1` (`OVR-04`) = **`860`** (`7,350 - 6,490 = 860`)
   - **Validation:** **`199`** (`3,549 - 3,350 = 199`)
   - **Test:** **`54`** (`3,199 - 3,145 = 54`)
   - **Total:** **`1,113`** (`14,098 - 12,985 = 1,113`)
4. **Stress-only same-phone substitutions (`3` intervals):** `LXC/arctic_a0013` (`IY1,IY0,s`, Train), `TLV/arctic_a0101` (`AH1,AH0,s`, Test), and `TNI/arctic_a0115` (`ER1, ER0,s`, Test) have `is_accent_only_deviation=False` and remain `"substitution"` in both views.

**Conclusion:** Do **not** alter the prepared dataset; **`1,113`** is the mathematically consistent count.

---

## 3. Dataset Integrity Audit (Task B)

Verified directly against `prepare_l2_arctic_task_b.py`, `validate_l2_arctic_task_b.py`, `processed/dataset_metadata.json`, `processed/override_and_exclusion_audit.json`, and the JSONL/manifest files:

1. **Source preservation & traceability:** 18 randomly sampled records across `scenario_a`, `scenario_b`, and `suitcase` matched their source TextGrid intervals (`raw_label`, `xmin_sec`, `xmax_sec`) 100% identically.
2. **Pre-normalization `error_type`:** Derived directly from the raw tag before normalization (`360` substitutions with `*` where `norm_cpl != norm_ppl`, `1,113` accent-only substitutions, and `3` stress-only substitutions all preserve `error_type="substitution"`).
3. **Overrides & exclusions:** Exactly `8` overrides (`OVR-01`..`OVR-08`) applied by exact `(source_file, raw_label)` key; `normalize_single_phone('D_')` raises `ValueError` (no blanket regex stripping). Both `ERMS/arctic_a0097` (`Y_`) and `HJK/arctic_a0104` (`Z_`) have `review_status="excluded_unresolved"`, `norm_cpl=None`, `norm_ppl=None`.
4. **Splits & leakage:** Scenario A (`12/6/6` speakers, `3,599` utts), Scenario B (`12/6/6` speakers, `184/59/57` disjoint prompts, `1,443` included + `2,156` excluded), and Suitcase (`10/6/6` speakers, `22` recordings) have zero speaker overlap, zero Scenario B prompt overlap, and isolated Test partitions.

---

## 4. Final 39-Phone Inventory & CTC Vocabulary Mapping

### 4.1 Special Tokens (IDs `0–2`)

| Token | ID | Role |
|---|---:|---|
| `<pad>` | `0` | **CTC blank token** (`blank=0`) and batch padding token. **Distinct from silence.** |
| `<unk>` | `1` | Fallback for unexpected symbols (not expected in clean targets). |
| `\|` | `2` | Optional word-boundary delimiter token. |

### 4.2 39-Phone ARPAbet Inventory (IDs `3–41`, Total `vocab_size = 42`)

- **15 Vowels (`[012]` stress stripped for acoustic class; stress preserved in metadata):**
  `AA:3, AE:4, AH:5, AO:6, AW:7, AY:8, EH:13, ER:14, EY:15, IH:19, IY:20, OW:27, OY:28, UH:35, UW:36`
- **24 Consonants:**
  `B:9, CH:10, D:11, DH:12, F:16, G:17, HH:18, JH:21, K:22, L:23, M:24, N:25, NG:26, P:29, R:30, S:31, SH:32, T:33, TH:34, V:37, W:38, Y:39, Z:40, ZH:41`
  *(Alphabetical order in config: `AA=3 .. ZH=41`.)*

### 4.3 Normalization Rules & Unmapped Tokens

- **Rules (`l2arctic-arpabet39-v1`):** (1) Strip outer/comma whitespace; (2) Case-normalize phone & S/D/I flags; (3) Strip `[012]` stress digits into `cpl_stress`/`ppl_stress`; (4) Collapse `AX`/`AX0` → `AH` (justified: standard CMUdict 39-phone convention; affects `1` read `CPL` / `283` `PPL` and `10` Suitcase `CPL` / `65` `PPL`); (5) Extract `*` into `is_accented`; (6) Retain `ERR` as unidentifiable perceived-phone marker (`269` read, `4` Suitcase); (7) Separate silence tokens (`SIL`, `SP`, `SPN`, `EMPTY`) from the 39 CTC speech classes and from `<pad>` blank.
- **Cannot be safely mapped (excluded):** `ERMS/arctic_a0097` (`Y_`) and `HJK/arctic_a0104` (`Z_`) due to `IPA`-tier substitution conflicts.

---

## 5. G2P / CMUdict Coverage Findings (Missing-Resource Status)

- **Local inspection result:**
  - `pronunciation_research/datasets/` contains only `l2_arctic` and `speechocean762`. **LibriSpeech `train-clean-100` is NOT present locally.**
  - Active Python environment has **none** of `torch`, `torchaudio`, `transformers`, `cmudict`, `g2p_en`, `phonemizer`, `nltk`, `datasets`, or `librosa` installed.
- **Measured vs. unmeasured:** **0% measured locally** for LibriSpeech `train-clean-100` target coverage. No coverage numbers are guessed.
- **Mandatory Stage 1 coverage-measurement procedure (in Colab before CTC training):**
  1. Download/stream `LibriSpeech train-clean-100` (`*.trans.txt` + audio).
  2. Normalize words (uppercase, strip punctuation except internal apostrophes).
  3. Look up primary unnumbered entry in `cmudict`; fall back to `g2p_en` for OOV words; strip `[012]` stress digits (collapsing any `AX` → `AH`).
  4. Reject utterances with unmappable tokens, duration `< 0.3 s` or `> 20.0 s`, or `len(phones) + repeats >= T_frames`.
  5. Log exact `total_words`, `cmudict_covered`, `g2p_covered`, `unresolved_words`, `total_phone_targets`, `% usable words`, and `% excluded utterances`.

---

## 6. Recommended Acoustic Architecture (`wav2vec2-base` + 39-Phone CTC)

1. **Encoder:** `facebook/wav2vec2-base` (Apache 2.0, 7-layer CNN stride `320` = 20 ms / 50 Hz + 12 Transformer blocks, `hidden_size=768`, `~94.4M` parameters).
2. **CTC Head:** Linear layer `nn.Linear(768, 42)` (`vocab_size = 42`), total `~94.43M` params.
3. **Audio & Resampling:** 16 kHz, mono, 16-bit PCM. L2-ARCTIC (44.1 kHz) **must** be resampled to 16 kHz; SpeechOcean762 and LibriSpeech are natively 16 kHz.
4. **CTC Loss & Batching:** `nn.CTCLoss(blank=0, zero_infinity=True, reduction="mean")`, dynamic padding per batch with `attention_mask`, `freeze_feature_extractor=True` (CNN stays frozen; Transformer layers fine-tuned).
5. **Alignment & Candidate Acoustic Features:** Log-space Viterbi forced alignment over blank-interleaved canonical phones extracts per-phone span `[t_start, t_end]`, peak/mean non-blank log-posterior margin, phone duration ratio, and pooled 768-dim hidden states.
6. **Technical boundary:** CTC posterior margin is a **candidate acoustic feature**, **not** a validated classical HMM-DNN GOP score until empirically calibrated on SpeechOcean762 `new_val_20`.
7. **Strict Task Separation:** **Task A (SpeechOcean762)** predicts human quality ratings (`0–2` / `0–10`); **Task B (L2-ARCTIC)** detects S/D/I phoneme errors. Their labels and scores are never merged.

---

## 7. Training Configuration & Evaluation Protocol

Full machine-readable specification: `pronunciation_research/configs/mission_3_6_ctc_training_config.json` (all proposed hyperparameters explicitly marked `_proposed`).

- **Stage 1 (CTC Backbone):** LibriSpeech `train-clean-100` (with official `dev-clean` for PER early stopping), `AdamW` (`lr=3e-5`, linear warmup 10%), effective batch size `32` (`8 × 4` grad accum), `fp16=True`, `gradient_checkpointing=True`, `seed=42`, early stopping patience `3` on `val_per`.
- **Official Test Isolation:** SpeechOcean762 `official_test_125` and L2-ARCTIC Scenario A/B/Suitcase `test` partitions are **never** touched during training, checkpoint selection, or hyperparameter tuning.
- **Task B Metrics:** Per-class P/R/F1 (`correct`, `s`, `d`, `a`), Macro-F1, confusion matrix, binary error detection F1/ROC-AUC, separate **All-errors** vs. **Phonemic-only** reporting, and per-L1 breakdown (with `N=4` speakers/L1 caveat; Hindi-L1 ≠ Pakistani/Urdu-L1).
- **Task A Metrics:** MAE, RMSE, Pearson `r`, Spearman `ρ` on `accuracy`, `prosodic`, `total`, speaker-level correlation, and A1 vs. A2 vs. A3 comparison (word stress kept diagnostic-only).

---

## 8. Google Colab Training Feasibility & Backend Deployment Feasibility

*(All Colab and runtime numbers below are **estimates**; none were measured in a live Colab session.)*

### 8.1 Google Colab Training Feasibility

- **Suitable Runtimes:** Free-tier **T4 (16 GB VRAM)** is sufficient for all proposed configurations; Paid **L4 (24 GB)** or **A100 (40 GB)** improves throughput on `train-clean-100` but is not strictly required. (Available GPU depends on the user's Colab session allocation.)
- **Estimated VRAM (batch size 8, max 20 s audio, dynamic padding):**
  - Frozen encoder + CTC head / feature caching: **`~3–4 GB` VRAM** (fast initial sanity check, ~1–2 hrs for 15 epochs on cached features, but frozen self-supervised features are weaker for fine phoneme discrimination than partial/full Transformer tuning).
  - Partial encoder fine-tuning (top 4–6 Transformer layers): **`~6–8 GB` VRAM** with `fp16` + gradient checkpointing.
  - Full `wav2vec2-base` Transformer fine-tuning (CNN frozen, all 12 Transformer blocks trainable): **`~9–12 GB` VRAM** with `fp16=True`, `gradient_checkpointing=True`, `batch_size=8`, `grad_accum=4` — fits comfortably inside a 16 GB T4.
- **Recommended initial strategy:** Start with a **frozen-encoder sanity check** (1–2 epochs on `dev-clean` / small subset to verify CTC loss convergence and 42-token alignment), then run **full Transformer fine-tuning** (`fp16` + gradient checkpointing + dynamic padding) for the Stage 1 CTC backbone.
- **Storage & Persistence:**
  - **Ephemeral `/content` SSD (`~70–100 GB`):** Extracted LibriSpeech `train-clean-100` (~6.3 GB tar → ~12–15 GB extracted) and temporary audio caches.
  - **Persistent Google Drive (`~2–5 GB`):** Frozen manifests, `mission_3_6_ctc_training_config.json`, training logs, and **per-epoch resumable checkpoints** (`model + optimizer + scheduler + RNG state`) so Colab disconnects/timeouts never lose completed epochs.

### 8.2 Separate Deployment Consideration (SpeakWise Backend CPU Inference)

- **Path:** Trained model runs on the SpeakWise Python FastAPI backend (not on Android).
- **Estimated Footprint:** `~360 MB` FP32 weights (`~90–100 MB` if INT8 quantized later), adding an estimated `~400–480 MB` RSS on top of the measured `~758–765 MB` GECToR backend RSS (`~1.15–1.25 GB` combined).
- **Concurrency & Latency Risk:** CPU inference on Ryzen 5 7430U is estimated at `~0.4–1.2 s` per 5–10 s turn (`torch.set_num_threads(4)`), which is why **bounded single-worker async queueing** is mandatory so conversational STT latency is never blocked. Real CPU latency and RSS must be benchmarked after Stage 1 produces a checkpoint.

---

## 9. SpeakWise Integration Feasibility Review

- **Existing constraint verified in `backend/app/services/firestore_evidence_service.py`:** `save_turn_evidence()` protects committed `COMPLETED`/`PARTIAL` `turn_evidence` documents (`PRESERVED_COMMITTED`, `written=False`) and raises `SessionClosedError` if `session_status == "COMPLETED"` and existing evidence is not `"FAILED"`.
- **Impact:** The async pronunciation worker **cannot** call `save_turn_evidence()` because fluency evidence is already written synchronously during `POST /api/v1/stt/transcribe`.
- **Required backend change (deferred to future integration stage):** Implement a dedicated transactional `merge_pronunciation_evidence()` that verifies dual ownership, checks `pronunciation_evidence.extraction_status` independently, writes only `pronunciation_evidence` + `updated_at`, and records `FAILED` / `SKIPPED_QUEUE_FULL` cleanly when the bounded in-memory queue (`maxsize=8`) drops or fails an item. `AssessmentPipelineRunner` must treat pronunciation as an independent dimension (`UNAVAILABLE` / `LOW_CONFIDENCE` when missing) without blocking Fluency or Grammar.

---

## 10. Risks, Outstanding Prerequisites & Final Recommendation

- **Key Risks:** (1) Unmeasured LibriSpeech-100h CMUdict/G2P coverage; (2) L1/domain shift (Mandarin read speech & 6 non-Pakistani L1s → Pakistani/Urdu-L1 spontaneous speech); (3) Whisper substitution masking in free-form conversation; (4) Colab session disconnects; (5) Backend CPU memory/latency under concurrent Fluency + GECToR + wav2vec2 load.
- **Outstanding Prerequisites:** (1) User authorization to run Stage 1 in Google Colab; (2) Empirical LibriSpeech `train-clean-100` G2P target-coverage audit; (3) Explicit sign-off on `mission_3_6_ctc_training_config.json`.
- **Final Recommendation:** **CONDITIONAL GO** — Proceed to **Stage 1 in Google Colab** (LibriSpeech `train-clean-100` empirical G2P coverage measurement followed by `wav2vec2-base` 39-phone CTC training) once explicitly authorized by the user.
