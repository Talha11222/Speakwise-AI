# SpeakWise AI — Mission 3.6 Stage 1 Diagnostic Audit Report

**Date:** 2026-12-13  
**Mode:** Strictly read-only inspection of `pronunciation_research/notebooks/mission_3_6_stage1_ctc_readiness.ipynb` and `pronunciation_research/configs/mission_3_6_ctc_training_config.json` (no code, notebook, config, or dataset files modified; no training launched).  
**Note on local artifacts:** `pronunciation_research/stage1_outputs/` is not present locally (Colab outputs remain on Google Drive); all findings below are grounded in the exact notebook source, configuration JSON, and the user-reported Colab Stage 1 results.

---

## 1. Executive Summary

- **Part A (G2P Coverage):** Genuine **PASS** (`28,538` usable `train-clean-100` utterances, `2,642` usable `dev-clean` utterances, `100%` word coverage, `0` unresolved words, all `39` ARPAbet phones covered).
- **Part B (Controlled CTC Pilot):** **TECHNICAL INFRASTRUCTURE PASS, MODEL-LEARNING GATE FAIL / INCOMPLETE.** While `part_b_gate` returned `PASS` (finite CTC loss `13.4320 → 5.0028`, checkpoint saved/resumed, T4 VRAM `3.877 GB`, runtime `101.17 s`), **`dev_pilot_per = 1.0000` in Epochs 2–4 indicates CTC blank collapse** (predicting `<pad>` blank ID `0` on ~100% of frames), caused by an under-sized pilot optimization budget (`32` total optimizer steps) and a gate criterion that did not verify non-blank emission or PER improvement.
- **Recommendation for Full CTC Training:** **NO-GO (Hold)** until a short, corrected **Stage 1B Pilot (v2)** confirms the model exits the CTC blank-collapse regime (`dev_pilot_per < 0.85` and `blank_frame_ratio < 0.90`).

---

## 2. Verification of Investigation Points (1–8)

| # | Area | Status | Evidence & File/Line References |
|---|---|---|---|
| 1 | **CTC blank & vocabulary IDs** | **VERIFIED OK** | `mission_3_6_ctc_training_config.json` L22–44 (`vocab_size=42`, `<pad>=0` blank, `<unk>=1`, `|=2`, 39 ARPAbet `3..41`); notebook L359 asserts `3 <= lid <= 41`; L399–400 sets `vocab_size=42, pad_token_id=0`. |
| 2 | **Target sequences & output lengths** | **VERIFIED OK** | `DataCollatorCTCWithPadding` (L377–382) pads `labels` with `-100`; L476–478 asserts `input_lengths = model._get_feat_extract_output_lengths(attention_mask.sum(-1)) > (labels != -100).sum(-1)`. |
| 3 | **Attention masks & padded audio** | **VERIFIED OK** | `feature_extractor.pad(..., padding=True, return_attention_mask=True)` (L371–376); `attention_mask` passed to `model(...)` in both training (L481) and eval (L433). |
| 4 | **Greedy CTC decoding** | **VERIFIED OK** | L437–444 collapses consecutive identical IDs (`p != prev`) and drops blank (`p != 0`), preserving repeated phones separated by blank. |
| 5 | **PER & edit distance (`jiwer.wer`)** | **VERIFIED OK (with empty-pred behavior)** | L445–448 joins space-separated phone tokens and calls `jiwer.wer(refs, preds)`. When `collapsed == []` (100% blank predictions), `jiwer.wer` returns **`1.0000`** (`100%` deletions). |
| 6 | **Model predictions (`blank` vs `<unk>` vs phones)** | **CONFIRMED GAP (Blank Collapse Inferred)** | `evaluate_dev_per()` (L425–448) does **not** log `blank_frame_ratio`, `unk`/`|` emission rates, or sample decoded strings. However, `PER = 0.9992 → 1.0000` paired with CTC loss dropping `13.43 → 5.00` is the signature of **CTC blank collapse** (driving `P(blank)` near `1.0` to minimize initial uniform-logit CTC loss). |
| 7 | **Meaningfulness of loss `13.43 → 5.00`** | **CONFIRMED ISSUE** | With `256` utterances, `batch_size=8`, `grad_accum=4`, there are only **8 optimizer steps/epoch (32 steps total)**, with `lr=3e-5` decaying to `0` at step 32. The `13.43 → 5.00` drop reflects the randomly initialized `lm_head` learning the prior `P(blank) ≈ 0.9` rather than phonetic alignment; 32 steps is far too short to escape the CTC blank plateau. |
| 8 | **Checkpoint save/resume** | **PARTIAL / CONFIRMED BUG** | Model, optimizer, scheduler, and scaler state dicts were saved/loaded (L502–520), and `global_step` continued `16 → 32`. **Bugs:** (a) `torch_rng_state` was saved (L509) but **never restored** (`torch.set_rng_state` missing), and CUDA/NumPy/Python RNG states were not saved; (b) objects were reloaded in-place into live variables rather than freshly instantiated objects, so clean-restart equivalence was not proven. |

---

## 3. Confirmed Issues (With File & Line References)

1. **Pilot optimization budget too small & LR decays to zero at step 32 (`mission_3_6_stage1_ctc_readiness.ipynb` L336, L419–421):**
   - `PILOT_TRAIN_N = 256` with `effective_batch_size = 32` yields only `8` updates/epoch (`32` total steps). `wav2vec2-base` CTC heads typically require several hundred gradient steps (and higher head LR or frozen-encoder warmup) to break out of blank collapse.
2. **Gate criterion `part_b_gate` ignores PER and blank collapse (`mission_3_6_stage1_ctc_readiness.ipynb` L531):**
   - `part_b_gate = "PASS" if (all(np.isfinite(epoch_losses)) and loss_decreased and resume_ok) else "FAIL"` passed despite `dev_pilot_per = 1.0000`.
3. **Zero prediction-distribution diagnostics (`mission_3_6_stage1_ctc_readiness.ipynb` L425–448):**
   - No logging of `blank_frame_ratio`, `unk_or_delimiter_ratio`, mean predicted phone length, or sample `(ref, pred)` pairs.
4. **Incomplete checkpoint-resume verification (`mission_3_6_stage1_ctc_readiness.ipynb` L509, L514–520):**
   - `torch_rng_state` saved without `torch.set_rng_state(...)`, CUDA RNG state omitted, and resume tested in-place rather than on a freshly constructed `model`/`optimizer`/`scheduler`.
5. **Minor step-count rounding bug for full training (`mission_3_6_stage1_ctc_readiness.ipynb` L420):**
   - `steps_per_epoch = max(1, len(train_loader) // grad_accum)` uses floor division `//` instead of `math.ceil(len(train_loader) / grad_accum)`, which will undercount `num_training_steps` on `28,538` utterances.

---

## 4. Potential Issues Requiring Additional Experiments

1. **Optimal CTC learning rate & head warmup:** `lr = 3e-5` across both Transformer and random `lm_head` may be too conservative for the new `lm_head` over short runs; test whether `lr = 1e-4` (or `3e-4` on `lm_head` / `3e-5` on Transformer) breaks blank collapse faster without instability.
2. **`lm_head` weight/bias initialization:** Inspect whether initializing blank bias slightly negative (or zero-mean head) accelerates non-blank phone emission.
3. **Overfit sanity check:** Verify on `32–64` utterances (`batch_size=8`, `grad_accum=1`, `~200–300` steps) that the model can drive training PER `< 0.20` before scaling to `train-clean-100`.

---

## 5. Ranked Corrective Actions

1. **[P0 — Blocker] Run a 250-step CTC Learning-Verification Pilot (v2):**
   - Use `512–1,024` `train-clean-100` utterances with `batch_size=8`, `grad_accum=1` (or `2`) for `~250–300` optimizer steps (keeping `fp16`, `gradient_checkpointing`, and `seed=42`).
   - Log `blank_frame_ratio`, `unk_or_delimiter_ratio`, `mean_pred_len`, and 3 sample `(ref, pred)` phone sequences per epoch.
2. **[P0 — Blocker] Tighten `part_b_gate`:**
   - Require `dev_pilot_per < 0.85` (meaningful phone decoding beyond blank collapse) and `blank_frame_ratio < 0.90` in addition to finite decreasing loss and resume verification.
3. **[P1 — High] Fix checkpoint resume & RNG restoration:**
   - Save and restore `random`, `numpy`, `torch`, and `torch.cuda` RNG states, and verify resume into a **freshly instantiated** `Wav2Vec2ForCTC` + `AdamW` + `scheduler` + `GradScaler`.
4. **[P2 — Medium] Fix `steps_per_epoch` ceiling division:**
   - Replace `len(train_loader) // grad_accum` with `math.ceil(len(train_loader) / grad_accum)` before full `train-clean-100` training.

---

## 6. Final Recommendation for Full CTC Training

**NO-GO (Hold Full Training).**

Part A (`train-clean-100` G2P coverage) is **approved and verified**, and the Colab T4 memory/pipeline mechanics are **verified (`3.877 GB` VRAM)**. However, because the 32-step pilot ended in **100% blank-token predictions (`dev_pilot_per = 1.0000`)**, launching a multi-hour full `train-clean-100` run now risks wasting Colab GPU quota on a suboptimal LR/head-warmup setup. Run the P0 ~250-step Pilot v2 with blank-ratio and sample-prediction logging first; once `dev_pilot_per < 0.85` is observed, authorize full `train-clean-100` training.
