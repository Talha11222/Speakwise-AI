# SpeakWise AI — Mission 3.6 Stage 1: Part B Controlled CTC Pilot Report

**Date:** 2026-12-13  
**Notebook:** `pronunciation_research/notebooks/mission_3_6_stage1_ctc_readiness.ipynb`  
**Config Source of Truth:** `pronunciation_research/configs/mission_3_6_ctc_training_config.json` (`mission-3.6-ctc-v1-proposal`)  
**Execution Status:** **PENDING COLAB EXECUTION (NOT YET RUN)**

---

## 1. Gate Verdict

| Gate | Verdict | Reason |
|---|---|---|
| **Part B — Controlled `wav2vec2-base` 39-Phone CTC Pilot** | **BLOCKED (Pending Colab Execution)** | Requires Part A `PASS` in Google Colab plus GPU runtime (`torch`, `transformers`, `torchaudio`); no pilot training has been executed yet. |

---

## 2. Implemented Pilot Verification (Notebook Section 4)

The prepared notebook enforces every approved CTC configuration rule:
- **Model & Tokenizer:** `facebook/wav2vec2-base` with `vocab_size=42`, `pad_token_id=0` (CTC blank), `freeze_feature_encoder()`, `gradient_checkpointing_enable()`, `fp16` mixed precision, and fixed `seed=42`.
- **Target & Length Invariants:**
  - Asserts every target ID is strictly in `3..41` (no blank `0`, no `<unk>` `1`, no `|` `2`).
  - Dynamic input padding with `attention_mask=True` and target padding with `label_pad_token_id=-100`.
  - Computes `input_lengths = model._get_feat_extract_output_lengths(attention_mask.sum(-1))` and asserts `input_lengths > target_lengths` for every batch item.
- **Controlled Pilot & Resume Verification:**
  - Trains on `256` usable `train-clean-100` utterances and evaluates `dev_pilot_per` on `64` `dev-clean` utterances for Epochs 1–2.
  - Saves full checkpoint (`model`, `optimizer`, `scheduler`, `scaler`, `torch_rng_state`, `epoch`, `global_step`) to Google Drive (`pilot_checkpoints/pilot_epoch2.pt`), reloads it, and runs Epochs 3–4 to verify training resumes cleanly.
  - Records `gpu_name`, `gpu_total_vram_gb`, `peak_vram_allocated_gb`, `process_rss_mb`, `runtime_sec`, `epoch_losses`, and `dev_pilot_pers` into `stage1_outputs/stage1_ctc_pilot_report.json`.

---

## 3. Measured Results

*Not yet measured — awaiting Colab GPU execution of `mission_3_6_stage1_ctc_readiness.ipynb`.*

| Metric | Measured Value | Pass Criterion |
|---|---|---|
| GPU type & total VRAM | *Pending* | Recorded |
| Peak VRAM allocated (GB) | *Pending* | Recorded |
| Process RSS (MB) & runtime (s) | *Pending* | Recorded |
| CTC loss finite across all steps | *Pending* | `True` |
| Loss decreased (`epoch 4 < epoch 1`) | *Pending* | `True` |
| Checkpoint save & resume verified | *Pending* | `True` |

---

## 4. Recommended Next Action

1. Sync `SpeakWiseAI` to Google Drive (`/content/drive/MyDrive/SpeakWiseAI`).
2. Open `pronunciation_research/notebooks/mission_3_6_stage1_ctc_readiness.ipynb` in Google Colab with a GPU runtime (e.g., T4) and run all cells.
3. Share the generated `stage1_g2p_coverage_report.json` and `stage1_ctc_pilot_report.json` outputs to evaluate the `PASS / FAIL` gates before authorizing full backbone training.
