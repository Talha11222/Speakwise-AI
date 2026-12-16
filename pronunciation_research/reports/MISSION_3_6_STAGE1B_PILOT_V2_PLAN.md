# SpeakWise AI — Mission 3.6 Stage 1B: Pilot v2 Plan

**Date:** 2026-12-13  
**Mode:** Preparation only (no training launched).  
**Notebook:** `pronunciation_research/notebooks/mission_3_6_stage1_ctc_readiness.ipynb`  
**Config:** `pronunciation_research/configs/mission_3_6_ctc_training_config.json` (`pilot_v2` section)

---

## 1. Objective

Isolate and resolve the **CTC blank collapse** observed in Stage 1 Pilot v1 (`dev_pilot_per = 1.0000` over 32 optimizer steps) before authorizing full `train-clean-100` training, while keeping the approved `facebook/wav2vec2-base` backbone, 42-token (`39`-phone ARPAbet) vocabulary, and `seed = 42` unchanged.

---

## 2. Controlled Training Configuration (`pilot_v2`)

| Parameter | Pilot v1 | Pilot v2 | Rationale |
|---|---:|---:|---|
| Training utterances | `256` | **`1,024`** | Increases data diversity within the 512–1,024 budget. |
| Dev utterances | `64` | **`64`** | Preserves direct comparison with Pilot v1. |
| Batch size | `8` | **`8`** | Fits T4 16 GB VRAM (~3.9 GB measured). |
| Grad accumulation | `4` | **`2`** | Effective batch `16`; doubles updates per epoch. |
| Epochs | `4` | **`4`** | `math.ceil(128 / 2) = 64` steps/epoch. |
| Total optimizer steps | `32` | **`256`** | `8×` larger optimization budget (within 250–300 target). |
| Learning rate | `3e-5` | **`3e-5`** | **Unchanged intentionally:** isolates step budget as the single variable before changing LR; 10% linear warmup (`26` warmup steps). |

---

## 3. Prediction Diagnostics (`evaluate_dev_diagnostics`)

Computed on every epoch over the 64 `dev-clean` utterances:
- `blank_frame_ratio`: Raw frame-level `ID == 0` count divided by total `out_lens` **before** CTC collapse.
- `unk_frame_ratio`: Raw frame-level `ID == 1` count divided by total `out_lens`.
- `mean_pred_len` & `mean_ref_len`: Mean post-collapse decoded phone length vs. reference phone length.
- `empty_pred_count`: Number of utterances with empty decoded phone sequences.
- `per`: `jiwer.wer(refs, preds)`.
- `examples`: First **5** `{"utt_id", "ref", "pred"}` pairs.

---

## 4. Reproducibility & Fresh-Instantiation Resume Verification

- Epoch 2 saves `pilot_v2_checkpoints/pilot_v2_epoch2.pt` containing:
  - `python_rng_state`, `numpy_rng_state`, `torch_cpu_rng_state`, `torch_cuda_rng_state_all`
  - `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict`
  - `epoch`, `global_step`
- After saving, the live `model`, `optimizer`, `scheduler`, and `scaler` objects are deleted (`del ...`), **freshly instantiated** via `build_training_components()`, restored from disk, and executed for Epochs 3–4.

---

## 5. Provisional Quality Gate (`part_b_gate`)

All 7 checks must pass in `stage1_ctc_pilot_v2_report.json`:
1. `finite_losses`: All epoch losses finite.
2. `loss_decreased`: `epoch_losses[3] < epoch_losses[0]`.
3. `fresh_resume_verified`: Resumed into fresh objects at Epoch 2 and advanced `global_step`.
4. `non_empty_predictions`: `empty_pred_count < 64`.
5. `per_below_provisional_threshold`: `final PER < 0.85`.
6. `per_improved_over_epoch1`: `final PER < epoch 1 PER`.
7. `blank_ratio_below_provisional_threshold`: `final blank_frame_ratio < 0.90`.

*(Note: `PER < 0.85` and `blank_frame_ratio < 0.90` are **provisional diagnostic thresholds** confirming exit from blank collapse, not proof of production-quality recognition.)*
