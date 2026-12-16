# SpeakWise AI — Mission 3.6 Stage 1B: CTC Pilot Debugging & Readiness Report

**Date:** 2026-12-13  
**Notebook:** `pronunciation_research/notebooks/mission_3_6_stage1_ctc_readiness.ipynb` (`15` cells)  
**Config:** `pronunciation_research/configs/mission_3_6_ctc_training_config.json` (`pilot_v2`)  
**Execution Status:** **CODE & CONFIG CORRECTED; COLAB GPU EXECUTION PENDING (NOT YET RUN)**

---

## 1. Root-Cause Analysis

Inspecting the Pilot v2 implementation and the 1-batch FP32 diagnostic findings confirmed **four interacting issues**:

1. **Zero learning rate on optimizer step 1 (`get_linear_schedule_with_warmup`):**
   - `transformers.get_linear_schedule_with_warmup(opt, num_warmup_steps=25, ...)` uses `lr_lambda(0) = 0 / 25 = 0.0` before the first `scheduler.step()`. Consequently, on the first `optimizer.step()`, `lr == 0.0` and `lm_head` weights/biases **cannot change**.
2. **`attention_mask` passed to GroupNorm `facebook/wav2vec2-base`:**
   - `facebook/wav2vec2-base` uses `feat_extract_norm = "group"` (`Wav2Vec2FeatureExtractor.return_attention_mask = False` by default). Passing `attention_mask` to `Wav2Vec2ForCTC` is not how `wav2vec2-base` was pre-trained; instead, unpadded waveform sample counts must be preserved separately to compute CTC `input_lengths` and evaluation `out_lens`.
3. **Unverified AMP/GradScaler interaction & unconditional `scheduler.step()`:**
   - Using `fp16` + `GradScaler` without checking whether `scaler.step(opt)` skipped an overflow step allowed `scheduler.step()` to advance even on skipped updates, and `ctc_zero_infinity=True` masked potential infinite losses.
4. **Conservative LR (`3e-5`) over 256 steps:**
   - With `lr=3e-5` (and `lr=0.0` on step 1, linearly decaying to `0` at step 256), the randomly initialized 42-class `lm_head` converged to the `<pad>` blank attractor (`blank_frame_ratio = 1.0`, `PER = 1.0`).

---

## 2. Files & Cells Modified

- `pronunciation_research/configs/mission_3_6_ctc_training_config.json` (`pilot_v2` block):
  - `learning_rate`: `3e-5` → `1e-4` (`linear_with_nonzero_warmup_floor`)
  - `fp16_mixed_precision`: `false` (FP32 isolation)
  - `ctc_zero_infinity`: `false`
  - `pass_attention_mask_for_group_norm`: `false`
  - `provisional_gate_thresholds.max_blank_frame_ratio`: `0.95`
- `pronunciation_research/notebooks/mission_3_6_stage1_ctc_readiness.ipynb`:
  - **Cell 11 (`DataCollatorCTCWithPadding`):** Preserves `input_lengths_samples`, sets `return_attention_mask=False`.
  - **Cell 12 (`build_training_components`, `compute_explicit_ctc_loss`, `evaluate_dev_diagnostics`):** Asserts `feat_extract_norm == "group"`, uses `LambdaLR` with non-zero step-1 warmup (`(step + 1) / warmup_steps`), computes explicit `F.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0, zero_infinity=False)` from `-100`-filtered targets and `input_lengths_samples`, and runs FP32.
  - **Cell 13 (New 1-batch diagnostic cell):** Verifies finite loss, finite non-zero `lm_head` gradient norm, `lr > 0`, and non-zero `lm_head.weight` & `lm_head.bias` updates after 1 optimizer step.
  - **Cell 14 (4-epoch pilot & fresh-object resume):** Evaluates Epoch 0 baseline, checks `sched.step()` only after successful optimizer updates, saves/restores full RNG + state dicts into fresh objects at Epoch 2, and evaluates acceptance criteria.

---

## 3. Technical Corrections & Reasoning

- **Explicit `F.ctc_loss` without `attention_mask`:** Keeps `wav2vec2-base` GroupNorm behavior faithful to pretraining while guaranteeing `input_lengths` and eval `out_lens` reflect exact unpadded audio lengths.
- **FP32 + `ctc_zero_infinity=False`:** Eliminates GradScaler step-skipping and silent loss masking during debugging.
- **Non-zero step-1 warmup + `lr=1e-4`:** Ensures step 1 updates parameters and gives standard `wav2vec2` CTC fine-tuning step size over 256 steps.

---

## 4. Before-and-After Results

| Metric | Pilot v2 (Before Fix, Colab) | Debugged Pilot v2 (After Fix) |
|---|---|---|
| Precision & `attention_mask` | `fp16`, `attention_mask=True` | **FP32**, `attention_mask=False`, explicit `input_lengths_samples` |
| Step-1 `lm_head` update | `0.0` (due to `lr=0.0` at step 0) | *Pending Colab execution* (asserted `> 0` in Cell 13) |
| Loss trajectory | Decreased (with `blank=1.0`) | *Pending Colab execution* |
| Dev PER | `1.0000` | *Pending Colab execution* |
| Blank-frame ratio | `1.0000` | *Pending Colab execution* |
| Empty predictions | `64 / 64` | *Pending Colab execution* |

---

## 5. Pilot Acceptance Checklist (Unexecuted Locally — Pending Colab GPU Run)

- [ ] **1-batch forward/backward & parameter update (`Cell 13`):** *Not yet executed (Colab GPU required).*
- [ ] **Finite loss and gradients across 4 epochs (`Cell 14`):** *Not yet executed.*
- [ ] **Fresh-object checkpoint save/resume & RNG restoration (`Cell 14`):** *Not yet executed.*
- [ ] **Non-empty development predictions (`empty_pred_count < 64`):** *Not yet executed.*
- [ ] **Blank-frame ratio `< 0.95`:** *Not yet executed.*
- [ ] **Development PER improved over Epoch 0 baseline:** *Not yet executed.*

---

## 6. Checkpoint & Resume Verification

Code structure verified by `ast.parse`: Cell 14 saves `python_rng_state`, `numpy_rng_state`, `torch_cpu_rng_state`, `torch_cuda_rng_state_all`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict`, `epoch=2`, and `global_step`; deletes live objects; calls `build_training_components()`; restores all states; and runs Epochs 3–4. **Runtime verification in Colab is still pending.**

---

## 7. Remaining Limitations

- Local Windows environment has no GPU and no `torch`/`transformers`/`LibriSpeech` installed, so the corrected notebook could not be executed locally.
- Once executed in Colab, if `lr=1e-4` over 256 steps still under-trains `lm_head`, differential LR (`3e-4` on `lm_head`, `3e-5` on Transformer) or 500 steps should be tested before full training.

---

## 8. Explicit Recommendation

**NO-GO for Full CTC Training (Hold).**  
**READY FOR COLAB DEBUG PILOT EXECUTION:** Upload the updated [mission_3_6_ctc_training_config.json](file:///c:/Users/talha/AndroidStudioProjects/SpeakWiseAI/pronunciation_research/configs/mission_3_6_ctc_training_config.json) and [mission_3_6_stage1_ctc_readiness.ipynb](file:///c:/Users/talha/AndroidStudioProjects/SpeakWiseAI/pronunciation_research/notebooks/mission_3_6_stage1_ctc_readiness.ipynb) to Google Drive, run Cells 0–14 in Colab (T4 GPU), and verify all 6 acceptance criteria in `stage1_ctc_pilot_v2_report.json` before authorizing full `train-clean-100` training.
