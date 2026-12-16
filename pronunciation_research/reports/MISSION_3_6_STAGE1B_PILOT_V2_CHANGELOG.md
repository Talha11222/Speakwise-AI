# SpeakWise AI — Mission 3.6 Stage 1B: Pilot v2 Changelog

**Date:** 2026-12-13  
**Modified Files:**
1. `pronunciation_research/configs/mission_3_6_ctc_training_config.json`
2. `pronunciation_research/notebooks/mission_3_6_stage1_ctc_readiness.ipynb`

---

## 1. Configuration Changes (`mission_3_6_ctc_training_config.json`)

- **Added `pilot_v2` block** (preserving all `model`, `vocabulary`, `audio`, `ctc_training`, `datasets`, and `evaluation` fields untouched):
  - `pilot_train_utterances: 1024`, `pilot_dev_utterances: 64`
  - `per_device_batch_size: 8`, `gradient_accumulation_steps: 2`, `effective_batch_size: 16`, `epochs: 4`, `expected_optimizer_steps: 256`
  - `learning_rate: 3e-5` with explicit `learning_rate_rationale`
  - `provisional_gate_thresholds`: `max_dev_per: 0.85`, `max_blank_frame_ratio: 0.90` with explicit provisional-diagnostic disclaimer.

---

## 2. Notebook Changes (`mission_3_6_stage1_ctc_readiness.ipynb`)

1. **Step-count calculation fix:** Imported `math` and replaced `len(train_loader) // grad_accum` with `math.ceil(len(train_loader) / grad_accum)` so `total_training_steps` matches the actual optimizer-step loop.
2. **Pilot v2 data & schedule:** Switched Part B to read `CFG["pilot_v2"]` (`1,024` train / `64` dev, `grad_accum=2`, `256` steps).
3. **Prediction diagnostics (`evaluate_dev_diagnostics`):** Replaced scalar `evaluate_dev_per` with full diagnostics reporting raw pre-collapse `blank_frame_ratio`, `unk_frame_ratio`, post-collapse `mean_pred_len`, `mean_ref_len`, `empty_pred_count`, `per`, and `5` `(utt_id, ref, pred)` examples per epoch.
4. **Full RNG & fresh-instantiation checkpoint resume:** Added `build_training_components()` factory; saved and restored `python_rng_state`, `numpy_rng_state`, `torch_cpu_rng_state`, and `torch_cuda_rng_state_all`; deleted live objects after Epoch 2 and verified restoration into freshly instantiated `model`, `optimizer`, `scheduler`, and `scaler`.
5. **Quality gate upgrade:** Replaced loss-only `part_b_gate` with 7-check `gate_checks` dict enforcing non-empty predictions, `PER < 0.85`, `PER < epoch 1 PER`, and `blank_frame_ratio < 0.90`, writing output to `stage1_outputs/stage1_ctc_pilot_v2_report.json`.
6. **Validation:** Verified valid JSON and clean `ast.parse` across all 14 notebook cells.
