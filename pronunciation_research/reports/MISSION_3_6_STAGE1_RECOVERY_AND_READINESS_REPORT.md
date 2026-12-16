# SpeakWise AI — Mission 3.6 Stage 1: Notebook Recovery, Optimization & Execution Readiness Report

**Date:** 2026-12-13  
**Updated Notebook:** `pronunciation_research/notebooks/mission_3_6_stage1_ctc_readiness.ipynb` (`15` cells)  
**Config:** `pronunciation_research/configs/mission_3_6_ctc_training_config.json`  
**Status:** Locally validated; Colab GPU execution pending.

---

## 1. Inspection Findings & Original Bottleneck Root Cause

Inspecting the prior notebook and environment established the exact causes of the ~20–25 minute delays and repeated re-runs:

1. **No persistent dataset directory or reusable per-utterance manifest:**
   - `OUTPUT_DIR` (`DRIVE_PROJECT_DIR / "pronunciation_research/stage1_outputs"`) resolved to persistent Google Drive, **but `LOCAL_DATA_DIR` pointed to ephemeral `/content/librispeech_data`**. Any Colab runtime disconnect wiped the extracted LibriSpeech files.
   - `stage1_g2p_coverage_report.json` from the earlier run stored only **summary counts**, not the per-utterance `train_usable` / `dev_usable` manifests (`utt_id`, `rel_audio_path`, `duration_sec`, `phones`, `label_ids`) needed by Part B.
2. **Sequential I/O & repeated metadata/G2P work:**
   - Calling `sf.info()` sequentially on `31,242` `.flac` files (`28,539 + 2,703`), especially over Google Drive FUSE (`~50–100 ms` per RPC) or fresh extractions, plus recomputing `g2p_en` on OOV words from an empty `word_cache` on every restart, drove audit runtime to ~20–25 minutes.
3. **Previous Pilot v2 failure (treated as FAILED, not passed):**
   - `PER = 1.0`, `blank_frame_ratio = 1.0`, `mean_pred_len = 0.0` across 256 steps due to: (a) `get_linear_schedule_with_warmup` giving `lr = 0.0` on step 1, (b) `attention_mask` passed to GroupNorm `facebook/wav2vec2-base`, (c) `fp16` `GradScaler` + `ctc_zero_infinity=True`, and (d) conservative `lr = 3e-5` over 256 steps.

---

## 2. Files Modified

1. `pronunciation_research/notebooks/mission_3_6_stage1_ctc_readiness.ipynb`:
   - **Cell 4:** Added persistent `DRIVE_DATA_DIR = DRIVE_PROJECT_DIR / "pronunciation_research/datasets/librispeech"` alongside `OUTPUT_DIR`, plus `atomic_write_text()` and `atomic_write_json()` (`*.tmp` + `os.replace()`).
   - **Cell 6:** Reuses existing `DRIVE_DATA_DIR / "LibriSpeech" / split_name` or `LOCAL_CACHE_DATA_DIR`, downloads tarballs atomically to persistent `DRIVE_DATA_DIR` only if missing, and extracts to fast local SSD for training speed.
   - **Cell 8:** Loads and atomically saves persistent `OUTPUT_DIR / "stage1_word_phone_cache.json"` so `cmudict`/`g2p_en` conversions are never recomputed across restarts.
   - **Cell 9 (`audit_librispeech_split`):** Validates `fingerprint` (config + normalization/G2P source + sorted `*.trans.txt` hashes), `manifest_sha256`, record count, and **100%** of `.flac` paths via a single fast `_scan_existing_flacs()` `os.walk` pass (avoiding `31,242` individual `stat()` RPCs); when rebuilding, probes `sf.info()` with `ThreadPoolExecutor(max_workers=16)` and progress/ETA logging every `5,000` files, then writes manifests/cache atomically. Preserves all duration (`0.3–20.0 s`), 39-phone ARPAbet, and CTC frame-budget checks.
   - **Cells 11–14 (Part B Debugged Pilot v2):** FP32 isolation (`fp16=False`), `ctc_zero_infinity=False`, `feat_extract_norm == "group"` without `attention_mask`, explicit `F.ctc_loss` with `-100`-filtered targets and true `input_lengths_samples`, non-zero step-1 warmup (`lr=1e-4`), 1-batch parameter-update verification (`Cell 13`), Epoch 0 baseline + per-epoch diagnostics, atomic Epoch 2 checkpoint + fresh-object/full-RNG resume (`Cell 14`), and 6-check acceptance gate.

---

## 3. Cache Behavior & Persistence

All persistent artifacts live under `/content/drive/MyDrive/SpeakWiseAI/pronunciation_research/`:
- `datasets/librispeech/`: Persistent LibriSpeech tarballs / extracted data.
- `stage1_outputs/stage1_word_phone_cache.json`: Persistent word-to-phone lookup cache.
- `stage1_outputs/stage1_usable_manifest_{split}.jsonl` + `stage1_audit_cache_{split}.json`: Per-utterance manifests guarded by `fingerprint`, `manifest_sha256`, record count, and `_scan_existing_flacs()` verification. Any mismatch automatically triggers a clean rebuild; atomic `.tmp` + `os.replace` writes prevent partial caches on disconnect.

---

## 4. Validation Results (Local vs. Colab-Only)

| Check | Environment | Status |
|---|---|---|
| Notebook JSON validity (`15` cells) | Local | **PASS** |
| Python syntax (`ast.parse` on all code cells) | Local | **PASS** |
| Presence of all 9 critical invariants (`DRIVE_DATA_DIR`, `atomic_write_json`, `manifest_sha256`, `_scan_existing_flacs`, `return_attention_mask=False`, `F.ctc_loss`, etc.) | Local | **PASS** |
| Config JSON validity (`mission_3_6_ctc_training_config.json`) | Local | **PASS** |
| Google Drive mount & LibriSpeech cache reuse / rebuild speed | **Colab Only** | *Pending execution* |
| Cell 13: 1-batch finite loss, non-zero `lr`, and `lm_head` parameter update | **Colab GPU Only** | *Pending execution* |
| Cell 14: 4-epoch FP32 Pilot v2 (`PER` improvement, `blank < 0.95`, non-empty preds, fresh-object resume) | **Colab GPU Only** | *Pending execution* |

---

## 5. Exact Actions for You in Google Colab

1. Upload the updated [mission_3_6_stage1_ctc_readiness.ipynb](file:///c:/Users/talha/AndroidStudioProjects/SpeakWiseAI/pronunciation_research/notebooks/mission_3_6_stage1_ctc_readiness.ipynb) and [mission_3_6_ctc_training_config.json](file:///c:/Users/talha/AndroidStudioProjects/SpeakWiseAI/pronunciation_research/configs/mission_3_6_ctc_training_config.json) to `SpeakWiseAI/pronunciation_research/` in Google Drive.
2. Open the notebook in Google Colab with a **T4 GPU** runtime and run **`Runtime → Run all`** (authorize `drive.mount` if prompted).
3. Share the resulting `stage1_outputs/stage1_ctc_pilot_v2_report.json` output.

---

## 6. Final Decision

**NO-GO for Full CTC Training (Hold).**  
**READY FOR COLAB STAGE 1 EXECUTION:** The workflow is now self-contained, atomic, and cache-backed. Full `train-clean-100` training remains gated until `stage1_ctc_pilot_v2_report.json` reports `part_b_gate: "PASS"`.
