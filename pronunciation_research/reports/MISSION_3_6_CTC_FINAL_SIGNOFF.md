# SpeakWise AI — Mission 3.6: Final CTC Configuration Sign-Off

**Date:** 2026-12-11  
**Reviewed Artifacts:** `pronunciation_research/reports/MISSION_3_6_FINAL_TRAINING_CONFIGURATION_REVIEW.md` and `pronunciation_research/configs/mission_3_6_ctc_training_config.json`  
**Mode:** Technical sign-off review only (no training, no downloads, no backend/Android/dataset modifications).

---

## 1. CTC Blank, Target-Padding & Length-Masking Correctness

Auditing `mission_3_6_ctc_training_config.json` identified **three omissions/ambiguities** in the original draft, which have now been explicitly resolved in the JSON config:

1. **CTC Blank ID (`0`) & Target Exclusion:**
   - `<pad>` is assigned ID `0` and configured as `ctc_blank_id = 0` (`ctc_blank_token = "<pad>"`).
   - `forbid_blank_in_ctc_targets = true`: No CTC target sequence may contain `0`. Target sequences consist strictly of 39-phone ARPAbet IDs (`3`–`41`).
2. **Variable-Length Target Padding (`-100`) & `CTCLoss` Conversion:**
   - Added `label_pad_token_id: -100` to `ctc_training`.
   - In Hugging Face `Wav2Vec2ForCTC`, padded target positions use `-100`. Before calling `torch.nn.functional.ctc_loss`, `Wav2Vec2ForCTC.forward()` builds `labels_mask = labels >= 0`, sets `target_lengths = labels_mask.sum(-1)`, and flattens `flattened_targets = labels.masked_select(labels_mask)` — ensuring `-100` is **never** passed to `CTCLoss` and never confused with blank ID `0`.
3. **Attention Mask & `input_lengths`:**
   - Added `use_attention_mask: true` and `input_lengths_source: "wav2vec2_feat_extract_output_lengths_from_attention_mask"`.
   - Because batches use dynamic input padding (`16 kHz` waveforms of varying lengths), passing `attention_mask` (`1` for real audio samples, `0` for padded samples) ensures `input_lengths = model._get_feat_extract_output_lengths(attention_mask.sum(-1))` computes the exact unpadded 50 Hz frame count per utterance rather than `T_max`.
4. **`<unk>` and `|` Word-Delimiter Consistency:**
   - Previously, `|` (ID `2`) was described as "optional" without specifying whether it is emitted in training targets, and `<unk>` (ID `1`) lacked an explicit rejection flag in the JSON.
   - **Corrected policy:** `reject_utterances_with_unk_targets: true` (any utterance with an unresolved word after CMUdict + `g2p_en` is excluded from CTC training rather than receiving `<unk>` targets) and `include_word_delimiter_in_ctc_targets: false` (`|` at ID `2` is reserved for tokenizer compatibility, excluded from phoneme CTC targets, and masked/ignored during forced alignment).

---

## 2. LibriSpeech Pseudo-Label Limitations

CMUdict + `g2p_en` produces **lexicon/G2P-derived canonical pseudo-labels from orthographic transcripts**, **not** manually verified phonetic transcriptions:

- **CTC Training:** Canonical dictionary pronunciations ignore natural native-speaker coarticulation, vowel reduction, flapping, and fast-speech deletions in LibriSpeech `train-clean-100`, introducing label noise that the CTC model averages over.
- **`dev-clean` PER Evaluation:** Validation Phoneme Error Rate (`val_per_phoneme_error_rate`) measures agreement with **canonical G2P pseudo-labels**, not human phonetic ground truth. It is a valid convergence/early-stopping signal for the CTC backbone, not a calibrated human PER benchmark.
- **Acoustic Alignment:** Forced alignment aligns audio against expected canonical phones; if a speaker uses a valid pronunciation variant not in the primary CMUdict entry, alignment confidence for that phone may dip even for native speech.
- **Generalization to Non-Native English:** LibriSpeech `train-clean-100` is native (predominantly US) read English; acoustic boundaries and phone posteriors on accented L2 speech (and spontaneous speech) will exhibit domain shift and must be empirically calibrated on Task A (`SpeechOcean762`) and Task B (`L2-ARCTIC`) rather than assuming native-level calibration.

---

## 3. Downstream Assessment Tasks (Strictly Separate)

The `wav2vec2-base` + 39-phone CTC model is **only the Stage 1 acoustic backbone**, not the final pronunciation assessor.

### Task A — SpeechOcean762 (Pronunciation-Quality Scoring)
- **Model Input Features:** From the frozen or fine-tuned Stage 1 CTC backbone via log-space Viterbi forced alignment against SpeechOcean762 canonical phones:
  - Per-phone acoustic features: peak/mean non-blank log-posterior margin (`CTC GOP proxy`), log-posterior entropy, aligned frame duration & speech-rate ratio, canonical phone ID, and lexical stress (`0/1/2`).
  - Pooled `768`-dim `wav2vec2-base` hidden state per phone span (for Models A2/A3).
- **Targets:** Human ratings — phoneme `accuracy` (`0–2`), word `accuracy` (`0–10`), sentence `accuracy`, `prosodic`, `total` (`0–10`). *(Word `stress` and sentence `completeness` remain diagnostic-only due to 99.1%/99.5% class imbalance.)*
- **Candidate Model Comparison:**
  - **A1 (Baseline):** CTC posterior-margin + duration features → Ridge/LightGBM/MLP regressor.
  - **A2 (Frozen Embedding):** Pooled `wav2vec2` phone/utterance embeddings + A1 features → lightweight MLP.
  - **A3 (GOPT-Inspired):** Multi-task Transformer over phone tokens predicting phoneme, word, and sentence scores jointly.
- **Protocol:** Train on `105` speakers, tune/select on `20` stratified validation speakers (`val_speaker_ids` in config), evaluate once on untouched `official_test_125` (`MAE`, `RMSE`, Pearson `r`, Spearman `ρ`, speaker-level correlation).

### Task B — L2-ARCTIC v5.0 (Phone-Level S/D/I Detection)
- **Feature Extraction from CTC + Forced Alignment:** Run CTC forced alignment against canonical prompt phones (`norm_cpl`) to obtain aligned frame spans `[t_start, t_end]`, framewise 39-phone log-posteriors, blank probability spikes (deletion indicator), unconstrained CTC greedy/beam decode vs. canonical phone alignment (addition/substitution indicator), and pooled `768`-dim acoustic embeddings.
- **S/D/I Detection & Classification Architecture:**
  - Frame/segment-level phone-error detector (e.g., sequence/segment classifier over `[aligned_hidden_state, ctc_posterior_margin, blank_ratio, canonical_phone_emb]`) predicting `{correct, substitution, deletion, addition}` (and binary error detection).
- **Evaluation Protocol:**
  - Primary: **Scenario A** (`12/6/6` speaker-disjoint, `l2arctic-arpabet39-v1`, 2 unresolved intervals excluded).
  - Secondary diagnostic: **Scenario B** (`12/6/6` speakers + `184/59/57` disjoint prompts) + **Suitcase** (`10/6/6` spontaneous, reported separately with small-addition caveats).
  - Report **All-errors** and **Phonemic-only** (`is_accent_only_deviation` reclassified as `correct`) results side by side using per-class P/R/F1, Macro-F1, confusion matrix, and per-L1 breakdown (`N=4` caveat).
- **Strict Separation:** Task A ratings and Task B S/D/I labels are **never** merged.

---

## 4. JSON Configuration Verification & Recorded Changes

Verified `pronunciation_research/configs/mission_3_6_ctc_training_config.json`:
- `vocab_size = 42` matches `3` special tokens (`0..2`) + `39` ARPAbet phones (`3..41`).
- `audio`: `16000` Hz, mono, 16-bit; L2-ARCTIC `44100` Hz resampling flagged.
- `ctc_training`: `AdamW`, `lr=3e-5` (proposed), `batch_size=8` × `grad_accum=4` = `32` (proposed), `fp16=true`, `gradient_checkpointing=true`, `dynamic_padding=true`, `seed=42`.
- `datasets`: `105/20/125` SpeechOcean762 + `12/6/6` & `10/6/6` L2-ARCTIC (`official_test_isolated=true`, `separate_from_task_a=true`).

**Changes applied to `mission_3_6_ctc_training_config.json` during this sign-off:**
1. Added `forbid_blank_in_ctc_targets: true`, `unk_token_id: 1`, `reject_utterances_with_unk_targets: true`, `include_word_delimiter_in_ctc_targets: false`, and `word_delimiter_policy` under `vocabulary`.
2. Added `label_pad_token_id: -100`, `use_attention_mask: true`, `input_lengths_source`, and `target_lengths_source` under `ctc_training`.
3. Added `save_strategy: "epoch"`, `save_total_limit: 3`, `save_optimizer_and_rng_state: true`, and `resume_from_checkpoint_supported: true` under `ctc_training`.

---

## 5. Dataset Verification Wording Clarification

To maintain strict scientific accuracy across all Mission 3.6 documentation:
- **Automated dataset validation (`validate_l2_arctic_task_b.py`):** Exhaustively checked **all** `15` generated output files, `3,599` read utterances, `22` Suitcase recordings, `146,976` intervals, `8` overrides, `2` exclusions, and byte-for-byte reproducibility (`20/20 PASS`).
- **Source-level TextGrid traceability spot-check (`review_ctc_prereqs.py`):** Checked **`18` sampled records** (`2` per partition across `scenario_a`, `scenario_b`, `suitcase`) against raw TextGrid intervals (`100%` match). This is a **random/targeted spot-check**, **not** an exhaustive interval-by-interval re-comparison of the JSONL outputs against raw TextGrids (though `prepare_l2_arctic_task_b.py` parsed all `3,621` source TextGrids deterministically).

---

## 6. Sign-Off Summary

1. **Confirmed corrections:** Explicitly locked `label_pad_token_id=-100`, `use_attention_mask=true`, `forbid_blank_in_ctc_targets=true`, `reject_utterances_with_unk_targets=true`, `include_word_delimiter_in_ctc_targets=false`, and per-epoch checkpoint/resume settings in `mission_3_6_ctc_training_config.json`.
2. **Remaining technical limitations:** LibriSpeech `train-clean-100` CMUdict/G2P coverage is unmeasured locally; LibriSpeech targets are canonical G2P pseudo-labels (not manual phonetic transcriptions); L1/domain shift to Pakistani/Urdu-L1 spontaneous speech remains uncalibrated.
3. **Colab pilot readiness:** **YES** — the CTC backbone configuration is technically sound, internally consistent, and ready for a Google Colab Stage 1 pilot.
4. **Downstream Task A & Task B plans:** **YES** — both downstream input features, targets, architectures, splits, and metrics are clearly defined and strictly separated.
5. **Final Recommendation:** **CONDITIONAL GO** — Authorize **Stage 1 in Google Colab** (1. measure empirical LibriSpeech `train-clean-100` CMUdict/G2P coverage; 2. run Stage 1 `wav2vec2-base` 39-phone CTC pilot/training with per-epoch Drive checkpointing), while keeping Task A/Task B downstream training and backend integration gated on Stage 1 validation.
