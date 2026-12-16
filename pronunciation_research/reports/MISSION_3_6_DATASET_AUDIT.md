# SpeakWise AI — Mission 3.6: Pronunciation Dataset Acquisition & Comprehensive Audit

**Date:** 2026-12-11  
**Mode:** Isolated Data Acquisition & Audit (`pronunciation_research/` only). Zero models trained, zero pretrained weights downloaded, zero SpeakWise backend/Android/Git files modified.

---

## 1. Executive Summary

- **Dataset A — SpeechOcean762 (OpenSLR 101, CC BY 4.0):** **Acquired, verified, extracted, and fully audited** (`speechocean762.tar.gz`, `520,810,923` bytes / `496.68 MB`, SHA-256 `876c34b828c2ebcc35ba2ff1ba5947d50e6b0162fc4a4af91db0942422b3bdd5`). All `5,245` WAV files (`5.978` hours; `5,000` scored utterances + `245` unannotated WAVs) are 100% readable, 16 kHz, mono, 16-bit PCM with zero corruption, zero silence, zero clipping, and zero duplicates. Official 2,500/2,500 train/test split is verified **100% speaker-independent** (125 train vs. 125 test speakers, `0` overlap).
- **Dataset B — L2-ARCTIC (PSI Lab, Texas A&M, CC BY-NC 4.0):** **Not yet acquired** because the official portal requires user Name, Email, Affiliation, and reCAPTCHA verification before emailing the official Google Drive download link. Per strict licensing and access-control rules, no CAPTCHA was bypassed and no unofficial mirror was used. Exact manual download steps and a ready-to-run Praat TextGrid audit parser are provided.
- **Key empirical risks discovered:**
  1. **No phoneme timestamps in SpeechOcean762:** Forced alignment (e.g., CTC alignment via pretrained `wav2vec2` or MFA) is mandatory before phoneme-level acoustic pooling or GOP extraction.
  2. **Extreme label skew in SpeechOcean762:** `99.5%` of sentences have `completeness = 10.0`, `99.1%` of words have `stress = 10.0` (only `287 / 31,816` words have `stress = 5.0`), and `80.7%` of phonemes have `phones-accuracy = 2.0`. Unweighted regression/classification will collapse toward majority values.
  3. **SpeakWise audio lifecycle:** Raw WAV audio exists in FastAPI RAM **only** during `POST /api/v1/stt/transcribe` and is deleted on Android immediately after STT succeeds. Pronunciation acoustic evidence must therefore be extracted in memory during STT (isolated from conversation failure) and stored as compact structured evidence in `turn_evidence/{clientTurnId}`.

---

## 2. Official Dataset Sources (Source Register)

| Dataset | Official Source | Research Paper | Licence | Access Requirements | Verified Date |
|---|---|---|---|---|---|
| **SpeechOcean762** | [OpenSLR 101](https://www.openslr.org/101/) (`https://www.openslr.org/resources/101/speechocean762.tar.gz`) | Zhang et al. (2021), *speechocean762: An Open-Source Non-native English Speech Corpus For Pronunciation Assessment*, Interspeech 2021, pp. 3710–3714, DOI `10.21437/Interspeech.2021-1259` | **CC BY 4.0** (verified) | Direct public download, no registration | 2026-12-11 |
| **L2-ARCTIC** | [Texas A&M PSI Lab](https://psi.engr.tamu.edu/l2-arctic-corpus/) | Zhao et al. (2018), *L2-ARCTIC: A Non-native English Speech Corpus*, Interspeech 2018, pp. 2783–2787, DOI `10.21437/Interspeech.2018-1110` | **CC BY-NC 4.0** (verified) | Official web form (Name, Email, Affiliation + reCAPTCHA) → automated email with Google Drive link | 2026-12-11 |

---

## 3. Licence & Access Verification

- **SpeechOcean762 (CC BY 4.0 — Officially documented):** Permits academic research, model training, commercial use, and derived model weights with attribution to Zhang et al. (2021) / OpenSLR 101. Original audio/annotations must not be uploaded to SpeakWise's GitHub repository.
- **L2-ARCTIC (CC BY-NC 4.0 — Officially documented):** Permits **non-commercial academic research and model training** with attribution to Zhao et al. (2018) (Texas A&M University & Iowa State University). Prohibits commercial use; derived weights trained on L2-ARCTIC inherit non-commercial restrictions.
- **User action required to acquire L2-ARCTIC officially:**
  1. Open `https://psi.engr.tamu.edu/l2-arctic-corpus/` in your browser.
  2. Review the CC BY-NC 4.0 terms, enter Name, Email, Affiliation, and complete reCAPTCHA.
  3. Download the official archive from the automated email link (check spam if delayed; `adas@tamu.edu`).
  4. Place the original archive in `pronunciation_research/datasets/l2_arctic/original/` and extract into `pronunciation_research/datasets/l2_arctic/extracted/`.
  5. Re-run `backend\.venv\Scripts\python.exe pronunciation_research\scripts\audit_datasets.py` to populate `l2_arctic_audit.json`.

---

## 4. Dataset Acquisition Status

- **SpeechOcean762:** **Acquired & Verified.**
  - Original archive preserved at `pronunciation_research/datasets/speechocean762/original/speechocean762.tar.gz` (`520,810,923` B / `496.68 MB`, SHA-256 `876c34b828c2ebcc35ba2ff1ba5947d50e6b0162fc4a4af91db0942422b3bdd5`).
  - Extracted cleanly into `pronunciation_research/datasets/speechocean762/extracted/speechocean762/`.
- **L2-ARCTIC:** **Pending user form submission** (see Section 3). `pronunciation_research/audit/l2_arctic_audit.json` records `acquired: false` honestly.

---

## 5. Directory Structures

### SpeechOcean762 (Directly Measured)
```text
pronunciation_research/datasets/speechocean762/extracted/speechocean762/
├── README.md
├── WAVE/                     # 250 SPEAKERxxxx folders, 5,245 .WAV files
├── resource/
│   ├── lexicon.txt
│   ├── scores.json           # 5,000 aggregated utterance records
│   ├── scores-detail.json    # 5-expert individual rater scores & {}/()/[] tags
│   └── text-phone
├── train/                    # spk2age, spk2gender, spk2utt, text, utt2spk, wav.scp (2,500 utts)
└── test/                     # spk2age, spk2gender, spk2utt, text, utt2spk, wav.scp (2,500 utts)
```

### L2-ARCTIC (Officially Documented — Unverified Locally Until Acquired)
Expected per-speaker folders (`ABA/`, `ASI/`, ..., 24 speakers) each containing `wav/`, `transcript/`, `textgrid/` (forced-aligned), and `annotation/` (~150 manually annotated Praat TextGrid files per speaker, ~3,599 total).

---

## 6. Audio Statistics (Directly Measured — SpeechOcean762)

| Metric | Measured Value (SpeechOcean762) |
|---|---|
| Total `.WAV` files in `WAVE/` | **5,245** *(5,000 in `train`/`test` `wav.scp` + 245 unannotated extras)* |
| Readable / Corrupted files | **5,245 readable / 0 corrupted** |
| Missing WAVs referenced in `train`/`test` `wav.scp` | **0 train / 0 test** |
| Format / Sample rate / Channels / Bit depth | **100% `.WAV`, 16,000 Hz, mono (1 ch), 16-bit PCM** |
| Duration (min / mean / median / p95 / max) | `1.590 s` / `4.103 s` / `3.584 s` / `7.680 s` / `20.408 s` |
| Total duration | **`21,520.86 s` (`5.978 hours`)** |
| Silent / near-silent (RMS < −50 dBFS or peak < 0.005) | **0** |
| Clipping (≥ 0.1% samples at full scale) | **0** |
| Duplicate audio files (by PCM MD5) | **0** |

**Audio standardisation feasibility:**
- SpeechOcean762 (`16 kHz / mono / 16-bit PCM`) already matches SpeakWise's `WavAudioRecorder.java` identically; conversion to `float32` in `[-1.0, 1.0]` is lossless scaling (`int16 / 32768.0`).
- **L2-ARCTIC (unverified locally, officially documented as 44.1 kHz):** Requires **true DSP anti-aliased resampling** (e.g., `torchaudio.functional.resample` or `scipy.signal.resample_poly`) down to `16 kHz`. Simply overwriting WAV header sample-rate metadata slows playback by `44.1 / 16 = 2.756×`, shifts all formants and pitch downward by >1 octave, and destroys acoustic validity.

---

## 7. Annotation Schemas

### SpeechOcean762 (`resource/scores.json` & `resource/scores-detail.json` — Directly Measured)
- **Utterance-level keys:** `text` (uppercase prompt), `accuracy` (int `1–10`), `completeness` (float `0.0–10.0` in `scores.json`; `0.0–1.0` per rater in `scores-detail.json`), `fluency` (`0–10`), `prosodic` (`0–10`), `total` (`0–10`), `words` (list).
- **Word-level keys:** `text`, `accuracy` (`0–10`), `stress` (`{5, 10}`), `total` (`1–10`), `phones` (list of CMU/ARPAbet symbols), `phones-accuracy` (list of floats in `0.0–2.0`, 0.2 increments = mean of 5 raters).
- **Rater detail (`scores-detail.json`):** Contains all **5 independent expert scores** per metric plus inline phoneme markers: unmarked = score 2, `{phone}` = score 1 (heavy accent), `(phone)` = score 0 (incorrect/missed), `[phone]` = inserted phone.
- **Data integrity:** `0` missing sentence fields, `0` missing word fields, `0` invalid types, `0` `len(phones) != len(phones-accuracy)` mismatches across all 5,000 utterances / 31,816 words / 94,445 phonemes.

---

## 8. SpeechOcean762 Label Analysis (Directly Measured)

| Level & Field | Count | Min | Max | Mean | Median | Skew / Modeling Note |
|---|---:|---:|---:|---:|---:|---|
| Sentence `accuracy` | 5,000 | 1.0 | 10.0 | 7.657 | 8.0 | Good spread (3–10) |
| Sentence `completeness` | 5,000 | 0.0 | 10.0 | 9.980 | 10.0 | **99.5% (4,975/5,000) are `10.0`** — nearly constant |
| Sentence `fluency` | 5,000 | 0.0 | 10.0 | 7.784 | 8.0 | Good spread |
| Sentence `prosodic` | 5,000 | 0.0 | 10.0 | 7.462 | 8.0 | Good spread |
| Sentence `total` | 5,000 | 0.0 | 10.0 | 7.222 | 8.0 | Good spread |
| Word `accuracy` | 31,816 | 0.0 | 10.0 | 9.378 | 10.0 | 88.8% are `10.0` |
| Word `stress` | 31,816 | 5.0 | 10.0 | 9.955 | 10.0 | **99.1% (31,529) are `10.0`; only 287 (0.9%) are `5.0`** |
| Word `total` | 31,816 | 1.0 | 10.0 | 9.431 | 10.0 | 87.2% are `10.0` |
| Phoneme `phones-accuracy` | 94,445 | 0.0 | 2.0 | 1.862 | 2.0 | 80.7% (76,202) are `2.0`; 2,287 are `0.0` |

- **Phoneme inventory:** `67` unique ARPAbet symbols (standard CMUdict stress-marked vowels `AA0..UW2` + consonants `B..ZH`, plus 2 stressless vowel anomalies: bare `IH` and bare `UH`).

---

## 9. L2-ARCTIC Error-Label Analysis

- **Status:** **Unverified locally** (pending user download from official Texas A&M PSI Lab form).
- **Officially documented properties (Zhao et al., 2018):** 24 speakers across 6 L1 groups (Arabic, Mandarin, **Hindi**, Korean, Spanish, Vietnamese — 4 speakers each, 2M/2F); ~26,867 total read utterances, of which **only ~3,599 utterances (~150/speaker)** carry manual phonetician substitution (`s`), deletion (`d`), and addition (`a`) labels in `annotation/*.TextGrid` (format `CPL,PPL,error_type` on the `phones` tier). **Never treat all 26,867 utterances as manually labelled error data.**
- Exact counts, per-phoneme/speaker/L1 distributions, and 10+ real TextGrid examples will be populated automatically by `pronunciation_research/scripts/audit_datasets.py` once the official archive is extracted.

---

## 10. Representative Real Examples (Directly Measured — SpeechOcean762)

| # | Utterance / Audio File | Split / Speaker (Age, Sex) | Text | Sentence Scores (`acc/comp/flu/pros/tot`) | Sample Word & Phoneme Scores |
|---|---|---|---|---|---|
| 1 | `000010011` (`WAVE/SPEAKER0001/000010011.WAV`) | `train` / `0001` (6, m) | `WE CALL IT BEAR` | `8 / 10.0 / 9 / 9 / 8` | `BEAR` (`acc=6, stress=10`): `B:2.0, EH0:1.0, R:1.0` |
| 2 | `010270117` (`WAVE/SPEAKER1027/010270117.WAV`) | `train` / `1027` (37, m) | `YELL THE VERY SAME THING` | `9 / 10.0 / 9 / 8 / 8` | `YELL` (`acc=10`): `Y:2.0, EH0:1.6, L:2.0` |
| 3 | `020160042` (`WAVE/SPEAKER2016/020160042.WAV`) | `test` / `2016` (19, m) | `THIS MAY NOT BE EASY TO ACHIEVE` | `9 / 10.0 / 9 / 9 / 9` | `THIS`: `DH:2.0, IH0:2.0, S:2.0` |
| 4 | `030230003` (`WAVE/SPEAKER3023/030230003.WAV`) | `train` / `3023` (19, m) | `BUT IT'S A REALLY NICE PRISON SO` | `8 / 10.0 / 8 / 8 / 8` | `BUT` (`acc=3, tot=4`): `B:2.0, AH0:1.2, T:1.6`; `REALLY`: `R, IH, AH1, L, IY0` *(bare `IH`)* |
| 5 | `081530002` (`WAVE/SPEAKER8153/081530002.WAV`) | `test` / `8153` (14, f) | `BE QUIET FOR A MOMENT` | `8 / 10.0 / 9 / 9 / 8` | `QUIET` (`acc=10`): `K:2.0, W:2.0, AY1:1.6, AH0:1.6, T:2.0` |

*(L2-ARCTIC 10-example TextGrid table awaits official archive acquisition; no examples or timestamps were fabricated.)*

---

## 11 & 12. Speaker Distribution & Proposed Speaker-Independent Splits

### SpeechOcean762 (Directly Measured — Zero Leakage Verified)
- **Official train:** 125 speakers (`58` child <18, `67` adult ≥18; `58` M, `67` F) → **2,500 utterances** (20/speaker).
- **Official test:** 125 speakers (`64` child <18, `61` adult ≥18; `67` M, `58` F) → **2,500 utterances** (20/speaker).
- **Train ∩ Test speaker overlap:** **`0` speakers** (strictly speaker-disjoint).
- **Proposed split (preserving official test set untouched; NOT yet materialized):**
  - **Train:** `105` speakers (`2,100` utterances)
  - **Validation (stratified by adult/child + gender, seed=42):** `20` speakers (`400` utterances): `0001, 0006, 0026, 0075, 0594, 1012, 1029, 1033, 1435, 2059, 2061, 2799, 2981, 3837, 5424, 6504, 8585, 9607, 9619, 9625`.
  - **Test (official frozen):** `125` speakers (`2,500` utterances).

### L2-ARCTIC (Proposed Speaker-Independent Split — Pending Verification After Download)
- 24 speakers = 6 L1 groups × 4 speakers (2M, 2F per L1).
- **Proposed split:** Per L1 group: **2 train speakers (1M/1F) / 1 val speaker / 1 test speaker** → **12 train / 6 val / 6 test speakers** (strictly speaker-disjoint, all 6 L1s represented in every split).
- **Limitation:** Only 1 speaker per L1 in val and test means high per-L1 speaker variance; consider 4-fold cross-validation across speakers for final academic reporting.

---

## 13 & 14. Phoneme Alignment & Acoustic Feature Feasibility

- **SpeechOcean762 timing:** `0` alignment files bundled (`phoneme_timing_files_found: []`). Forced alignment is **required** (recommended: CTC Viterbi forced alignment from a pretrained English phoneme/char `wav2vec2-base` model or Montreal Forced Aligner).
- **L2-ARCTIC timing:** Bundled `TextGrid` boundaries can be used directly for training/evaluation once verified.
- **Phoneme mapping:** Both SpeechOcean762 and L2-ARCTIC use **CMU/ARPAbet** (SpeechOcean762 includes stress digits `0/1/2` plus bare `IH`/`UH`; stripping stress digits yields a clean 39-phoneme shared core while retaining stress digits as a separate binary/categorical feature for word-stress modeling).
- **Audio-required vs. annotation-derived features:**
  - *Require original audio waveform:* `wav2vec2-base` frame embeddings (50 Hz, 768-dim), CTC frame log-posteriors & GOP scores, phoneme durations, F0 pitch contour / energy / prosody features.
  - *Derived from annotations/transcript only:* canonical phoneme sequence, lexical stress markers, word boundaries.

---

## 15, 16 & 17. Model Architecture Comparison, Training & Deployment Feasibility

| Architecture | Approx. Size | Training Cost (Colab T4) | Local CPU Inference (per turn) | RAM Overhead | Pros / Technical Risks |
|---|---:|---|---|---:|---|
| **1. CTC-GOP Baseline** (pretrained `wav2vec2-base` CTC + MLP/Ridge) | ~95M frozen + <0.1M head | Minutes (even local CPU once GOP extracted) | ~0.3–0.6 s | ~400 MB | Simple, interpretable baseline; misses fine spectral/prosodic cues. |
| **2. Frozen `wav2vec2-base` + lightweight utterance/phone head** | ~95M frozen + ~0.5M head | ~5–15 min (cached embeddings) | ~0.4–0.8 s | ~450 MB | Fast, low overfitting risk; limited cross-phoneme context. |
| **3. Phoneme-pooled `wav2vec2-base` + GOP → GOPT-inspired Transformer** *(not verbatim Kaldi-GOPT)* | ~95M frozen + ~1–2M Transformer | ~10–25 min on T4 (head training also CPU-viable on cached features) | ~0.4–0.9 s | ~480 MB | Strong multi-task phoneme/word/sentence scoring; requires linear projection (768+GOP → `d_model`) + class-weighted loss for imbalanced stress/phonemes. |
| **4. Shared encoder + Task A (SO762) & Task B (L2-ARCTIC) heads** | ~95M frozen + ~2–3M dual heads | ~20–40 min on T4 | ~0.5–1.0 s | ~500 MB | Cleanly separates incompatible label spaces (0–10 scoring vs. S/D/I detection); requires L2-ARCTIC acquisition first and careful multi-task balancing so neither task degrades the other. |

- **Critical distinction:** Original GOPT (Gong et al., 2022) consumes 84-dim Kaldi GOP vectors. Our adapted architecture using phoneme-pooled `wav2vec2-base` embeddings + CTC-GOP should be described accurately as a **GOPT-inspired multi-task Transformer**, not verbatim GOPT.
- **Deployment fit:** Frozen `wav2vec2-base` (~450 MB RAM) + existing `GectorGrammarBackend` (~765 MB RAM) totals ~1.25 GB RSS — **practical on the local 15.4 GB RAM laptop**. Full `XLS-R 300M` fine-tuning is **not practical locally**.

---

## 18. SpeakWise Integration Plan (Read-Only Analysis — No Files Modified)

- **Recommended strategy (zero raw-audio storage, matching Mission 3.3):**
  1. Extract compact structured pronunciation evidence (aligned phoneme GOP + turn-level pronunciation scores/confidence) **in memory during `POST /api/v1/stt/transcribe`** while `validated_audio.raw_bytes` is in RAM, strictly wrapped in failure isolation so STT/conversation never fails.
  2. Persist under `users/{uid}/sessions/{sessionId}/turn_evidence/{clientTurnId}` (optional `pronunciation` sub-schema).
  3. Aggregate and score deterministically in a new `PronunciationEvaluator` inside `AssessmentPipelineRunner` with independent lease checkpointing and `modelVersions.pronunciation`.
- **Existing files that would eventually need modification (NOT modified now):**
  - `backend/app/schemas/turn_evidence.py`, `backend/app/api/routes/conversation.py`, `backend/app/core/config.py`, `backend/app/api/routes/assessment.py`, `backend/app/services/assessment_pipeline_runner.py`
  - Android: `AssessmentReportActivity.java`, `activity_assessment_report.xml`, `strings.xml` (adding a third Pronunciation card).

---

## 19, 20 & 21. Limitations, Risks & Recommended Next Steps

- **Limitations & risks:** (1) SpeechOcean762 is Mandarin-L1 read speech (49% children) vs. SpeakWise's adult Pakistani/Urdu-L1 spontaneous speech; (2) Whisper ASR transcript has no reference script in free conversation, so `completeness` is not meaningful and ASR errors can mask mispronunciations; (3) extreme class imbalance on `stress` (0.9% negative) and `completeness` (0.5% non-10); (4) L2-ARCTIC is CC BY-NC 4.0 (academic-only) and requires manual download form completion.
- **Recommended next steps (awaiting approval):**
  1. *(Optional, recommended)* Complete the 1-minute official L2-ARCTIC form at `https://psi.engr.tamu.edu/l2-arctic-corpus/` and re-run `audit_datasets.py` so both datasets are 100% audited.
  2. Approve the proposed SpeechOcean762 speaker-independent split (`105 train / 20 val / 125 official test`).
  3. Proceed to **Mission 3.6.2:** Build an isolated CTC forced-alignment + GOP baseline benchmark on SpeechOcean762 before training the adapted `wav2vec2-base` + GOPT-inspired multi-task head on Colab T4.
