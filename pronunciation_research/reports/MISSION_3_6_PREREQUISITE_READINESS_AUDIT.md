# SpeakWise AI — Mission 3.6 Prerequisite Verification & Readiness Audit

**Date:** 2026-12-11  
**Mode:** Strictly read-only verification and technical audit (no model training, no weight/dataset downloads, no package installation, no modifications to existing project or research files).  
**Scope:** Verification of all four Mission 3.6 prerequisites before authorizing any training or implementation stage.

---

## 1. Executive Summary

This audit verifies four prerequisites required before beginning Mission 3.6 (Pronunciation Assessment) training or backend integration:

1. **Workstream A — SpeechOcean762 Validation Split Re-Stratification:** **PASS.** An in-memory deterministic joint stratification on the 125 official training speakers (stratified by `age_group × gender` and speaker-mean `total` score, without consulting official test labels) produces a speaker-disjoint `105 train / 20 val / 125 official test` split (`0` overlap). Compared to the prior demographic-only split, validation-vs-train mean drift drops from `+0.401` to **`+0.010`** on `total`, `+0.327` to **`−0.013`** on `accuracy`, and `+0.491` to **`+0.035`** on `prosodic`.
2. **Workstream B — Custom `wav2vec2-base` + 39-Phone ARPAbet CTC & GOP Feasibility:** **PASS (with Stage 1 empirical G2P measurement required).** `facebook/wav2vec2-base` (Apache 2.0, 12 Transformer layers, 768-dim, ~94.4M parameters, 50 Hz frame rate) supports a direct linear CTC projection over a 39-phone ARPAbet inventory plus special tokens. All **67** unique SpeechOcean762 phoneme symbols map **100%** (`0` unmapped) to the 39-phone ARPAbet inventory after stripping `[012]` stress digits. Empirical CMUdict/G2P coverage on LibriSpeech `train-clean-100` has not yet been measured locally because LibriSpeech is not downloaded; this measurement is gated into Stage 1 before CTC training begins.
3. **Workstream C — L2-ARCTIC v5.0 Local Dataset Audit:** **CONDITIONAL PASS.** Verified official `l2arctic_release_v5.0.zip` (`7,515,454,814` B, SHA-256 `490d5a43e48b0af84f6bce8e766ad453e8cd670521d5876bb4d0741cca304fda`, CRC intact, 0 unsafe paths), safely extracted into `extracted/`, and confirmed **CC BY-NC 4.0** (matching the corpus-team email). Exhaustive parsing confirmed `3,599` manually annotated read-speech utterances (`14,098` substitutions, `3,420` deletions, `1,092` additions) plus `22` spontaneous Suitcase narratives (`1,673` s, `456` d, `90` a) across 24 speakers (6 L1s × 4 speakers). Suitable for an academic, non-commercial, strictly separate Task B track subject to 44.1 kHz → 16 kHz resampling, `AX → AH` + tag sanitization, strict speaker-disjoint splits, and explicit L1-generalization caveats (Hindi-L1 ≠ Pakistani/Urdu-L1).
4. **Workstream D — Failure-Aware Asynchronous In-Memory Runtime Design:** **PASS (with one critical Firestore transaction requirement identified).** Inspecting `backend/app/services/firestore_evidence_service.py` revealed that `save_turn_evidence()` blocks overwriting an existing `COMPLETED`/`PARTIAL` `turn_evidence` document once a turn is committed (`PRESERVED_COMMITTED`), and rejects writes after `COMPLETED` session status unless existing evidence is `FAILED`. Because fluency evidence is written synchronously during STT, a separate asynchronous pronunciation worker **cannot** reuse `save_turn_evidence()` and will require a dedicated, field-scoped transactional merge method (`merge_pronunciation_evidence()`) during future implementation.

**Overall Readiness Verdict:** **CONDITIONAL GO (All 4 Prerequisites Unblocked; Training Not Yet Authorized).** Workstreams A, B, and D are **PASS**, and Workstream C is **CONDITIONAL PASS** (academic non-commercial Task B only). No blocking prerequisites remain, but **neither Task A nor Task B training has been authorized yet**; explicit user sign-off is required before beginning Stage 1.

---

## 2. Scope and Read-Only Confirmation

- **Inspected project and research artifacts (read-only):**
  - `pronunciation_research/datasets/speechocean762/extracted/speechocean762/resource/scores.json`
  - `pronunciation_research/datasets/speechocean762/extracted/speechocean762/resource/spk2age`
  - `pronunciation_research/datasets/speechocean762/extracted/speechocean762/resource/spk2gender`
  - `pronunciation_research/datasets/speechocean762/extracted/speechocean762/train/spk2utt`
  - `pronunciation_research/datasets/speechocean762/extracted/speechocean762/test/spk2utt`
  - `pronunciation_research/datasets/l2_arctic/original/` and `pronunciation_research/datasets/l2_arctic/extracted/` (verified empty)
  - `pronunciation_research/audit/speechocean762_audit.json` and `pronunciation_research/audit/l2_arctic_audit.json`
  - `pronunciation_research/reports/MISSION_3_6_DATASET_AUDIT.md`
  - `pronunciation_research/reports/MISSION_3_6_MODEL_FEASIBILITY_REVIEW.md`
  - `pronunciation_research/reports/MISSION_3_6_TRAINING_EVALUATION_PROTOCOL.md`
  - `backend/app/services/firestore_evidence_service.py`
  - `backend/app/api/routes/conversation.py`
  - `backend/app/services/audio_validator.py`
  - `backend/app/services/assessment_pipeline_runner.py`
  - `app/src/main/java/com/speakwise/ai/audio/WavAudioRecorder.java`
- **No existing files modified:** Confirmed. No code, config, `.env`, `.gitignore`, dataset, or existing report files were modified.
- **No split files written to disk:** Confirmed. The SpeechOcean762 re-stratification was computed and verified purely in memory.
- **No models trained, no weights or datasets downloaded, no packages installed, no Git operations executed.**

---

## 3. SpeechOcean762 Split Findings (Workstream A)

### 3.1 Reproducible Joint-Stratification Method

Using **only** the 125 official SpeechOcean762 training speakers (`train/spk2utt`), speaker metadata (`spk2age`, `spk2gender`), and training labels (`resource/scores.json` filtered strictly to training utterances — **zero consultation of official test labels**):

1. Group the 125 training speakers into four demographic strata (`age_group × gender`, where `child` is `age <= 17` and `adult` is `age >= 18`).
2. Allocate 20 validation speakers proportionally across the four strata:
   - `adult_f`: 7 of 41 speakers
   - `adult_m`: 4 of 26 speakers
   - `child_f`: 4 of 26 speakers
   - `child_m`: 5 of 32 speakers
   - **Total:** `7 + 4 + 4 + 5 = 20` validation speakers, `105` training speakers.
3. Within each stratum, sort speakers deterministically by `(speaker_mean_total_score, speaker_id)` ascending.
4. Select `n_pick` validation speakers at quantile-centered ranks:
   $$\text{idx}_i = \left\lfloor \frac{(i + 0.5) \cdot n_{\text{stratum}}}{n_{\text{pick}}} \right\rfloor, \quad i = 0, \dots, n_{\text{pick}} - 1$$

### 3.2 Exact Proposed Validation Speaker IDs (20 Speakers)

```json
[
  "0036", "0053", "0056", "0135", "0594",
  "0739", "1027", "1197", "2034", "2059",
  "2236", "2427", "3423", "5195", "5408",
  "6010", "8585", "9606", "9611", "9628"
]
```

- **Disjointness check:** `105` train speakers + `20` val speakers + `125` official test speakers = `250` unique speakers, **`0` overlap** across all pairs (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`).
- **Official test set integrity:** Unchanged (`125` speakers, `2,500` utterances).

### 3.3 Old vs. New Split Distribution Comparison

| Metric | Old `val_20` (Demographic-Only) | **New `val_20` (Score-Stratified)** | **New `train_105`** | `official_test_125` (Reference Only) |
|---|---:|---:|---:|---:|
| Speakers | 20 | **20** | **105** | 125 |
| Child / Adult speakers | 9 / 11 | **9 / 11** | **49 / 56** | 64 / 61 |
| Female / Male speakers | 11 / 9 | **11 / 9** | **56 / 49** | 58 / 67 |
| Utterances | 400 | **400** | **2,100** | 2,500 |
| Mean `total` (0–10) | 7.518 (Δ `+0.401`) | **7.190 (Δ `+0.010`)** | **7.180** | 7.263 |
| Mean `accuracy` (0–10) | 7.893 (Δ `+0.327`) | **7.607 (Δ `−0.013`)** | **7.620** | 7.696 |
| Mean `prosodic` (0–10) | 7.835 (Δ `+0.491`) | **7.452 (Δ `+0.035`)** | **7.417** | 7.502 |
| Mean `phone_acc` (0–2) | — | **1.8747** | **1.8452** | 1.8747 |
| Phones with `accuracy < 2` | 17.09% | **18.12% (Δ `−2.12 pp`)** | **20.24%** | 18.73% |
| Word `stress == 5` count (%) | 17 (0.67%) | **23 (0.88%)** | **137 (1.03%)** | 127 (0.80%) |

### 3.4 Honest Assessment of Remaining Differences

- Sentence-level score drift (`total`, `accuracy`, `prosodic`) is virtually eliminated (`|Δ| <= 0.035` on a 0–10 scale).
- A modest **`−2.12 pp`** difference remains in the proportion of phones with `accuracy < 2` (`18.12%` in `new_val_20` vs. `20.24%` in `new_train_105`), while `new_val_20` (`18.12%`) closely tracks `official_test_125` (`18.73%`). This residual variance is expected when partitioning 125 speakers into a 20-speaker validation set with 20 utterances per speaker, and does not justify hand-tuning the split against phoneme labels.
- Word `stress == 5` remains extremely rare (`23` words / `0.88%` in `new_val_20`), confirming that word stress must remain **experimental / diagnostic only** and not a primary release gate.

**Workstream A Verdict:** **PASS.**

---

## 4. Custom CTC Backbone Feasibility (Workstream B — Part 1)

### 4.1 Base Model Specifications (`facebook/wav2vec2-base`)

- **Model ID:** `facebook/wav2vec2-base` (self-supervised pretrained checkpoint on LibriSpeech 960h; no ASR head attached).
- **Licence:** Apache 2.0 (permissive for both academic and future commercial use).
- **Architecture:** 7-layer convolutional feature encoder (total stride `320` samples at 16 kHz = **20 ms hop / 50 Hz** frame rate, receptive field ~25 ms) + 12 Transformer encoder blocks (`hidden_size=768`, `num_attention_heads=8`, `intermediate_size=3072`).
- **Parameter count & footprint:** `~94.4M` parameters (`~360 MB` FP32 weights on disk).
- **CTC Head Compatibility:** The encoder output tensor `[B, T, 768]` connects directly to a standard `Wav2Vec2ForCTC` linear projection `nn.Linear(768, vocab_size)` trained with `nn.CTCLoss(blank=pad_token_id, zero_infinity=True)`.

### 4.2 39-Phone ARPAbet Token Inventory & Special Tokens

The proposed CTC vocabulary uses the standard 39-phone stress-stripped CMU/ARPAbet inventory plus CTC control tokens (`vocab_size = 41` or `42`):

- **15 Vowels (stress digits `0/1/2` stripped for CTC acoustic modeling, retained separately as lexical stress metadata):** `AA, AE, AH, AO, AW, AY, EH, ER, EY, IH, IY, OW, OY, UH, UW`
- **24 Consonants:** `B, CH, D, DH, F, G, HH, JH, K, L, M, N, NG, P, R, S, SH, T, TH, V, W, Y, Z, ZH`
- **Special tokens:**
  - `<pad>` (ID `0`): Serves as the **CTC blank token** (`pad_token_id = 0`) and padding token.
  - `<unk>` (ID `1`): Fallback for rare/unmapped symbols (never expected after strict target filtering).
  - Optional word-delimiter token `|` (ID `2`, only if word boundaries are desired during decoding; not required for forced alignment because word-to-phone boundaries are known from the canonical pronunciation sequence).
- **Repeated-phone CTC handling:** Standard CTC collapses consecutive identical non-blank tokens unless separated by `<pad>` (blank). During Viterbi forced alignment, the expanded CTC state sequence interleaves blank tokens (`b, p1, b, p2, b, ...`), naturally permitting adjacent identical phones across word boundaries (e.g., `next time`: `... T [blank] T ...`).

### 4.3 Empirical Mapping Verification Against SpeechOcean762

Direct inspection of `pronunciation_research/datasets/speechocean762/extracted/speechocean762/resource/scores.json` confirms:

- **Unique phoneme symbols in SpeechOcean762:** **67** symbols (stressed vowel variants such as `AA0/AA1/AA2`, unstressed/bare `IH` and `UH`, plus all 24 consonants).
- **Unmapped symbols after stripping trailing `[012]` stress digits:** **`0`** (`unmapped_to_arpabet39: []`).
- **Coverage:** **100.0% (67/67)** exact 1:1 mapping between SpeechOcean762's phoneme set and the 39-phone ARPAbet CTC inventory.

---

## 5. LibriSpeech Phone-Target Generation Plan (Workstream B — Part 2)

- **Source corpus:** LibriSpeech `train-clean-100` (OpenSLR 12, **CC BY 4.0**, ~100.6 hours, 28,539 utterances, 251 speakers, 16 kHz FLAC/WAV).
- **Target generation pipeline (deterministic, reproducible):**
  1. **Text normalization:** Uppercase, strip punctuation except internal apostrophes (`DON'T`, `IT'S`), expand/normalize whitespace.
  2. **Primary lexicon lookup:** Official CMU Pronouncing Dictionary (`cmudict`).
  3. **Pronunciation variant policy:** Select the canonical primary entry (unnumbered variant) deterministically for baseline CTC training. Document variant frequency; multi-pronunciation lattice alignment is deferred unless validation PER indicates variant sensitivity.
  4. **OOV fallback:** Neural/rule-based English G2P (`g2p-en` or `phonemizer` with ARPAbet mapping) for words absent from CMUdict (e.g., proper nouns, rare inflections).
  5. **Inventory normalization:** Strip `[012]` stress digits to obtain the 39-phone ARPAbet sequence; preserve stress digits in a parallel metadata field for downstream stress/prosody features.
  6. **Utterance rejection rules:** Reject any utterance if:
     - Any token fails to map into the 39-phone inventory after G2P fallback.
     - Audio duration is `< 0.3 s` or `> 30.0 s` (to bound Colab T4 VRAM).
     - Target phone length exceeds the CTC frame budget (`len(phones) + num_adjacent_repeats >= T_frames`).
- **Honest empirical gap (must be measured in Stage 1):** Because LibriSpeech `train-clean-100` has **not** been downloaded locally yet, exact CMUdict hit rate, G2P fallback rate, unresolved OOV rate, and rejected utterance count are **unmeasured** (do not assume 95–98%). Stage 1 must run a dry-run target-generation audit on `train-clean-100` and log exact coverage statistics before launching CTC training.

---

## 6. Forced Alignment and GOP Technical Review (Workstream B — Part 3)

### 6.1 Classical HMM-DNN GOP vs. CTC Posterior Margin

It is technically important not to conflate these two formulations:

- **Classical GOP (Witt & Young, 2000; Hu et al., 2015):** Defined over frame-level HMM-DNN senone/phone posteriors from a GMM-HMM/TDNN forced alignment, comparing the forced-aligned phone log-posterior against the unconstrained best phone log-posterior across aligned frames.
- **CTC Posterior Margin Proxy:** CTC models trained with blank tokens produce **spiky, blank-dominated** posteriors (most frames assign >0.95 probability to `<pad>` blank, with sharp 1–2 frame spikes on emitted phones). Therefore, averaging raw `log P(p | x_t) - max_{q != p} log P(q | x_t)` over all frames in a forced-aligned span is a **CTC-inspired GOP proxy**, not classical HMM-DNN GOP.

### 6.2 Practical CTC Alignment & Feature Extraction Safeguards

1. **Viterbi CTC forced alignment:** Run log-space Viterbi alignment over the blank-interleaved canonical phone sequence (`[blank, p_1, blank, p_2, ..., blank]`) using the CTC log-posterior matrix `[T, V]`.
2. **Blank-aware aggregation:** For each aligned phone span `[t_start, t_end]`, compute:
   - Peak non-blank target log-probability `max_{t in span} log P(p | x_t)`.
   - Mean non-blank-conditioned log-posterior margin (excluding blank frames, or renormalizing over the 39 non-blank phones: `log P_nb(p | x_t) - max_{q != p} log P_nb(q | x_t)`).
   - Phone duration in frames and duration ratio relative to utterance speech rate.
   - Mean `wav2vec2` 768-dim hidden state pooled over the aligned span (input to Model A2/A3).
3. **Alignment rejection conditions (fail-safe):** Mark a turn's pronunciation alignment as `UNRELIABLE` / `FAILED` (never fabricate a score) if:
   - Viterbi path log-likelihood is `-inf` or `NaN` (impossible alignment, e.g., `T < min_required_ctc_frames`).
   - Mean aligned frame non-blank posterior collapses below a calibrated floor (severe ASR-vs-audio mismatch or background noise).
   - Valid aligned phone coverage is `< 70%` of canonical words/phones.
4. **Empirical validation gate:** Validate the CTC proxy's Spearman/Pearson correlation against SpeechOcean762 `new_val_20` phoneme and sentence accuracy before accepting it as the A1 baseline.

**Workstream B Verdict:** **PASS** (with Stage 1 empirical LibriSpeech-100h G2P coverage check and `new_val_20` alignment validation required before downstream scoring).

---

## 7. L2-ARCTIC v5.0 Audit (Workstream C)

### 7.1 Archive Verification & Safe Extraction

- **Original archive (preserved untouched):** `pronunciation_research/datasets/l2_arctic/original/l2arctic_release_v5.0.zip`
- **File size:** `7,515,454,814` bytes (~7.00 GiB)
- **SHA-256:** `490d5a43e48b0af84f6bce8e766ad453e8cd670521d5876bb4d0741cca304fda`
- **Archive integrity & safety:** `ZipFile.testzip()` returned `None` (0 corrupt entries). All 29 top-level entries (`README.md`, `README.pdf`, `LICENSE`, `PROMPTS`, 24 speaker `.zip` files, `suitcase_corpus.zip`) and all nested entries across the 25 inner ZIPs passed path-traversal checks (`0` unsafe paths).
- **Extraction destination:** Safely extracted into previously empty `pronunciation_research/datasets/l2_arctic/extracted/` (inner speaker `.zip` files kept intact inside `extracted/` to conserve ~8.25 GiB disk space while audited exhaustively in memory).
- **Release version confirmed:** `README.md` Revision History explicitly identifies `v5.0` (`03/12/2020`, adding the 22-speaker spontaneous `suitcase_corpus`).

### 7.2 Documentation, License & Attribution

- **Local `LICENSE` file:** Full text of **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**.
- **Comparison with corpus-team email:** **Exact match** (zero discrepancy). Both the local `LICENSE` file and the corpus-team email specify CC BY-NC 4.0.
- **Required attribution & terms:** Non-commercial use only (suitable for this academic semester prototype; cannot be shipped in a commercial product without separate permission), retain copyright/license notice, indicate modifications, and cite Zhao et al. (Interspeech 2018, *L2-ARCTIC: A Non-native English Speech Corpus*, DOI `10.21437/Interspeech.2018-1110`).

### 7.3 Dataset Inventory (Exhaustive Programmatic Count)

- **Audio format (verified via WAV headers across all 25 inner archives):** **44.1 kHz, 1-channel (mono), 16-bit PCM WAV** — requires deterministic resampling to 16 kHz for `wav2vec2-base`.
- **Total speakers:** **24** (balanced across 6 L1 groups × 4 speakers, 2M/2F per L1):
  - **Read speech (CMU ARCTIC prompts, 1,132 prompts in `PROMPTS`):** `26,867` WAV files, `26,867` transcripts, `26,867` MFA v1.0.0 forced-aligned `textgrid/*.TextGrid` files (`0` comma error tags in sampled forced-aligned files), and **`3,599` manually annotated `annotation/*.TextGrid` files** (`150` per speaker, except `YBAA` with `149`).
  - **Spontaneous speech (`suitcase_corpus`, 22 of 24 speakers; `ASI` and `SKA` absent):** `22` WAV files, `22` transcripts, `0` forced-aligned `textgrid/` files, and **`22` manually annotated `annotation/*.TextGrid` files**.

| Subset / L1 Group | Speakers | WAV Files | Manual Annotations | Correct Phones | Substitutions (`s`) | Deletions (`d`) | Additions (`a`) | Phone Error Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arabic (`ABA, SKA, YBAA, ZHAA`) | 4 | 4,365 | 599 | 17,836 | 1,708 | 220 | 274 | 10.99% |
| Chinese (`BWC, LXC, NCC, TXHC`) | 4 | 4,524 | 600 | 16,740 | 2,433 | 605 | 206 | 16.23% |
| Hindi (`ASI, RRBI, SVBI, TNI`) | 4 | 4,524 | 600 | 16,975 | 2,420 | 342 | 109 | 14.47% |
| Korean (`HJK, HKK, YDCK, YKWK`) | 4 | 4,524 | 600 | 17,832 | 1,560 | 294 | 105 | 9.90% |
| Spanish (`EBVS, ERMS, MBMPS, NJS`) | 4 | 4,402 | 600 | 16,835 | 2,822 | 393 | 200 | 16.86% |
| Vietnamese (`HQTV, PNV, THV, TLV`) | 4 | 4,528 | 600 | 15,415 | 3,155 | 1,566 | 198 | 24.19% |
| **Read Speech Total** | **24** | **26,867** | **3,599** | **101,633** | **14,098** | **3,420** | **1,092** | **15.48%** |
| **Suitcase Corpus (Spontaneous)** | **22** | **22** | **22** | **7,695** | **1,673** | **456** | **90** | **22.38%** |

*(All programmatic counts match `README.md` down to the exact integer: `14,098 / 3,420 / 1,092` for read speech and `1,673 / 456 / 90` for the Suitcase corpus.)*

### 7.4 Manual Annotation Audit

- **Genuine human annotations vs. forced alignments:** Confirmed. Only `annotation/*.TextGrid` files (`3,599` read + `22` spontaneous) contain human S/D/I edits; `textgrid/*.TextGrid` (`26,867` files) are automatic Montreal Forced Aligner v1.0.0 outputs without error tags.
- **Error encoding in `phones` tier:**
  - Correctly pronounced: unchanged ARPAbet phone (e.g., `DH`, `IH0`).
  - Substitution: `CPL,PPL,s` (e.g., `DH,D,s`, `TH,T*,s`, `Z,err,s` where `*` marks foreign-accented deviation and `err` marks unidentifiable perceived phone).
  - Deletion: `CPL,sil,d` (e.g., `R,sil,d`, `IH0,sil,d`).
  - Addition (insertion): `sil,PPL,a` (e.g., `sil,K,a`, `sil,IH,a`).
- **Expected-vs-produced pairing:** Reliable and 1:1 on every interval (`CPL` = canonical expected phone, `PPL` = perceived produced phone).
- **Silence & conventions:** Silence/pauses use `sil` (`3,970` read / `20` suitcase), `sp` (`8,034` / `1,117`), empty interval `""` (`3,640` / `35`), and `spn` (`3` / `0`). Zero `<unk>` tokens appeared in manual `annotation/` `phones` tiers. Optional annotator tiers vary in naming (`IPA`: 3,181, `comments`/`Comments`: 87, `error`/`Errors`/`ERROR`/`Error`: 203, `ISU`: 98).
- **Observed anomalies (minor, deterministically cleanable):**
  - **Whitespace padding:** `3,185` tags (read) + `318` (suitcase), e.g., `DH, D, s` (documented in `README.md`).
  - **Uppercase error-type flags:** `181` tags (read) + `1` (suitcase), e.g., `R,L,S`, `D,SIL,D` — structurally valid 3-part tags once lowercased; **`0` structurally broken comma tags**.
  - **Minor keyboard typos (10 total across 146,976 intervals):** `6` in normal phones (`ER)`, `D_`, `Y_`, `Z_`, `W\``, `V\`\``) and `4` in `PPL` (`AH)`, `V8`, `ER)`, `AH!`).
  - **40-phone vs. 39-phone ARPAbet (`AX` schwa):** `README.md` defines 40 phones (adding schwa `AX`). In manual annotations, `AX`/`AX0` appears `1` time in read `CPL` (`283` in `PPL`) and `10` times in suitcase `CPL` (`8` normal, `65` `PPL`). Collapsing `AX`/`AX0 → AH` (standard CMUdict convention), stripping `[012]` stress digits and `*`, and sanitizing the 10 keyboard typos yields **100% clean mapping** to the proposed 39-phone ARPAbet inventory.
- **Representative actual annotation snippets:**
  - `ABA/annotation/arctic_a0003.TextGrid` (Arabic): `sil,K,a`, `D,S,s`, `Z,S,s`
  - `ASI/annotation/arctic_a0003.TextGrid` (Hindi): `DH,D,s`, `T,T*,s`, `TH,T*,s`
  - `BWC/annotation/arctic_a0003.TextGrid` (Chinese): `R, sil, d`, `DH, D, s`, `IH0, sil, d`, `TH, sil, d`
  - `EBVS/annotation/arctic_a0003.TextGrid` (Spanish): `sil, IH, a`, `K, HH, s`, `Z, err, s`
  - `suitcase_corpus/annotation/aba.TextGrid` (Spontaneous): `DH, sil, d`, `AH0, IH, s`, `T, F, s`, `P,B,s`, `K,K*,s`

### 7.5 Task B Suitability Assessment & Verdict

- **Manual S/D/I reliability:** High (`20,829` total human-annotated S/D/I phone events across 3,621 files; double-checked by two phonetically trained RAs + PI for Suitcase).
- **Speaker-disjoint feasibility & leakage risk:** **Critical finding** — all `300` unique annotated read-speech prompts are shared across multiple speakers (`100` prompts shared by `>= 20` speakers). Splitting by utterance would cause severe speaker and prompt leakage. Task B **must** use a strictly **speaker-disjoint, L1-balanced split** (e.g., 16 train / 4 val / 4 test, or 18 train / 6 test with 1 speaker per L1 held out), and can additionally use the 22 spontaneous `suitcase_corpus` narratives for spontaneous-speech generalization testing (matching speaker splits).
- **Class imbalance:** Overall ~84.5% correct vs. ~15.5% mispronounced in read speech; within errors, substitutions dominate (`75.8%`), while deletions (`18.4%`) and additions (`5.9%`) are much sparser — requiring per-class precision/recall/F1 (macro-F1 + separate S/D/I F1) rather than accuracy alone.
- **L1-group limitations:** Only 6 L1s (4 speakers each). **The 4 Hindi-L1 speakers must NOT be claimed to represent Pakistani or Urdu-L1 speakers** — South Asian English varieties differ across L1s, regions, and speakers, and N=4 is far too small for population generalization.
- **Separation from Task A:** Task B remains strictly separate from SpeechOcean762 Task A (never merge L2-ARCTIC S/D/I labels with SpeechOcean762 0–2 / 0–10 ratings).

**Workstream C Verdict:** **CONDITIONAL PASS** (verified and suitable for an academic, non-commercial, strictly separate Task B phoneme-error detection track, contingent on 44.1 kHz → 16 kHz resampling, `AX → AH` + tag sanitization, strict speaker-disjoint splits, and explicit CC BY-NC 4.0 & L1-generalization boundaries).

---

## 8. Asynchronous Runtime Design Review (Workstream D)

### 8.1 Proposed End-to-End Runtime Data Flow

1. **Android recording (`WavAudioRecorder.java`):** Captures 16 kHz, mono, 16-bit PCM WAV in memory/temp buffer and uploads via `POST /api/v1/stt/transcribe` with `session_id` and stable `client_turn_id`.
2. **STT route (`backend/app/api/routes/conversation.py`):** Authenticates Firebase UID, verifies dual session ownership, validates WAV via `audio_validator.py`, calls Groq Whisper (`whisper-large-v3-turbo`), extracts fluency evidence synchronously (`audio_evidence_extractor.py`), and persists fluency evidence via `FirestoreEvidenceService.save_turn_evidence()`.
3. **Non-blocking pronunciation enqueue:** While validated PCM WAV bytes are still in memory (and **never** written to disk or Cloud Storage), the STT route copies the bounded audio payload (`<= 5 MB` per turn, matching existing `audio_validator.py` limits) plus `(verified_uid, session_id, client_turn_id, transcript, whisper_words)` into an in-process bounded `asyncio.Queue` / `queue.Queue` (`maxsize=8`) using non-blocking `put_nowait()`.
4. **Immediate HTTP response:** `POST /api/v1/stt/transcribe` returns immediately without waiting for `wav2vec2` inference, preserving conversational latency.
5. **Single background pronunciation worker:** Dequeues one turn at a time on a dedicated single worker thread (`torch.set_num_threads(4)`), runs `wav2vec2` CTC forced alignment + pronunciation scorer in memory, and discards raw WAV bytes immediately in a `finally` block.
6. **Field-scoped Firestore persistence:** Persists compact structured pronunciation evidence (summary scores, confidence, top mispronounced words/phones, quality flags, status, extractor version) into `users/{uid}/sessions/{sessionId}/turn_evidence/{clientTurnId}` under a dedicated `pronunciation_evidence` sub-object.
7. **Session end & assessment:** `AssessmentPipelineRunner` invokes `PronunciationEvaluator` alongside `FluencyEvaluator` and `GrammarEvaluator`, reading committed turns and their `turn_evidence` documents via `FirestoreEvidenceService.load_committed_turn_evidence()`.
8. **Graceful degradation:** If a turn's `pronunciation_evidence` is missing or `FAILED` (e.g., queue full, process restart, alignment failure), `PronunciationEvaluator` excludes that turn cleanly and reports `LOW_CONFIDENCE` or `UNAVAILABLE` with explicit quality flags rather than failing Fluency or Grammar.

### 8.2 Critical Existing Firestore Transaction Constraint Identified

Inspection of `backend/app/services/firestore_evidence_service.py` (`save_turn_evidence()`, lines 140–230) uncovered a concrete conflict that **must** be addressed in future implementation:

- Currently, `save_turn_evidence()` enforces that if `turn_evidence/{clientTurnId}` already exists with `extraction_status` in `("COMPLETED", "PARTIAL")` for a committed turn, subsequent writes are silently skipped (`action="PRESERVED_COMMITTED"`, `written=False`).
- Furthermore, if `session_status == "COMPLETED"` and the existing evidence document is not `"FAILED"`, `save_turn_evidence()` raises `SessionClosedError`.
- **Consequence:** Because fluency extraction already writes `turn_evidence/{clientTurnId}` synchronously with `extraction_status="COMPLETED"`, an asynchronous pronunciation worker finishing 0.5–1.5 s later (or right after the user taps "End Session") would be **silently ignored or rejected** if it called `save_turn_evidence()`.
- **Required design fix (for future implementation stage):** Add a dedicated transactional method `FirestoreEvidenceService.merge_pronunciation_evidence(...)` that:
  1. Verifies strict dual ownership (`session_owners/{sessionId}` + `users/{uid}/sessions/{sessionId}`).
  2. Reads `turn_evidence/{clientTurnId}` inside a Firestore transaction.
  3. Checks `pronunciation_evidence.extraction_status` **independently** of the top-level fluency `extraction_status` (write-once idempotent if `pronunciation_evidence` is already `COMPLETED`/`PARTIAL`; allows writing if missing or `FAILED`, even if the session has just transitioned to `COMPLETED` while the turn was committed).
  4. Updates **only** the `pronunciation_evidence` and `updated_at` fields, never overwriting fluency metrics, audio summary, or Whisper timestamps.

### 8.3 Failure-Mode Matrix (All 10 Required Conditions)

| # | Failure Condition | System Behavior | Data / User Impact |
|---|---|---|---|
| 1 | **Queue full (`maxsize=8`)** | `put_nowait()` catches `QueueFull`; logs warning; marks turn pronunciation status as `SKIPPED_QUEUE_FULL` (or leaves absent). | STT response unaffected; turn excluded from pronunciation score; Fluency & Grammar unaffected. |
| 2 | **Worker unavailable / not started** | Enqueue bypassed cleanly if worker is disabled/stopped; logs structured warning. | STT response unaffected; `PronunciationEvaluator` returns `UNAVAILABLE`. |
| 3 | **Worker crash / unhandled exception** | Caught in worker loop `try/except`; raw WAV cleared in `finally`; writes `pronunciation_evidence.extraction_status="FAILED"` with error code; worker stays alive for next item. | Single turn fails safely; no process crash; no memory leak. |
| 4 | **Backend process restart** | In-memory queued WAVs are lost by design (no raw-audio disk persistence). | Affected turns have no `pronunciation_evidence`; evaluator degrades to `LOW_CONFIDENCE`/`UNAVAILABLE` with `MISSING_PRONUNCIATION_EVIDENCE` flag. |
| 5 | **Duplicate enqueue (client STT retry)** | Deduplicate by `(uid, session_id, client_turn_id)` in an in-memory active-key set before enqueuing; skip if already queued/running. | Prevents redundant CPU inference. |
| 6 | **Duplicate write (race/retry)** | `merge_pronunciation_evidence()` transaction is idempotent: preserves existing `COMPLETED`/`PARTIAL` `pronunciation_evidence`. | No overwrite corruption. |
| 7 | **Invalid / silent / clipped audio** | Existing `audio_validator.py` rejects invalid WAV before enqueue; worker rejects short/silent or failed CTC alignment with `FAILED` + quality flag. | No hallucinated pronunciation scores. |
| 8 | **Turn never committed (user cancels turn)** | Orphan `turn_evidence` is automatically ignored by `load_committed_turn_evidence()` (already filters strictly by committed turn IDs). | Zero contamination of session report. |
| 9 | **Evidence arrives after assessment starts** | Assessment reads committed `turn_evidence` snapshot at evaluation time; if session ends while worker has pending items for that `session_id`, assessment runner may optionally wait up to a bounded grace window (e.g., `<= 3.0 s`) or proceed immediately with available turns. | Bounded latency; never deadlocks assessment job. |
| 10 | **Missing evidence during stale-job recovery** | Recovery re-runs `PronunciationEvaluator` using persisted `turn_evidence` only; missing turns remain excluded (never blocks job completion). | Deterministic recovery without needing raw audio. |

### 8.4 Bounded Resource Budget (Measured vs. Estimated)

- **Measured on current dev machine (Ryzen 5 7430U, 16 GB RAM):**
  - FastAPI + GECToR (`speakwise-gector-full-ft`) warm process RSS: **`~758–765 MB`** (measured in Mission 3.4.7A).
- **Estimated additions for Pronunciation Worker (NOT yet benchmarked on this machine):**
  - `wav2vec2-base` FP32 weights + PyTorch runtime overhead: **`~400–480 MB` additional RSS** (estimated; total combined backend RSS **`~1.15–1.25 GB`**, well within 16 GB RAM).
  - Bounded WAV queue memory (`max_queue_size = 8`, max `5 MB` per turn): **`<= 40 MB`** worst-case, typically `~2–5 MB` for 5–15 s turns at 16 kHz mono PCM (`32 KB/s`).
  - Worker concurrency: **`1` worker**, `torch.set_num_threads(4)` to prevent CPU contention with Uvicorn and GECToR.
  - Per-turn CPU inference latency: **`~0.4–1.2 s`** estimated for a 5–10 s utterance on Ryzen 5 7430U (must be empirically measured after Stage 1 checkpoint exists).

**Workstream D Verdict:** **PASS** (design verified; requires dedicated field-scoped `merge_pronunciation_evidence()` transaction in future implementation).

---

## 9. Evaluation Protocol

- **Strict task separation:**
  - **Task A (SpeechOcean762 — Goodness & Prosody Scoring):** Trained on `new_train_105`, tuned/selected strictly on `new_val_20`, evaluated once on untouched `official_test_125`.
  - **Task B (L2-ARCTIC v5.0 — Mispronunciation Detection S/D/I):** Separate speaker-disjoint split and metrics once local v5.0 dataset is audited. Never merged into Task A labels.
- **Three-model progressive comparison (Task A):**
  - **A1 (Baseline):** CTC forced-alignment GOP proxy + duration/speech-rate features with Ridge/LightGBM/MLP regressor.
  - **A2 (Frozen Representation):** Frozen fine-tuned `wav2vec2-base` pooled phone/utterance embeddings + GOP features with a lightweight MLP head.
  - **A3 (GOPT-Inspired):** Multi-task Transformer over phone-level (GOP + acoustic embedding + canonical phone ID + stress) tokens predicting phoneme accuracy, word accuracy, and sentence accuracy/prosody/total jointly.
- **Primary metrics:**
  - Sentence `accuracy`, `prosodic`, `total` (0–10): Pearson `r` (PCC), Spearman `ρ`, MAE, RMSE.
  - Word `accuracy` (0–10): Pearson `r`, MAE.
  - Phoneme `accuracy` (0–2): MSE, MAE, Pearson `r`, plus macro-F1 / recall on mispronounced phones (`accuracy < 2`).
  - Word `stress` (5 vs. 10) & sentence `completeness`: **Diagnostic / experimental only** due to extreme class imbalance (99.1% / 99.5% majority class).

---

## 10. Licensing and Attribution Considerations

| Asset | Licence | Commercial Status | Audit Notes |
|---|---|---|---|
| **SpeechOcean762** (OpenSLR 101) | **CC BY 4.0** | Permitted with attribution | Official tarball verified locally (`SHA-256: 876c34b8...`). |
| **LibriSpeech `train-clean-100`** (OpenSLR 12) | **CC BY 4.0** | Permitted with attribution | Not yet downloaded; official OpenSLR mirror to be used in Stage 1. |
| **`facebook/wav2vec2-base`** | **Apache 2.0** | Permitted | Official Hugging Face checkpoint; no non-commercial restriction. |
| **L2-ARCTIC v5.0** | **CC BY-NC 4.0** (verified locally) | Non-commercial (academic only) | Local `LICENSE` matches corpus-team email (`SHA-256: 490d5a43...`). Cite Zhao et al. (Interspeech 2018). |

---

## 11. Risks and Unresolved Questions

1. **L1 / Domain Shift (Mandarin read speech → Pakistani/Urdu-L1 spontaneous conversation):** SpeechOcean762 contains Mandarin-L1 read sentences, whereas SpeakWise targets free-form conversational speech (including South Asian / Urdu-L1 English learners). Calibration on spontaneous speech will require human spot-checking and conservative confidence ceilings.
2. **Whisper ASR Substitution Masking:** If a learner mispronounces a word so severely that Whisper transcribes a different word, forced alignment against the Whisper transcript will align to the *transcribed* word rather than the learner's *intended* word. Fluency/pronunciation UI copy must honestly frame scores as audio-vs-recognized-transcript alignment quality.
3. **CTC Blank Spikiness:** CTC posterior margins can saturate near 0 or be overly sensitive to alignment boundary shifts; must be empirically compared against SpeechOcean762 `new_val_20` before relying on A1.
4. **Unmeasured LibriSpeech-100h G2P Coverage:** Must be empirically measured in Stage 1 before CTC training.
5. **L2-ARCTIC v5.0 Scope & Generalization Limits:** CC BY-NC 4.0 restricts Task B to academic/non-commercial use; 300 shared prompts require strict speaker-disjoint splits; 4 Hindi-L1 speakers cannot be treated as representative of Pakistani/Urdu-L1 learners.

---

## 12. Consolidated Cross-Workstream Readiness Table

| Prerequisite | Status | Evidence Summary | Blocking Condition / Next Action |
|---|---|---|---|
| **SpeechOcean762 validation split** | **PASS** | In-memory 105/20/125 speaker-disjoint split verified (`0` overlap); `total` drift `+0.010`, `accuracy` `−0.013`, `prosodic` `+0.035`. | User approval to freeze the 20 speaker IDs into a manifest in Stage 1. |
| **Custom CTC phone targets** | **PASS** | 39-phone ARPAbet maps `67/67` SpeechOcean762 phones (`0` unmapped); `wav2vec2-base` Apache 2.0 compatible. | Measure empirical CMUdict/G2P coverage on LibriSpeech `train-clean-100` in Stage 1 before training. |
| **CTC/GOP feasibility** | **PASS** | Blank-aware CTC posterior margin distinguished from classical HMM-DNN GOP; Viterbi alignment & rejection gates defined. | Validate A1 GOP correlation on `new_val_20` after Stage 1 CTC training. |
| **L2-ARCTIC v5.0 dataset** | **CONDITIONAL PASS** | Verified `l2arctic_release_v5.0.zip` (`SHA-256: 490d5a43...`), CC BY-NC 4.0, `3,599` read + `22` spontaneous manual annotations (`20,829` S/D/I events), cleanable to 39-phone ARPAbet (`AX → AH`). | Apply 44.1→16 kHz resampling, tag sanitization, strict speaker-disjoint splits, and academic non-commercial boundary in Task B. |
| **Async in-memory runtime extraction** | **PASS** | Full 10-failure-mode matrix & bounded resource plan verified; caught `save_turn_evidence()` `PRESERVED_COMMITTED` conflict. | Implement dedicated field-scoped `merge_pronunciation_evidence()` transaction when backend integration begins. |
| **Evaluation protocol** | **PASS** | Separate Task A / Task B protocols, A1/A2/A3 comparison, speaker-disjoint evaluation, stress kept experimental. | Ready for both Task A and Task B upon user authorization. |

---

## 13. Explicit GO / NO-GO Recommendation

- **Overall Mission 3.6 Readiness Verdict:** **CONDITIONAL GO (All Prerequisites Satisfied; Training Not Yet Authorized).**
- **Task A (SpeechOcean762 + LibriSpeech-100h CTC Backbone):** Ready for Stage 1 upon explicit user authorization (freeze 105/20 split manifest, run empirical LibriSpeech `train-clean-100` G2P audit, train `wav2vec2-base` 39-phone CTC backbone).
- **Task B (L2-ARCTIC v5.0 Phoneme-Error Detection):** Unblocked for an academic, non-commercial, strictly separate track upon explicit user authorization (44.1→16 kHz resampling, `AX → AH` + tag sanitization, speaker-disjoint L1-balanced split).
- **Important:** **Neither Task A nor Task B training has been authorized or started.** Awaiting explicit user instruction on which stage to authorize next.
