# SpeakWise AI — Mission 3.6: Pronunciation Training & Evaluation Protocol

**Date:** 2026-12-11  
**Mode:** Strictly research & read-only protocol design. Zero models trained, zero weights downloaded, zero packages installed, zero backend/Android/existing research/Git files modified.

---

## 1. Executive Recommendation

- **Go / No-Go Verdict for Training Right Now:** **CONDITIONAL NO-GO (Resolve 4 Pre-Training Decisions First).**
  - **Task A (SpeechOcean762 scoring):** Ready to move to **Stage 1 (Alignment & CTC-GOP Baseline)** *immediately after* approving: (1) the phoneme-CTC acoustic model choice, (2) score-stratified speaker validation split (fixing the +0.49 prosodic drift found in our initial demographic-only 105/20 split), and (3) final target scope (dropping `completeness`, treating `word stress` as experimental).
  - **Task B (L2-ARCTIC phoneme-error detection):** **Blocked on local ingestion & audit** of the user's newly obtained L2-ARCTIC v5.0 archive (`pronunciation_research/datasets/l2_arctic/original/` is currently empty; local README/licence and TextGrid statistics remain unverified until placed and audited).
- **Recommended Technical Path (Staged & Evidence-Driven):**
  1. Build a **39-phone CMU/ARPAbet CTC acoustic model** on `facebook/wav2vec2-base` (~94M params, Apache 2.0) via LibriSpeech-100h CMUdict+G2P conversion on Colab T4 (one-time ~1–2 h job), OR evaluate an existing verified phoneme-CTC checkpoint first as a fast reference.
  2. Run **3 progressively stronger baselines** on SpeechOcean762 (`105 train / 20 score+demographic-stratified val / 125 frozen official test` speakers):
     - **Model 1:** Pure CTC-GOP + Ridge/MLP baseline.
     - **Model 2:** Frozen `wav2vec2-base` phoneme-pooled embeddings + lightweight MLP.
     - **Model 3:** Phoneme-pooled `wav2vec2-base` + CTC-GOP + stress/duration features → **GOPT-inspired multi-task Transformer** (only kept if it measurably beats Models 1 & 2 on the 20-speaker validation split!).
  3. Keep **Task B (L2-ARCTIC S/D/I detection)** strictly separate with its own sequence/segment classification head and speaker-disjoint split. Never merge SpeechOcean762 and L2-ARCTIC labels into a single score.

---

## 2. Dataset Suitability & Label Analysis

### Dataset-to-Task Mapping Table

| Dataset | Licence | Role in SpeakWise Research | Included Targets | Excluded / Deferred Targets | Local Audit Status |
|---|---|---|---|---|---|
| **SpeechOcean762** (OpenSLR 101) | **CC BY 4.0** | **Task A:** Continuous pronunciation-quality scoring | Sentence `accuracy`, `prosodic`, `total`; Phoneme `phones-accuracy` (`0–2`); Word `accuracy` (`0–10`); Experimental: Word `stress` (`{5, 10}` masked to polysyllabic words) | Sentence `completeness` (99.5% = 10.0; undefined in free conversation); Sentence `fluency` (duplicates Mission 3.3 `FluencyEvaluator`) | **Verified locally** (5,000 scored utts, 250 speakers, 94,445 phones) |
| **L2-ARCTIC v5.0** (PSI Lab, Texas A&M) | **CC BY-NC 4.0** | **Task B:** Discrete phoneme-error detection (S/D/I) + cross-accent validation | Manual `annotation/*.TextGrid` (~3,599 utts): `Correct`, `Substitution`, `Deletion`, `Addition` (+ `err` / `*` handling) | Remaining ~23,268 unannotated utts (must NOT be treated as manually labelled error data); never mixed into Task A 0–10 scoring | **Unverified locally** (user has official access; archive not yet in `l2_arctic/original/`) |

### Explicit Score Normalization Policy (SpeechOcean762)
- `scores.json` uses `[0, 10]` for sentence/word scores and `[0.0, 2.0]` for `phones-accuracy`; `scores-detail.json` uses `[0.0, 1.0]` for `completeness`.
- **Protocol rule:** All Task A training targets are explicitly normalized to `[0.0, 1.0]` (`sentence / 10.0`, `word / 10.0`, `phone / 2.0`) during training and de-normalized back to original human scales (`0–10` / `0–2`) for reporting MAE, RMSE, PCC, and Spearman $\rho$.

---

## 3. Phone-Target Generation Strategy for LibriSpeech

LibriSpeech provides **word-level uppercase orthographic transcripts only** — it cannot be used directly as phoneme CTC targets without explicit grapheme-to-phoneme conversion.

### Strategy Comparison & Recommended Pipeline

1. **Primary Lookup — CMU Pronouncing Dictionary (`cmudict`):**
   - Deterministic, high-precision mapping of standard English words to 39-phone CMU/ARPAbet with lexical stress (`0/1/2`).
   - Covers ~95–98% of LibriSpeech-100h word tokens directly.
2. **OOV Fallback — Neural G2P (`g2p-en` / Sequitur):**
   - Handles proper nouns, rare inflections, and hyphenated words absent from CMUdict, outputting identical ARPAbet symbols.
   - Log exact OOV rate and reject/flag utterances with non-ASCII or unconvertible tokens.
3. **Handling Multiple Valid Pronunciations (Pronunciation Variants):**
   - CMUdict lists variants (e.g., `THE`: `DH AH0` vs. `DH IY0`; `READ`: `R IY1 D` vs. `R EH1 D`).
   - **Recommended approach:** Use canonical primary pronunciation for initial CTC training (proven effective in prior wav2vec2-phoneme literature because CTC marginalizes over alignments and tolerates minor lexical noise), OR optionally run a 1-pass forced-alignment re-selection over CMUdict variants using the initial checkpoint to pick the acoustically best-matching variant per utterance.
4. **Mapping to the 39-Phone Acoustic Inventory & Stress Separation:**
   - Strip stress digits (`[012]`) from vowels during CTC target creation (`AA0/AA1/AA2` → `AA`, matching SpeechOcean762's `67` symbols including bare `IH`/`UH` and L2-ARCTIC's ARPAbet core cleanly).
   - Keep lexical stress (`0/1/2/none`) as a **separate input feature** in Task A's scoring head rather than tripling the CTC vowel classes (which would hurt CTC acoustic probability calibration).
5. **Reliability Assessment:**
   - Generated CMUdict+G2P targets are **sufficiently reliable for training a 39-phone English CTC acoustic model** on LibriSpeech-100h (~28,539 utterances, 251 native speakers) for alignment and CTC-GOP extraction. However, because LibriSpeech is **native US/UK read speech**, its CTC posteriors reflect native acoustic prototypes — which is actually **desirable** for GOP (measuring deviation from native canonical acoustics), though it must be calibrated carefully for L2 accents so accented-but-intelligible speech is not over-penalized.

---

## 4. Acoustic-Model Comparison

| Candidate Model | Params / FP32 Size | Output Token Inventory | Phoneme Posteriors & CTC-GOP? | CMU/ARPAbet Compatibility | Local CPU Feasibility (16 GB RAM, alongside GECToR) | Licence & Restrictions | Generalization Limitations |
|---|---:|---|---|---|---|---|---|
| `facebook/wav2vec2-base-960h` | 94M / ~360 MB | 32 English **characters** | **No** (character CTC only; NOT phoneme GOP) | None directly | Comfortable (~400 MB RAM, ~0.4 s/turn est.) | Apache 2.0 | Native LibriSpeech; cannot score phonemes directly. |
| `facebook/wav2vec2-lv-60-espeak-cv-ft` | **317M** / ~1.2 GB | 392 **eSpeak-NG IPA** tokens | **Yes** | Requires lossy ARPAbet→eSpeak-IPA mapping | **Tight / Slow** (~1.5–2 GB RAM; ~2.1–2.4 GB with GECToR; ~1.5–3.5 s/turn est.) | Apache 2.0 | eSpeak diacritic/diphthong mismatches; heavy on CPU. |
| `facebook/wav2vec2-xlsr-53-espeak-cv-ft` | **317M** / ~1.2 GB | 392 **eSpeak-NG IPA** tokens | **Yes** (multilingual IPA) | Requires lossy ARPAbet→eSpeak-IPA mapping | **Tight / Slow** (same ~317M footprint) | Apache 2.0 | Multilingual IPA helpful for L2 accents, but too heavy for local CPU runtime. |
| `bookbot/wav2vec2-ljspeech-gruut` | 94M / ~360 MB | **Gruut IPA** tokens | **Yes** | Requires ARPAbet→Gruut-IPA mapping | Comfortable (~400 MB RAM) | Apache 2.0 *(verify card)* | **Severe limitation:** trained on single-speaker female LJSpeech — poor generalization to diverse male/child/L2 speakers. |
| **`facebook/wav2vec2-base` + custom 39-phone ARPAbet CTC head** *(LibriSpeech-100h)* | **94M** / ~360 MB | **39 CMU/ARPAbet** + `<pad>` | **Yes** (native ARPAbet CTC posteriors + 768-dim hidden states in 1 pass) | **100% 1:1 native match** with SpeechOcean762 & L2-ARCTIC | **Practical** (~420 MB RAM; ~1.2 GB combined with GECToR; ~0.4–0.9 s/turn est.) | Apache 2.0 (base) + CC BY 4.0 (LibriSpeech) | Requires 1–2 h one-time Colab T4 CTC training; native LibriSpeech acoustics require L2 calibration on SpeechOcean762. |

---

## 5. Forced Alignment & CTC-GOP Methodology

1. **Forced Alignment (`torchaudio.functional.forced_align` / Viterbi over CTC log-posteriors):**
   - Given frame-level log-posteriors $\log P(c \mid x_t)$ at 50 Hz (20 ms/frame) and canonical 39-phone sequence $p_1, \dots, p_L$, compute the highest-probability monotonic CTC alignment path yielding exact frame spans $[s_i, e_i]$ per phoneme $p_i$.
   - **Failure / uncertainty guards:** Reject alignment (mark turn `UNAVAILABLE`) if audio frame count $T < L$, if alignment fails to reach end state, or if mean aligned log-prob falls below a validated floor.
2. **CTC-GOP Feature Computation (per aligned phoneme $p_i$ over frames $t \in [s_i, e_i]$):**
   - Canonical log-posterior: $\bar{\ell}_{p_i} = \frac{1}{e_i - s_i + 1} \sum_{t=s_i}^{e_i} \log P(p_i \mid x_t)$ (excluding blank-dominated frames or using max-frame pooling over non-blank frames to counter CTC peakiness).
   - Log-posterior ratio (margin GOP): $\text{GOP}_{\text{margin}}(p_i) = \bar{\ell}_{p_i} - \max_{q \neq p_i, q \neq \text{blank}} \bar{\ell}_q$.
   - Auxiliary per-phoneme acoustic scalars: phoneme duration (frames & z-normalized relative duration), log-posterior entropy, and blank-frame ratio.
3. **Phoneme-Span Pooled Embeddings:**
   - Extract learnable weighted average of `wav2vec2-base` hidden layers (e.g., layers 6–12, 768-dim), mean-pool over $[s_i, e_i]$, and project via linear layer (`768 → d_model`) concatenated with canonical phone embedding + stress-digit embedding + CTC-GOP scalars.

---

## 6. Task A Training Protocol (SpeechOcean762 — Pronunciation Quality Scoring)

### Three-Model Experimental Progression
1. **Baseline A1 — Pure CTC-GOP + Ridge / 2-layer MLP:**
   - *Inputs:* Scalar CTC-GOP features + phoneme duration + canonical phone ID (utterance-level summary stats for sentence heads).
   - *Purpose:* Interpretable lower bound; establishes how much signal pure GOP carries without 768-dim neural embeddings.
2. **Model A2 — Frozen `wav2vec2-base` Phoneme-Pooled Embeddings + Lightweight MLP:**
   - *Inputs:* Mean-pooled 768-dim hidden states per phoneme + CTC-GOP + stress embedding → shared projection (`768 → 128`) + independent linear/MLP heads for phoneme, word (mean-pooled over word's phones), and sentence (attention-pooled over utterance phones).
   - *Purpose:* Tests whether rich acoustic representations beat pure GOP without Transformer complexity.
3. **Model A3 — GOPT-Inspired Multi-Task Transformer *(explicitly NOT verbatim Kaldi-GOPT)*:**
   - *Inputs:* Same projected phoneme-level sequence (`d_model=128`, max length 100 phones) + positional + canonical-phone + stress embeddings.
   - *Architecture:* 2–3 Transformer encoder layers (4 heads, dropout 0.2) + `[CLS]` tokens for sentence `accuracy`, `prosodic`, `total`; word-pooled head for word `accuracy` (and experimental masked `stress`); token-level head for phoneme `phones-accuracy`.
   - *Selection rule:* Adopt A3 **only** if it outperforms A1 and A2 on the 20-speaker validation split across primary metrics.

### Targets, Loss Functions & Hyperparameters
- **Primary targets:** Sentence `accuracy`, `prosodic`, `total` (Huber loss on `[0, 1]`); Phoneme `phones-accuracy` (sample-weighted Huber loss, upweighting `< 2.0` phones by `2.0×–3.0×`; also compare against **CORAL ordinal regression** with thresholds `0.5` and `1.5` on validation!).
- **Secondary targets:** Word `accuracy` (weighted Huber loss); Experimental word `stress` (loss masked to polysyllabic words only + focal/weighted BCE, tiny loss weight `0.1` so it never distorts primary heads).
- **Training protocol:** AdamW (`lr=1e-3` for frozen-encoder heads, weight decay `1e-2`, cosine/linear decay with 10% warmup, gradient clipping `1.0`, batch size `16–32`, max `30` epochs, early stopping patience `6` on validation composite PCC, 3 fixed seeds `{42, 123, 777}` reporting mean ± std).

---

## 7. Task B Training Protocol (L2-ARCTIC — Phoneme Error Detection)

*(Executed ONLY after official L2-ARCTIC v5.0 archive is placed locally and audited.)*

### TextGrid-to-Label Conversion Rules
- Parse `annotation/*.TextGrid` `phones` tier (`xmin`, `xmax`, `text`):
  1. `CPL` (plain ARPAbet) → class `0: CORRECT`.
  2. `CPL,PPL,s` or `CPL,err,s` (including `*`-marked accented variants like `AO*`) → class `1: SUBSTITUTION` (preserve separate `is_accented_variant` / `is_err_distorted` audit flags; never treat `err` as a valid ARPAbet class).
  3. `CPL,sil,d` → class `2: DELETION` (cannot be treated as 1:1 regression — modeled as a structural omission class over the expected phoneme position using surrounding left/right acoustic context).
  4. `sil,PPL,a` → class `3: ADDITION` (modeled via **inter-phoneme / frame-boundary insertion detector** between adjacent canonical phonemes rather than forcing it onto a canonical phoneme slot!).
  5. Intervals with `xmax <= xmin`, empty/corrupted labels, or unaligned silence boundaries → explicitly excluded and counted in audit logs.
- **Architecture:** Frozen `wav2vec2-base` + BiLSTM or 2-layer Transformer over canonical phone sequence + left/right boundary acoustic context:
  - **Head B1 (3-class per canonical phone):** `CORRECT` vs. `SUBSTITUTION` vs. `DELETION` (with class-balanced focal loss).
  - **Head B2 (binary per inter-phone boundary):** `NO_ADDITION` vs. `ADDITION` (with `pos_weight` / focal loss).
- **Evaluation metrics:** Per-class Precision, Recall, F1 (`CORRECT`, `SUBSTITUTION`, `DELETION`, `ADDITION`), **Macro-F1**, PR-AUC for each error type, and full confusion matrix — reported overall and broken down by L1 group (noting the small 1-speaker/L1 test size).

---

## 8. Experimental Baselines, Metrics & Workflow

```text
[1. Freeze Speaker Splits] ──► [2. Train/Verify 39-Phone ARPAbet CTC (Colab T4)]
                                          │
                                          ▼
                   [3. Forced Alignment + Cache CTC-GOP & wav2vec2 Features]
                                          │
                 ┌────────────────────────┴────────────────────────┐
                 ▼                                                 ▼
    [Task A: SpeechOcean762]                            [Task B: L2-ARCTIC (once audited)]
    A1 (GOP) vs A2 (MLP) vs A3 (GOPT-inspired)          B1 (Sub/Del) + B2 (Add) vs GOP threshold
    Select best on 20-spk Val (3 seeds)                 Evaluate via 4-fold Speaker-Disjoint CV
                 │                                                 │
                 ▼                                                 ▼
    [Final Frozen 125-Spk Official Test Eval]           [Per-L1 & Macro-F1 Error Report]
```

- **Task A Metrics:**
  - Sentence (`accuracy`, `prosodic`, `total`): **PCC**, **Spearman $\rho$**, **MAE**, **RMSE**.
  - Phoneme (`phones-accuracy`): **PCC**, **MAE/RMSE** (overall + stratified on `< 2.0` phones + per-phoneme-class breakdown for vowels/fricatives/stops/liquids), plus binary mispronunciation **F1 / PR-AUC** (`< 1.5`).
  - Word (`accuracy` / experimental `stress`): **PCC / MAE** (word accuracy); **Macro-F1 / Minority-class F1 / PR-AUC** (stress).

---

## 9. Speaker-Independent Validation Strategy (Verified Against Actual Data)

### SpeechOcean762 — Empirical Audit of Initial 105/20 Split
Directly checking our initial demographic-only 105/20 split (`seed=42`) revealed **proficiency drift**:

| Split | Speakers (Child / Adult) | Utterances | Sent `accuracy` Mean | Sent `prosodic` Mean | Sent `total` Mean | Phone `<2.0` % | Word `stress=5` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial `train_105` | 105 (49 / 56) | 2,100 | `7.566` | `7.344` | `7.117` | `20.43%` | `143` (`1.07%`) |
| Initial `val_20` | 20 (9 / 11) | 400 | `7.893` *(+0.33)* | `7.835` *(+0.49)* | `7.518` *(+0.40)* | `17.09%` *(−3.34%)* | `17` (`0.67%`) |
| Official `test_125` | 125 (64 / 61) | 2,500 | `7.696` | `7.502` | `7.263` | `18.73%` | `127` (`0.80%`) |

- **Required correction before training:** Re-stratify the 20 validation speakers jointly by **(age group × gender × speaker-mean `total` score quartile)** so `val_20` matches `train_105` and `test_125` within `±0.10` mean score and `±1.0%` phoneme error rate. Keep `official_test_125` **100% untouched** until final evaluation.

### L2-ARCTIC — Speaker-Independent Strategy
- 24 speakers (6 L1 × 4 speakers: 2M, 2F).
- Single fixed split (`12 train / 6 val / 6 test`, 1 speaker/L1 in val and test) has **high speaker variance**.
- **Recommended protocol:** Use **4-fold speaker-disjoint cross-validation** (each fold holds out 1 speaker per L1 = 6 test speakers, 1 per L1 = 6 val speakers, 2 per L1 = 12 train speakers; zero speaker overlap across splits) so every speaker is evaluated out-of-fold while keeping L1 coverage balanced.

---

## 10. Generalization Risks, Limitations & Academically Unsafe Claims

- **What models CAN learn:** Acoustic goodness of English phonemes, segmental clarity, word-level pronunciation accuracy, and read-speech prosodic smoothness on Mandarin-L1 (SpeechOcean762) and 6-L1 read speech (L2-ARCTIC).
- **What models CANNOT reliably generalize to without local data:** Spontaneous Pakistani/Urdu-L1 conversational English, code-switching, rapid conversational coarticulation, and Whisper ASR substitution errors masking mispronunciations.
- **Additional evaluation data eventually needed:** A small consented pilot evaluation set (e.g., 10–15 Pakistani university speakers × 5–10 spontaneous turns) rated by English instructors/phoneticians to calibrate confidence and thresholds.
- **Claims that are academically UNSAFE / UNSUPPORTED (never make these):**
  1. *"Our pronunciation model is validated for Pakistani or Urdu-L1 English speakers."* (False — neither dataset contains Urdu-L1 speakers; Hindi-L1 in L2-ARCTIC has only 4 read-speech speakers.)
  2. *"We reproduced GOPT."* (False unless exact 84-dim Kaldi GOP inputs and architecture are used — call it **GOPT-inspired**.)
  3. *"Our model assesses spontaneous completeness or fluency from SpeechOcean762."* (False — completeness is 99.5% constant and undefined in open conversation.)
  4. *"All 26,867 L2-ARCTIC utterances are manually labelled for pronunciation errors."* (False — only ~3,599 are manually annotated.)
  5. *"Whisper transcripts alone evaluate pronunciation."* (False — acoustic waveform analysis is mandatory.)

---

## 11. Runtime & SpeakWise Backend/Android Integration Design

- **Proposed architecture (zero raw WAV persistence, mirroring Mission 3.3 & 3.5):**
  1. During `POST /api/v1/stt/transcribe`, `validated_audio.raw_bytes` is copied into an in-memory bounded single-worker **PronunciationEvidenceDispatcher** (`max_queue_size=8`, `max_audio_bytes=5MB`, cap ~40 MB queued RAM) keyed by `(uid, session_id, client_turn_id)`.
  2. STT returns `TranscribeResponse` immediately (**honest overhead estimate:** ~5–15 ms memory copy + enqueue, NOT "zero"; if queue is full, drop cleanly and log `PRONUNCIATION_QUEUE_FULL` — never block or fail STT!).
  3. Background worker runs `wav2vec2-base` ARPAbet CTC alignment + scoring head on CPU, merges compact `pronunciation_evidence` (~1–3 KB: turn score, confidence, alignment quality, worst-5 phoneme flags — zero raw audio/frame arrays) transactionally into `users/{uid}/sessions/{sessionId}/turn_evidence/{clientTurnId}` (idempotent upsert, preserving fluency evidence).
  4. Post-session `AssessmentPipelineRunner` loads `shared_evidence` and runs `PronunciationEvaluator` with independent lease checkpointing; missing/crashed turns remain honestly `UNAVAILABLE` or lower confidence (raw audio is gone after worker crash/restart — accepted trade-off of zero raw-audio retention).
- **Measured vs. Estimated Runtime Footprint (Ryzen 5 7430U, 15.41 GB RAM, CPU):**
  - *Measured:* `GectorGrammarBackend` RSS = `765 MB` (`+425 MB` delta); warm GECToR = `80–317 ms`/turn; `audio_evidence_extractor` = `<20 ms`.
  - *Estimated (must be benchmarked before production integration):* `wav2vec2-base` (94M FP32) + small head = `+380–450 MB` RAM (combined RSS **`~1.15–1.25 GB`**); cold load `~3–5 s`; warm CPU inference **`~0.4–0.9 s`/turn** for 5–10 s speech (chunked if >20 s); contention if GECToR and wav2vec2 run simultaneously on CPU is avoided by serializing or bounding PyTorch intra-op threads (`torch.set_num_threads(4)`).

---

## 12 & 13. Licensing, Attribution, Compute & Storage Requirements

- **Licences & Attribution:**
  - SpeechOcean762: **CC BY 4.0** (cite Zhang et al., Interspeech 2021).
  - L2-ARCTIC v5.0: **CC BY-NC 4.0** (academic/non-commercial only; cite Zhao et al., Interspeech 2018; *confirm exact bundled `LICENSE`/`README` text once placed locally*).
  - `facebook/wav2vec2-base`: **Apache 2.0**; LibriSpeech-100h: **CC BY 4.0**.
- **Compute & Storage Estimates:**
  - *Training (Google Colab T4, 16 GB VRAM):* LibriSpeech-100h ARPAbet CTC fine-tune (~1–2 h once); SpeechOcean762 feature extraction (~5–8 min); Task A models A1/A2/A3 (~5–20 min total across 3 seeds); Task B L2-ARCTIC (~10–20 min).
  - *Local disk (35.58 GB free currently):* SpeechOcean762 (~1.1 GB archive+extracted, *measured*); L2-ARCTIC v5.0 (~3–5 GB est.); `wav2vec2-base` + heads (~0.5 GB est.); isolated `pronunciation_research/.venv` (~1.5 GB est.) → **~7–8 GB total** (fits comfortably in 35.58 GB free).

---

## 14, 15 & 16. Unresolved Decisions, Staged Plan & Go/No-Go Recommendation

### Unresolved Decisions Requiring User Approval
1. **Acoustic CTC backbone:** Approve training a **39-phone CMU/ARPAbet CTC head on `facebook/wav2vec2-base` (LibriSpeech-100h on Colab T4)**, OR test an existing IPA checkpoint (`facebook/wav2vec2-lv-60-espeak-cv-ft`) first as an offline-only reference?
2. **SpeechOcean762 validation split:** Approve regenerating the 20-speaker validation split with **joint demographic + score-quartile stratification** before any training?
3. **L2-ARCTIC v5.0 local audit:** Place the official L2-ARCTIC v5.0 archive into `pronunciation_research/datasets/l2_arctic/original/` so we can run `audit_datasets.py` and verify its exact licence/TextGrid counts before Task B?
4. **Runtime trade-off:** Confirm **asynchronous in-memory extraction during STT** (accepting that a server crash mid-turn loses that turn's raw audio rather than persisting WAVs to disk)?

### Recommended Staged Implementation Plan (Do Not Start Until Approved)
- **Stage 1:** Place & audit L2-ARCTIC v5.0 locally + freeze score-stratified SpeechOcean762 `105/20/125` split manifest + add `pronunciation_research/` to `.gitignore`.
- **Stage 2:** Train/verify 39-phone ARPAbet CTC `wav2vec2-base` on Colab T4 + verify CTC forced alignment on SpeechOcean762.
- **Stage 3:** Run fair Task A comparison (A1 GOP vs. A2 MLP vs. A3 GOPT-inspired, 3 seeds) on SpeechOcean762 validation, then evaluate winner once on frozen `test_125`.
- **Stage 4:** Run Task B (L2-ARCTIC S/D/I detection, 4-fold speaker-disjoint CV) independently.
- **Stage 5:** Benchmark local CPU latency/RAM alongside GECToR before any SpeakWise backend/Android integration.

### Final Go/No-Go Answer
**Are we ready to train?** **Not quite yet — NO-GO until the 4 decisions above are approved** (specifically: fixing the score-skewed 20-speaker SpeechOcean762 validation split, confirming the 39-phone ARPAbet CTC backbone path, and locally auditing the L2-ARCTIC v5.0 archive for Task B). Once approved, Stage 1–2 can begin cleanly and reproducibly.
