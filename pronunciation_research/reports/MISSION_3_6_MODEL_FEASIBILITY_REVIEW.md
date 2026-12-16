# SpeakWise AI — Mission 3.6: Dataset Audit Review & Acoustic Model Feasibility

**Date:** 2026-12-11  
**Mode:** Strictly read-only technical review + official documentation verification. Zero models trained, zero weights downloaded, zero backend/Android/Git/audit-report files modified.

---

## 1. SpeechOcean762 Label Imbalance & Suitability Analysis

### 1.1 Independent Re-Verification (Train vs. Test Parity — Directly Measured)

Re-auditing `resource/scores.json` and `resource/scores-detail.json` separately on the official `2,500 train` and `2,500 test` splits confirms that the reported distributions are **100% accurately calculated** and consistent across both splits:

| Label | Official Train (`2,500` utts) | Official Test (`2,500` utts) | Combined (`5,000` utts) | Scale & Official Documentation Match |
|---|---|---|---|---|
| Sentence `completeness == 10.0` | `2,490` (`99.6%`) / `<10`: **`10`** | `2,485` (`99.4%`) / `<10`: **`15`** | `4,975` (`99.5%`) / `<10`: **`25`** | **Scale nuance confirmed:** `README.md` & `scores-detail.json` use `[0.0, 1.0]` (e.g., utt `000050083`: `[1.0, 0.75, 0.75, 0.75, 0.75]`), whereas `scores.json` multiplies by `10×` (`7.5` on `[0.0, 10.0]`). |
| Word `stress == 10` vs. `5` | `15,689` (`99.0%`) / `5`: **`160`** | `15,840` (`99.2%`) / `5`: **`127`** | `31,529` (`99.1%`) / `5`: **`287`** | Matches `README.md` binary `{5, 10}` (`10` = correct or monosyllabic word; `5` = wrong stress). `0` other values. |
| Word `accuracy == 10` | `13,940 / 15,849` (`88.0%`) | `14,319 / 15,967` (`89.7%`) | `28,259 / 31,816` (`88.8%`) | Matches `README.md` `0–10` scale. |
| Phoneme `phones-accuracy == 2.0` | `37,707 / 47,076` (`80.1%`) / `<2.0`: **`9,369`** | `38,495 / 47,369` (`81.3%`) / `<2.0`: **`8,874`** | `76,202 / 94,445` (`80.7%`) / `<2.0`: **`18,243`** | Matches `README.md` `0–2` mean across 5 raters (`0.2` step increments). |

### 1.2 Supervised Learning Suitability & Dimension Prioritization

| Priority | Dimension(s) | Suitable for Supervised Learning? | Recommended Loss / Modeling Strategy | Recommended Evaluation Metrics |
|---|---|---|---|---|
| **Priority 1 (Core)** | Sentence `accuracy`, `prosodic`, `total` | **Yes** — well-distributed across `3–10` (`mean ~7.2–7.7`). | MSE / Huber loss (or Smooth L1) on normalized `[0, 1]` targets. | **Pearson Correlation Coefficient (PCC)**, **Spearman $\rho$**, **MAE**, **RMSE**. |
| **Priority 1 (Core)** | Phoneme `phones-accuracy` (`0.0–2.0`) | **Yes** — `9,369` non-perfect training phonemes (`19.9%`) provide substantial error signal despite `80.1%` ceiling. | Sample-weighted MSE / Huber loss (upweighting `<2.0` phones by e.g. `2×–3×`) or ordinal regression (CORAL/cumulative thresholds at `0.5, 1.5`). | **PCC**, **MSE/MAE** overall **and** stratified on `<2.0` phones; binary mispronunciation **F1 / PR-AUC** at threshold `<1.5`. |
| **Priority 2 (Secondary)** | Word `accuracy` (`0–10`) | **Yes, with weighting** — `88.0%` at `10.0`, `1,909` training words `<10`. | Weighted Huber loss + consistency with constituent phoneme predictions. | **PCC**, **MAE**, plus **MAE on `<10` words**. |
| **Priority 3 (Experimental / Low-Support)** | Word `stress` (`{5, 10}`) | **Weakly supervised only** — only **`160` negative training words** across 15,849 words (`1.0%`), heavily diluted by monosyllabic words automatically scored `10`. | Mask out monosyllabic words during loss computation; use binary cross-entropy with positive-class weight (`pos_weight`) or **Focal Loss**. Never report raw accuracy! | **Macro-F1**, **Minority-class (`stress=5`) Precision/Recall/F1**, **PR-AUC**. |
| **Defer / Exclude** | Sentence `completeness` & `fluency` | **Do not train `completeness`** (only `10` non-10 training examples, AND semantically undefined in SpeakWise's spontaneous conversation without a fixed prompt). **Exclude `fluency`** from pronunciation head to avoid duplicating Mission 3.3's dedicated `FluencyEvaluator`. | N/A | N/A |

---

## 2. Acoustic Model & CTC Feasibility (Technical Validation)

> **Critical correction to the earlier draft recommendation:** Standard **`facebook/wav2vec2-base-960h`** predicts **English characters** (`A–Z`, `'`, `|`, `<pad>`), **NOT phonemes**. A character-based CTC model **cannot** directly compute phoneme-level posterior probabilities or phoneme-level GOP! Using wav2vec2 for phoneme GOP strictly requires a **phoneme-level CTC head**.

### 2.1 Candidate Pretrained Models Verified from Official Hugging Face Documentation

| Model ID & Official Source | Params / Size (FP32) | Output Token Inventory | Phoneme Posteriors & CTC-GOP? | Licence | Compatibility & Failure Risks |
|---|---|---|---|---|---|
| `facebook/wav2vec2-base-960h` (Meta AI) | ~94M / ~360 MB | 32 English **characters** | **No** (character CTC only; useful as encoder or char alignment, NOT phoneme GOP) | Apache 2.0 | Cannot produce phoneme GOP directly. |
| `facebook/wav2vec2-lv-60-espeak-cv-ft` (Meta AI) | **~317M (Large)** / ~1.2 GB | 392 **eSpeak-NG IPA** tokens (`<pad>`=0, 20 ms hop) | **Yes** — frame-level IPA log-posteriors `(1, T, 392)` support CTC forced alignment & CTC-GOP | Apache 2.0 | **Heavy on local CPU** (~1.5–2 GB RAM, slow alongside GECToR); requires ARPAbet → eSpeak-IPA mapping; eSpeak diacritics/diphthong splits can cause token mismatches. |
| `facebook/wav2vec2-xlsr-53-espeak-cv-ft` (Meta AI) | **~317M (Large)** / ~1.2 GB | 392 **eSpeak-NG IPA** tokens | **Yes** (multilingual IPA) | Apache 2.0 | Same CPU memory/latency bottleneck as `lv-60-espeak`. |
| `bookbot/wav2vec2-ljspeech-gruut` (Bookbot) | **~94M (Base)** / ~360 MB | **Gruut IPA** tokens | **Yes** | Apache 2.0 *(verify repo card)* | Trained only on **single-speaker LJSpeech** (1 female US voice) → **high risk** of poor generalization on diverse L2 learner accents & children! |
| `vitouphy/wav2vec2-xls-r-300m-timit-phoneme` | **~315M (Large)** / ~1.2 GB | TIMIT / **ARPAbet** phones | **Yes** (native ARPAbet) | Apache 2.0 *(TIMIT training data has LDC restrictions; verify)* | Heavy 300M model on CPU; small TIMIT training set (630 native US speakers). |
| **Custom-aligned option:** `facebook/wav2vec2-base` fine-tuned on **LibriSpeech-100h** with a **39-phone CMU/ARPAbet CTC head** (trained once on Colab T4) | **~94M (Base)** / ~360 MB | **39 CMU/ARPAbet** phones + `<pad>` | **Yes** — exact 1:1 match with SpeechOcean762 & L2-ARCTIC! | Apache 2.0 (base) + CC BY 4.0 (LibriSpeech) | Requires ~1–2 h one-time Colab T4 CTC fine-tuning, but eliminates IPA mismatch AND fits comfortably on local CPU! |

### 2.2 Comparison of Approaches A vs. B

| Dimension | Approach A: Pretrained Phoneme CTC Model + CTC-GOP | Approach B: Frozen `wav2vec2-base` Encoder + Forced Alignment + Phoneme-Pooled Embeddings |
|---|---|---|
| **How it works** | Single forward pass produces frame phoneme log-posteriors → CTC Viterbi forced alignment gives phoneme boundaries `[t_start, t_end]` → CTC-GOP computes `log P(p_canonical) - max_{q != p} log P(q)` per aligned phoneme → small regressor/MLP scores phoneme/word/sentence. | Forced aligner (either MFA offline or a lightweight phoneme CTC head) gives phoneme boundaries → pool `wav2vec2-base` 768-dim hidden states (layer 8–12 weighted sum) within each phoneme span → project to `d_model` → GOPT-inspired Transformer predicts phoneme/word/sentence scores. |
| **Advantages** | Directly interpretable phoneme goodness scores; zero separate aligner needed; works natively at inference time on arbitrary transcripts. | Richer prosodic, spectral, and co-articulatory information (captures accent & prosody far better than scalar GOP alone); small `wav2vec2-base` (~94M) fits local CPU cleanly. |
| **Disadvantages** | Off-the-shelf Apache-2.0 phoneme CTC models are either **Large (317M, slow on CPU)** or **single-speaker (LJSpeech)**; IPA models require lossy ARPAbet↔IPA mapping; scalar GOP misses intonation/prosody. | Requires a reliable phoneme aligner at **both** training and live inference time; slightly higher head complexity (~1–2M params) and overfitting risk if unregularized. |
| **Failure cases** | CTC blank-peakiness ("spiky" posteriors) makes naive CTC-GOP poorly calibrated without log-posterior temperature/margin normalization; IPA mapping errors break alignment. | If forced alignment drifts by >50 ms on noisy or fast L2 speech, pooled embeddings mix adjacent phonemes and degrade phoneme-level accuracy. |

**Best Unified Architecture (Combining A + B in ONE 94M-parameter forward pass):**
If we use a **single `wav2vec2-base` (~94M) model with a 39-phone CMU/ARPAbet CTC head** (either verified open ARPAbet checkpoint or fine-tuned once on LibriSpeech-100h on Colab T4), **one CPU forward pass** yields BOTH:
1. **Frame-level ARPAbet CTC log-posteriors** → CTC forced alignment + CTC-GOP features (Approach A baseline), AND
2. **Intermediate 768-dim `wav2vec2-base` hidden states** → phoneme-span pooled embeddings (Approach B + GOPT-inspired multi-task head)!

---

## 3. SpeechOcean762 Alignment Feasibility

- **Required phoneme representation:** SpeechOcean762 provides exact canonical CMU/ARPAbet sequences per word in `scores.json` (`words[i].phones`, 67 symbols = 39 base ARPAbet phones with `0/1/2` lexical stress digits on vowels + 2 stressless anomalies `IH`, `UH`).
- **Expected transcript format:** Uppercase word list (`WE CALL IT BEAR`) already paired 1:1 with canonical `phones` — no G2P guessing is needed during SpeechOcean762 training! (At live SpeakWise inference, Whisper transcript words are converted to ARPAbet via `g2p-en` / CMUdict lookup.)
- **Handling stress-marked vowels:** Strip stress digits (`[012]`) when mapping to the 39-phone acoustic alignment inventory (so `IH0`, `IH1`, `IH2`, and bare `IH` all align cleanly to `IH`), while **retaining the original stress digit (`0/1/2/none`) as a separate embedding/feature** fed into the GOPT-inspired scoring head so word-stress information is never lost!
- **Uncertain / failed alignment handling:**
  - Validate alignment monotonicity, non-zero span coverage, and mean aligned CTC log-probability.
  - If CTC forced alignment fails (e.g., audio shorter than phoneme count, extreme background noise, or alignment confidence below threshold), explicitly mark the turn's pronunciation evidence `PARTIAL` or `UNAVAILABLE` — never fabricate zero or perfect scores.

---

## 4. L2-ARCTIC Compatibility (Official Documentation Only)

*(Dataset not yet locally acquired; all facts below are from official Texas A&M / Iowa State documentation and Zhao et al., 2018 — local file counts remain unverified until downloaded.)*

- **Phone inventory:** Standard ASCII **CMU/ARPAbet** (39-phone core, typically without stress digits or with strip-safe digits — *exact stress-digit presence to be verified on download*).
- **TextGrid structure:** Praat `.TextGrid` files in `annotation/` contain `words`, `phones`, and optional `comments` tiers with `[xmin, xmax]` timestamps.
- **Manual error annotation format (`phones` tier):**
  - Correct: `CPL`
  - Substitution: `CPL,PPL,s` (or `CPL,err,s` when distorted/unidentifiable; `*` suffix like `AO*` denotes strong accented subphonemic variant)
  - Deletion: `CPL,sil,d`
  - Addition/Insertion: `sil,PPL,a`
- **Mapping to SpeechOcean762's CMU/ARPAbet inventory:**
  - **Clean 1:1 core mapping:** Stripping stress digits from SpeechOcean762's 67 symbols maps directly onto L2-ARCTIC's 39-phone ARPAbet core.
  - **Errors that CANNOT be mapped cleanly:**
    1. `err` (unidentifiable distorted sound) — has no canonical ARPAbet target class; must map to an explicit `<DISTORTED/ERR>` or binary "mispronounced" target.
    2. `*`-marked subphonemic variants (`AO*`) — must be normalized (strip `*` for phone ID while optionally preserving an accented-variant flag).
    3. `sil,PPL,a` (additions) and `CPL,sil,d` (deletions) — represent structural length changes rather than 1:1 phoneme accuracy scores, confirming that L2-ARCTIC **must use a separate Task B error-detection head** rather than merging into SpeechOcean762's 0–2 phoneme regression target.

---

## 5. SpeakWise Runtime Feasibility (STT-Time Evidence Extraction)

| Resource / Aspect | Measured Baseline (Existing System) | Estimated Addition (`wav2vec2-base` 94M + small GOPT head on CPU) | Combined Estimate & Verdict |
|---|---|---|---|
| **Model loading RAM** | `GectorGrammarBackend`: **~425 MB delta** (`765 MB` total RSS — *measured in Step 1E*) | *Estimate:* **~380–450 MB** FP32 weights + runtime tensors | **~1.15–1.25 GB RSS** total — **Feasible** on 15.4 GB RAM laptop (`7.9 GB` free). *(By contrast, `wav2vec2-large` 317M would add ~1.3–1.6 GB → ~2.1–2.4 GB RSS — risky.)* |
| **Peak per-turn extraction RAM** | `audio_evidence_extractor.py`: <20 MB (*measured*) | *Estimate:* **~100–250 MB** transient activations for a 5–15 s turn (chunked/windowed if >20 s) | **Safe** with `torch.inference_mode()` and 20 s–30 s chunking. |
| **Additional CPU time / latency** | Groq Whisper STT: ~0.5–1.5 s network; `extract_turn_evidence`: <20 ms (*measured*) | *Estimate:* **~0.35–0.90 s** warm CPU inference for a 5–10 s turn (`wav2vec2-base`); ~3–5 s cold load once per process | **Acceptable if decoupled or bounded**; synchronous execution inside STT adds noticeable ~0.5–1.0 s per turn, whereas **asynchronous in-memory handoff** (copying `validated_audio.raw_bytes` to a bounded single-worker background extractor while returning `TranscribeResponse` immediately!) adds **0 ms** to user-perceived STT latency! |
| **Independence from STT** | `extract_turn_evidence()` already wrapped in `try/except` in `conversation.py` (*verified*) | Same isolation contract: any alignment/model/timeout error logs safely and never fails STT or conversation turn submission | **Fully independent.** |
| **Compact `turn_evidence` storage** | `TurnEvidenceDocumentSchema` stores word timestamps + scalar stats (~2–5 KB/turn — *measured*) | Compact per-turn `pronunciation_evidence` sub-document (turn-level scores, confidence, worst-N phoneme flags, summary GOP stats: **~1–3 KB/turn**; **zero** raw audio or frame arrays) | **Fits cleanly** well below Firestore's 1 MB document limit. |

---

## 6. Final Technical Recommendation

1. **Suitable acoustic model:** **`facebook/wav2vec2-base` (~94M params, Apache 2.0)** equipped with a **39-phone CMU/ARPAbet CTC head** (fine-tuned once on LibriSpeech-100h on Colab T4, or a verified multi-speaker ARPAbet checkpoint if available). **Reject** `facebook/wav2vec2-base-960h` for GOP (character-only), **reject** `bookbot/wav2vec2-ljspeech-gruut` (single-speaker LJSpeech), and **avoid** `wav2vec2-lv-60-espeak-cv-ft` / `XLS-R 300M` for local CPU deployment (~317M params too heavy alongside GECToR).
2. **Suitable alignment approach:** **CTC Viterbi forced alignment** (`torchaudio.functional.forced_align` or custom NumPy/PyTorch Viterbi) over the 39-phone ARPAbet CTC log-posteriors, with strict monotonicity & log-prob confidence fallback to `UNAVAILABLE` on alignment failure.
3. **GOP feasibility:** **High** once a 39-phone ARPAbet CTC head is used — compute margin-based CTC-GOP per aligned phoneme span as both an interpretable baseline (Approach A) and an auxiliary input feature to the GOPT-inspired head (Approach B).
4. **Phoneme inventory compatibility:** **Strong (1:1 core match)** between SpeechOcean762 and L2-ARCTIC via stress-stripped 39-phone CMU/ARPAbet, while passing SpeechOcean762 stress digits (`0/1/2/none`) as a separate feature and mapping L2-ARCTIC `err`/`*`/S/D/I tags strictly to a separate Task B head.
5. **Training architecture:** Train and compare **(1) Pure CTC-GOP baseline** vs. **(2) Frozen `wav2vec2-base` phoneme-pooled embeddings + CTC-GOP → GOPT-inspired multi-task Transformer head** on SpeechOcean762 (`105 train / 20 val / 125 frozen official test` speakers) on Colab T4. Keep L2-ARCTIC Task B (S/D/I error detection) strictly as a separate head once acquired.
6. **Label imbalance strategy:** Prioritize **sentence `accuracy`, `prosodic`, `total`** and **phoneme `phones-accuracy`** (with weighted Huber loss + stratified `<2.0` evaluation); treat **word `stress`** as secondary with monosyllable masking + focal/weighted BCE + PR-AUC/Macro-F1; **drop `completeness`** (99.5% constant & undefined in free conversation) and **exclude `fluency`** (already covered by Mission 3.3).
7. **Runtime feasibility:** **Feasible on local CPU** (~1.25 GB combined RSS with GECToR, ~0.4–0.9 s warm CPU per turn). Strongly recommend **asynchronous in-memory pronunciation evidence extraction** triggered from `POST /api/v1/stt/transcribe` (bounded worker, zero raw WAV persistence, 0 ms added to STT response time) writing compact ~2 KB evidence to `turn_evidence/{clientTurnId}`.
8. **Unresolved risks:** (a) L2-ARCTIC not yet acquired locally (pending user form submission); (b) Mandarin-L1 read speech vs. adult Pakistani/Urdu-L1 spontaneous speech domain shift requires calibration/honest confidence capping; (c) Whisper ASR substitutions on heavily mispronounced spontaneous words can mask errors; (d) `pronunciation_research/` must be added to `.gitignore` before any future Git commit.
