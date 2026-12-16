# SpeakWise AI — Mission 3.6 Task B: Split Design & Phone Normalization Audit

**Date:** 2026-12-11  
**Dataset:** L2-ARCTIC v5.0 (`pronunciation_research/datasets/l2_arctic/extracted/`, original archive `l2arctic_release_v5.0.zip`, SHA-256 `490d5a43e48b0af84f6bce8e766ad453e8cd670521d5876bb4d0741cca304fda`)  
**Mode:** Strictly read-only methodological audit. No original dataset files, annotations, existing reports, backend code, or Android code were modified. No production split manifests or normalized training datasets were written to disk. No models were trained or downloaded.

---

## 1. Executive Summary

This audit resolves two methodological prerequisites for **Mission 3.6 Task B (L2-ARCTIC v5.0 phoneme-level pronunciation error detection)** before any dataset generation or training begins:

1. **Speaker & Prompt Leakage (Workstream 1):**
   - Exhaustive inspection of all `3,599` manually annotated read-speech utterances across `24` speakers (`6` L1s × `4` speakers) confirmed `300` unique annotated prompts: `100` shared across all 6 L1 groups (`99` by all 24 speakers, `1` by 23 speakers) and `200` L1-targeted prompts (`119` single-L1, `64` two-L1, `15` three-L1, `2` four-L1).
   - A `16 / 4 / 4` speaker split **cannot** be L1-balanced (only `4/6` L1 groups appear in Validation and `4/6` in Test). A **`12 / 6 / 6` speaker-disjoint split** (`2` train / `1` val / `1` test per L1; gender-balanced `6M/6F`, `3M/3F`, `3M/3F`; placing `ASI` and `SKA` in Train) achieves **6/6 L1 coverage** and **100% Suitcase Corpus coverage (`6/6` L1s)** in both Validation and Test.
   - **Scenario A (`12 / 6 / 6`, unseen speakers, familiar prompts)** is recommended as the **primary Task B evaluation** (`1,800` train / `899` val / `900` test utterances; `242` additions in both val and test).
   - **Scenario B (`12 / 6 / 6` + 60/20/20 disjoint prompts, unseen speakers AND unseen prompts)** is feasible as a **secondary diagnostic leakage check** (`1,088` train / `177` val / `178` test utterances), but discards **60.0%** of annotated utterances and shrinks additions (`a`) to `46` (val) and `48` (test).
   - **Suitcase Corpus (`22` spontaneous speakers, `22` files)** provides a **PASS** separate spontaneous-speech evaluation (`10` train / `6` val / `6` test speakers aligned to the `12 / 6 / 6` speaker split; reported strictly separately from read speech).

2. **Phone Normalization & Keyboard Anomaly Forensics (Workstream 2):**
   - Across all `146,976` phone intervals (`135,890` read + `11,086` Suitcase), there are **`0` structurally broken S/D/I tags**.
   - **Critical methodological discovery:** Three proposed rules (`*` stripping, `[012]` stress stripping, and `AX → AH` collapse) cause `norm_cpl == norm_ppl` in **`1,286` human-annotated substitutions** (`1,112` read + `169` Suitcase same-phone accented `*` deviations like `R,R*,s`; `3` read + `1` Suitcase stress-only substitutions like `IY1,IY0,s`; and `1` Suitcase `AH,AX,s`). Therefore, `error_type` **must always be preserved from the original annotation tag** (never recomputed from normalized phones), and `is_accented` and stress metadata must be retained as separate fields.
   - **Critical forensic discovery on the 10 keyboard anomalies:** Inspecting the `IPA` tier at the exact timestamp revealed that **2 of the 10 anomalies (`Y_` in `ERMS/arctic_a0097` and `Z_` in `HJK/arctic_a0104`) have explicit substitution annotations in the `IPA` tier (`j,d͡ʒ,s` and `z,dz,s`)**! Blindly stripping `_` would silently mislabel real pronunciation errors as "correct". Those 2 intervals are classified as **UNRESOLVED and excluded from model targets** pending human adjudication. The remaining **8** anomalies have clear `IPA`/forced-alignment evidence supporting explicit, versioned overrides (never blind regex stripping).
   - **Mapping coverage:** Because 2 intervals remain unresolved, safe mapping is **`99.9985%`** (`130,155 / 130,157` non-silence intervals with the 8 evidence-backed overrides; `130,147 / 130,157` = `99.9923%` with all 10 excluded) — **not 100%**.

---

## 2. Workstream 1 — Speaker & Prompt Leakage Audit

### 2.1 Corpus Verification (Actual Annotation & Prompt Metadata)

Verified directly from `pronunciation_research/datasets/l2_arctic/extracted/` (`24` speaker ZIPs + `suitcase_corpus.zip`):

- **24 read-speech speakers** across 6 L1 groups (`4` speakers per L1, `2M / 2F` each), `3,599` manually annotated read utterances (`150` per speaker, except `YBAA` with `149`).
- **22 Suitcase Corpus spontaneous speakers** (`ASI` [Hindi M] and `SKA` [Arabic F] did not participate), `22` manually annotated spontaneous recordings, `0` shared read prompts.
- **Prompt sharing across the `300` unique annotated read-speech prompts:**
  - Shared by all **6 L1s** (`24` speakers for 99 prompts, `23` speakers for 1 prompt): **`100` prompts**
  - Shared by **4 L1s** (`16` speakers): **`2` prompts**
  - Shared by **3 L1s** (`12` speakers): **`15` prompts**
  - Shared by **2 L1s** (`8` speakers): **`64` prompts**
  - Exclusive to **1 L1** (`4` speakers): **`119` prompts** (`Arabic: 28`, `Hindi: 32`, `Chinese: 24`, `Spanish: 24`, `Korean: 11`, `Vietnamese: 0`)

| L1 | Speaker | Gender | Read Utts | Read Correct | Read `s` | Read `d` | Read `a` | Read Err % | Suitcase (c / s / d / a) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Arabic | `ABA` | M | 150 | 4,502 | 402 | 31 | 78 | 10.19% | 378 / 95 / 11 / 5 |
| Arabic | `SKA` | F | 150 | 4,328 | 571 | 59 | 116 | 14.70% | *Not recorded* |
| Arabic | `YBAA` | M | 149 | 4,572 | 331 | 31 | 30 | 7.90% | 288 / 51 / 10 / 4 |
| Arabic | `ZHAA` | F | 150 | 4,434 | 404 | 99 | 50 | 11.09% | 304 / 41 / 7 / 10 |
| Chinese | `BWC` | M | 150 | 4,045 | 696 | 206 | 44 | 18.95% | 337 / 72 / 34 / 2 |
| Chinese | `LXC` | F | 150 | 4,015 | 709 | 216 | 58 | 19.67% | 300 / 103 / 33 / 12 |
| Chinese | `NCC` | F | 150 | 4,356 | 536 | 55 | 31 | 12.49% | 312 / 42 / 15 / 3 |
| Chinese | `TXHC` | M | 150 | 4,324 | 492 | 128 | 73 | 13.81% | 386 / 27 / 17 / 7 |
| Hindi | `ASI` | M | 150 | 4,053 | 761 | 120 | 26 | 18.29% | *Not recorded* |
| Hindi | `RRBI` | M | 150 | 4,429 | 451 | 65 | 47 | 11.28% | 248 / 109 / 15 / 2 |
| Hindi | `SVBI` | F | 150 | 4,113 | 717 | 89 | 28 | 16.86% | 197 / 58 / 18 / 2 |
| Hindi | `TNI` | F | 150 | 4,380 | 491 | 68 | 8 | 11.46% | 362 / 120 / 19 / 4 |
| Korean | `HJK` | F | 150 | 4,586 | 330 | 4 | 7 | 6.92% | 446 / 46 / 9 / 1 |
| Korean | `HKK` | M | 150 | 4,498 | 318 | 103 | 44 | 9.37% | 525 / 121 / 17 / 7 |
| Korean | `YDCK` | F | 150 | 4,421 | 450 | 58 | 24 | 10.74% | 1,048 / 126 / 59 / 4 |
| Korean | `YKWK` | M | 150 | 4,327 | 462 | 129 | 30 | 12.55% | 433 / 83 / 32 / 1 |
| Spanish | `EBVS` | M | 150 | 3,939 | 876 | 194 | 93 | 22.79% | 313 / 120 / 22 / 10 |
| Spanish | `ERMS` | M | 150 | 4,102 | 855 | 56 | 43 | 18.87% | 288 / 108 / 18 / 2 |
| Spanish | `MBMPS` | F | 150 | 4,424 | 530 | 63 | 26 | 12.27% | 330 / 69 / 12 / 0 |
| Spanish | `NJS` | F | 150 | 4,370 | 561 | 80 | 38 | 13.45% | 318 / 99 / 22 / 0 |
| Vietnamese | `HQTV` | M | 150 | 3,752 | 809 | 477 | 72 | 26.58% | 118 / 31 / 9 / 1 |
| Vietnamese | `PNV` | F | 150 | 4,154 | 631 | 246 | 16 | 17.69% | 328 / 38 / 14 / 2 |
| Vietnamese | `THV` | F | 150 | 3,698 | 926 | 406 | 67 | 27.45% | 173 / 46 / 23 / 5 |
| Vietnamese | `TLV` | M | 150 | 3,811 | 789 | 437 | 43 | 24.98% | 263 / 68 / 40 / 6 |

### 2.2 Evaluation Scenarios Defined

- **Scenario A — Unseen speakers, familiar prompts:** Train, Validation, and Test speaker sets are strictly mutually disjoint, while read-speech prompts may appear across partitions. **What it measures:** Generalization of phoneme-error detection to *new speakers* across all L1s when sentence content/lexicon overlaps with training prompts. It cannot isolate whether a sequence model memorized sentence-specific phone transitions from the 300 prompts.
- **Scenario B — Unseen speakers AND unseen prompts:** Both speaker sets and prompt sets are strictly mutually disjoint across Train, Validation, and Test (`prompts_train ∩ prompts_val = ∅`, `prompts_train ∩ prompts_test = ∅`, `prompts_val ∩ prompts_test = ∅`). **What it measures:** Strict generalization to *both* unseen speakers and unseen linguistic contexts (zero prompt memorization).

### 2.3 Candidate Split Comparison (`12 / 6 / 6` vs. `16 / 4 / 4`)

**Why `16 / 4 / 4` is rejected as the primary L1-balanced split:** Because L2-ARCTIC has **6 L1 groups** (4 speakers each), allocating only 4 speakers to Validation and 4 speakers to Test makes L1 balance mathematically impossible — **2 L1 groups have zero speakers in Validation and 2 L1 groups have zero speakers in Test** (e.g., 0 Chinese/Spanish in Val; 0 Arabic/Korean in Test).

**Proposed `12 / 6 / 6` L1-balanced, gender-balanced, Suitcase-aligned speaker allocation (proposal only; not frozen):**
- **Train (12 speakers — 2 per L1, 6M/6F; includes `ASI` & `SKA`):** `ABA` (Ar M), `SKA` (Ar F), `BWC` (Zh M), `LXC` (Zh F), `ASI` (Hi M), `SVBI` (Hi F), `HJK` (Ko F), `HKK` (Ko M), `EBVS` (Es M), `MBMPS` (Es F), `HQTV` (Vi M), `PNV` (Vi F).
- **Validation (6 speakers — 1 per L1, 3M/3F; 6/6 in Suitcase):** `YBAA` (Ar M), `NCC` (Zh F), `RRBI` (Hi M), `YDCK` (Ko F), `ERMS` (Es M), `THV` (Vi F).
- **Test (6 speakers — 1 per L1, 3M/3F; 6/6 in Suitcase):** `ZHAA` (Ar F), `TXHC` (Zh M), `TNI` (Hi F), `YKWK` (Ko M), `NJS` (Es F), `TLV` (Vi M).

*(For Scenario B, the 300 prompts were stratified across the 100 common prompts and 200 L1-targeted prompts into mutually disjoint `184` train / `59` val / `57` test prompts, i.e., ~60% / 20% / 20%.)*

| Split & Scenario | Partition | Spks | L1s | Prompts | Utts | Correct (%) | Sub `s` (%) | Del `d` (%) | Add `a` (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`12/6/6` Scenario A** | Train | 12 | 6/6 | 300 | 1,800 | 50,409 (83.77%) | 7,350 (12.21%) | 1,808 (3.00%) | 608 (1.01%) |
| *(Speaker-disjoint)* | Val | 6 | 6/6 | 300 | 899 | 25,578 (85.15%) | 3,549 (11.81%) | 671 (2.23%) | 242 (0.81%) |
| | Test | 6 | 6/6 | 300 | 900 | 25,646 (85.41%) | 3,199 (10.65%) | 941 (3.13%) | 242 (0.81%) |
| **`12/6/6` Scenario B** | Train | 12 | 6/6 | 184 | 1,088 | 30,348 (83.93%) | 4,422 (12.23%) | 1,051 (2.91%) | 339 (0.94%) |
| *(Spk + Prompt disjoint)* | Val | 6 | 6/6 | 59 | 177 | 4,982 (85.51%) | 662 (11.36%) | 136 (2.33%) | **46 (0.79%)** |
| | Test | 6 | 6/6 | 57 | 178 | 5,207 (85.18%) | 664 (10.86%) | 194 (3.17%) | **48 (0.79%)** |
| **`16/4/4` Scenario A** | Train | 16 | 6/6 | 300 | 2,399 | 68,128 (85.03%) | 9,228 (11.52%) | 2,032 (2.54%) | 731 (0.91%) |
| *(Incomplete L1s in Val/Test)* | Val | 4 | **4/6** | 252 | 600 | 16,888 (84.34%) | 2,243 (11.20%) | 699 (3.49%) | 194 (0.97%) |
| | Test | 4 | **4/6** | 259 | 600 | 16,617 (82.67%) | 2,627 (13.07%) | 689 (3.43%) | 167 (0.83%) |
| **`16/4/4` Scenario B** | Train | 16 | 6/6 | 184 | 1,452 | 41,059 (85.17%) | 5,555 (11.52%) | 1,188 (2.46%) | 409 (0.85%) |
| *(Spk + Prompt disjoint)* | Val | 4 | **4/6** | 49 | 119 | 3,320 (84.69%) | 432 (11.02%) | 138 (3.52%) | **30 (0.77%)** |
| | Test | 4 | **4/6** | 50 | 120 | 3,374 (81.87%) | 572 (13.88%) | 143 (3.47%) | **32 (0.78%)** |

**Key Limitation of Scenario B:** Intersecting speaker-disjointness with prompt-disjointness necessarily discards off-diagonal speaker×prompt cells — dropping **`2,156 / 3,599` (60.0%)** of annotated utterances in `12/6/6` and leaving only **`46`** additions in Val and **`48`** additions in Test. It is therefore **not** suitable as the sole training/evaluation split, but **is** valuable as a secondary diagnostic check on prompt-leakage sensitivity (and even stronger when evaluating a Scenario A-trained model only on held-out prompts in a dedicated prompt-holdout run).

### 2.4 Suitcase Corpus (Separate Spontaneous-Speech Generalization)

Aligned strictly to the proposed `12 / 6 / 6` speaker split (zero speaker overlap with Read Train):

| Partition | Suitcase Spks | L1s | Correct (%) | Sub `s` (%) | Del `d` (%) | Add `a` (%) |
|---|---:|---:|---:|---:|---:|---:|
| Train (held out or optional spontaneous train) | 10 | 6/6 | 3,272 (77.06%) | 753 (17.73%) | 179 (4.22%) | 42 (0.99%) |
| **Val (spontaneous eval)** | **6** | **6/6** | 2,357 (78.59%) | 482 (16.07%) | 140 (4.67%) | **20 (0.67%)** |
| **Test (spontaneous eval)** | **6** | **6/6** | 2,066 (77.41%) | 438 (16.41%) | 137 (5.13%) | **28 (1.05%)** |

- **Feasibility:** **PASS** as a strictly separate spontaneous-speech generalization benchmark (zero shared read prompts; 6/6 L1 coverage in both Val and Test). Because additions (`a`) have only `20` (Val) and `28` (Test) instances — and two Spanish speakers (`MBMPS`, `NJS`) have `0` additions in Suitcase — Suitcase addition F1 must be reported with explicit sample-size caveats alongside binary error F1 and substitution/deletion F1. Never merge Suitcase scores with read-speech scores.

### 2.5 Split Recommendation (Proposal Only)

- **Primary evaluation:** **Scenario A** with **`12 / 6 / 6`** speaker-disjoint, L1- and gender-balanced split (`100%` of read annotations preserved; `6/6` L1s in all partitions; `242` additions in Val and Test).
- **Secondary evaluation:** **Scenario B** (`12 / 6 / 6` + disjoint 60/20/20 prompts) as a **diagnostic prompt-leakage audit** (reporting performance delta vs. Scenario A to verify the model is not memorizing prompts).
- **Spontaneous generalization evaluation:** **Suitcase Corpus** (`6` Val / `6` Test speakers matching the `12 / 6 / 6` speaker split), reported in a separate table.

---

## 3. Workstream 2 — Phone Normalization Audit

### 3.1 Immutable Source Principle

All original TextGrid `phones` tier labels are treated as immutable source records. Normalization is specified as a pure, versioned projection (`norm_version = "l2arctic-arpabet39-v1-proposal"`) in which every normalized record retains its exact original `raw_label`, source file, speaker, prompt, and interval `[xmin, xmax]`.

### 3.2 Independent Evaluation of Proposed Normalization Rules

| # | Rule | Original → Proposed | Occurrences (Read / Suitcase) | Safety Verdict | Information Lost & Retention Mechanism |
|---|---|---|---|---|---|
| 1 | **`AX` / `AX0` → `AH`** | `AX`, `AX0` → `AH` | Read: `0` norm, `1` CPL, `283` PPL<br>Suitcase: `8` norm, `10` CPL, `65` PPL | **CONDITIONAL** | Collapses schwa (`AX`) into `AH`. Causes **1** self-substitution (`suitcase/mbmps`: `AH,AX,s`). **Retain:** `original_cpl`, `original_ppl`, and source `error_type="s"`. |
| 2 | **Strip stress `[012]`** | `AA1` → `AA`, `AH0` → `AH`, etc. | Read: `41,047` norm, `5,570` CPL, `2,332` PPL<br>Suitcase: `3,235` norm, `684` CPL, `232` PPL | **CONDITIONAL** | Drops lexical/produced vowel stress. Causes **4** self-substitutions (`3` read: `IY1,IY0,s`, `AH1,AH0,s`, `ER1,ER0,s`; `1` suitcase: `ER1,ER,s`). **Retain:** `cpl_stress`, `ppl_stress`, and source `error_type="s"`. |
| 3 | **Handle `*` accent marker** | `R*` → `R` + `is_accented=True` | Read: `0` norm, `0` CPL, `1,496` PPL<br>Suitcase: `0` norm, `0` CPL, `274` PPL | **CONDITIONAL** | **`1,112` read + `169` suitcase** substitutions are same-phone accented deviations (`R,R*,s`, `K,K*,s`). Stripping `*` without a flag makes `norm_cpl == norm_ppl`. **Retain:** `is_accented=True` boolean + source `error_type="s"`; evaluate both *all-errors* and *phonemic-only* metrics. |
| 4 | **Whitespace around commas / edges** | `" DH, D, s "` → `["DH","D","s"]` | Read: `3,185` outer, `4,403` comma-ws<br>Suitcase: `318` outer, `1,215` comma-ws | **SAFE** | None (explicitly documented formatting artifact in `README.md`). |
| 5 | **Case-normalize flags & special tokens** | `S/D` → `s/d`; `SIL` → `sil`; `ERR` → `err` | Read: `181` etype, `7` SIL, `2` ERR<br>Suitcase: `1` etype, `0` SIL, `0` ERR | **SAFE** | None (`0` structurally invalid 3-part tags after case normalization). |
| 6 | **Ten keyboard anomalies** | See Section 3.3 forensic table | Read: `8` instances<br>Suitcase: `2` instances | **CONDITIONAL (8 override / 2 EXCLUDE)** | Blanket regex stripping is **REJECTED** because 2 instances (`Y_`, `Z_`) hide real substitutions documented in the `IPA` tier. |

### 3.3 Forensic Investigation of All Ten Keyboard Anomalies

Every unmapped symbol across all `146,976` phone intervals was inspected against its exact file, word, surrounding phones, forced-alignment `textgrid/` phone, and human `IPA` tier at the same timestamp:

| # | File & Interval `[xmin, xmax]` | Role | Raw Label | Word | FA Phone | `IPA` Tier at Timestamp | Evidence Assessment & Disposition |
|---|---|---|---|---|---|---|---|
| 1 | `ABA/arctic_a0025` `[2.58, 2.74]` | normal | `ER)` | `cooler` | `ER0` | `""` | Shift+`0` = `)` typo for `ER0`. **Evidence-backed override → `ER0` (`ER`, stress `0`)** (pending human sign-off). |
| 2 | `BWC/arctic_a0434` `[5.31, 5.38]` | normal | `D_` | `pounds` | `D` | `""` | Trailing `_` typo on unchanged `D`. **Evidence-backed override → `D`** (pending human sign-off). |
| 3 | `ERMS/arctic_a0097` `[0.31, 0.35]` | normal | `Y_` | `you` | `Y` | **`j,d͡ʒ,s`** | **CONFLICT:** `IPA` tier explicitly marks a **substitution (`Y → JH`)**, not a correct `Y`! **UNRESOLVED — EXCLUDE from model targets** (do NOT auto-correct to `Y`). |
| 4 | `HJK/arctic_a0104` `[0.44, 0.47]` | normal | `Z_` | `was` | `S` | **`z,dz,s`** | **CONFLICT:** `IPA` tier explicitly marks a **substitution (`z → dz`)**, not a correct `Z`! **UNRESOLVED — EXCLUDE from model targets** (do NOT auto-correct to `Z`). |
| 5 | `NCC/arctic_a0051` `[3.99, 4.07]` | PPL | `sil,AH),a` | `faintly` | `T` | `sil,ə,a` | Shift+`0` = `)` typo for `AH0`; `IPA` confirms schwa addition. **Evidence-backed override → `sil,AH0,a`**. |
| 6 | `SVBI/arctic_a0365` `[0.97, 1.00]` | PPL | `V,V8,s` | `even` | `V` | `v,v*,s` | Unshifted `8` instead of `*` (Shift+`8`); `IPA` explicitly confirms `v,v*,s`. **Evidence-backed override → `V,V*,s`**. |
| 7 | `TXHC/arctic_b0418` `[4.19, 4.25]` | normal | `W\`` | `willowy` | `W` | `""` | Stray backtick on unchanged `W`. **Evidence-backed override → `W`**. |
| 8 | `TXHC/arctic_b0488` `[4.17, 4.22]` | normal | `V\`\`` | `ourselves` | `V` | `""` | Stray backticks on unchanged `V`. **Evidence-backed override → `V`**. |
| 9 | `suitcase/txhc` `[33.02, 33.10]` | PPL | `R,ER),s` | `separate` | *(n/a)* | `ɹ,ɚ,s` | Shift+`0` = `)` typo for `ER0`; `IPA` confirms `ɚ`. **Evidence-backed override → `R,ER0,s`**. |
| 10 | `suitcase/ybaa` `[52.75, 52.81]` | PPL | `AO1,AH!,s` | `wrong` | *(n/a)* | `ɒ,ʌ,s` | Shift+`1` = `!` typo for `AH1`; `IPA` confirms `ʌ`. **Evidence-backed override → `AO1,AH1,s`**. |

### 3.4 Annotation Structure & 39-Phone Mapping Validation

- **Structural integrity:** `0` malformed S/D/I tags across all `3,621` manually annotated files. Every deletion (`3,420` read + `456` suitcase) has `PPL == sil`; every addition (`1,092` read + `90` suitcase) has `CPL == sil`; every substitution (`14,098` read + `1,673` suitcase) has non-`sil` `CPL` and `PPL`.
- **`err` tokens (unidentifiable perceived phone):** `269` in read `PPL` + `4` in Suitcase `PPL` (`0` in `CPL`). These remain valid substitution/addition events with `norm_ppl = "ERR"` (excluded only from confusion-matrix *target-phone* classification, retained in binary error and S/D/I detection).
- **Silence / non-speech intervals:** `15,647` read (`sil`, `sp`, `""`, `spn`) + `1,172` Suitcase (`sil`, `sp`, `""`) — separated cleanly from speech phones.
- **Mapping validation counts (Read + Suitcase combined):**
  - Total phone-tier intervals: **`146,976`** (`16,819` silence/empty + **`130,157`** speech/error intervals).
  - Unique raw labels: `1,458` (read), `523` (Suitcase).
  - Distinct 39-phone ARPAbet symbols covered: **`39 / 39`** in both Read and Suitcase.
  - Mapped cleanly by deterministic rules alone: **`130,147 / 130,157` (`99.9923%`)** (`10` unmapped).
  - Mapped with the 8 evidence-backed explicit overrides: **`130,155 / 130,157` (`99.9985%`)** (`2` unresolved: `Y_`, `Z_` excluded pending human review).
  - **Does any transformation change S/D/I classification?** **No**, *strictly provided* that `error_type` is copied from the raw tag before normalization and never re-derived from `norm_cpl == norm_ppl`.

### 3.5 Proposed Normalized Schema (Design Proposal Only)

```json
{
  "norm_version": "l2arctic-arpabet39-v1-proposal",
  "subset": "read | suitcase",
  "speaker_id": "ASI",
  "l1": "Hindi",
  "prompt_id": "arctic_a0003",
  "source_file": "ASI/annotation/arctic_a0003.TextGrid",
  "interval_index": 12,
  "xmin_sec": 0.77,
  "xmax_sec": 0.97,
  "raw_label": "TH,T*,s",
  "error_type": "correct | substitution | deletion | addition",
  "original_cpl": "TH",
  "original_ppl": "T*",
  "norm_cpl": "TH",
  "norm_ppl": "T",
  "cpl_stress": null,
  "ppl_stress": null,
  "is_accented": true,
  "is_unidentifiable_err": false,
  "is_same_phone_after_norm": false,
  "override_applied": null,
  "review_status": "valid | excluded_unresolved"
}
```

---

## 4. Workstream 3 — Final Methodological Recommendation

### 4.1 Decision Table

| Decision | Verdict | Rationale |
|---|---|---|
| **Scenario A speaker-disjoint evaluation** | **PASS** | `12 / 6 / 6` split preserves 100% of read annotations, achieves `6/6` L1 and gender balance in every partition, and provides `242` additions in both Val and Test. Recommended as **primary** Task B benchmark. |
| **Scenario B speaker-and-prompt-disjoint evaluation** | **CONDITIONAL** | Feasible as a **secondary diagnostic leakage check** (`177` val / `178` test utts), but discards 60.0% of data and drops additions to `46` / `48`. |
| **Suitcase spontaneous-speech evaluation** | **PASS** | `6` Val / `6` Test speakers aligned to the `12 / 6 / 6` split (`6/6` L1s, zero shared prompts). Report strictly separately from read speech, with explicit sample-size caveats for additions (`20` / `28`). |
| **39-phone normalization specification** | **CONDITIONAL** | Safe and reproducible (`99.9985%` coverage) **only if** `error_type` is preserved from raw tags, `is_accented` & stress metadata are retained separately, and both strict + phonemic-only metrics are reported. |
| **Ten keyboard anomaly handling** | **CONDITIONAL** | Blanket regex stripping is **rejected**. Approve explicit versioned overrides for the 8 `IPA`/FA-verified typos and **exclude** the 2 conflicting intervals (`Y_`, `Z_`) pending human review. |

### 4.2 Overall Task B Methodology Verdict

**CONDITIONAL PASS — Ready for Human Sign-Off on Split Policy & Normalization Spec (Training Not Yet Authorized).**

### 4.3 Explicit Epistemic Separation

- **Verified directly from the corpus:** All 24 speakers, 300 prompt-sharing counts, 3,599 read + 22 Suitcase manual annotation inventories, exact S/D/I counts (`14,098/3,420/1,092` and `1,673/456/90`), `0` structurally broken tags, `1,286` post-normalization self-substitutions, and forensic `IPA`/FA evidence for all 10 keyboard anomalies (including the `Y_` and `Z_` `IPA` conflicts).
- **Proposed methodology (not yet frozen or generated):** The `12 / 6 / 6` speaker allocation, Scenario B 60/20/20 prompt partition, `l2arctic-arpabet39-v1-proposal` schema, and 8 explicit typo overrides + 2 exclusions.
- **Still requires human review:** Sign-off on (1) freezing the `12 / 6 / 6` speaker split, (2) approving the 8 explicit typo overrides and excluding `ERMS/arctic_a0097` (`Y_`) and `HJK/arctic_a0104` (`Z_`), and (3) deciding whether primary Task B reporting includes or separates same-phone accented `*` deviations (`1,281` cases).
- **Cannot be decided until training & evaluation:** Whether prompt overlap in Scenario A materially inflates metrics relative to Scenario B, whether deletion/addition F1 is statistically stable on Suitcase (`20`/`28` additions), and how well a read-trained Task B model generalizes to spontaneous learner speech.
