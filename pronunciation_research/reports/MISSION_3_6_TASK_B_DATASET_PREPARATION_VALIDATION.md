# SpeakWise AI — Mission 3.6 Task B: Dataset Preparation & Validation Report

**Date:** 2026-12-11  
**Source Corpus:** L2-ARCTIC v5.0 (`pronunciation_research/datasets/l2_arctic/original/l2arctic_release_v5.0.zip`, SHA-256 `490d5a43e48b0af84f6bce8e766ad453e8cd670521d5876bb4d0741cca304fda`)  
**Normalization Version:** `l2arctic-arpabet39-v1`  
**Status:** Prepared and validated (no model training, model downloads, backend integration, or Android changes performed).

---

## 1. Summary of Created Artifacts

- **Preparation & Validation Scripts:**
  - `pronunciation_research/scripts/prepare_l2_arctic_task_b.py`
  - `pronunciation_research/scripts/validate_l2_arctic_task_b.py`
- **Processed Dataset Root:** `pronunciation_research/datasets/l2_arctic/processed/`
  - `dataset_metadata.json` — Source archive SHA-256, normalization version, split policy, derivation rules, and exact summary counts.
  - `override_and_exclusion_audit.json` — Full forensic audit log of all 8 explicit anomaly overrides, 2 unresolved exclusions, and Scenario B excluded utterance count.
  - `scenario_a/split_manifest.json`, `train_annotations.jsonl`, `val_annotations.jsonl`, `test_annotations.jsonl`
  - `scenario_b/split_manifest.json`, `train_annotations.jsonl`, `val_annotations.jsonl`, `test_annotations.jsonl`, `excluded_utterances.json`
  - `suitcase/split_manifest.json`, `train_annotations.jsonl`, `val_annotations.jsonl`, `test_annotations.jsonl`

---

## 2. Actual Split Sizes & S/D/I Counts

### 2.1 Scenario A (Primary Read-Speech Benchmark — 12/6/6 Speaker-Disjoint)

All `3,599` manually annotated read-speech utterances are preserved across mutually disjoint speaker partitions (`6/6` L1 coverage and balanced gender in every partition):

| Partition | Speakers | L1s | Utts | Silence | Unresolved Excl. | **All-Errors View (`c / s / d / a`)** | **Phonemic-Only View (`c / s / d / a`)** |
|---|---:|---:|---:|---:|---:|---|---|
| **Train** | 12 (`6M/6F`) | 6/6 | 1,800 | 7,887 | 1 (`HJK/arctic_a0104` `Z_`) | `50,408 / 7,350 / 1,808 / 608` | `51,268 / 6,490 / 1,808 / 608` |
| **Val** | 6 (`3M/3F`) | 6/6 | 899 | 4,124 | 1 (`ERMS/arctic_a0097` `Y_`) | `25,577 / 3,549 / 671 / 242` | `25,776 / 3,350 / 671 / 242` |
| **Test** | 6 (`3M/3F`) | 6/6 | 900 | 3,636 | 0 | `25,646 / 3,199 / 941 / 242` | `25,700 / 3,145 / 941 / 242` |
| **Total** | **24** | **6/6** | **3,599** | **15,647** | **2** | **`101,631 / 14,098 / 3,420 / 1,092`** | **`102,744 / 12,985 / 3,420 / 1,092`** |

### 2.2 Scenario B (Secondary Diagnostic — 12/6/6 Speakers + 184/59/57 Disjoint Prompts)

An utterance is included only when both its speaker and prompt belong to the same partition (`1,443` included; `2,156` off-diagonal speaker/prompt combinations recorded in `scenario_b/excluded_utterances.json`):

| Partition | Speakers | Prompts | Utts | Silence | Unresolved Excl. | **All-Errors View (`c / s / d / a`)** | **Phonemic-Only View (`c / s / d / a`)** |
|---|---:|---:|---:|---:|---:|---|---|
| **Train** | 12 | 184 | 1,088 | 4,740 | 0 | `30,348 / 4,422 / 1,051 / 339` | `30,861 / 3,909 / 1,051 / 339` |
| **Val** | 6 | 59 | 177 | 791 | 0 | `4,982 / 662 / 136 / 46` | `5,015 / 629 / 136 / 46` |
| **Test** | 6 | 57 | 178 | 733 | 0 | `5,207 / 664 / 194 / 48` | `5,217 / 654 / 194 / 48` |
| **Total** | **24** | **300** | **1,443** | **6,264** | **0** | **`40,537 / 5,748 / 1,381 / 433`** | **`41,093 / 5,192 / 1,381 / 433`** |

### 2.3 Suitcase Corpus (Separate Spontaneous-Speech Generalization — 10/6/6 Speakers)

Kept strictly separate from read-speech partitions. **Small-sample warning:** Addition (`a`) counts are small in Validation (`20`) and Test (`28`) and must be reported with explicit sample-size caveats.

| Partition | Speakers | L1s | Silence | Unresolved Excl. | **All-Errors View (`c / s / d / a`)** | **Phonemic-Only View (`c / s / d / a`)** |
|---|---:|---:|---:|---:|---|---|
| **Train** | 10 | 6/6 | 484 | 0 | `3,272 / 753 / 179 / 42` | `3,336 / 689 / 179 / 42` |
| **Val** | 6 | 6/6 | 410 | 0 | `2,357 / 482 / 140 / 20` | `2,412 / 427 / 140 / 20` |
| **Test** | 6 | 6/6 | 278 | 0 | `2,066 / 438 / 137 / 28` | `2,116 / 388 / 137 / 28` |
| **Total** | **22** | **6/6** | **1,172** | **0** | **`7,695 / 1,673 / 456 / 90`** | **`7,864 / 1,504 / 456 / 90`** |

---

## 3. Normalization Policy & Evaluation Views

- **Immutable source preservation:** Original ZIPs and extracted TextGrids were untouched. Every normalized JSONL record preserves `raw_label`, `original_cpl`, `original_ppl`, original `error_type`, `cpl_stress`, `ppl_stress`, `is_accented`, `source_file`, `interval_index`, `[xmin_sec, xmax_sec]`, `norm_version="l2arctic-arpabet39-v1"`, `override_applied`, and `review_status`.
- **Two reproducible evaluation views:**
  - **All-errors view (`error_type`):** Preserves all original S/D/I labels, including same-phone accented `*` deviations (`1,112` read + `169` Suitcase).
  - **Phonemic-only view (`phonemic_only_error_type`):** Reclassifies intervals where `error_type == "substitution" and norm_cpl == norm_ppl and is_accented == True` as `"correct"` without altering original labels.

---

## 4. Explicit Overrides & Unresolved Exclusions

- **8 explicit overrides applied (keyed strictly by `(source_file, raw_label)` — zero blanket regex):**
  - `OVR-01` (`ABA/annotation/arctic_a0025.TextGrid`, idx 23): `ER)` → `ER0`
  - `OVR-02` (`BWC/annotation/arctic_a0434.TextGrid`, idx 31): `D_` → `D`
  - `OVR-03` (`NCC/annotation/arctic_a0051.TextGrid`, idx 34): `sil,AH),a` → `sil,AH0,a`
  - `OVR-04` (`SVBI/annotation/arctic_a0365.TextGrid`, idx 12): `V,V8,s` → `V,V*,s`
  - `OVR-05` (`TXHC/annotation/arctic_b0418.TextGrid`, idx 40): `W\`` → `W` *(Note: the actual TextGrid raw string is `W\``, whereas the prompt's markdown table rendered `` `W`` due to backtick escaping.)*
  - `OVR-06` (`TXHC/annotation/arctic_b0488.TextGrid`, idx 40): `V\`\`` → `V`
  - `OVR-07` (`suitcase_corpus/annotation/txhc.TextGrid`, idx 246): `R,ER),s` → `R,ER0,s`
  - `OVR-08` (`suitcase_corpus/annotation/ybaa.TextGrid`, idx 347): `AO1,AH!,s` → `AO1,AH1,s`
- **2 unresolved exclusions (`review_status="excluded_unresolved"`, `norm_cpl=None`, `norm_ppl=None`):**
  - `EXC-01` (`ERMS/annotation/arctic_a0097.TextGrid`, idx 4): `Y_` (IPA tier shows `j,d͡ʒ,s`)
  - `EXC-02` (`HJK/annotation/arctic_a0104.TextGrid`, idx 5): `Z_` (IPA tier shows `z,dz,s`)

---

## 5. Automated Validation Results (`20 / 20 PASS`)

Executed `python pronunciation_research/scripts/validate_l2_arctic_task_b.py` after generation:

1. `source_archive_sha256` — **PASS** (`490d5a43e48b0af84f6bce8e766ad453e8cd670521d5876bb4d0741cca304fda`)
2. `extracted_corpus_intact` — **PASS** (all 25 inner ZIPs pass `testzip()`)
3. `scenario_a_no_speaker_overlap` — **PASS** (`12 / 6 / 6`)
4. `scenario_a_6_l1_coverage` — **PASS** (`6/6` L1s in Train/Val/Test)
5. `scenario_a_unique_utterances` — **PASS** (`3,599`)
6. `scenario_b_no_speaker_overlap` — **PASS** (`12 / 6 / 6`)
7. `scenario_b_6_l1_coverage` — **PASS** (`6/6` L1s in Train/Val/Test)
8. `scenario_b_unique_utterances` — **PASS** (`1,443`)
9. `suitcase_no_speaker_overlap` — **PASS** (`10 / 6 / 6`)
10. `suitcase_unique_utterances` — **PASS** (`22`)
11. `scenario_a_preserves_all_read` — **PASS** (`3,599`)
12. `scenario_b_prompt_disjoint` — **PASS** (`184 / 59 / 57`, `0` overlap)
13. `scenario_b_utterance_accounting` — **PASS** (`1,443 + 2,156 = 3,599`)
14. `suitcase_separate` — **PASS** (`22` recordings, `10 / 6 / 6`)
15. `normalized_inventory_and_views` — **PASS** (all tokens in 39-ARPAbet or permitted special tokens; metadata matches JSONL recomputation)
16. `eight_overrides_exact` — **PASS** (`OVR-01` through `OVR-08`)
17. `two_unresolved_excluded` — **PASS** (`ERMS/arctic_a0097` `Y_`, `HJK/arctic_a0104` `Z_`)
18. `sdi_totals_match_corpus` — **PASS** (`read=(14098,3420,1092)`, `suitcase=(1673,456,90)`)
19. `no_blanket_punctuation_stripping` — **PASS** (`normalize_single_phone('D_')` raises `ValueError`)
20. `deterministic_reproducibility` — **PASS** (`15` output files byte-for-byte identical on re-run)

---

## 6. Readiness Verdict

**READY FOR MODEL-TRAINING CONFIGURATION REVIEW.** All Task B manifests, normalized datasets, audit logs, and validation checks are complete, reproducible, and verified. Model training has not been started.
