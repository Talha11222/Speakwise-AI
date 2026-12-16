# SpeakWise AI — Mission 3.6 Stage 1: Part A G2P Coverage Report

**Date:** 2026-12-13  
**Notebook:** `pronunciation_research/notebooks/mission_3_6_stage1_ctc_readiness.ipynb`  
**Config Source of Truth:** `pronunciation_research/configs/mission_3_6_ctc_training_config.json` (`mission-3.6-ctc-v1-proposal`)  
**Execution Status:** **PENDING COLAB EXECUTION (NOT YET RUN)**

---

## 1. Gate Verdict

| Gate | Verdict | Reason |
|---|---|---|
| **Part A — LibriSpeech `train-clean-100` G2P Coverage Audit** | **BLOCKED (Pending Colab Execution)** | LibriSpeech `train-clean-100`, `cmudict`, and `g2p_en` are not available in the local workspace; no coverage numbers have been measured yet. |

---

## 2. Implemented Audit Procedure (Notebook Section 3)

The prepared notebook implements the exact approved pipeline without modifying the 39-phone ARPAbet vocabulary or split policies:
1. Downloads and extracts official OpenSLR LibriSpeech `train-clean-100` and `dev-clean` to ephemeral `/content/librispeech_data`.
2. Normalizes transcript words (uppercase, strips leading/trailing punctuation while preserving internal apostrophes).
3. Looks up primary unnumbered entries in `cmudict`, applies `g2p_en` fallback to out-of-vocabulary words, strips `[012]` stress digits, and maps `AX` → `AH`.
4. Rejects utterances with any unresolved word (`reject_utterances_with_unk_targets=true`), duration `< 0.3 s` or `> 20.0 s`, or `len(phones) + adjacent_repeats >= estimated_ctc_frames`.
5. Validates that 100% of resulting phone tokens belong to the 39-phone ARPAbet inventory (`IDs 3..41`).
6. Writes measured output to `stage1_outputs/stage1_g2p_coverage_report.json` in Google Drive.

---

## 3. Measured Results

*Not yet measured — awaiting Colab execution of `mission_3_6_stage1_ctc_readiness.ipynb`.*

| Metric (`train-clean-100`) | Measured Value | Pass Threshold |
|---|---:|---|
| Total utterances | *Pending* | — |
| Usable utterances (%) | *Pending* | `>= 90.0%` |
| Total words | *Pending* | — |
| CMUdict covered words | *Pending* | — |
| `g2p_en` covered words | *Pending* | — |
| Unresolved words | *Pending* | — |
| Usable word coverage (%) | *Pending* | `>= 95.0%` |
| All tokens in 39-phone ARPAbet | *Pending* | `True` |

---

## 4. Recommended Next Action

Run Sections 1–3 of `pronunciation_research/notebooks/mission_3_6_stage1_ctc_readiness.ipynb` on Google Colab and inspect `stage1_g2p_coverage_report.json` before proceeding to Part B or full backbone training.
