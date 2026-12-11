# SpeakWise AI — Dataset Acquisition Readiness & Annotation Workflow (Mission 3.4.6E)

> **READINESS & WORKFLOW SPECIFICATION ONLY — NO CORPUS DOWNLOADED, NO PARTICIPANTS RECRUITED, NO REAL LEARNER DATA COLLECTED.**

---

## 1. Verified Official Source Restrictions

### A. ICNALE (International Corpus Network of Asian Learners of English)

- **Official Website & Terms:** `https://www.language.sakura.ne.jp/icnale/`
- **Official Download Information:** `https://language.sakura.ne.jp/icnale/download.html`
- **Verified Structure (Spoken Dialogue Module):**
  - Semi-structured 30–40 minute OPI-style sessions containing **10 L2 English task parts**: (1) Introduction, (2) Picture Description 1 (PD1), (3) PD1 QA, (4) Role-Play 1 (RP1), (5) RP1 QA, (6) Picture Description 2 (PD2), (7) PD2 QA, (8) Role-Play 2 (RP2), (9) RP2 QA, and (10) Final Reflection.
  - Sessions also include a **3–5 minute L1 follow-up reflection interview** conducted in the participant's native language (tracked separately via `Time (L2/ L1 Intv)`).
- **Mandatory Restrictions:**
  1. **Never analyse interviewer speech** as learner data.
  2. **Never reproduce or redistribute** any part of the corpus (no Git commits, no public dumps, no bulk excerpts).
  3. **Exclude non-English L1 follow-up material** completely from the English grammar benchmark.
  4. **Verify eligibility per turn:** Do not assume every utterance in the Spoken Dialogue module is eligible; select only confirmed L2 English learner turns from the English task parts.
  5. **Record full provenance** in the local source manifest: exact module, version, pseudonymous participant ID, task/topic ID, and permitted academic usage conditions.

### B. Trinity Lancaster Corpus (TLC)

- **Official CASS Information:** `https://cass.lancs.ac.uk/trinity-lancaster-corpus/`
- **Official Trinity Information:** `https://www.trinitycollege.co.uk/about-us/research/Trinity-corpus`
- **Research Data Record:** `https://doi.org/10.17635/lancaster/researchdata/332`
- **Verified Licence & Access Conditions:**
  - The Lancaster University Research Directory record lists **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** (requires attribution and strictly non-commercial use).
  - Access through the official interface (`cass.lancs.ac.uk` / TLC Hub / UCREL) is **available upon request** (registration / access approval required).
  - **Do not assume** full offline bulk download is automatically granted, or that every access route or downloadable subset carries identical terms — verify the exact licence/agreement attached to the specific subset when access is granted.
- **Mandatory Restrictions:**
  1. **Only eligible L2 candidate (learner) turns** may be considered.
  2. **Never include L1 examiner speech** as learner data.
  3. **Preserve attribution and non-commercial restrictions** in all local provenance manifests and academic reporting.
  4. **Never redistribute raw corpus content.**

---

## 2. Three-Way Source Comparison

| Criterion | 1. Consented SpeakWise Pilot Transcripts | 2. ICNALE Spoken Dialogues (SD) | 3. Trinity Lancaster Corpus (TLC) |
| :--- | :--- | :--- | :--- |
| **Access Requirements** | Supervisor / institutional approval + explicit voluntary informed consent from adult volunteers (18+). | Free academic researcher registration & download password via `language.sakura.ne.jp/icnale/download.html`. | Formal access request / registration via Lancaster CASS / TLC Hub (`doi:10.17635/lancaster/researchdata/332`). Full offline availability must be confirmed upon approval. |
| **Licence & Permitted Use** | Project-owned under explicit participant consent terms (academic research / SpeakWise evaluation). | Academic / non-commercial research only under official ICNALE terms. | Research record specifies **CC BY-NC 4.0** (attribution + non-commercial); verify exact terms of granted access route. |
| **Redistribution Restrictions** | No public redistribution without separate explicit written participant permission. | Strictly prohibited (no reproduction or redistribution of corpus files). | Do not redistribute raw corpus content; maintain attribution and NC terms. |
| **Learner-Turn Identification** | Direct: only committed user turns (`role="user"`), never AI tutor turns. | Must filter out **all interviewer turns** and **all L1 follow-up reflection turns**; retain only L2 English learner turns from tasks 1–10. | Must filter out **all L1 examiner turns**; retain only L2 candidate turns. |
| **Speaker & Topic Metadata** | Pseudonymous `speaker_id` + SpeakWise conversation `topic_id` (high topic diversity). | Participant ID + L1/CEFR survey + 10 OPI task parts (multiple picture/roleplay tasks; Monologues alone have only 2 topics). | Rich L1/CEFR/age/gender metadata + diverse interactive GESE exam topics (personal, discussion, conversation). |
| **Suitability for 120/30/50 Split** | **High** — direct control over speaker and topic disjointness across `train`/`validation`/`test`. | **Moderate–High (SD only)** — requires assigning distinct picture/roleplay tasks and disjoint speakers across splits (Monologues alone cannot form 3 disjoint topic splits). | **High** (if offline text access is approved) — large speaker pool (2,000+) and diverse topics. |
| **Known Limitations & Risks** | Requires supervisor/ethics sign-off and volunteer recruitment time; smaller initial speaker pool; includes real Whisper ASR noise (realistic, but requires careful ambiguity flagging). | Human-transcribed rather than Whisper ASR output (domain gap vs live SpeakWise audio); strict non-commercial restriction; must rigorously strip interviewer + L1 turns. | Access approval turnaround uncertainty; offline bulk download not guaranteed until verified; human-transcribed rather than Whisper ASR; strict NC restriction. |

### Recommended Acquisition Priority
1. **Pursue First (Primary Domain Benchmark): Consented SpeakWise Pilot Transcripts (Adult Volunteers)** — subject to supervisor/institutional approval — because they directly match SpeakWise's real Whisper `whisper-large-v3-turbo` input distribution, conversational turn structure, and speaker/topic control.
2. **Pursue in Parallel (Academic Supplement): ICNALE Spoken Dialogues (L2 English learner turns only)** — once approved — because registration is straightforward for academic use and supplements L1/category diversity while keeping TLC as an optional institutional backup if additional topic diversity is needed.

---

## 3. Target Allocation & Anti-Fabrication Quota Rule

| Split | Target Utterances | Error-Free Controls (35%) | Error-Bearing (65%) |
| :--- | ---: | ---: | ---: |
| `train` | **120** | 42 | 78 |
| `validation` | **30** | 11 | 19 |
| `test` *(FROZEN)* | **50** | 17 | 33 |
| **Total** | **200** | **70** | **130** |

> **Strict Quota Integrity Rule:** Never force, distort, or relabel an utterance into a grammar category merely to satisfy category or split quotas. If the acquired eligible learner turns cannot fill every category quota naturally, **report the exact shortfall transparently** rather than fabricating or mislabeling examples.

---

## 4. Twelve-Step Split & Annotation Workflow

1. **Confirm source access and permitted use:** Obtain written supervisor/institutional approval (pilot) or verified corpus access terms (ICNALE/TLC). Record provenance in a local gitignored copy of `manifests/source_manifest.template.json`.
2. **Identify eligible learner speech:** Exclude all interviewer/examiner turns, AI tutor turns, and non-English L1 follow-up turns. Record eligibility decisions (`APPROVED_LEARNER_L2` vs excluded reasons).
3. **Assign pseudonymous speaker and topic identifiers:** Replace all source/participant IDs with pseudonymous `speaker_id` and canonical `topic_id`. Scrub any incidental spoken PII.
4. **Establish speaker-, topic-, and text-disjoint splits:** Partition speaker and topic pools first so no `speaker_id`, `topic_id`, or normalized transcript crosses `train`/`validation`/`test`.
5. **Assign the 120/30/50 split BEFORE annotation:** Save pre-assigned unannotated working splits into `data/working/` and verify zero leakage with `validate_no_split_leakage()`.
6. **Annotate original transcripts:** Primary annotator produces minimal, meaning-preserving reference corrections, `gold_errors`, conversational acceptability, and ambiguity flags (`data/annotations/`).
7. **Independently double-annotate >=40 examples (>=20%):** Secondary annotator independently labels a stratified subset (across all 3 splits and control/error-bearing items) without seeing primary labels.
8. **Calculate inter-annotator agreement:** Run `compute_inter_annotator_agreement()` to inspect binary Cohen's $\kappa$ (with prevalence/imbalance diagnostics), multi-label category-signature Cohen's $\kappa$, per-category agreement, span-level $F_1$, and excluded ambiguous items.
9. **Adjudicate disagreements:** Review all `disagreement_example_ids`; record `DOUBLE_AGREED`, `ADJUDICATED`, or `FLAGGED_AMBIGUOUS` (`ambiguous=true`) in `data/adjudicated/`.
10. **Validate annotation completeness:** Run `validate_annotation_completeness()` to verify size, 120/30/50 ratios, >=35% controls, >=20% double annotation, category coverage (reporting any natural shortfall honestly), and zero split leakage.
11. **Generate the frozen-test manifest:** Copy the finalized 50-item `test` split to `data/frozen_test/` and generate its SHA-256 digest manifest in `manifests/frozen_test_manifest/` using `build_frozen_test_manifest()`.
12. **Verify frozen manifest before any evaluation:** Every future benchmark or model evaluation script MUST call `verify_frozen_test_manifest()` before loading `test` data.

---

## 5. Privacy & Consent Safeguards (Future Pilot Only)

- **Adult Volunteers Default:** Recruit consenting adults (18+) only by default.
- **No Independent Minor Recruitment:** Do **not** independently recruit minors or collect recordings from minors. Any proposed minor-participant research must be referred to the institutional ethics review process and an adult academic supervisor before any activity.
- **Supervisor/Institutional Approval First:** Obtain formal supervisor/institutional sign-off prior to any participant contact or data export.
- **Explicit Voluntary Informed Consent:** Participation is strictly voluntary; declining has zero effect on access to SpeakWise AI.
- **Data Minimization & Zero Raw Audio:** Store only de-identified transcript text and minimal metadata; do **not** retain raw audio for this benchmark.
- **Separated Pseudonym Mapping & Deletion:** Keep any consent-receipt-to-pseudonym mapping strictly outside this repository and benchmark directory; honor participant withdrawal/deletion requests promptly by purging all matching `speaker_id` rows and destroying the offline link once the withdrawal window closes.
