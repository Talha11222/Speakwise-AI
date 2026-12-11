# SpeakWise AI — Human-Verified Spoken-English Grammar Benchmark & Acquisition Protocol (Mission 3.4.6D)

> **PLANNING & QUALITY-CONTROL SPECIFICATION ONLY — NO REAL LEARNER DATA HAS BEEN INVENTED, DOWNLOADED, OR COLLECTED.**
> **NO INTER-ANNOTATOR AGREEMENT SCORES ARE CLAIMED UNTIL ACTUAL INDEPENDENT HUMAN ANNOTATIONS EXIST.**

---

## 1. Split Strategy (Established BEFORE Collection or Annotation)

To prevent data leakage and preserve an unbiased evaluation benchmark, split boundaries are defined **before** collecting or annotating any examples:

| Split | Target Share | Target Count (of 200) | Permitted Use |
| :--- | ---: | ---: | :--- |
| `train` | **60%** | **~120** | Future fine-tuning or training-set error analysis only (if later approved). |
| `validation` | **15%** | **~30** | Model selection, threshold calibration, and spoken-English filter tuning. |
| `test` | **25%** | **~50** | **FROZEN** final benchmark evaluation only. Never used for fine-tuning, prompt development, threshold tuning, or model selection. |
| **Total** | **100%** | **~200** *(range 150–300)* | Balanced spoken L2 evaluation with >=35% error-free controls. |

### Mandatory Separation & Frozen-Test Rules
1. **Disjoint Speakers:** Every `speaker_id` belongs to **exactly one** split (`train`, `validation`, or `test`).
2. **Disjoint Topics:** Every `topic_id` belongs to **exactly one** split so topic-specific vocabulary or prompt templates cannot leak across splits.
3. **No Text Duplicates:** Normalized `raw_transcript` strings must never cross split boundaries.
4. **Frozen Test-Set Protection:** Immediately after double annotation and adjudication of the `test` split, a cryptographic SHA-256 manifest (`build_frozen_test_manifest()`) is generated. Before any benchmark or training run, `verify_frozen_test_manifest()` verifies that no test example was modified, deleted, or copied into `train` or `validation`.

---

## 2. Target Annotation Allocation (~200 Utterances)

| Category | Target Count (of 200) | Train (60%) | Val (15%) | Test (25%) | Purpose |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Valid casual spoken English (`contains_grammar_error=false`) | 40 | 24 | 6 | 10 | Measure False-Positive Rate (FPR) on contractions & informal register |
| Valid disfluent spoken English (`contains_grammar_error=false`) | 30 | 18 | 5 | 7 | Measure FPR on fillers (`um`, `uh`), self-corrections, pauses, missing ASR commas |
| Subject-verb agreement (`SUBJECT_VERB_AGREEMENT`) | 18 | 11 | 3 | 4 | Core L2 finite-verb agreement recall & precision |
| Verb tense & verb form (`VERB_TENSE_FORM`) | 20 | 12 | 3 | 5 | Past/present/participle/irregular verb accuracy |
| Articles & determiners (`ARTICLE_DETERMINER`) | 18 | 11 | 3 | 4 | Missing, redundant, or swapped `a`/`an`/`the` |
| Prepositions (`PREPOSITION`) | 16 | 10 | 2 | 4 | Incorrect, missing, or redundant prepositions |
| Pluralization & noun number (`NOUN_NUMBER`) | 14 | 8 | 2 | 4 | Countable/uncountable & singular/plural errors |
| Pronouns (`PRONOUN`) | 10 | 6 | 1 | 3 | Case, reference, and reflexive pronoun errors |
| Word order (`WORD_ORDER`) | 10 | 6 | 2 | 2 | Adverb placement & clause word-order errors |
| Auxiliaries, modals & function words (`MISSING_FUNCTION_WORD`) | 12 | 7 | 2 | 3 | Missing copula/auxiliary (`be`, `do`, `have`) & modal forms |
| Morphology & other grammatical errors (`MORPHOLOGY`) | 12 | 7 | 1 | 4 | Comparative/superlative & derivational form errors |
| **Total** | **200** | **120** | **30** | **50** | **35.0% error-free controls** (70/200) + all 9 grammar categories covered |

---

## 3. Verified Public Spoken Learner Corpus Assessment

No corpus has been downloaded in Mission 3.4.6D. Access and licensing verified from official corpus documentation:

| Dimension | ICNALE Spoken (Monologues v2.1 & Dialogues v1.4) | Trinity Lancaster Corpus (TLC) |
| :--- | :--- | :--- |
| **Custodian** | Dr. Shin'ichiro Ishikawa, Kobe University | Trinity College London & CASS, Lancaster University |
| **Official Access** | Free registration for academic researchers via `http://language.sakura.ne.jp/icnale.html` (unzipping password issued after registration). | Online query via CQPweb; offline full corpus access requires formal institutional academic data-access application via Lancaster University CASS / TLC Hub. |
| **License & Permitted Use** | **Academic / Non-Commercial Research Only.** Local processing for academic benchmarking is permitted after registration. | **Academic / Non-Commercial Research Only.** Local processing permitted only under signed institutional access terms. |
| **Redistribution** | **Prohibited.** Raw corpus files, archives, or bulk excerpts must never be committed to GitHub or redistributed. | **Prohibited.** Raw corpus files or derived redistribution packages must never be published or committed to GitHub. |
| **Speaker & Topic Metadata** | Rich speaker survey sheets (L1 including Pakistani, Chinese, Japanese, Korean, etc., CEFR A2–B2+, native controls). **Critical limitation:** Monologues cover only **2 core topics** (*part-time job* PTJ, *smoking ban* SMK); Dialogues add OPI picture/roleplay tasks. | Rich speaker metadata (L1 across India, Sri Lanka, Spain, Italy, China, Mexico, etc., CEFR B1–C2, age group, gender) and **diverse interactive exam topics** (personal, discussion, conversation tasks). |
| **Category Coverage** | High coverage of all 9 SpeakWise grammar categories in L2 speech, plus disfluencies. | Very high coverage of all 9 SpeakWise grammar categories and natural spoken interaction across B1–C2. |
| **Topic-Split Suitability** | Monologues alone **cannot** support 3-way topic-independent splits (only 2 topics). Must be paired with Dialogues roleplay topics or SpeakWise pilot topics. | Strong topic diversity suitable for 3-way speaker- and topic-independent splits if institutional offline access is approved. |

---

## 4. Consented SpeakWise Pilot Acquisition & Privacy Protocol

> **Do NOT contact participants or collect real recordings during Mission 3.4.6D.** This protocol governs future data collection only after explicit project approval.

1. **Explicit Informed Consent:**
   - Every participant receives a plain-language consent form explaining: what transcripts are collected, why they are used (academic grammar-assessment benchmarking), that participation is strictly voluntary, and that declining has zero impact on using SpeakWise AI.
   - Consent is recorded explicitly before any session transcript is eligible for export.
2. **Safeguards for Minors:**
   - Default policy: recruit **consenting adult volunteers (18+)** only.
   - **Do NOT independently recruit minors or collect recordings from minors.** Any proposed minor-participant research must be referred to the appropriate institutional ethics review process and an adult academic supervisor before any activity begins.
3. **Data Minimization & Zero Unnecessary PII:**
   - Collect **only** the de-identified spoken transcript text, anonymous `speaker_id` (e.g., `spk_001`), and `topic_id`.
   - **Never** collect or store real names, emails, phone numbers, Firebase UIDs, device IDs, or raw identifiable audio recordings in the benchmark dataset.
   - Manually scrub any incidental PII spoken inside a transcript (e.g., replace personal names, universities, or street addresses with generic placeholders like `[NAME]` or `[CITY]` before annotation).
4. **Anonymous Identifiers & Withdrawal / Deletion Procedure:**
   - Issue each participant a one-way anonymous receipt code linked to their `speaker_id` in an **offline, encrypted, non-repository** consent log (never committed to Git).
   - Participants may request withdrawal and deletion at any time by providing their receipt code. Upon request, all matching `speaker_id` rows are deleted from local benchmark JSONL files and the offline mapping entry is purged.
   - Once the withdrawal window closes (or if the participant waives withdrawal), destroy the offline code-to-identity link so the remaining transcripts are permanently anonymized.
5. **Redistribution Prohibition:**
   - Pilot transcripts remain strictly local and `.gitignore`d. **No public redistribution** (including GitHub, Hugging Face, or paper appendices containing full speaker sets) is permitted without separate explicit written permission from participants.

---

## 5. Human Annotation Guidelines

### Core Principles
1. **Spoken English != Formal Written Essay:**
   - **Do NOT penalize** valid contractions (`I'm`, `don't`, `gonna`, `wanna`), discourse markers (`like`, `you know`, `I mean`), hesitation fillers (`um`, `uh`), or missing/inconsistent Whisper punctuation and capitalization.
   - **Do NOT rewrite** incomplete but contextually natural spoken replies (e.g., *"Probably around seven."*, *"Yeah, mostly on weekends."*) into full formal written sentences.
2. **Distinguish Learner Grammar Errors from ASR Artifacts:**
   - If an utterance contains an obvious Whisper homophone or acoustic misrecognition (e.g., nonsensical word substitution clearly caused by ASR rather than grammar), mark `ambiguous=true`, `adjudication_status="FLAGGED_AMBIGUOUS"`, and explain in `notes`. **Never force a fake grammar label.**
3. **Minimal, Meaning-Preserving Reference Corrections:**
   - Change only what is grammatically necessary. Keep the learner's vocabulary, register, and polarity/negation (`meaning_change_acceptable=false`).
   - Record every genuine grammatical edit in `gold_errors` with `original_span`, `corrected_span`, and one of SpeakWise's 9 internal categories.
4. **Required Metadata Per Example:**
   - `example_id`, `split`, `data_origin` (`GENUINE_SPOKEN_LEARNER` | `PUBLIC_LICENSED_LEARNER` | `SYNTHETIC_FORMAT_EXAMPLE`), `human_verified`, `speaker_id`, `topic_id`, `data_source`, `license_info`, `raw_transcript`, `reference_corrected_text`, `contains_grammar_error`, `gold_errors`, `conversationally_acceptable`, `meaning_change_acceptable`, `annotation_confidence` (`HIGH` | `MEDIUM` | `LOW`), `ambiguous`, `annotator_id`, `secondary_annotator_id`, `adjudication_status`.

---

## 6. Quality Control, Agreement & Adjudication

1. **Double-Annotation Subset:** At least **20% of examples** (minimum 40 of 200 utterances, stratified across `train`/`validation`/`test` and across error-free and error-bearing items) are independently annotated by two annotators (`annotator_id` + `secondary_annotator_id`) without seeing each other's labels.
2. **Automated Quality Tooling (`annotation_quality.py`):**
   - **Completeness & Allocation Validation:** Verifies minimum error-free control share (>=35%), coverage of all 9 SpeakWise grammar categories, double-annotation coverage (>=20%), split allocation ratios (60/15/25), and zero speaker/topic/text leakage across splits.
   - **Binary Cohen's $\kappa$:** Computed on `contains_grammar_error` across non-ambiguous paired annotations (target $\kappa \ge 0.80$), always reported alongside prevalence/class-imbalance diagnostics.
   - **Multi-Label Category-Signature & Per-Category Agreement:** Because a single utterance may contain multiple grammar categories, utterance-level category-signature Cohen's $\kappa$ (`sorted(unique_categories)`) is explicitly labelled as multi-label signature agreement — never misrepresented as ordinary single-label agreement — and complemented by per-category binary Cohen's $\kappa$ and per-category span-level $F_1$ wherever sample counts permit.
   - **Span-Level $F_1$:** Computed on exact normalized `(original_span, corrected_span, category)` tuples between primary and secondary annotators (target $F_1 \ge 0.75$).
   - **Ambiguous Example Handling:** Examples flagged `ambiguous=true` by either annotator are excluded from primary binary/category/span agreement and tracked separately (`ambiguous_examples_excluded`, `ambiguity_flag_agreement_count`) so they are never silently counted as correct or incorrect.
   - **Adjudication Tracking:** Tracks counts of `SINGLE_ANNOTATED`, `DOUBLE_AGREED`, `ADJUDICATED`, and `FLAGGED_AMBIGUOUS`.
   - **Frozen Test-Set Protection:** SHA-256 manifest generation and verification (`build_frozen_test_manifest`, `verify_frozen_test_manifest`) prevents silent test-set edits or leakage into `train`/`validation`.
3. **Disagreement Resolution:**
   - Annotators review all disagreements; resolved items are marked `adjudication_status="ADJUDICATED"`.
   - Persistently subjective or ASR-corrupted items are marked `ambiguous=true`, `adjudication_status="FLAGGED_AMBIGUOUS"` and excluded from primary $F_{0.5}$ scoring (reported transparently in `BenchmarkReport.ambiguous_examples_excluded`).
