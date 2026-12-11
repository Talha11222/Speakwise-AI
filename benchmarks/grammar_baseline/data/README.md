# Local Spoken-English Grammar Benchmark Data Directory

> **DO NOT COMMIT REAL LEARNER TRANSCRIPTS, CORPUS ARCHIVES, OR AUDIO FILES.**
> All subdirectories below are protected by `.gitignore` (only `README.md` placeholders are tracked).

## Subdirectory Layout

- `raw/` — Unmodified, authorized source files (e.g., local academic corpus extracts or de-identified consented pilot exports). Never store raw audio or participant PII here.
- `working/` — Pre-annotation filtered learner turns with pseudonymous `speaker_id`/`topic_id` and pre-assigned `train`/`validation`/`test` splits (120/30/50).
- `annotations/` — Independent primary and secondary human annotation JSONL files.
- `adjudicated/` — Post-adjudication finalized JSONL files after resolving inter-annotator disagreements and flagging ambiguous ASR items.
- `frozen_test/` — Immutable frozen `test` split (50 utterances) verified against its SHA-256 manifest before any model evaluation.

`sample_synthetic_format.jsonl` is a 2-row synthetic schema-format fixture strictly for automated unit tests (`allow_synthetic=True`). It is never used as real learner data.
