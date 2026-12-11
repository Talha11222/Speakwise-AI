"""
Dataset schema and split-leakage validation for the isolated Spoken-English
Grammar Benchmark (Mission 3.4.6C).

Enforces:
- Explicit distinction between GENUINE_SPOKEN_LEARNER, PUBLIC_LICENSED_LEARNER,
  and SYNTHETIC_FORMAT_EXAMPLE.
- Full annotation metadata (conversational acceptability, meaning-change policy,
  annotation confidence, ambiguity flagging, source & license tracking).
- Strict speaker_id, topic_id, and text-level non-overlap across train/validation/test.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Literal, Optional

DatasetSplit = Literal["train", "validation", "test"]
DataOrigin = Literal[
    "GENUINE_SPOKEN_LEARNER",
    "PUBLIC_LICENSED_LEARNER",
    "SYNTHETIC_FORMAT_EXAMPLE",
]
AnnotationConfidence = Literal["HIGH", "MEDIUM", "LOW"]
AdjudicationStatus = Literal[
    "SINGLE_ANNOTATED",
    "DOUBLE_AGREED",
    "ADJUDICATED",
    "FLAGGED_AMBIGUOUS",
]

ALLOWED_GRAMMAR_CATEGORIES: frozenset[str] = frozenset(
    {
        "SUBJECT_VERB_AGREEMENT",
        "VERB_TENSE_FORM",
        "ARTICLE_DETERMINER",
        "PREPOSITION",
        "NOUN_NUMBER",
        "PRONOUN",
        "WORD_ORDER",
        "MISSING_FUNCTION_WORD",
        "MORPHOLOGY",
    }
)


@dataclass(frozen=True)
class GoldGrammarError:
    original_span: str
    corrected_span: str
    category: str

    def __post_init__(self) -> None:
        if self.category not in ALLOWED_GRAMMAR_CATEGORIES:
            raise ValueError(f"Unsupported gold grammar category: '{self.category}'.")


@dataclass(frozen=True)
class SpokenBenchmarkExample:
    example_id: str
    split: DatasetSplit
    data_origin: DataOrigin
    human_verified: bool
    speaker_id: str
    topic_id: str
    data_source: str
    license_info: str
    raw_transcript: str
    reference_corrected_text: str
    contains_grammar_error: bool
    conversationally_acceptable: bool = True
    meaning_change_acceptable: bool = False
    annotation_confidence: AnnotationConfidence = "HIGH"
    ambiguous: bool = False
    gold_errors: list[GoldGrammarError] = field(default_factory=list)
    notes: str = ""
    annotator_id: Optional[str] = None
    secondary_annotator_id: Optional[str] = None
    adjudication_status: AdjudicationStatus = "SINGLE_ANNOTATED"

    def __post_init__(self) -> None:
        if not self.example_id.strip():
            raise ValueError("example_id must be non-empty.")
        if not self.speaker_id.strip() or not self.topic_id.strip():
            raise ValueError("speaker_id and topic_id are required to prevent split leakage.")
        if not self.data_source.strip() or not self.license_info.strip():
            raise ValueError("data_source and license_info must be explicitly documented.")
        if not self.raw_transcript.strip():
            raise ValueError("raw_transcript must be non-empty.")
        if not self.reference_corrected_text.strip():
            raise ValueError("reference_corrected_text must be non-empty.")
        if not self.ambiguous:
            if self.contains_grammar_error and not self.gold_errors:
                raise ValueError(
                    "Non-ambiguous examples with contains_grammar_error=True must list gold_errors."
                )
            if not self.contains_grammar_error and self.gold_errors:
                raise ValueError(
                    "Examples with contains_grammar_error=False must have empty gold_errors."
                )
        if self.data_origin in ("GENUINE_SPOKEN_LEARNER", "PUBLIC_LICENSED_LEARNER") and not self.human_verified:
            raise ValueError("Real learner benchmark examples must have human_verified=True.")
        if self.adjudication_status == "FLAGGED_AMBIGUOUS" and not self.ambiguous:
            raise ValueError("adjudication_status='FLAGGED_AMBIGUOUS' requires ambiguous=True.")


def load_benchmark_jsonl(
    path: Path,
    *,
    allow_synthetic: bool = False,
) -> list[SpokenBenchmarkExample]:
    """
    Loads and validates a JSONL spoken benchmark file.
    By default (`allow_synthetic=False`), refuses SYNTHETIC_FORMAT_EXAMPLE rows so
    synthetic fixtures can never be accidentally reported as real learner benchmarks.
    """
    examples: list[SpokenBenchmarkExample] = []
    seen_ids: set[str] = set()

    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        record = json.loads(stripped)
        gold_errors = [
            GoldGrammarError(
                original_span=str(e["original_span"]),
                corrected_span=str(e["corrected_span"]),
                category=str(e["category"]),
            )
            for e in (record.get("gold_errors") or [])
        ]
        ex = SpokenBenchmarkExample(
            example_id=str(record["example_id"]),
            split=record["split"],
            data_origin=record["data_origin"],
            human_verified=bool(record["human_verified"]),
            speaker_id=str(record["speaker_id"]),
            topic_id=str(record["topic_id"]),
            data_source=str(record["data_source"]),
            license_info=str(record["license_info"]),
            raw_transcript=str(record["raw_transcript"]),
            reference_corrected_text=str(record["reference_corrected_text"]),
            contains_grammar_error=bool(record["contains_grammar_error"]),
            conversationally_acceptable=bool(record.get("conversationally_acceptable", True)),
            meaning_change_acceptable=bool(record.get("meaning_change_acceptable", False)),
            annotation_confidence=record.get("annotation_confidence", "HIGH"),
            ambiguous=bool(record.get("ambiguous", False)),
            gold_errors=gold_errors,
            notes=str(record.get("notes", "")),
            annotator_id=record.get("annotator_id"),
            secondary_annotator_id=record.get("secondary_annotator_id"),
            adjudication_status=record.get("adjudication_status", "SINGLE_ANNOTATED"),
        )
        if not allow_synthetic and ex.data_origin == "SYNTHETIC_FORMAT_EXAMPLE":
            raise ValueError(
                f"Line {line_no} ({ex.example_id}): synthetic example rejected for real benchmark run."
            )
        if ex.example_id in seen_ids:
            raise ValueError(f"Duplicate example_id '{ex.example_id}' at line {line_no}.")
        seen_ids.add(ex.example_id)
        examples.append(ex)

    return examples


def validate_no_split_leakage(examples: list[SpokenBenchmarkExample]) -> None:
    """
    Enforces strict speaker_id, topic_id, and normalized-transcript separation across
    `train`, `validation`, and `test` splits to prevent data leakage.
    """
    speakers_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    topics_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    texts_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}

    for ex in examples:
        speakers_by_split[ex.split].add(ex.speaker_id.strip().lower())
        topics_by_split[ex.split].add(ex.topic_id.strip().lower())
        norm_text = " ".join(ex.raw_transcript.lower().split())
        texts_by_split[ex.split].add(norm_text)

    split_pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    for s1, s2 in split_pairs:
        shared_speakers = speakers_by_split[s1] & speakers_by_split[s2]
        if shared_speakers:
            raise ValueError(
                f"Speaker leakage detected between {s1} and {s2}: {sorted(shared_speakers)}"
            )
        shared_topics = topics_by_split[s1] & topics_by_split[s2]
        if shared_topics:
            raise ValueError(
                f"Topic leakage detected between {s1} and {s2}: {sorted(shared_topics)}"
            )
        shared_texts = texts_by_split[s1] & texts_by_split[s2]
        if shared_texts:
            raise ValueError(
                f"Transcript text leakage detected between {s1} and {s2}."
            )
