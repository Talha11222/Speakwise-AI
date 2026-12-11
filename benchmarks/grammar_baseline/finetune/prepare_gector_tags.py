"""
Isolated GECToR fine-tuning dataset validator and tag converter (Step 1B).

Converts curated `(source_text, target_text)` JSONL datasets into the exact
`<TOKEN>SEPL|||SEPR<TAG>` line format expected by `gotutiyan/gector`
(`gector.dataset.load_gector_format` / `load_dataset`), validates every tag
against the pretrained model's `config.json` `label2id` vocabulary and
`verb-form-vocab.txt`, verifies exact text reconstruction using GECToR's
tag-application semantics, and optionally verifies subword alignment with the
model's tokenizer.

Strictly isolated under `benchmarks/grammar_baseline/`. Does not touch
production backend code, Android code, or cached pretrained model weights.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from typing import Any, Callable, Optional, Sequence

DELIMITER = "SEPL|||SEPR"
ADDITIONAL_DELIMITER = "SEPL__SEPR"
START_TOKEN = "$START"
KEEP_TAG = "$KEEP"
DELETE_TAG = "$DELETE"
OOV_TOKEN = "<OOV>"
PAD_TOKEN = "<PAD>"
CORRECT_TAG = "$CORRECT"
INCORRECT_TAG = "$INCORRECT"

_SCRIPT_DIR = Path(__file__).resolve().parent
_BENCHMARK_DIR = _SCRIPT_DIR.parent
DEFAULT_MODEL_DIR = _BENCHMARK_DIR / "models" / "gector-roberta-base-5k"
DEFAULT_VOCAB_PATH = _BENCHMARK_DIR / "models" / "verb-form-vocab.txt"
DEFAULT_TRAIN_JSONL = _BENCHMARK_DIR / "data" / "finetuning" / "train_80.jsonl"
DEFAULT_TEST_JSONL = _BENCHMARK_DIR / "data" / "finetuning" / "test_20.jsonl"
DEFAULT_OUTPUT_DIR = _BENCHMARK_DIR / "data" / "finetuning" / "gector_tags"

REQUIRED_RECORD_FIELDS = (
    "id",
    "source_text",
    "target_text",
    "category",
    "is_control",
    "origin",
    "split",
)

EXPECTED_TRAIN_CATEGORY_COUNTS: dict[str, int] = {
    "subject_verb_agreement": 10,
    "verb_tense": 10,
    "articles": 10,
    "prepositions": 10,
    "pronouns": 8,
    "singular_plural": 8,
    "word_order": 10,
    "conversational_mistake": 6,
    "conversational_control": 8,
}

ALLOWED_CATEGORIES: frozenset[str] = frozenset(EXPECTED_TRAIN_CATEGORY_COUNTS.keys())

_INFORMAL_MARKERS = (
    "i'm",
    "don't",
    "can't",
    "we're",
    "won't",
    "didn't",
    "doesn't",
    "isn't",
    "aren't",
    "haven't",
    "hasn't",
    "i've",
    "she's",
    "he's",
    "let's",
    "gonna",
    "wanna",
    "kinda",
)

_NEGATION_WORDS = frozenset(
    {
        "not",
        "no",
        "never",
        "neither",
        "none",
        "nothing",
        "nobody",
        "nowhere",
        "don't",
        "doesn't",
        "didn't",
        "can't",
        "won't",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "haven't",
        "hasn't",
        "hadn't",
        "shouldn't",
        "wouldn't",
        "couldn't",
    }
)


@dataclass(frozen=True)
class FinetuningRecord:
    id: str
    source_text: str
    target_text: str
    category: str
    is_control: bool
    origin: str
    split: str


@dataclass(frozen=True)
class NearDuplicateFinding:
    train_id: str
    test_id: str
    jaccard_similarity: float
    sequence_ratio: float
    train_source: str
    test_source: str


@dataclass
class DatasetValidationReport:
    train_count: int = 0
    test_count: int = 0
    train_category_counts: dict[str, int] = field(default_factory=dict)
    test_category_counts: dict[str, int] = field(default_factory=dict)
    invalid_records: list[str] = field(default_factory=list)
    duplicate_ids: list[str] = field(default_factory=list)
    duplicate_sources: list[str] = field(default_factory=list)
    exact_train_test_overlaps: list[str] = field(default_factory=list)
    near_duplicates: list[NearDuplicateFinding] = field(default_factory=list)
    category_mismatches: list[str] = field(default_factory=list)
    control_violations: list[str] = field(default_factory=list)
    origin_warnings: list[str] = field(default_factory=list)
    conversational_warnings: list[str] = field(default_factory=list)
    meaning_warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not (
            self.invalid_records
            or self.duplicate_ids
            or self.duplicate_sources
            or self.exact_train_test_overlaps
            or self.category_mismatches
            or self.control_violations
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "train_count": self.train_count,
            "test_count": self.test_count,
            "train_category_counts": self.train_category_counts,
            "test_category_counts": self.test_category_counts,
            "invalid_records": self.invalid_records,
            "duplicate_ids": self.duplicate_ids,
            "duplicate_sources": self.duplicate_sources,
            "exact_train_test_overlaps": self.exact_train_test_overlaps,
            "near_duplicates": [
                {
                    "train_id": f.train_id,
                    "test_id": f.test_id,
                    "jaccard_similarity": round(f.jaccard_similarity, 4),
                    "sequence_ratio": round(f.sequence_ratio, 4),
                    "train_source": f.train_source,
                    "test_source": f.test_source,
                }
                for f in self.near_duplicates
            ],
            "category_mismatches": self.category_mismatches,
            "control_violations": self.control_violations,
            "origin_warnings": self.origin_warnings,
            "conversational_warnings": self.conversational_warnings,
            "meaning_warnings": self.meaning_warnings,
        }


@dataclass(frozen=True)
class TagStep:
    tokens: tuple[str, ...]
    tags: tuple[str, ...]

    def to_gector_line(self, delimiter: str = DELIMITER) -> str:
        return " ".join(f"{tok}{delimiter}{tag}" for tok, tag in zip(self.tokens, self.tags))


@dataclass
class ExampleConversionResult:
    example_id: str
    source_text: str
    target_text: str
    success: bool
    steps: list[TagStep] = field(default_factory=list)
    reconstructed_text: str = ""
    reconstruction_exact_match: bool = False
    unknown_tags: list[str] = field(default_factory=list)
    unsupported_transformations: list[str] = field(default_factory=list)
    alignment_issues: list[str] = field(default_factory=list)
    total_tag_count: int = 0
    oov_tag_count: int = 0
    failure_reason: Optional[str] = None


@dataclass
class DatasetConversionReport:
    split: str
    total_examples: int = 0
    successful_conversions: int = 0
    failed_conversions: int = 0
    total_generated_lines: int = 0
    total_tags: int = 0
    oov_tag_count: int = 0
    oov_tag_rate: float = 0.0
    exact_reconstruction_matches: int = 0
    reconstruction_mismatches: int = 0
    unknown_tags: list[dict[str, Any]] = field(default_factory=list)
    unsupported_transformations: list[dict[str, Any]] = field(default_factory=list)
    alignment_issues: list[dict[str, Any]] = field(default_factory=list)
    failed_examples: list[dict[str, Any]] = field(default_factory=list)
    tag_operation_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "total_examples": self.total_examples,
            "successful_conversions": self.successful_conversions,
            "failed_conversions": self.failed_conversions,
            "total_generated_lines": self.total_generated_lines,
            "total_tags": self.total_tags,
            "oov_tag_count": self.oov_tag_count,
            "oov_tag_rate": round(self.oov_tag_rate, 6),
            "exact_reconstruction_matches": self.exact_reconstruction_matches,
            "reconstruction_mismatches": self.reconstruction_mismatches,
            "unknown_tags": self.unknown_tags,
            "unsupported_transformations": self.unsupported_transformations,
            "alignment_issues": self.alignment_issues,
            "failed_examples": self.failed_examples,
            "tag_operation_counts": self.tag_operation_counts,
        }


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _content_word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9']+", text.lower()))


def load_finetuning_jsonl(
    path: Path, expected_split: Optional[str] = None
) -> tuple[list[FinetuningRecord], list[str]]:
    records: list[FinetuningRecord] = []
    errors: list[str] = []
    if not path.exists():
        return records, [f"Dataset file not found: {path}"]

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"{path.name}:{line_no}: invalid JSON ({exc})")
                continue

            if not isinstance(obj, dict):
                errors.append(f"{path.name}:{line_no}: record must be a JSON object")
                continue

            missing = [f for f in REQUIRED_RECORD_FIELDS if f not in obj]
            if missing:
                errors.append(f"{path.name}:{line_no}: missing required fields {missing}")
                continue

            rec_id = obj["id"]
            src = obj["source_text"]
            tgt = obj["target_text"]
            cat = obj["category"]
            is_ctrl = obj["is_control"]
            origin = obj["origin"]
            split = obj["split"]

            if not isinstance(rec_id, str) or not rec_id.strip():
                errors.append(f"{path.name}:{line_no}: 'id' must be a non-empty string")
                continue
            if not isinstance(src, str) or not src.strip():
                errors.append(f"{path.name}:{line_no} ({rec_id}): 'source_text' must be non-empty")
                continue
            if not isinstance(tgt, str) or not tgt.strip():
                errors.append(f"{path.name}:{line_no} ({rec_id}): 'target_text' must be non-empty")
                continue
            if not isinstance(cat, str) or cat not in ALLOWED_CATEGORIES:
                errors.append(
                    f"{path.name}:{line_no} ({rec_id}): invalid category '{cat}'"
                )
                continue
            if not isinstance(is_ctrl, bool):
                errors.append(
                    f"{path.name}:{line_no} ({rec_id}): 'is_control' must be boolean"
                )
                continue
            if not isinstance(origin, str) or not origin.strip():
                errors.append(
                    f"{path.name}:{line_no} ({rec_id}): 'origin' must be non-empty string"
                )
                continue
            if split not in ("train", "test"):
                errors.append(
                    f"{path.name}:{line_no} ({rec_id}): 'split' must be 'train' or 'test'"
                )
                continue
            if expected_split and split != expected_split:
                errors.append(
                    f"{path.name}:{line_no} ({rec_id}): expected split '{expected_split}', got '{split}'"
                )
                continue

            records.append(
                FinetuningRecord(
                    id=rec_id.strip(),
                    source_text=src.strip(),
                    target_text=tgt.strip(),
                    category=cat,
                    is_control=is_ctrl,
                    origin=origin.strip(),
                    split=split,
                )
            )
    return records, errors


def validate_finetuning_datasets(
    train_records: Sequence[FinetuningRecord],
    test_records: Sequence[FinetuningRecord],
    *,
    initial_errors: Sequence[str] = (),
    expected_train_count: int = 80,
    expected_test_count: int = 20,
    expected_train_categories: Optional[dict[str, int]] = None,
    near_dup_jaccard_threshold: float = 0.60,
    near_dup_seq_threshold: float = 0.72,
) -> DatasetValidationReport:
    report = DatasetValidationReport(
        train_count=len(train_records),
        test_count=len(test_records),
        invalid_records=list(initial_errors),
    )

    if expected_train_count is not None and len(train_records) != expected_train_count:
        report.invalid_records.append(
            f"Expected {expected_train_count} train records, found {len(train_records)}"
        )
    if expected_test_count is not None and len(test_records) != expected_test_count:
        report.invalid_records.append(
            f"Expected {expected_test_count} test records, found {len(test_records)}"
        )

    train_cats = Counter(r.category for r in train_records)
    test_cats = Counter(r.category for r in test_records)
    report.train_category_counts = dict(sorted(train_cats.items()))
    report.test_category_counts = dict(sorted(test_cats.items()))

    target_cats = (
        expected_train_categories
        if expected_train_categories is not None
        else EXPECTED_TRAIN_CATEGORY_COUNTS
    )
    for cat, expected_n in target_cats.items():
        actual_n = train_cats.get(cat, 0)
        if actual_n != expected_n:
            report.category_mismatches.append(
                f"train category '{cat}': expected {expected_n}, found {actual_n}"
            )

    all_records = list(train_records) + list(test_records)
    seen_ids: dict[str, str] = {}
    seen_sources: dict[str, str] = {}

    for rec in all_records:
        if rec.id in seen_ids:
            report.duplicate_ids.append(f"Duplicate id '{rec.id}' (already seen in {seen_ids[rec.id]})")
        else:
            seen_ids[rec.id] = rec.split

        norm_src = _normalize_text(rec.source_text)
        if norm_src in seen_sources:
            report.duplicate_sources.append(
                f"Duplicate source_text in '{rec.id}' (matches '{seen_sources[norm_src]}')"
            )
        else:
            seen_sources[norm_src] = rec.id

        if rec.is_control and rec.source_text != rec.target_text:
            report.control_violations.append(
                f"Control '{rec.id}' has differing source/target"
            )
        if not rec.is_control and rec.source_text == rec.target_text:
            report.control_violations.append(
                f"Error-bearing '{rec.id}' has identical source and target"
            )

        if "synthetic" not in rec.origin.lower():
            report.origin_warnings.append(
                f"Record '{rec.id}' origin '{rec.origin}' does not explicitly state synthetic"
            )

        # Heuristic check: flag if informal markers were unnecessarily stripped
        src_lower = rec.source_text.lower()
        tgt_lower = rec.target_text.lower()
        for marker in _INFORMAL_MARKERS:
            if re.search(rf"\b{re.escape(marker)}\b", src_lower) and not re.search(
                rf"\b{re.escape(marker)}\b", tgt_lower
            ):
                # Allow genuine grammar fixes like "don't -> doesn't" or "I'm living -> I've been living"
                if rec.category == "conversational_control":
                    report.conversational_warnings.append(
                        f"'{rec.id}' removed conversational marker '{marker}'"
                    )

        # Heuristic meaning check: flag negation polarity flips
        src_neg = sum(1 for w in re.findall(r"[a-zA-Z']+", src_lower) if w in _NEGATION_WORDS)
        tgt_neg = sum(1 for w in re.findall(r"[a-zA-Z']+", tgt_lower) if w in _NEGATION_WORDS)
        if (src_neg == 0) != (tgt_neg == 0):
            report.meaning_warnings.append(
                f"'{rec.id}' changed negation polarity (src={src_neg}, tgt={tgt_neg})"
            )

    train_norm_sources = {_normalize_text(r.source_text): r.id for r in train_records}
    train_norm_targets = {_normalize_text(r.target_text): r.id for r in train_records}

    for tst in test_records:
        tst_norm_src = _normalize_text(tst.source_text)
        tst_norm_tgt = _normalize_text(tst.target_text)
        if tst_norm_src in train_norm_sources:
            report.exact_train_test_overlaps.append(
                f"Test '{tst.id}' source matches train '{train_norm_sources[tst_norm_src]}'"
            )
        if tst_norm_tgt in train_norm_targets:
            report.exact_train_test_overlaps.append(
                f"Test '{tst.id}' target matches train '{train_norm_targets[tst_norm_tgt]}'"
            )

        tst_words = _content_word_set(tst.source_text)
        for trn in train_records:
            trn_words = _content_word_set(trn.source_text)
            union = trn_words | tst_words
            jaccard = (len(trn_words & tst_words) / len(union)) if union else 0.0
            seq_ratio = SequenceMatcher(
                None, _normalize_text(trn.source_text), tst_norm_src
            ).ratio()
            if jaccard >= near_dup_jaccard_threshold or seq_ratio >= near_dup_seq_threshold:
                report.near_duplicates.append(
                    NearDuplicateFinding(
                        train_id=trn.id,
                        test_id=tst.id,
                        jaccard_similarity=jaccard,
                        sequence_ratio=seq_ratio,
                        train_source=trn.source_text,
                        test_source=tst.source_text,
                    )
                )

    return report


def load_gector_resources(
    model_dir: Path = DEFAULT_MODEL_DIR,
    vocab_path: Path = DEFAULT_VOCAB_PATH,
    *,
    load_tokenizer: bool = False,
) -> dict[str, Any]:
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"GECToR config.json not found at {config_path}")
    if not vocab_path.exists():
        raise FileNotFoundError(f"GECToR verb-form-vocab.txt not found at {vocab_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    label2id: dict[str, int] = config["label2id"]
    d_label2id: dict[str, int] = config.get(
        "d_label2id", {CORRECT_TAG: 0, INCORRECT_TAG: 1, PAD_TOKEN: 2}
    )
    max_length: int = int(config.get("max_length", 80))

    encode, decode = load_verb_dict_file(vocab_path)

    tokenizer = None
    if load_tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)

    return {
        "config": config,
        "label2id": label2id,
        "d_label2id": d_label2id,
        "max_length": max_length,
        "encode": encode,
        "decode": decode,
        "tokenizer": tokenizer,
    }


def load_verb_dict_file(vocab_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """
    Loads `verb-form-vocab.txt` with exact compatibility with `gector.predict.load_verb_dict`,
    using `gector.load_verb_dict` directly when installed.
    """
    try:
        from gector import load_verb_dict

        return load_verb_dict(str(vocab_path))
    except ImportError:
        encode: dict[str, str] = {}
        decode: dict[str, str] = {}
        with vocab_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or ":" not in line:
                    continue
                words, tags = line.split(":", 1)
                word1, word2 = words.split("_", 1)
                tag1, tag2 = tags.split("_", 1)
                decode_key = f"{word1}_{tag1}_{tag2.strip()}"
                if decode_key not in decode:
                    encode[words] = tags
                    decode[decode_key] = word2
        return encode, decode


def _apply_single_step(
    tokens: Sequence[str],
    tags: Sequence[str],
    encode: dict[str, str],
    decode: dict[str, str],
) -> list[str]:
    """
    Reconstructs next-step token list using `gector.predict.edit_src_by_tags`
    when installed, with an identical fallback implementation.
    """
    try:
        from gector.predict import edit_src_by_tags

        edited = edit_src_by_tags([list(tokens)], [list(tags)], encode, decode)
        return list(edited[0])
    except ImportError:
        edited_tokens: list[str] = []
        for token, label in zip(tokens, tags):
            n_token: Optional[str]
            if "$APPEND_" in label:
                n_token = token + " " + label.replace("$APPEND_", "")
            elif token == START_TOKEN:
                n_token = token
            elif label in (PAD_TOKEN, OOV_TOKEN, KEEP_TAG):
                n_token = token
            elif "$TRANSFORM_" in label:
                if label == "$TRANSFORM_CASE_LOWER":
                    n_token = token.lower()
                elif label == "$TRANSFORM_CASE_UPPER":
                    n_token = token.upper()
                elif label == "$TRANSFORM_CASE_CAPITAL":
                    n_token = token.capitalize()
                elif label == "$TRANSFORM_CASE_CAPITAL_1":
                    n_token = token if len(token) <= 1 else token[0] + token[1:].capitalize()
                elif label == "$TRANSFORM_AGREEMENT_PLURAL":
                    n_token = token + "s"
                elif label == "$TRANSFORM_AGREEMENT_SINGULAR":
                    n_token = token[:-1]
                elif label == "$TRANSFORM_SPLIT_HYPHEN":
                    n_token = " ".join(token.split("-"))
                else:
                    encoding_part = f"{token}_{label[len('$TRANSFORM_VERB_'):]}"
                    n_token = decode.get(encoding_part)
            elif "$REPLACE_" in label:
                n_token = label.replace("$REPLACE_", "")
            elif label == DELETE_TAG:
                n_token = label
            elif "$MERGE_" in label:
                n_token = token + " " + label
            else:
                n_token = token

            if n_token is None:
                n_token = token
            edited_tokens.extend(n_token.split(" "))

        temp_str = (
            " ".join(edited_tokens)
            .replace(" $MERGE_HYPHEN ", "-")
            .replace(" $MERGE_SPACE ", "")
            .replace(" $DELETE", "")
            .replace("$DELETE ", "")
        )
        return temp_str.split(" ")


_CONTRACTION_SUFFIX_RE = re.compile(
    r"^([A-Za-zÀ-ÖØ-öø-ÿ]+)(n't|'ve|'re|'ll|'m|'d|'s)$",
    re.IGNORECASE,
)
_LEADING_PUNCT_RE = re.compile(r"^([(\"“‘]+)(.+)$")
_TRAILING_PUNCT_RE = re.compile(r"^(.+?)([.,?!;:)\"”’]+)$")
_NO_SPACE_BEFORE = frozenset({".", ",", "?", "!", ";", ":", ")", "\"", "”", "’"})
_NO_SPACE_AFTER = frozenset({"(", "“", "‘"})
_CONTRACTION_TOKENS = frozenset({"n't", "'ve", "'re", "'ll", "'m", "'d", "'s"})


def tokenize_for_gector(text: str) -> list[str]:
    """
    Deterministic PTB/GECToR-compatible tokenizer matching the 5k vocabulary of
    `gotutiyan/gector-roberta-base-5k`: separates boundary punctuation and
    English contractions (`n't`, `'ve`, `'m`, `'re`, `'ll`, `'d`, `'s`) while
    preserving Unicode letters (e.g., `café`) and internal hyphens (`well-known`).
    """
    tokens: list[str] = []
    for raw in text.strip().split():
        leading: list[str] = []
        trailing: list[str] = []
        core = raw

        while len(core) > 1:
            m_lead = _LEADING_PUNCT_RE.match(core)
            if not m_lead:
                break
            leading.extend(list(m_lead.group(1)))
            core = m_lead.group(2)

        while len(core) > 1:
            m_trail = _TRAILING_PUNCT_RE.match(core)
            if not m_trail:
                break
            core = m_trail.group(1)
            trailing = list(m_trail.group(2)) + trailing

        tokens.extend(leading)
        m_contr = _CONTRACTION_SUFFIX_RE.match(core)
        if m_contr:
            stem, suffix = m_contr.group(1), m_contr.group(2)
            # Keep `cannot`/`can't` split cleanly: `can't` -> `ca` + `n't` or `can` + `n't`?
            # Standard PTB splits `don't` -> `do` + `n't`, `doesn't` -> `does` + `n't`, `didn't` -> `did` + `n't`,
            # `I'm` -> `I` + `'m`, `I've` -> `I` + `'ve`, `it's` -> `it` + `'s`, `she's` -> `she` + `'s`.
            tokens.append(stem)
            tokens.append(suffix)
        else:
            tokens.append(core)
        tokens.extend(trailing)
    return tokens


def detokenize_from_gector(tokens: Sequence[str]) -> str:
    """
    Deterministic inverse of `tokenize_for_gector()` for exact reconstruction checks.
    """
    out: list[str] = []
    for tok in tokens:
        if not out:
            out.append(tok)
            continue
        prev = out[-1]
        if (
            tok in _NO_SPACE_BEFORE
            or tok.lower() in _CONTRACTION_TOKENS
            or prev in _NO_SPACE_AFTER
        ):
            out[-1] = prev + tok
        else:
            out.append(tok)
    return " ".join(out)


def reconstruct_from_steps(
    source_text: str,
    steps: Sequence[TagStep],
    encode: dict[str, str],
    decode: dict[str, str],
    *,
    use_ptb_tokenization: bool = True,
) -> str:
    initial_words = (
        tokenize_for_gector(source_text)
        if use_ptb_tokenization
        else source_text.strip().split(" ")
    )
    current = [START_TOKEN] + initial_words
    for step in steps:
        current = _apply_single_step(current, step.tags, encode, decode)
    words = current[1:] if current and current[0] == START_TOKEN else current
    if not words:
        return ""
    if use_ptb_tokenization:
        return detokenize_from_gector(words)
    return " ".join(words)


def _choose_substitution_tag(
    src_tok: str,
    tgt_tok: str,
    label2id: dict[str, int],
    encode: dict[str, str],
    decode: dict[str, str],
) -> tuple[Optional[str], Optional[str]]:
    """
    Returns `(tag, unsupported_reason)`.
    Never silently falls back to `$KEEP` when `src_tok != tgt_tok`.
    """
    if src_tok == tgt_tok:
        return KEEP_TAG, None

    # 1. Case transformations
    case_candidates: list[str] = []
    if src_tok.lower() == tgt_tok:
        case_candidates.append("$TRANSFORM_CASE_LOWER")
    if src_tok.upper() == tgt_tok:
        case_candidates.append("$TRANSFORM_CASE_UPPER")
    if src_tok.capitalize() == tgt_tok:
        case_candidates.append("$TRANSFORM_CASE_CAPITAL")
    if len(src_tok) > 1 and (src_tok[0] + src_tok[1:].capitalize()) == tgt_tok:
        case_candidates.append("$TRANSFORM_CASE_CAPITAL_1")
    for cand in case_candidates:
        if cand in label2id:
            return cand, None

    # 2. Regular plural/singular agreement transformations
    if src_tok + "s" == tgt_tok and "$TRANSFORM_AGREEMENT_PLURAL" in label2id:
        return "$TRANSFORM_AGREEMENT_PLURAL", None
    if len(src_tok) > 1 and src_tok[:-1] == tgt_tok and "$TRANSFORM_AGREEMENT_SINGULAR" in label2id:
        return "$TRANSFORM_AGREEMENT_SINGULAR", None

    # 3. Verb-form transformations backed by verb-form-vocab.txt
    verb_key = f"{src_tok}_{tgt_tok}"
    if verb_key in encode:
        raw_tags = encode[verb_key].strip()
        verb_tag = f"$TRANSFORM_VERB_{raw_tags}"
        if verb_tag in label2id and decode.get(f"{src_tok}_{raw_tags}") == tgt_tok:
            return verb_tag, None

    # 4. Direct $REPLACE_<word>
    replace_tag = f"$REPLACE_{tgt_tok}"
    if replace_tag in label2id:
        return replace_tag, None

    return None, f"Unsupported substitution '{src_tok}' -> '{tgt_tok}' (tag '{replace_tag}' not in vocabulary)"


def _vocab_aware_opcodes(
    src_words: Sequence[str],
    tgt_words: Sequence[str],
    label2id: dict[str, int],
) -> list[tuple[str, int, int, int, int]]:
    """
    Weighted LCS alignment that strongly prefers keeping tokens whose `$APPEND_<w>`
    or `$REPLACE_<w>` tag is absent from `label2id` (e.g. rare nouns like `roommate`),
    preventing unnecessary delete+re-append of OOV content words during reordering.
    """
    m, n = len(src_words), len(tgt_words)
    # Weight = 10 for words that cannot be inserted/replaced via vocab, else 1
    weights = [
        10 if (f"$APPEND_{w}" not in label2id and f"$REPLACE_{w}" not in label2id) else 1
        for w in tgt_words
    ]
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m - 1, -1, -1):
        for j in range(n - 1, -1, -1):
            if src_words[i] == tgt_words[j]:
                dp[i][j] = dp[i + 1][j + 1] + weights[j]
            else:
                dp[i][j] = dp[i + 1][j] if dp[i + 1][j] >= dp[i][j + 1] else dp[i][j + 1]

    matches: list[tuple[int, int]] = []
    i = j = 0
    while i < m and j < n:
        if src_words[i] == tgt_words[j] and dp[i][j] == dp[i + 1][j + 1] + weights[j]:
            matches.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1

    opcodes: list[tuple[str, int, int, int, int]] = []
    cur_i = cur_j = 0
    for mi, mj in matches:
        if cur_i < mi and cur_j < mj:
            opcodes.append(("replace", cur_i, mi, cur_j, mj))
        elif cur_i < mi:
            opcodes.append(("delete", cur_i, mi, cur_j, mj))
        elif cur_j < mj:
            opcodes.append(("insert", cur_i, mi, cur_j, mj))
        opcodes.append(("equal", mi, mi + 1, mj, mj + 1))
        cur_i = mi + 1
        cur_j = mj + 1

    if cur_i < m and cur_j < n:
        opcodes.append(("replace", cur_i, m, cur_j, n))
    elif cur_i < m:
        opcodes.append(("delete", cur_i, m, cur_j, n))
    elif cur_j < n:
        opcodes.append(("insert", cur_i, m, cur_j, n))

    return opcodes


def _build_single_iteration_tags(
    src_words: Sequence[str],
    tgt_words: Sequence[str],
    label2id: dict[str, int],
    encode: dict[str, str],
    decode: dict[str, str],
) -> tuple[list[str], list[str], list[str], list[str]]:
    """
    Builds one iteration of GECToR tags for `tokens = ['$START'] + list(src_words)`.
    Returns `(tokens, tags, unknown_tags, unsupported_reasons)`.
    When multiple edits target the same token (e.g., replace + append, or multi-word
    insert), emits the first valid edit on this iteration so the outer loop can apply
    subsequent edits on the next iteration (matching GECToR iterative decoding).
    """
    tokens = [START_TOKEN] + list(src_words)
    tags = [KEEP_TAG] * len(tokens)
    unknown_tags: list[str] = []
    unsupported_reasons: list[str] = []

    opcodes = _vocab_aware_opcodes(src_words, tgt_words, label2id)
    for op, i1, i2, j1, j2 in opcodes:
        if op == "equal":
            continue

        if op == "delete":
            if DELETE_TAG not in label2id:
                unknown_tags.append(DELETE_TAG)
                unsupported_reasons.append(f"'{DELETE_TAG}' missing from vocabulary")
                continue
            for idx in range(i1, i2):
                tags[idx + 1] = DELETE_TAG
            continue

        if op == "insert":
            anchor_idx = i1  # 0 => $START, >0 => src_words[i1 - 1]
            # Only apply the first inserted word on this iteration if anchor is free
            if tags[anchor_idx] == KEEP_TAG:
                word = tgt_words[j1]
                append_tag = f"$APPEND_{word}"
                if append_tag in label2id:
                    tags[anchor_idx] = append_tag
                else:
                    unknown_tags.append(append_tag)
                    unsupported_reasons.append(
                        f"Unsupported insertion of '{word}' (tag '{append_tag}' not in vocabulary)"
                    )
            continue

        if op == "replace":
            src_span = list(src_words[i1:i2])
            tgt_span = list(tgt_words[j1:j2])

            # Special case: 2 tokens merged into 1 token
            if len(src_span) == 2 and len(tgt_span) == 1:
                if src_span[0] + src_span[1] == tgt_span[0]:
                    if "$MERGE_SPACE" in label2id:
                        tags[i1 + 1] = "$MERGE_SPACE"
                        continue
                    unknown_tags.append("$MERGE_SPACE")
                    unsupported_reasons.append(
                        f"Unsupported merge '{src_span[0]} {src_span[1]}' -> '{tgt_span[0]}' ('$MERGE_SPACE' not in vocab)"
                    )
                    continue
                if f"{src_span[0]}-{src_span[1]}" == tgt_span[0]:
                    if "$MERGE_HYPHEN" in label2id:
                        tags[i1 + 1] = "$MERGE_HYPHEN"
                        continue
                    unknown_tags.append("$MERGE_HYPHEN")
                    unsupported_reasons.append(
                        f"Unsupported hyphen merge '{src_span[0]} {src_span[1]}' -> '{tgt_span[0]}' ('$MERGE_HYPHEN' not in vocab)"
                    )
                    continue

            # Special case: 1 hyphenated token split into multiple tokens
            if (
                len(src_span) == 1
                and "-" in src_span[0]
                and src_span[0].split("-") == tgt_span
            ):
                if "$TRANSFORM_SPLIT_HYPHEN" in label2id:
                    tags[i1 + 1] = "$TRANSFORM_SPLIT_HYPHEN"
                    continue
                unknown_tags.append("$TRANSFORM_SPLIT_HYPHEN")
                unsupported_reasons.append(
                    f"Unsupported hyphen split '{src_span[0]}' -> '{' '.join(tgt_span)}'"
                )
                continue

            # General replace: pairwise substitutions, then delete extra source or defer extra target appends
            pair_len = min(len(src_span), len(tgt_span))
            for k in range(pair_len):
                tag, reason = _choose_substitution_tag(
                    src_span[k], tgt_span[k], label2id, encode, decode
                )
                if tag is not None:
                    tags[i1 + 1 + k] = tag
                else:
                    unknown_tags.append(f"$REPLACE_{tgt_span[k]}")
                    unsupported_reasons.append(reason or f"Unsupported replace '{src_span[k]}' -> '{tgt_span[k]}'")

            if len(src_span) > len(tgt_span):
                if DELETE_TAG not in label2id:
                    unknown_tags.append(DELETE_TAG)
                    unsupported_reasons.append(f"'{DELETE_TAG}' missing from vocabulary")
                else:
                    for k in range(pair_len, len(src_span)):
                        tags[i1 + 1 + k] = DELETE_TAG
            elif len(tgt_span) > len(src_span):
                # If the last aligned source token stayed $KEEP, append the first extra target word now;
                # otherwise the next iteration will insert it cleanly after the substitution finishes.
                anchor_idx = i1 + pair_len
                if tags[anchor_idx] == KEEP_TAG:
                    word = tgt_span[pair_len]
                    append_tag = f"$APPEND_{word}"
                    if append_tag in label2id:
                        tags[anchor_idx] = append_tag
                    else:
                        unknown_tags.append(append_tag)
                        unsupported_reasons.append(
                            f"Unsupported insertion of '{word}' (tag '{append_tag}' not in vocabulary)"
                        )

    return tokens, tags, unknown_tags, unsupported_reasons


def convert_pair_to_gector_tags(
    example_id: str,
    source_text: str,
    target_text: str,
    *,
    label2id: dict[str, int],
    encode: dict[str, str],
    decode: dict[str, str],
    tokenizer: Any = None,
    max_length: int = 80,
    max_iterations: int = 5,
    use_ptb_tokenization: bool = True,
) -> ExampleConversionResult:
    src_clean = source_text.strip()
    tgt_clean = target_text.strip()

    if not src_clean or not tgt_clean:
        return ExampleConversionResult(
            example_id=example_id,
            source_text=source_text,
            target_text=target_text,
            success=False,
            failure_reason="Empty source_text or target_text",
        )

    tgt_words = (
        tokenize_for_gector(tgt_clean)
        if use_ptb_tokenization
        else tgt_clean.split(" ")
    )
    current_words = (
        tokenize_for_gector(src_clean)
        if use_ptb_tokenization
        else src_clean.split(" ")
    )

    steps: list[TagStep] = []
    all_unknown: list[str] = []
    all_unsupported: list[str] = []
    alignment_issues: list[str] = []

    if current_words == tgt_words:
        tokens = [START_TOKEN] + current_words
        tags = [KEEP_TAG] * len(tokens)
        if KEEP_TAG not in label2id:
            all_unknown.append(KEEP_TAG)
            all_unsupported.append(f"'{KEEP_TAG}' missing from vocabulary")
        else:
            steps.append(TagStep(tokens=tuple(tokens), tags=tuple(tags)))
    else:
        for _ in range(max_iterations):
            if current_words == tgt_words:
                break
            tokens, tags, unknown, unsupported = _build_single_iteration_tags(
                current_words, tgt_words, label2id, encode, decode
            )
            all_unknown.extend(unknown)
            all_unsupported.extend(unsupported)
            if unknown or unsupported:
                break

            step = TagStep(tokens=tuple(tokens), tags=tuple(tags))
            steps.append(step)

            next_tokens = _apply_single_step(tokens, tags, encode, decode)
            next_words = next_tokens[1:] if next_tokens and next_tokens[0] == START_TOKEN else next_tokens
            if next_words == current_words:
                all_unsupported.append(
                    f"No progress made while transforming '{' '.join(current_words)}' -> '{tgt_clean}'"
                )
                break
            current_words = next_words

    reconstructed = (
        reconstruct_from_steps(
            src_clean,
            steps,
            encode,
            decode,
            use_ptb_tokenization=use_ptb_tokenization,
        )
        if steps
        else ""
    )
    exact_match = reconstructed == tgt_clean

    total_tags = sum(len(s.tags) for s in steps)
    oov_count = sum(1 for s in steps for t in s.tags if t not in label2id or t == OOV_TOKEN)
    # Also count any unknown tags discovered before emitting a step
    if not steps and all_unknown:
        oov_count += len(all_unknown)

    # Optional subword alignment & truncation verification using installed GECToR utilities
    if tokenizer is not None and steps:
        try:
            from gector.dataset import align_labels_to_subwords

            for step_idx, step in enumerate(steps):
                d_labels, sub_labels, word_masks = align_labels_to_subwords(
                    [list(step.tokens)],
                    [list(step.tags)],
                    tokenizer=tokenizer,
                    batch_size=1,
                    max_length=max_length,
                )
                aligned_word_count = sum(word_masks[0])
                if aligned_word_count != len(step.tokens):
                    alignment_issues.append(
                        f"Step {step_idx + 1}: truncated or misaligned subwords "
                        f"(expected {len(step.tokens)} words, aligned {aligned_word_count} within max_length={max_length})"
                    )
                for lbl in sub_labels[0]:
                    if lbl != PAD_TOKEN and lbl not in label2id:
                        alignment_issues.append(
                            f"Step {step_idx + 1}: subword-aligned label '{lbl}' missing from label2id"
                        )
        except Exception as exc:
            alignment_issues.append(f"Tokenizer alignment failed: {exc}")

    failure_reason: Optional[str] = None
    if all_unknown or all_unsupported:
        failure_reason = "; ".join(all_unsupported) if all_unsupported else f"Unknown tags: {all_unknown}"
    elif not exact_match:
        failure_reason = (
            f"Reconstruction mismatch: expected '{tgt_clean}', got '{reconstructed}'"
        )
    elif oov_count > 0:
        failure_reason = f"Generated {oov_count} OOV tag(s)"
    elif alignment_issues:
        failure_reason = "; ".join(alignment_issues)

    return ExampleConversionResult(
        example_id=example_id,
        source_text=src_clean,
        target_text=tgt_clean,
        success=(failure_reason is None),
        steps=steps,
        reconstructed_text=reconstructed,
        reconstruction_exact_match=exact_match,
        unknown_tags=all_unknown,
        unsupported_transformations=all_unsupported,
        alignment_issues=alignment_issues,
        total_tag_count=total_tags,
        oov_tag_count=oov_count,
        failure_reason=failure_reason,
    )


def _classify_tag_op(tag: str) -> str:
    if tag == KEEP_TAG:
        return "$KEEP"
    if tag == DELETE_TAG:
        return "$DELETE"
    if tag.startswith("$APPEND_"):
        return "$APPEND_*"
    if tag.startswith("$REPLACE_"):
        return "$REPLACE_*"
    if tag.startswith("$TRANSFORM_VERB_"):
        return "$TRANSFORM_VERB_*"
    if tag.startswith("$TRANSFORM_CASE_"):
        return "$TRANSFORM_CASE_*"
    if tag.startswith("$TRANSFORM_AGREEMENT_"):
        return "$TRANSFORM_AGREEMENT_*"
    if tag.startswith("$TRANSFORM_"):
        return "$TRANSFORM_OTHER"
    if tag.startswith("$MERGE_"):
        return tag
    return "OTHER"


def convert_dataset_to_gector_tags(
    records: Sequence[FinetuningRecord],
    *,
    split: str,
    label2id: dict[str, int],
    encode: dict[str, str],
    decode: dict[str, str],
    tokenizer: Any = None,
    max_length: int = 80,
    max_iterations: int = 5,
    output_path: Optional[Path] = None,
) -> tuple[list[str], DatasetConversionReport, list[ExampleConversionResult]]:
    report = DatasetConversionReport(split=split, total_examples=len(records))
    output_lines: list[str] = []
    results: list[ExampleConversionResult] = []
    op_counter: Counter[str] = Counter()

    for rec in records:
        res = convert_pair_to_gector_tags(
            rec.id,
            rec.source_text,
            rec.target_text,
            label2id=label2id,
            encode=encode,
            decode=decode,
            tokenizer=tokenizer,
            max_length=max_length,
            max_iterations=max_iterations,
        )
        results.append(res)
        report.total_tags += res.total_tag_count
        report.oov_tag_count += res.oov_tag_count

        if res.reconstruction_exact_match:
            report.exact_reconstruction_matches += 1
        else:
            report.reconstruction_mismatches += 1

        if res.unknown_tags:
            report.unknown_tags.append({"id": rec.id, "tags": res.unknown_tags})
        if res.unsupported_transformations:
            report.unsupported_transformations.append(
                {"id": rec.id, "reasons": res.unsupported_transformations}
            )
        if res.alignment_issues:
            report.alignment_issues.append({"id": rec.id, "issues": res.alignment_issues})

        if res.success:
            report.successful_conversions += 1
            for step in res.steps:
                output_lines.append(step.to_gector_line())
                for tag in step.tags:
                    op_counter[_classify_tag_op(tag)] += 1
        else:
            report.failed_conversions += 1
            report.failed_examples.append(
                {
                    "id": rec.id,
                    "source_text": rec.source_text,
                    "target_text": rec.target_text,
                    "reconstructed_text": res.reconstructed_text,
                    "reason": res.failure_reason,
                }
            )

    report.total_generated_lines = len(output_lines)
    report.oov_tag_rate = (
        (report.oov_tag_count / report.total_tags) if report.total_tags > 0 else 0.0
    )
    report.tag_operation_counts = dict(sorted(op_counter.items()))

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="\n") as handle:
            for line in output_lines:
                handle.write(line + "\n")

    return output_lines, report, results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate curated fine-tuning JSONL datasets and convert to GECToR tag format."
    )
    parser.add_argument("--train-jsonl", type=Path, default=DEFAULT_TRAIN_JSONL)
    parser.add_argument("--test-jsonl", type=Path, default=DEFAULT_TEST_JSONL)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--vocab-path", type=Path, default=DEFAULT_VOCAB_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--skip-tokenizer-check", action="store_true")
    args = parser.parse_args(argv)

    train_records, train_load_errors = load_finetuning_jsonl(args.train_jsonl, expected_split="train")
    test_records, test_load_errors = load_finetuning_jsonl(args.test_jsonl, expected_split="test")

    validation = validate_finetuning_datasets(
        train_records,
        test_records,
        initial_errors=train_load_errors + test_load_errors,
    )

    resources = load_gector_resources(
        model_dir=args.model_dir,
        vocab_path=args.vocab_path,
        load_tokenizer=not args.skip_tokenizer_check,
    )

    train_out = args.output_dir / "train_80.gector.txt"
    test_out = args.output_dir / "test_20.gector.txt"
    report_out = args.output_dir / "conversion_report.json"

    _, train_conv, _ = convert_dataset_to_gector_tags(
        train_records,
        split="train",
        label2id=resources["label2id"],
        encode=resources["encode"],
        decode=resources["decode"],
        tokenizer=resources["tokenizer"],
        max_length=resources["max_length"],
        output_path=train_out,
    )
    _, test_conv, _ = convert_dataset_to_gector_tags(
        test_records,
        split="test",
        label2id=resources["label2id"],
        encode=resources["encode"],
        decode=resources["decode"],
        tokenizer=resources["tokenizer"],
        max_length=resources["max_length"],
        output_path=test_out,
    )

    summary = {
        "dataset_validation": validation.to_dict(),
        "train_conversion": train_conv.to_dict(),
        "test_conversion": test_conv.to_dict(),
        "output_files": {
            "train_tags": str(train_out),
            "test_tags": str(test_out),
            "report": str(report_out),
        },
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    with report_out.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not validation.is_valid or train_conv.failed_conversions > 0 or test_conv.failed_conversions > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
