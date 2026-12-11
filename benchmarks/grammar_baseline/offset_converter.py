"""
Deterministic conversion from `(source_text, corrected_text)` into 0-based Unicode
character-offset edits compatible with `GrammarProviderAdapter` and
`ProviderGrammarEditSchema`.

Handles:
- Substitutions, insertions (start, middle, end), and deletions.
- Repeated words with explicit ambiguity flagging (`REPEATED_ADJACENT_TOKEN`).
- Broad multi-token replacements (`MULTI_TOKEN_REPLACE`).
- Guarantees sorted, non-overlapping offsets with `source_text[start:end] == original_text`.
"""

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
from typing import Any, Optional

_TOKEN_SPAN_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class _TokenSpan:
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class ConvertedEdit:
    start_offset: int
    end_offset: int
    original_text: str
    replacement_text: str
    edit_type: str  # "replace" | "insert" | "delete"
    is_ambiguous: bool = False
    ambiguity_reason: Optional[str] = None

    def to_provider_edit_dict(self) -> dict[str, Any]:
        return {
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
            "original_text": self.original_text,
            "replacement_text": self.replacement_text,
        }


@dataclass(frozen=True)
class OffsetConversionResult:
    source_text: str
    corrected_text: str
    edits: list[ConvertedEdit]
    has_ambiguous_alignment: bool


def _tokenize_with_spans(text: str) -> list[_TokenSpan]:
    return [
        _TokenSpan(text=m.group(0), start=m.start(), end=m.end())
        for m in _TOKEN_SPAN_RE.finditer(text)
    ]


def _is_adjacent_repeated_token(
    tokens: list[str],
    index_start: int,
    index_end: int,
    candidate_tokens: list[str],
) -> bool:
    """
    Detects when an insertion or deletion touches an identical adjacent token
    (e.g., deleting one 'the' in 'the the book' or inserting 'very' next to 'very'),
    making exact character placement inherently ambiguous.
    """
    if len(candidate_tokens) != 1:
        return False
    target = candidate_tokens[0].lower()
    left_match = index_start > 0 and tokens[index_start - 1].lower() == target
    right_match = index_end < len(tokens) and tokens[index_end].lower() == target
    return left_match or right_match


def convert_corrected_text_to_offsets(
    source_text: str,
    corrected_text: str,
) -> OffsetConversionResult:
    """
    Converts `(source_text, corrected_text)` into sorted, non-overlapping 0-based
    character-offset edits aligned strictly to `source_text`.
    """
    if source_text == corrected_text:
        return OffsetConversionResult(
            source_text=source_text,
            corrected_text=corrected_text,
            edits=[],
            has_ambiguous_alignment=False,
        )

    src_spans = _tokenize_with_spans(source_text)
    src_tokens = [s.text for s in src_spans]
    corr_tokens = _TOKEN_SPAN_RE.findall(corrected_text)

    if not src_spans:
        if not corr_tokens:
            return OffsetConversionResult(
                source_text=source_text,
                corrected_text=corrected_text,
                edits=[],
                has_ambiguous_alignment=False,
            )
        return OffsetConversionResult(
            source_text=source_text,
            corrected_text=corrected_text,
            edits=[
                ConvertedEdit(
                    start_offset=0,
                    end_offset=0,
                    original_text="",
                    replacement_text=" ".join(corr_tokens),
                    edit_type="insert",
                    is_ambiguous=False,
                )
            ],
            has_ambiguous_alignment=False,
        )

    matcher = SequenceMatcher(None, src_tokens, corr_tokens, autojunk=False)
    edits: list[ConvertedEdit] = []
    any_ambiguous = False

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        if tag == "replace":
            start_off = src_spans[i1].start
            end_off = src_spans[i2 - 1].end
            orig_slice = source_text[start_off:end_off]
            repl_text = " ".join(corr_tokens[j1:j2])
            ambiguous = (i2 - i1) >= 3 or (j2 - j1) >= 3
            reason = "MULTI_TOKEN_REPLACE" if ambiguous else None
        elif tag == "delete":
            start_off = src_spans[i1].start
            end_off = src_spans[i2 - 1].end
            orig_slice = source_text[start_off:end_off]
            repl_text = ""
            ambiguous = _is_adjacent_repeated_token(
                src_tokens, i1, i2, src_tokens[i1:i2]
            )
            reason = "REPEATED_ADJACENT_TOKEN" if ambiguous else None
        elif tag == "insert":
            if i1 == 0:
                start_off = 0
                end_off = 0
            elif i1 >= len(src_spans):
                start_off = src_spans[-1].end
                end_off = src_spans[-1].end
            else:
                start_off = src_spans[i1 - 1].end
                end_off = src_spans[i1 - 1].end
            orig_slice = ""
            repl_text = " ".join(corr_tokens[j1:j2])
            ambiguous = _is_adjacent_repeated_token(
                src_tokens, i1, i1, corr_tokens[j1:j2]
            )
            reason = "REPEATED_ADJACENT_TOKEN" if ambiguous else None
        else:
            continue

        if ambiguous:
            any_ambiguous = True
        edits.append(
            ConvertedEdit(
                start_offset=start_off,
                end_offset=end_off,
                original_text=orig_slice,
                replacement_text=repl_text,
                edit_type=tag,
                is_ambiguous=ambiguous,
                ambiguity_reason=reason,
            )
        )

    # Guarantee deterministic order and non-overlap
    edits.sort(key=lambda e: (e.start_offset, e.end_offset))
    return OffsetConversionResult(
        source_text=source_text,
        corrected_text=corrected_text,
        edits=edits,
        has_ambiguous_alignment=any_ambiguous,
    )


def apply_converted_edits_to_text(
    source_text: str,
    edits: list[ConvertedEdit],
) -> str:
    """
    Applies converted edits to `source_text` and normalizes whitespace to verify
    token-level round-trip equivalence with `corrected_text`.
    """
    pieces: list[str] = []
    cursor = 0
    for edit in edits:
        pieces.append(source_text[cursor : edit.start_offset])
        if edit.edit_type == "insert":
            if edit.replacement_text:
                pieces.append(" " + edit.replacement_text + " ")
        elif edit.edit_type == "delete":
            pieces.append(" ")
        else:
            pieces.append(edit.replacement_text)
        cursor = edit.end_offset
    pieces.append(source_text[cursor:])
    return " ".join("".join(pieces).split())
