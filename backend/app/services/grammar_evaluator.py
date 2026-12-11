"""
Provider-independent Grammar Evaluation Core and GrammarEvaluator service (Mission 3.4.3).

Responsibilities:
1. Define the pluggable `GrammarCorrectionProvider` protocol and `GrammarProviderError`.
2. Conservatively preprocess spoken-English transcripts while ALWAYS preserving
   the verbatim original transcript.
3. Align, filter, and categorize provider-suggested edits—strictly separating
   provider suggestions from accepted, scored grammatical errors.
4. Compute deterministic grammar metrics, provisional score, provisional confidence,
   and evidence-backed learner feedback compatible with `DimensionResultSchema`.

IMPORTANT — PROVISIONAL ENGINEERING HEURISTICS:
All numeric scoring curves, confidence caps, and the configurable `max_rewrite_ratio`
safeguard in this module are provisional engineering heuristics. They are NOT
statistically calibrated psychometric measurements and must NOT be interpreted as
certified CEFR, IELTS, or TOEFL scores.
"""

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
import logging
import re
from typing import Any, Optional, Protocol

from pydantic import ValidationError

from app.core.config import Settings
from app.schemas.assessment import DimensionStatus
from app.schemas.grammar_evaluation import (
    GRAMMAR_CATEGORY_LABELS,
    GRAMMAR_EVALUATOR_SCHEMA_VERSION,
    GRAMMAR_EVALUATOR_VERSION,
    AnalyzedGrammarEditSchema,
    GrammarCorrectionResultSchema,
    GrammarEditDisposition,
    GrammarErrorCategory,
    GrammarEvaluationResultSchema,
    GrammarSessionMetricsSchema,
    GrammarTurnEvaluationSchema,
    PreprocessedTranscriptSchema,
    ProviderGrammarEditSchema,
    RemovedSpanSchema,
)
from app.services.firestore_evidence_service import (
    FirestoreEvidenceService,
    SessionCommittedEvidenceResult,
)

logger = logging.getLogger(__name__)


class GrammarProviderError(Exception):
    """
    Raised when a `GrammarCorrectionProvider` fails due to timeout, unavailable
    backend/model, or unexpected runtime error. Distinct from ownership, lease,
    and persistence errors so the pipeline can isolate grammar failures cleanly.
    """

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "GRAMMAR_PROVIDER_ERROR",
        is_timeout: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.is_timeout = is_timeout


class GrammarCorrectionProvider(Protocol):
    """
    Replaceable protocol for grammatical error correction backends.
    Decoupled from PyTorch, Transformers, LanguageTool, and external APIs.
    """

    @property
    def provider_name(self) -> str: ...

    @property
    def provider_version(self) -> str: ...

    def correct_text(self, text: str) -> GrammarCorrectionResultSchema: ...


@dataclass(frozen=True)
class GrammarEvaluationConfig:
    """
    Centralized, configurable provisional thresholds for grammar evaluation.
    Documented as engineering heuristics pending calibration on real learner speech.
    """

    # Minimum eligible words across usable turns required before producing any score
    min_eligible_words_for_score: int = 12
    # Word count below which confidence is capped into LOW_CONFIDENCE
    low_word_volume_threshold: int = 25
    # Provisional rewrite-ratio ceiling above which a correction is marked unreliable
    # (Token-overlap ratio alone does NOT prove meaning preservation; this is a
    # conservative safeguard against excessive paraphrasing.)
    max_rewrite_ratio: float = 0.40
    # Confidence threshold separating SCORED vs LOW_CONFIDENCE
    low_confidence_status_threshold: float = 0.60
    # Provisional confidence ceilings
    base_confidence: float = 0.90
    single_turn_confidence_cap: float = 0.55
    low_word_volume_confidence_cap: float = 0.55
    # Provisional score weights
    weight_error_rate: float = 0.75
    weight_error_free_turns: float = 0.25


DEFAULT_GRAMMAR_CONFIG = GrammarEvaluationConfig()

# ---------------------------------------------------------------------------
# Lexical tables for conservative spoken preprocessing & deterministic filtering
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_PUNCT_STRIP_RE = re.compile(r"[^\w\s']", re.UNICODE)

# Isolated hesitation fillers ONLY (never includes "like", "you know", "I mean")
_HESITATION_FILLER_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s,;:\-\u2014]))"
    r"(?:,\s*)?"
    r"(um+|uh+|er+m?|ah+|hm+)"
    r"(?:\s*(?:,|\.{2,}|--|\u2014))?"
    r"(?=$|[\s,.;:!?])",
    re.IGNORECASE,
)

# Conservative stutter repeat ONLY when separated by explicit spoken pause punctuation
_PUNCTUATED_REPEAT_RE = re.compile(
    r"\b([A-Za-z']+)\s*(?:,|\.{2,}|--|\u2014|-)\s*\1\b",
    re.IGNORECASE,
)

# Unpunctuated adjacent repeat detector (preserved untouched; tracked for traceability)
_UNPUNCTUATED_REPEAT_RE = re.compile(r"\b([A-Za-z']+)\s+\1\b", re.IGNORECASE)

# Words where even punctuated repeats may reflect valid clause boundaries
_PRESERVE_EVEN_IF_PUNCTUATED: frozenset[str] = frozenset({"had", "that"})

_PAUSE_PUNCT_RE = re.compile(r"(?:\.{2,}|,{2,}|--|\u2014)")

_CONTRACTION_EQUIVALENTS: dict[str, str] = {
    "i'm": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "he's": "he is",
    "she's": "she is",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "what's": "what is",
    "who's": "who is",
    "i've": "i have",
    "you've": "you have",
    "we've": "we have",
    "they've": "they have",
    "i'll": "i will",
    "you'll": "you will",
    "he'll": "he will",
    "she'll": "she will",
    "we'll": "we will",
    "they'll": "they will",
    "i'd": "i would",
    "you'd": "you would",
    "he'd": "he would",
    "she'd": "she would",
    "we'd": "we would",
    "they'd": "they would",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "can't": "cannot",
    "couldn't": "could not",
    "won't": "will not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "let's": "let us",
    "gonna": "going to",
    "wanna": "want to",
    "gotta": "got to",
    "kinda": "kind of",
    "sorta": "sort of",
    "cannot": "can not",
}

_ARTICLES_AND_DETERMINERS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "this",
        "that",
        "these",
        "those",
        "some",
        "any",
        "much",
        "many",
        "few",
        "little",
        "several",
        "each",
        "every",
    }
)

_PREPOSITIONS: frozenset[str] = frozenset(
    {
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "about",
        "into",
        "onto",
        "over",
        "under",
        "between",
        "among",
        "through",
        "during",
        "since",
        "until",
        "before",
        "after",
        "around",
        "near",
        "without",
        "within",
        "across",
        "along",
        "against",
        "toward",
        "towards",
    }
)

_PRONOUNS: frozenset[str] = frozenset(
    {
        "i",
        "me",
        "my",
        "mine",
        "myself",
        "you",
        "your",
        "yours",
        "yourself",
        "he",
        "him",
        "his",
        "himself",
        "she",
        "her",
        "hers",
        "herself",
        "it",
        "its",
        "itself",
        "we",
        "us",
        "our",
        "ours",
        "ourselves",
        "they",
        "them",
        "their",
        "theirs",
        "themselves",
        "who",
        "whom",
        "whose",
        "which",
    }
)

_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "am",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "shall",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
        "to",
        "that",
    }
)

_NEGATION_WORDS: frozenset[str] = frozenset(
    {"not", "never", "no", "none", "nobody", "nothing", "neither", "nowhere"}
)

_SVA_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("is", "are"),
        ("are", "is"),
        ("was", "were"),
        ("were", "was"),
        ("has", "have"),
        ("have", "has"),
        ("do", "does"),
        ("does", "do"),
        ("am", "is"),
        ("is", "am"),
        ("am", "are"),
        ("are", "am"),
        ("don't", "doesn't"),
        ("doesn't", "don't"),
        ("isn't", "aren't"),
        ("aren't", "isn't"),
        ("wasn't", "weren't"),
        ("weren't", "wasn't"),
        ("hasn't", "haven't"),
        ("haven't", "hasn't"),
    }
)

_IRREGULAR_VERB_FAMILIES: list[frozenset[str]] = [
    frozenset({"be", "am", "is", "are", "was", "were", "been", "being"}),
    frozenset({"go", "goes", "went", "gone", "going"}),
    frozenset({"have", "has", "had", "having"}),
    frozenset({"do", "does", "did", "done", "doing"}),
    frozenset({"see", "sees", "saw", "seen", "seeing"}),
    frozenset({"eat", "eats", "ate", "eaten", "eating"}),
    frozenset({"buy", "buys", "bought", "buying"}),
    frozenset({"take", "takes", "took", "taken", "taking"}),
    frozenset({"come", "comes", "came", "coming"}),
    frozenset({"make", "makes", "made", "making"}),
    frozenset({"write", "writes", "wrote", "written", "writing"}),
    frozenset({"speak", "speaks", "spoke", "spoken", "speaking"}),
    frozenset({"give", "gives", "gave", "given", "giving"}),
    frozenset({"get", "gets", "got", "gotten", "getting"}),
    frozenset({"know", "knows", "knew", "known", "knowing"}),
    frozenset({"think", "thinks", "thought", "thinking"}),
    frozenset({"tell", "tells", "told", "telling"}),
    frozenset({"find", "finds", "found", "finding"}),
    frozenset({"forget", "forgets", "forgot", "forgotten", "forgetting"}),
    frozenset({"leave", "leaves", "left", "leaving"}),
    frozenset({"feel", "feels", "felt", "feeling"}),
    frozenset({"bring", "brings", "brought", "bringing"}),
    frozenset({"begin", "begins", "began", "begun", "beginning"}),
    frozenset({"run", "runs", "ran", "running"}),
    frozenset({"meet", "meets", "met", "meeting"}),
    frozenset({"read", "reads", "reading"}),
    frozenset({"teach", "teaches", "taught", "teaching"}),
    frozenset({"learn", "learns", "learned", "learnt", "learning"}),
    frozenset({"drive", "drives", "drove", "driven", "driving"}),
    frozenset({"fly", "flies", "flew", "flown", "flying"}),
    frozenset({"sleep", "sleeps", "slept", "sleeping"}),
    frozenset({"drink", "drinks", "drank", "drunk", "drinking"}),
    frozenset({"spend", "spends", "spent", "spending"}),
    frozenset({"understand", "understands", "understood", "understanding"}),
]

_IRREGULAR_NOUN_PLURALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("child", "children"),
        ("children", "child"),
        ("person", "people"),
        ("people", "person"),
        ("man", "men"),
        ("men", "man"),
        ("woman", "women"),
        ("women", "woman"),
        ("foot", "feet"),
        ("feet", "foot"),
        ("tooth", "teeth"),
        ("teeth", "tooth"),
        ("mouse", "mice"),
        ("mice", "mouse"),
        ("leaf", "leaves"),
        ("leaves", "leaf"),
        ("life", "lives"),
        ("lives", "life"),
        ("wife", "wives"),
        ("wives", "wife"),
        ("information", "informations"),
        ("informations", "information"),
        ("advice", "advices"),
        ("advices", "advice"),
        ("furniture", "furnitures"),
        ("furnitures", "furniture"),
        ("equipment", "equipments"),
        ("equipments", "equipment"),
        ("homework", "homeworks"),
        ("homeworks", "homework"),
    }
)

_NOUN_CONTEXT_PRECEDERS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "many",
        "much",
        "several",
        "few",
        "some",
        "any",
        "all",
        "most",
        "every",
        "each",
        "these",
        "those",
        "this",
        "that",
        "my",
        "your",
        "his",
        "her",
        "our",
        "their",
        "more",
        "other",
        "another",
    }
)

_MORPHOLOGY_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("gooder", "better"),
        ("more better", "better"),
        ("most best", "best"),
        ("badder", "worse"),
        ("more worse", "worse"),
        ("interest", "interested"),
        ("interested", "interesting"),
        ("interesting", "interested"),
        ("bore", "bored"),
        ("bored", "boring"),
        ("boring", "bored"),
        ("excite", "excited"),
        ("excited", "exciting"),
        ("exciting", "excited"),
        ("quick", "quickly"),
        ("quickly", "quick"),
        ("slow", "slowly"),
        ("slowly", "slow"),
        ("happy", "happily"),
        ("happily", "happy"),
        ("easy", "easily"),
        ("easily", "easy"),
        ("careful", "carefully"),
        ("carefully", "careful"),
        ("good", "well"),
        ("well", "good"),
    }
)


def _piecewise_linear(value: float, points: list[tuple[float, float]]) -> float:
    if value <= points[0][0]:
        return points[0][1]
    for idx in range(1, len(points)):
        x0, y0 = points[idx - 1]
        x1, y1 = points[idx]
        if value <= x1:
            if x1 == x0:
                return y1
            ratio = (value - x0) / (x1 - x0)
            return y0 + ratio * (y1 - y0)
    return points[-1][1]


def _extract_words(text: str) -> list[str]:
    return _WORD_RE.findall(text or "")


def _strip_punct_lower(text: str) -> str:
    cleaned = _PUNCT_STRIP_RE.sub(" ", (text or "").lower())
    return " ".join(cleaned.split())


def _canonicalize_contractions(text: str) -> str:
    tokens = _strip_punct_lower(text).split()
    expanded: list[str] = []
    for tok in tokens:
        expanded.extend(_CONTRACTION_EQUIVALENTS.get(tok, tok).split())
    return " ".join(expanded)


def _same_irregular_verb_family(a: str, b: str) -> bool:
    for fam in _IRREGULAR_VERB_FAMILIES:
        if a in fam and b in fam:
            return True
    return False


def _is_plural_or_3sg_pair(a: str, b: str) -> bool:
    """Checks whether `a` and `b` differ only by regular English -s / -es / -ies inflection."""
    if a == b or len(a) < 2 or len(b) < 2:
        return False
    short, long = (a, b) if len(a) < len(b) else (b, a)
    if long == short + "s" or long == short + "es":
        return True
    if short.endswith("y") and len(short) >= 3 and long == short[:-1] + "ies":
        return True
    return False


def _is_regular_verb_inflection(a: str, b: str) -> bool:
    """Checks whether `a` and `b` share a regular verb stem with -ed / -ing / -d inflection."""
    if a == b or len(a) < 2 or len(b) < 2:
        return False
    pairs = [(a, b), (b, a)]
    for base, inflected in pairs:
        if inflected in (base + "ed", base + "d", base + "ing"):
            return True
        if base.endswith("e") and len(base) >= 3 and inflected == base[:-1] + "ing":
            return True
        if base.endswith("y") and len(base) >= 3 and inflected == base[:-1] + "ied":
            return True
        # Doubled final consonant: stop -> stopped / stopping
        if len(base) >= 3 and inflected in (base + base[-1] + "ed", base + base[-1] + "ing"):
            return True
    return False


def _has_shared_morphological_stem(a: str, b: str) -> bool:
    if a == b or len(a) < 4 or len(b) < 4:
        return False
    prefix_len = 0
    for ca, cb in zip(a, b):
        if ca == cb:
            prefix_len += 1
        else:
            break
    min_len = min(len(a), len(b))
    return prefix_len >= 4 and (prefix_len / min_len) >= 0.70


# ---------------------------------------------------------------------------
# 1. Conservative Spoken-English Preprocessing
# ---------------------------------------------------------------------------


def preprocess_spoken_transcript(raw_text: str) -> PreprocessedTranscriptSchema:
    """
    Produces a normalized working representation of a spoken-English transcript
    while preserving `original_text` verbatim.

    Conservative policy:
    - Removes isolated hesitation fillers (`um`, `uh`, `er`, `ah`, `hmm`), never
      touching meaningful conversational expressions (`like`, `you know`, `I mean`).
    - Collapses repeated words ONLY when separated by explicit spoken pause
      punctuation (e.g. "I, I went" or "and... and"), leaving unpunctuated repeats
      (e.g. "I had had enough", "that that was my mistake") untouched and recorded
      under `uncertain_repetitions_preserved`.
    - Normalizes Whisper-style pause ellipses / repeated commas without destroying
      sentence-ending punctuation (`.`, `?`, `!`).
    """
    original = raw_text if isinstance(raw_text, str) else ""
    if not original.strip():
        return PreprocessedTranscriptSchema(
            original_text=original,
            normalized_text="",
            removed_spans=[],
            transformation_uncertainty=0.0,
        )

    removed_spans: list[RemovedSpanSchema] = []
    working = original

    # Step A: Remove isolated hesitation fillers
    filler_count = 0

    def _strip_filler(match: re.Match[str]) -> str:
        nonlocal filler_count
        filler_count += 1
        removed_spans.append(
            RemovedSpanSchema(
                start_char=match.start(),
                end_char=match.end(),
                text=match.group(0).strip(),
                reason="HESITATION_FILLER",
            )
        )
        return " "

    working = _HESITATION_FILLER_RE.sub(_strip_filler, working)

    # Step B: Conservatively collapse ONLY punctuation-separated stutter repeats
    repeat_removals = 0

    def _collapse_punct_repeat(match: re.Match[str]) -> str:
        nonlocal repeat_removals
        word = match.group(1)
        if word.lower() in _PRESERVE_EVEN_IF_PUNCTUATED:
            return match.group(0)
        repeat_removals += 1
        removed_spans.append(
            RemovedSpanSchema(
                start_char=match.start(),
                end_char=match.end(),
                text=match.group(0),
                reason="PUNCTUATION_DISFLUENCY_REPEAT",
            )
        )
        return word

    working = _PUNCTUATED_REPEAT_RE.sub(_collapse_punct_repeat, working)

    # Step C: Normalize Whisper pause punctuation (ellipses, repeated commas, dashes)
    pause_norm_count = 0

    def _norm_pause(match: re.Match[str]) -> str:
        nonlocal pause_norm_count
        pause_norm_count += 1
        removed_spans.append(
            RemovedSpanSchema(
                start_char=match.start(),
                end_char=match.end(),
                text=match.group(0),
                reason="PAUSE_PUNCTUATION_NORMALIZATION",
            )
        )
        return " "

    working = _PAUSE_PUNCT_RE.sub(_norm_pause, working)

    # Clean stray spacing around punctuation without stripping sentence terminators
    working = re.sub(r"\s+([,.?!;:])", r"\1", working)
    working = re.sub(r"^[\s,;:\-]+", "", working)
    working = re.sub(r"\s{2,}", " ", working).strip()

    # Track unpunctuated repeated words left untouched for full traceability
    uncertain_repeats = len(_UNPUNCTUATED_REPEAT_RE.findall(working))

    word_count = max(1, len(_extract_words(working)))
    uncertainty = min(
        1.0,
        round(
            (0.05 * filler_count + 0.08 * repeat_removals + 0.10 * uncertain_repeats)
            / max(1.0, word_count / 8.0),
            3,
        ),
    )

    return PreprocessedTranscriptSchema(
        original_text=original,
        normalized_text=working,
        removed_spans=removed_spans,
        filler_removals_count=filler_count,
        disfluency_repeat_removals_count=repeat_removals,
        pause_normalizations_count=pause_norm_count,
        uncertain_repetitions_preserved=uncertain_repeats,
        transformation_uncertainty=uncertainty,
    )


# ---------------------------------------------------------------------------
# 2. Edit Alignment, Filtering & Categorization
# ---------------------------------------------------------------------------


def _classify_edit(
    *,
    original_span: str,
    corrected_span: str,
    left_context_word: str = "",
    provider_rule_category: Optional[str] = None,
) -> AnalyzedGrammarEditSchema:
    """
    Deterministically filters and categorizes a single edit span.
    Strictly distinguishes provider suggestions from accepted grammatical errors.
    """
    orig_raw = (original_span or "").strip()
    corr_raw = (corrected_span or "").strip()

    orig_no_punct = _strip_punct_lower(orig_raw)
    corr_no_punct = _strip_punct_lower(corr_raw)

    # 1. Punctuation-only change -> ignore
    if orig_no_punct == corr_no_punct:
        if orig_raw.lower() == corr_raw.lower() and orig_raw != corr_raw:
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="IGNORED_CAPITALIZATION",
                included_in_scoring=False,
                explanation="Capitalization-only difference ignored.",
            )
        return AnalyzedGrammarEditSchema(
            original_span=orig_raw,
            corrected_span=corr_raw,
            disposition="IGNORED_PUNCTUATION",
            included_in_scoring=False,
            explanation="Punctuation-only difference ignored.",
        )

    # 2. Valid contraction / informal spoken equivalence -> ignore
    if _canonicalize_contractions(orig_raw) == _canonicalize_contractions(corr_raw):
        return AnalyzedGrammarEditSchema(
            original_span=orig_raw,
            corrected_span=corr_raw,
            disposition="IGNORED_CONTRACTION",
            included_in_scoring=False,
            explanation="Valid contraction or informal spoken equivalent ignored.",
        )

    orig_tokens = orig_no_punct.split()
    corr_tokens = corr_no_punct.split()

    # 3. Meaning-changing polarity flip (adding or removing negation) -> reject
    orig_has_neg = any(t in _NEGATION_WORDS or t.endswith("n't") for t in orig_tokens)
    corr_has_neg = any(t in _NEGATION_WORDS or t.endswith("n't") for t in corr_tokens)
    if orig_has_neg != corr_has_neg:
        return AnalyzedGrammarEditSchema(
            original_span=orig_raw,
            corrected_span=corr_raw,
            disposition="REJECTED_MEANING_CHANGE",
            included_in_scoring=False,
            explanation="Correction flips negation/polarity and changes intended meaning.",
        )

    # 3b. Destructive subject, co-subject, or auxiliary deletion -> reject
    # Pure deletion of pronouns/auxiliaries (e.g. "I have" -> "") or multi-word
    # collapse dropping a pronoun/subject (e.g. "Me and my" -> "My") alters meaning.
    if orig_tokens and not corr_tokens:
        if any(t in _PRONOUNS or t in _FUNCTION_WORDS for t in orig_tokens):
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="REJECTED_MEANING_CHANGE",
                included_in_scoring=False,
                explanation="Correction deletes subject pronoun or auxiliary token(s) and alters intended meaning.",
            )
    elif len(orig_tokens) > len(corr_tokens) and corr_tokens:
        dropped_counts = Counter(orig_tokens) - Counter(corr_tokens)
        if any(t in _PRONOUNS for t in dropped_counts):
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="REJECTED_MEANING_CHANGE",
                included_in_scoring=False,
                explanation="Correction deletes a subject or co-subject pronoun and alters intended meaning.",
            )

    # 4. Word-order edit (same words reordered, e.g., "always I go" -> "I always go")
    if len(orig_tokens) >= 2 and Counter(orig_tokens) == Counter(corr_tokens) and orig_tokens != corr_tokens:
        return AnalyzedGrammarEditSchema(
            original_span=orig_raw,
            corrected_span=corr_raw,
            disposition="ACCEPTED",
            category="WORD_ORDER",
            included_in_scoring=True,
            explanation="Word order correction.",
        )

    # 5. Pure insertion (missing word) or pure deletion (redundant grammatical word)
    if not orig_tokens and len(corr_tokens) == 1:
        tok = corr_tokens[0]
        if tok in _ARTICLES_AND_DETERMINERS:
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="ARTICLE_DETERMINER",
                included_in_scoring=True,
                explanation=f"Missing article/determiner '{tok}'.",
            )
        if tok in _PREPOSITIONS:
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="PREPOSITION",
                included_in_scoring=True,
                explanation=f"Missing preposition '{tok}'.",
            )
        if tok in _FUNCTION_WORDS:
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="MISSING_FUNCTION_WORD",
                included_in_scoring=True,
                explanation=f"Missing auxiliary/function word '{tok}'.",
            )
        if tok in _PRONOUNS:
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="PRONOUN",
                included_in_scoring=True,
                explanation=f"Missing pronoun '{tok}'.",
            )
        return AnalyzedGrammarEditSchema(
            original_span=orig_raw,
            corrected_span=corr_raw,
            disposition="EXCLUDED_AMBIGUOUS",
            included_in_scoring=False,
            explanation="Inserted content word could not be confidently classified as a grammatical error.",
        )

    if len(orig_tokens) == 1 and not corr_tokens:
        tok = orig_tokens[0]
        if tok in _ARTICLES_AND_DETERMINERS:
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="ARTICLE_DETERMINER",
                included_in_scoring=True,
                explanation=f"Redundant article/determiner '{tok}'.",
            )
        if tok in _PREPOSITIONS:
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="PREPOSITION",
                included_in_scoring=True,
                explanation=f"Redundant preposition '{tok}'.",
            )
        return AnalyzedGrammarEditSchema(
            original_span=orig_raw,
            corrected_span=corr_raw,
            disposition="EXCLUDED_AMBIGUOUS",
            included_in_scoring=False,
            explanation="Deleted token could not be confidently classified as a grammatical error.",
        )

    # 6. Multi-word morphological fixes (e.g. "more better" -> "better")
    if (orig_no_punct, corr_no_punct) in _MORPHOLOGY_PAIRS:
        return AnalyzedGrammarEditSchema(
            original_span=orig_raw,
            corrected_span=corr_raw,
            disposition="ACCEPTED",
            category="MORPHOLOGY",
            included_in_scoring=True,
            explanation="Morphological/comparative form correction.",
        )

    # 7. Single-word substitution rules
    if len(orig_tokens) == 1 and len(corr_tokens) == 1:
        a, b = orig_tokens[0], corr_tokens[0]
        left_lower = left_context_word.lower()

        if a in _ARTICLES_AND_DETERMINERS and b in _ARTICLES_AND_DETERMINERS:
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="ARTICLE_DETERMINER",
                included_in_scoring=True,
                explanation=f"Article/determiner correction ('{a}' -> '{b}').",
            )

        if a in _PREPOSITIONS and b in _PREPOSITIONS:
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="PREPOSITION",
                included_in_scoring=True,
                explanation=f"Preposition correction ('{a}' -> '{b}').",
            )

        if a in _PRONOUNS and b in _PRONOUNS:
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="PRONOUN",
                included_in_scoring=True,
                explanation=f"Pronoun correction ('{a}' -> '{b}').",
            )

        if (a, b) in _SVA_PAIRS:
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="SUBJECT_VERB_AGREEMENT",
                included_in_scoring=True,
                explanation=f"Subject-verb agreement correction ('{a}' -> '{b}').",
            )

        if (a, b) in _IRREGULAR_NOUN_PLURALS:
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="NOUN_NUMBER",
                included_in_scoring=True,
                explanation=f"Noun number/plurality correction ('{a}' -> '{b}').",
            )

        if _is_plural_or_3sg_pair(a, b):
            if left_lower in _NOUN_CONTEXT_PRECEDERS or (
                provider_rule_category and "NOUN" in provider_rule_category.upper()
            ):
                return AnalyzedGrammarEditSchema(
                    original_span=orig_raw,
                    corrected_span=corr_raw,
                    disposition="ACCEPTED",
                    category="NOUN_NUMBER",
                    included_in_scoring=True,
                    explanation=f"Noun number/plurality correction ('{a}' -> '{b}').",
                )
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="SUBJECT_VERB_AGREEMENT",
                included_in_scoring=True,
                explanation=f"Subject-verb agreement correction ('{a}' -> '{b}').",
            )

        if _same_irregular_verb_family(a, b) or _is_regular_verb_inflection(a, b):
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="VERB_TENSE_FORM",
                included_in_scoring=True,
                explanation=f"Verb tense/form correction ('{a}' -> '{b}').",
            )

        if (a, b) in _MORPHOLOGY_PAIRS or _has_shared_morphological_stem(a, b):
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="MORPHOLOGY",
                included_in_scoring=True,
                explanation=f"Morphological form correction ('{a}' -> '{b}').",
            )

        # Unrelated single-word replacement -> stylistic/synonym substitution (reject!)
        return AnalyzedGrammarEditSchema(
            original_span=orig_raw,
            corrected_span=corr_raw,
            disposition="REJECTED_STYLISTIC_OR_SYNONYM",
            included_in_scoring=False,
            explanation=f"Rejected unrelated word/synonym substitution ('{a}' -> '{b}').",
        )

    # 8. Multi-word replacement: accept only clear auxiliary+verb tense repairs (e.g., "did went" -> "went")
    if len(orig_tokens) == 2 and len(corr_tokens) == 1:
        if orig_tokens[0] in _FUNCTION_WORDS and (
            _same_irregular_verb_family(orig_tokens[1], corr_tokens[0])
            or _is_regular_verb_inflection(orig_tokens[1], corr_tokens[0])
            or orig_tokens[1] == corr_tokens[0]
        ):
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="VERB_TENSE_FORM",
                included_in_scoring=True,
                explanation="Verb tense/auxiliary form correction.",
            )
    if len(orig_tokens) == 1 and len(corr_tokens) == 2:
        if corr_tokens[0] in _FUNCTION_WORDS and (
            _same_irregular_verb_family(orig_tokens[0], corr_tokens[1])
            or _is_regular_verb_inflection(orig_tokens[0], corr_tokens[1])
            or orig_tokens[0] == corr_tokens[1]
        ):
            return AnalyzedGrammarEditSchema(
                original_span=orig_raw,
                corrected_span=corr_raw,
                disposition="ACCEPTED",
                category="VERB_TENSE_FORM",
                included_in_scoring=True,
                explanation="Verb tense/auxiliary form correction.",
            )

    # Ambiguous multi-word rewrite -> exclude from scoring rather than inventing a category
    return AnalyzedGrammarEditSchema(
        original_span=orig_raw,
        corrected_span=corr_raw,
        disposition="EXCLUDED_AMBIGUOUS",
        included_in_scoring=False,
        explanation="Ambiguous multi-word rewrite excluded from scoring.",
    )


def _compute_token_rewrite_ratio(original_text: str, corrected_text: str) -> float:
    """
    Computes a provisional token-level rewrite ratio in [0.0, 1.0].
    NOTE: Token overlap alone does NOT prove meaning preservation; this serves only
    as a configurable safeguard against excessively broad provider rewrites.
    """
    orig_tokens = _strip_punct_lower(original_text).split()
    corr_tokens = _strip_punct_lower(corrected_text).split()
    if not orig_tokens and not corr_tokens:
        return 0.0
    if not orig_tokens or not corr_tokens:
        return 1.0
    similarity = SequenceMatcher(None, orig_tokens, corr_tokens).ratio()
    return round(max(0.0, min(1.0, 1.0 - similarity)), 3)


def _align_text_diff_edits(
    normalized_text: str,
    corrected_text: str,
) -> list[AnalyzedGrammarEditSchema]:
    """
    Extracts minimal word-level diff spans when provider supplies corrected_text only.
    - Merges adjacent transpositions (`insert X, equal Y, delete X` or `delete X, equal Y, insert X`)
      into a single WORD_ORDER span rather than an unrelated insertion + deletion.
    - Splits compound 1->2 edits where a single verb/word edit is immediately followed by an
      inserted article or preposition (e.g., "buy" -> "bought a") so neither edit is masked.
    """
    orig_raw_tokens = normalized_text.split()
    corr_raw_tokens = corrected_text.split()
    matcher = SequenceMatcher(None, orig_raw_tokens, corr_raw_tokens)
    opcodes = matcher.get_opcodes()

    analyzed: list[AnalyzedGrammarEditSchema] = []
    idx = 0
    while idx < len(opcodes):
        tag, i1, i2, j1, j2 = opcodes[idx]
        if tag == "equal":
            idx += 1
            continue

        # Detect adjacent transposition: (insert/delete X) + (equal Y) + (delete/insert X)
        if idx + 2 < len(opcodes):
            tag2, i2_1, i2_2, j2_1, j2_2 = opcodes[idx + 1]
            tag3, i3_1, i3_2, j3_1, j3_2 = opcodes[idx + 2]
            if tag2 == "equal" and (i2_2 - i2_1) <= 2:
                if (
                    tag == "insert"
                    and tag3 == "delete"
                    and _strip_punct_lower(" ".join(corr_raw_tokens[j1:j2]))
                    == _strip_punct_lower(" ".join(orig_raw_tokens[i3_1:i3_2]))
                ) or (
                    tag == "delete"
                    and tag3 == "insert"
                    and _strip_punct_lower(" ".join(orig_raw_tokens[i1:i2]))
                    == _strip_punct_lower(" ".join(corr_raw_tokens[j3_1:j3_2]))
                ):
                    orig_span = " ".join(orig_raw_tokens[i1:i3_2])
                    corr_span = " ".join(corr_raw_tokens[j1:j3_2])
                    left_word = _strip_punct_lower(orig_raw_tokens[i1 - 1]) if i1 > 0 else ""
                    analyzed.append(
                        _classify_edit(
                            original_span=orig_span,
                            corrected_span=corr_span,
                            left_context_word=left_word,
                        )
                    )
                    idx += 3
                    continue

        orig_slice = orig_raw_tokens[i1:i2]
        corr_slice = corr_raw_tokens[j1:j2]
        left_word = _strip_punct_lower(orig_raw_tokens[i1 - 1]) if i1 > 0 else ""

        # Split compound 1->2 replace when trailing inserted token is an article/preposition
        if (
            tag == "replace"
            and len(orig_slice) == 1
            and len(corr_slice) == 2
            and _strip_punct_lower(corr_slice[1]) in (_ARTICLES_AND_DETERMINERS | _PREPOSITIONS)
        ):
            analyzed.append(
                _classify_edit(
                    original_span=orig_slice[0],
                    corrected_span=corr_slice[0],
                    left_context_word=left_word,
                )
            )
            analyzed.append(
                _classify_edit(
                    original_span="",
                    corrected_span=corr_slice[1],
                    left_context_word=_strip_punct_lower(corr_slice[0]),
                )
            )
            idx += 1
            continue

        orig_span = " ".join(orig_slice)
        corr_span = " ".join(corr_slice)
        analyzed.append(
            _classify_edit(
                original_span=orig_span,
                corrected_span=corr_span,
                left_context_word=left_word,
            )
        )
        idx += 1
    return analyzed


def _analyze_structured_provider_edits(
    normalized_text: str,
    edits: list[ProviderGrammarEditSchema],
) -> list[AnalyzedGrammarEditSchema]:
    """
    Validates structured provider offsets, deduplicates overlapping spans so edits are
    never double-counted, and classifies each valid non-overlapping edit.
    """
    analyzed: list[AnalyzedGrammarEditSchema] = []
    valid_spans: list[ProviderGrammarEditSchema] = []
    text_len = len(normalized_text)

    for edit in edits:
        if (
            edit.start_offset < 0
            or edit.end_offset < edit.start_offset
            or edit.end_offset > text_len
        ):
            analyzed.append(
                AnalyzedGrammarEditSchema(
                    original_span=edit.original_text,
                    corrected_span=edit.replacement_text,
                    disposition="REJECTED_INVALID_SPAN",
                    included_in_scoring=False,
                    explanation="Provider edit offsets are out of bounds or inverted.",
                )
            )
            continue

        actual_slice = normalized_text[edit.start_offset : edit.end_offset]
        if edit.original_text and actual_slice != edit.original_text:
            analyzed.append(
                AnalyzedGrammarEditSchema(
                    original_span=edit.original_text,
                    corrected_span=edit.replacement_text,
                    disposition="REJECTED_INVALID_SPAN",
                    included_in_scoring=False,
                    explanation="Provider edit original_text does not match text slice at offsets.",
                )
            )
            continue
        valid_spans.append(edit)

    # Sort deterministically and reject overlapping spans to prevent double-counting
    valid_spans.sort(key=lambda e: (e.start_offset, -(e.end_offset - e.start_offset)))
    last_end = -1
    for edit in valid_spans:
        if edit.start_offset < last_end:
            analyzed.append(
                AnalyzedGrammarEditSchema(
                    original_span=edit.original_text
                    or normalized_text[edit.start_offset : edit.end_offset],
                    corrected_span=edit.replacement_text,
                    disposition="REJECTED_OVERLAPPING",
                    included_in_scoring=False,
                    explanation="Overlapping provider edit excluded to prevent double-counting.",
                )
            )
            continue

        last_end = max(last_end, edit.end_offset)
        left_prefix = normalized_text[: edit.start_offset].strip().split()
        left_word = _strip_punct_lower(left_prefix[-1]) if left_prefix else ""
        span_text = edit.original_text or normalized_text[edit.start_offset : edit.end_offset]
        analyzed.append(
            _classify_edit(
                original_span=span_text,
                corrected_span=edit.replacement_text,
                left_context_word=left_word,
                provider_rule_category=edit.rule_category,
            )
        )

    return analyzed


def analyze_turn_correction(
    *,
    turn_id: str,
    turn_number: int,
    preprocessed: PreprocessedTranscriptSchema,
    provider_result: GrammarCorrectionResultSchema,
    config: GrammarEvaluationConfig = DEFAULT_GRAMMAR_CONFIG,
) -> GrammarTurnEvaluationSchema:
    """
    Analyzes a single turn's provider correction result against its preprocessed
    transcript while preserving `original_text` verbatim.
    """
    normalized = preprocessed.normalized_text
    corrected = (provider_result.corrected_text or "").strip()
    eligible_words = len(_extract_words(normalized))

    # Empty corrected_text for non-empty input is treated as a malformed provider result
    if normalized and not corrected:
        return GrammarTurnEvaluationSchema(
            turn_id=turn_id,
            turn_number=turn_number,
            original_transcript=preprocessed.original_text,
            normalized_transcript=normalized,
            eligible_word_count=eligible_words,
            correction_reliable=False,
            excluded_reason="MALFORMED_PROVIDER_RESULT",
        )

    rewrite_ratio = _compute_token_rewrite_ratio(normalized, corrected)

    # Provisional meaning-preservation / excessive-rewrite safeguard
    if rewrite_ratio > config.max_rewrite_ratio:
        rejected_edit = AnalyzedGrammarEditSchema(
            original_span=normalized,
            corrected_span=corrected,
            disposition="REJECTED_EXCESSIVE_REWRITE",
            included_in_scoring=False,
            explanation=(
                f"Correction rewrite ratio ({rewrite_ratio:.2f}) exceeded provisional "
                f"threshold ({config.max_rewrite_ratio:.2f}); marked unreliable."
            ),
        )
        return GrammarTurnEvaluationSchema(
            turn_id=turn_id,
            turn_number=turn_number,
            original_transcript=preprocessed.original_text,
            normalized_transcript=normalized,
            eligible_word_count=eligible_words,
            provider_suggested_edit_count=max(1, len(provider_result.edits)),
            accepted_error_count=0,
            excluded_or_uncertain_edit_count=1,
            rewrite_ratio=rewrite_ratio,
            correction_reliable=False,
            excluded_reason="UNRELIABLE_CORRECTION",
            edits=[rejected_edit],
        )

    if provider_result.edits:
        analyzed_edits = _analyze_structured_provider_edits(
            normalized, provider_result.edits
        )
    else:
        analyzed_edits = _align_text_diff_edits(normalized, corrected)

    accepted_count = sum(1 for e in analyzed_edits if e.included_in_scoring)
    meaning_change_rejections = sum(
        1 for e in analyzed_edits if e.disposition == "REJECTED_MEANING_CHANGE"
    )
    excluded_or_uncertain = sum(
        1
        for e in analyzed_edits
        if not e.included_in_scoring
        and e.disposition
        not in ("IGNORED_PUNCTUATION", "IGNORED_CAPITALIZATION", "IGNORED_CONTRACTION")
    )

    # Do not turn a turn whose only provider edits were meaning-changing rejections
    # into clean zero-error evidence. Preserve legitimate accepted edits when mixed.
    if meaning_change_rejections > 0 and accepted_count == 0:
        return GrammarTurnEvaluationSchema(
            turn_id=turn_id,
            turn_number=turn_number,
            original_transcript=preprocessed.original_text,
            normalized_transcript=normalized,
            eligible_word_count=eligible_words,
            provider_suggested_edit_count=len(analyzed_edits),
            accepted_error_count=0,
            excluded_or_uncertain_edit_count=excluded_or_uncertain,
            rewrite_ratio=rewrite_ratio,
            correction_reliable=False,
            excluded_reason="UNRELIABLE_CORRECTION",
            edits=analyzed_edits,
        )

    return GrammarTurnEvaluationSchema(
        turn_id=turn_id,
        turn_number=turn_number,
        original_transcript=preprocessed.original_text,
        normalized_transcript=normalized,
        eligible_word_count=eligible_words,
        provider_suggested_edit_count=len(analyzed_edits),
        accepted_error_count=accepted_count,
        excluded_or_uncertain_edit_count=excluded_or_uncertain,
        rewrite_ratio=rewrite_ratio,
        correction_reliable=True,
        excluded_reason=None,
        edits=analyzed_edits,
    )


# ---------------------------------------------------------------------------
# 3. Deterministic Metrics, Provisional Score, Confidence & Feedback
# ---------------------------------------------------------------------------


def _compute_provisional_score(
    *,
    error_rate_per_100_words: float,
    error_free_turn_ratio: float,
    config: GrammarEvaluationConfig,
) -> float:
    """
    Provisional 0–100 grammar score combining grammatical error density (75%) and
    error-free turn ratio (25%). Not statistically calibrated or CEFR/IELTS-aligned.
    """
    rate_score = _piecewise_linear(
        error_rate_per_100_words,
        [
            (0.0, 96.0),
            (3.0, 88.0),
            (6.0, 78.0),
            (12.0, 62.0),
            (20.0, 44.0),
            (35.0, 20.0),
        ],
    )
    turn_ratio_score = _piecewise_linear(
        error_free_turn_ratio,
        [(0.0, 35.0), (0.5, 70.0), (1.0, 98.0)],
    )
    raw = (
        config.weight_error_rate * rate_score
        + config.weight_error_free_turns * turn_ratio_score
    )
    return round(max(0.0, min(100.0, raw)), 1)


def _compute_provisional_confidence(
    *,
    usable_turn_count: int,
    committed_turn_count: int,
    unreliable_turn_count: int,
    eligible_word_count: int,
    accepted_error_count: int,
    excluded_or_uncertain_edit_count: int,
    mean_preprocessing_uncertainty: float,
    config: GrammarEvaluationConfig,
) -> float:
    """
    Provisional confidence in [0.0, 1.0] reflecting transcript volume, turn coverage,
    correction reliability, edit ambiguity, and preprocessing uncertainty.
    Not a statistically calibrated probability.
    """
    coverage = usable_turn_count / max(1, committed_turn_count)
    confidence = config.base_confidence * (0.50 + 0.50 * coverage)

    if committed_turn_count > 0 and unreliable_turn_count > 0:
        confidence -= 0.35 * (unreliable_turn_count / committed_turn_count)

    total_non_trivial_edits = accepted_error_count + excluded_or_uncertain_edit_count
    if total_non_trivial_edits > 0 and excluded_or_uncertain_edit_count > 0:
        ambiguous_ratio = excluded_or_uncertain_edit_count / total_non_trivial_edits
        confidence -= 0.25 * ambiguous_ratio

    confidence -= 0.15 * min(1.0, max(0.0, mean_preprocessing_uncertainty))

    if usable_turn_count == 1:
        confidence = min(confidence, config.single_turn_confidence_cap)
    if eligible_word_count < config.low_word_volume_threshold:
        confidence = min(confidence, config.low_word_volume_confidence_cap)

    return round(max(0.0, min(1.0, confidence)), 2)


def _build_grammar_feedback(
    *,
    metrics: GrammarSessionMetricsSchema,
    usable_turn_count: int,
    status: DimensionStatus,
) -> tuple[list[str], list[str]]:
    """
    Generates learner-understandable, strictly evidence-backed strengths and areas to
    improve. Avoids generic filler statements and avoids making claims from a single
    isolated example.
    """
    strengths: list[str] = []
    areas: list[str] = []

    if metrics.eligible_word_count >= 25 and usable_turn_count >= 2:
        if metrics.error_free_turn_ratio is not None and metrics.error_free_turn_ratio >= 0.75:
            pct = int(round(metrics.error_free_turn_ratio * 100))
            strengths.append(
                f"Most assessed responses ({pct}%) were free of detected grammatical errors."
            )
        if (
            metrics.category_counts.get("SUBJECT_VERB_AGREEMENT", 0) == 0
            and metrics.category_counts.get("VERB_TENSE_FORM", 0) == 0
        ):
            strengths.append(
                "Consistent verb tense and subject-verb agreement across the assessed responses."
            )
        elif (
            metrics.category_counts.get("ARTICLE_DETERMINER", 0) == 0
            and metrics.category_counts.get("PREPOSITION", 0) == 0
        ):
            strengths.append(
                "Consistent use of articles and prepositions across the assessed responses."
            )

    # Only flag specific categories with >= 2 occurrences (never from a single isolated example)
    recurring_categories = sorted(
        (
            (cat, cnt)
            for cat, cnt in metrics.category_counts.items()
            if cnt >= 2
        ),
        key=lambda item: (-item[1], item[0]),
    )
    for cat, cnt in recurring_categories[:3]:
        label = GRAMMAR_CATEGORY_LABELS.get(cat, cat.lower().replace("_", " "))  # type: ignore[arg-type]
        areas.append(
            f"Review {label} ({cnt} recurring instances detected across assessed responses)."
        )

    if not recurring_categories and metrics.accepted_error_count >= 3:
        areas.append(
            f"Detected {metrics.accepted_error_count} grammatical corrections across multiple categories; "
            "reviewing sentence structure carefully will improve overall accuracy."
        )

    if status == "LOW_CONFIDENCE" and usable_turn_count == 1:
        areas.append(
            "Only one usable spoken turn was available; completing more turns will provide a more reliable grammar estimate."
        )

    return strengths, areas


def _build_evidence_summary(
    *,
    usable_turn_count: int,
    committed_turn_count: int,
    excluded_turn_count: int,
    metrics: GrammarSessionMetricsSchema,
    status: DimensionStatus,
    unavailable_reason: Optional[str] = None,
) -> str:
    if status == "UNAVAILABLE":
        reason = unavailable_reason or "Insufficient usable transcript evidence."
        return (
            f"Grammar evaluation unavailable ({usable_turn_count}/{committed_turn_count} committed turns usable, "
            f"{excluded_turn_count} excluded). {reason}"
        )
    rate_str = (
        f"{metrics.error_rate_per_100_words:.1f} errors/100 words"
        if metrics.error_rate_per_100_words is not None
        else "error rate unavailable"
    )
    return (
        f"Evaluated {usable_turn_count}/{committed_turn_count} committed turn(s) "
        f"({metrics.eligible_word_count} eligible words, {metrics.accepted_error_count} accepted "
        f"grammatical error(s), {rate_str})."
    )


def evaluate_grammar_from_turn_evaluations(
    *,
    session_id: str,
    committed_turn_count: int,
    turn_evaluations: list[GrammarTurnEvaluationSchema],
    preprocessing_uncertainties: list[float],
    provider_name: str,
    provider_version: str,
    config: GrammarEvaluationConfig = DEFAULT_GRAMMAR_CONFIG,
) -> GrammarEvaluationResultSchema:
    """
    Pure deterministic aggregation of per-turn grammar analyses into a session-level
    `GrammarEvaluationResultSchema`. Never treats missing or excluded turns as zero errors.
    """
    usable_turns = [t for t in turn_evaluations if t.excluded_reason is None]
    excluded_turns = [t for t in turn_evaluations if t.excluded_reason is not None]
    unreliable_count = sum(
        1 for t in turn_evaluations if t.excluded_reason == "UNRELIABLE_CORRECTION"
    )

    exclusion_reasons: dict[str, int] = {}
    for t in excluded_turns:
        assert t.excluded_reason is not None
        exclusion_reasons[t.excluded_reason] = exclusion_reasons.get(t.excluded_reason, 0) + 1

    usable_count = len(usable_turns)
    excluded_count = committed_turn_count - usable_count

    eligible_words = sum(t.eligible_word_count for t in usable_turns)
    provider_edits_total = sum(t.provider_suggested_edit_count for t in turn_evaluations)
    accepted_errors = sum(t.accepted_error_count for t in usable_turns)
    excluded_uncertain_edits = sum(t.excluded_or_uncertain_edit_count for t in turn_evaluations)

    category_counts: dict[str, int] = {}
    for t in usable_turns:
        for edit in t.edits:
            if edit.included_in_scoring and edit.category is not None:
                category_counts[edit.category] = category_counts.get(edit.category, 0) + 1

    unavailable_metrics: list[str] = []
    error_rate: Optional[float] = None
    if eligible_words > 0:
        error_rate = round((accepted_errors / eligible_words) * 100.0, 1)
    else:
        unavailable_metrics.append("error_rate_per_100_words")

    error_free_ratio: Optional[float] = None
    if usable_count > 0:
        error_free_turns = sum(1 for t in usable_turns if t.accepted_error_count == 0)
        error_free_ratio = round(error_free_turns / usable_count, 3)
    else:
        unavailable_metrics.append("error_free_turn_ratio")

    coverage_ratio: Optional[float] = None
    if committed_turn_count > 0:
        coverage_ratio = round(usable_count / committed_turn_count, 3)
    else:
        unavailable_metrics.append("evidence_coverage_ratio")

    metrics = GrammarSessionMetricsSchema(
        eligible_word_count=eligible_words,
        provider_suggested_edit_count=provider_edits_total,
        accepted_error_count=accepted_errors,
        excluded_or_uncertain_edit_count=excluded_uncertain_edits,
        error_rate_per_100_words=error_rate,
        error_free_turn_ratio=error_free_ratio,
        evidence_coverage_ratio=coverage_ratio,
        category_counts=category_counts,
        unavailable_metrics=unavailable_metrics,
    )

    if usable_count == 0:
        return GrammarEvaluationResultSchema(
            schema_version=GRAMMAR_EVALUATOR_SCHEMA_VERSION,
            evaluator_version=GRAMMAR_EVALUATOR_VERSION,
            provider_name=provider_name,
            provider_version=provider_version,
            session_id=session_id,
            status="UNAVAILABLE",
            score=None,
            confidence=None,
            evidence_summary=_build_evidence_summary(
                usable_turn_count=0,
                committed_turn_count=committed_turn_count,
                excluded_turn_count=excluded_count,
                metrics=metrics,
                status="UNAVAILABLE",
                unavailable_reason="No committed turns had usable grammar correction evidence.",
            ),
            committed_turn_count=committed_turn_count,
            usable_turn_count=0,
            excluded_turn_count=excluded_count,
            unreliable_correction_turn_count=unreliable_count,
            exclusion_reasons=exclusion_reasons,
            metrics=metrics,
            turn_evaluations=turn_evaluations,
        )

    if eligible_words < config.min_eligible_words_for_score:
        return GrammarEvaluationResultSchema(
            schema_version=GRAMMAR_EVALUATOR_SCHEMA_VERSION,
            evaluator_version=GRAMMAR_EVALUATOR_VERSION,
            provider_name=provider_name,
            provider_version=provider_version,
            session_id=session_id,
            status="UNAVAILABLE",
            score=None,
            confidence=None,
            evidence_summary=_build_evidence_summary(
                usable_turn_count=usable_count,
                committed_turn_count=committed_turn_count,
                excluded_turn_count=excluded_count,
                metrics=metrics,
                status="UNAVAILABLE",
                unavailable_reason=(
                    f"Fewer than {config.min_eligible_words_for_score} eligible words "
                    "across usable turns."
                ),
            ),
            committed_turn_count=committed_turn_count,
            usable_turn_count=usable_count,
            excluded_turn_count=excluded_count,
            unreliable_correction_turn_count=unreliable_count,
            exclusion_reasons=exclusion_reasons,
            metrics=metrics,
            turn_evaluations=turn_evaluations,
        )

    assert error_rate is not None and error_free_ratio is not None
    score = _compute_provisional_score(
        error_rate_per_100_words=error_rate,
        error_free_turn_ratio=error_free_ratio,
        config=config,
    )
    mean_preproc_uncertainty = (
        sum(preprocessing_uncertainties) / len(preprocessing_uncertainties)
        if preprocessing_uncertainties
        else 0.0
    )
    confidence = _compute_provisional_confidence(
        usable_turn_count=usable_count,
        committed_turn_count=committed_turn_count,
        unreliable_turn_count=unreliable_count,
        eligible_word_count=eligible_words,
        accepted_error_count=accepted_errors,
        excluded_or_uncertain_edit_count=excluded_uncertain_edits,
        mean_preprocessing_uncertainty=mean_preproc_uncertainty,
        config=config,
    )
    eval_status: DimensionStatus = (
        "LOW_CONFIDENCE"
        if confidence < config.low_confidence_status_threshold
        else "SCORED"
    )
    strengths, areas = _build_grammar_feedback(
        metrics=metrics,
        usable_turn_count=usable_count,
        status=eval_status,
    )

    return GrammarEvaluationResultSchema(
        schema_version=GRAMMAR_EVALUATOR_SCHEMA_VERSION,
        evaluator_version=GRAMMAR_EVALUATOR_VERSION,
        provider_name=provider_name,
        provider_version=provider_version,
        session_id=session_id,
        status=eval_status,
        score=score,
        confidence=confidence,
        evidence_summary=_build_evidence_summary(
            usable_turn_count=usable_count,
            committed_turn_count=committed_turn_count,
            excluded_turn_count=excluded_count,
            metrics=metrics,
            status=eval_status,
        ),
        strengths=strengths,
        areas_to_improve=areas,
        committed_turn_count=committed_turn_count,
        usable_turn_count=usable_count,
        excluded_turn_count=excluded_count,
        unreliable_correction_turn_count=unreliable_count,
        exclusion_reasons=exclusion_reasons,
        metrics=metrics,
        turn_evaluations=turn_evaluations,
    )


# ---------------------------------------------------------------------------
# 4. Thin Coordinator Service (`GrammarEvaluator`)
# ---------------------------------------------------------------------------


class GrammarEvaluator:
    """
    Thin service coordinating committed transcript evidence, conservative spoken
    preprocessing, a pluggable `GrammarCorrectionProvider`, and the deterministic
    evaluation core.

    Accepts an already-loaded `SessionCommittedEvidenceResult` via
    `evaluate_committed_evidence()` so `AssessmentPipelineRunner` can share a single
    Firestore read across fluency and grammar evaluators.
    """

    def __init__(
        self,
        provider: GrammarCorrectionProvider,
        evidence_service: Optional[FirestoreEvidenceService] = None,
        config: GrammarEvaluationConfig = DEFAULT_GRAMMAR_CONFIG,
        *,
        isolate_provider_errors: bool = False,
    ) -> None:
        self._provider = provider
        self._evidence_service = evidence_service
        self._config = config
        self._isolate_provider_errors = isolate_provider_errors

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        provider: Optional[GrammarCorrectionProvider] = None,
        evidence_service: Optional[FirestoreEvidenceService] = None,
        config: GrammarEvaluationConfig = DEFAULT_GRAMMAR_CONFIG,
        isolate_provider_errors: bool = True,
    ) -> "GrammarEvaluator":
        """
        Builds a `GrammarEvaluator` honoring application settings.
        When `settings.grammar_provider_enabled` is False or no provider is supplied,
        falls back honestly to `UnconfiguredGrammarProvider()` with literal metadata
        (`provider_name='unconfigured'`, `provider_version='none'`) and never
        fabricates scores. Timeout ownership remains strictly in `GrammarProviderAdapter`.
        """
        from app.services.grammar_provider_adapter import UnconfiguredGrammarProvider

        resolved_provider: GrammarCorrectionProvider = (
            provider
            if (settings.grammar_provider_enabled and provider is not None)
            else UnconfiguredGrammarProvider()
        )
        return cls(
            provider=resolved_provider,
            evidence_service=evidence_service,
            config=config,
            isolate_provider_errors=isolate_provider_errors,
        )

    def evaluate_session(
        self,
        *,
        verified_uid: str,
        session_id: str,
    ) -> GrammarEvaluationResultSchema:
        if self._evidence_service is None:
            raise ValueError(
                "FirestoreEvidenceService is required when calling evaluate_session() directly."
            )
        # Ownership and Firestore retrieval errors intentionally propagate untouched.
        session_evidence = self._evidence_service.load_committed_turn_evidence(
            verified_uid=verified_uid,
            session_id=session_id,
        )
        return self.evaluate_committed_evidence(session_evidence)

    def evaluate_committed_evidence(
        self,
        session_evidence: SessionCommittedEvidenceResult,
    ) -> GrammarEvaluationResultSchema:
        turn_evaluations: list[GrammarTurnEvaluationSchema] = []
        preprocessing_uncertainties: list[float] = []
        committed_turns = session_evidence.committed_turns

        for turn in committed_turns:
            raw_transcript = turn.user_transcript if isinstance(turn.user_transcript, str) else ""
            preprocessed = preprocess_spoken_transcript(raw_transcript)

            if not preprocessed.normalized_text.strip():
                turn_evaluations.append(
                    GrammarTurnEvaluationSchema(
                        turn_id=turn.turn_id,
                        turn_number=turn.turn_number,
                        original_transcript=preprocessed.original_text,
                        normalized_transcript="",
                        eligible_word_count=0,
                        correction_reliable=False,
                        excluded_reason="EMPTY_TRANSCRIPT",
                    )
                )
                continue

            preprocessing_uncertainties.append(preprocessed.transformation_uncertainty)

            try:
                raw_provider_out: Any = self._provider.correct_text(
                    preprocessed.normalized_text
                )
            except GrammarProviderError as exc:
                if not self._isolate_provider_errors:
                    raise
                logger.warning(
                    "Grammar provider error isolated for session=%s turn=%s code=%s timeout=%s",
                    session_evidence.session_id,
                    turn.turn_id,
                    exc.error_code,
                    exc.is_timeout,
                )
                turn_evaluations.append(
                    GrammarTurnEvaluationSchema(
                        turn_id=turn.turn_id,
                        turn_number=turn.turn_number,
                        original_transcript=preprocessed.original_text,
                        normalized_transcript=preprocessed.normalized_text,
                        eligible_word_count=len(_extract_words(preprocessed.normalized_text)),
                        correction_reliable=False,
                        excluded_reason="PROVIDER_ERROR",
                    )
                )
                continue
            except TimeoutError as exc:
                timeout_err = GrammarProviderError(
                    "Grammar correction provider timed out.",
                    error_code="GRAMMAR_PROVIDER_TIMEOUT",
                    is_timeout=True,
                )
                if not self._isolate_provider_errors:
                    raise timeout_err from exc
                logger.warning(
                    "Grammar provider timeout isolated for session=%s turn=%s",
                    session_evidence.session_id,
                    turn.turn_id,
                )
                turn_evaluations.append(
                    GrammarTurnEvaluationSchema(
                        turn_id=turn.turn_id,
                        turn_number=turn.turn_number,
                        original_transcript=preprocessed.original_text,
                        normalized_transcript=preprocessed.normalized_text,
                        eligible_word_count=len(_extract_words(preprocessed.normalized_text)),
                        correction_reliable=False,
                        excluded_reason="PROVIDER_ERROR",
                    )
                )
                continue
            except Exception as exc:
                provider_err = GrammarProviderError(
                    f"Grammar correction provider failed: {type(exc).__name__}",
                    error_code=f"GRAMMAR_PROVIDER_{type(exc).__name__.upper()}"[:64],
                )
                if not self._isolate_provider_errors:
                    raise provider_err from exc
                logger.warning(
                    "Grammar provider exception isolated for session=%s turn=%s error=%s",
                    session_evidence.session_id,
                    turn.turn_id,
                    type(exc).__name__,
                )
                turn_evaluations.append(
                    GrammarTurnEvaluationSchema(
                        turn_id=turn.turn_id,
                        turn_number=turn.turn_number,
                        original_transcript=preprocessed.original_text,
                        normalized_transcript=preprocessed.normalized_text,
                        eligible_word_count=len(_extract_words(preprocessed.normalized_text)),
                        correction_reliable=False,
                        excluded_reason="PROVIDER_ERROR",
                    )
                )
                continue

            try:
                validated_result = (
                    raw_provider_out
                    if isinstance(raw_provider_out, GrammarCorrectionResultSchema)
                    else GrammarCorrectionResultSchema.model_validate(raw_provider_out)
                )
            except (ValidationError, TypeError, ValueError):
                turn_evaluations.append(
                    GrammarTurnEvaluationSchema(
                        turn_id=turn.turn_id,
                        turn_number=turn.turn_number,
                        original_transcript=preprocessed.original_text,
                        normalized_transcript=preprocessed.normalized_text,
                        eligible_word_count=len(_extract_words(preprocessed.normalized_text)),
                        correction_reliable=False,
                        excluded_reason="MALFORMED_PROVIDER_RESULT",
                    )
                )
                continue

            turn_eval = analyze_turn_correction(
                turn_id=turn.turn_id,
                turn_number=turn.turn_number,
                preprocessed=preprocessed,
                provider_result=validated_result,
                config=self._config,
            )
            turn_evaluations.append(turn_eval)

        return evaluate_grammar_from_turn_evaluations(
            session_id=session_evidence.session_id,
            committed_turn_count=len(committed_turns),
            turn_evaluations=turn_evaluations,
            preprocessing_uncertainties=preprocessing_uncertainties,
            provider_name=self._provider.provider_name,
            provider_version=self._provider.provider_version,
            config=self._config,
        )
