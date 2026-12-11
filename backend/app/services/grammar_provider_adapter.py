"""
Provider adapter infrastructure for Mission 3.4 Grammar Assessment (Checkpoint 3.4.4).

Connects any future approved Grammatical Error Correction (GEC) backend to the
`GrammarCorrectionProvider` protocol without coupling the evaluation core to
PyTorch, Transformers, LanguageTool, or any external API.

Coordinate System Contract:
- Every `ProviderGrammarEditSchema` returned by `GrammarProviderAdapter` uses
  0-based Python Unicode character indices `[start_offset, end_offset)` into the
  exact `text` string passed to `correct_text(text)` (i.e., the preprocessed
  `normalized_text`, NOT the raw pre-normalized transcript).
- Offsets are strictly validated for bounds, source-text slice alignment, ordering,
  and non-overlap before returning structured edits.

Timeout Ownership Contract:
- `GrammarProviderAdapter` is the single owner of the provider timeout contract.
- A generic synchronous Python thread cannot be forcibly terminated safely; therefore
  this adapter does NOT spawn per-call `ThreadPoolExecutor` threads.
- Instead, the adapter passes `timeout_seconds` directly to
  `RawGrammarProviderBackend.correct(text, timeout_seconds)` and converts backend
  timeout exceptions (`TimeoutError`) into `GrammarProviderError(is_timeout=True)`.
- Each concrete production backend MUST enforce `timeout_seconds` cooperatively
  (e.g., HTTP connect/read/request timeouts for HTTP backends; bounded execution
  or dedicated process/service isolation for local model inference).
"""

from typing import Any, Optional, Protocol

from pydantic import ValidationError

from app.schemas.grammar_evaluation import (
    GrammarCorrectionResultSchema,
    ProviderGrammarEditSchema,
)
from app.services.grammar_evaluator import GrammarProviderError


class RawGrammarProviderBackend(Protocol):
    """
    Minimal backend contract that a future concrete GEC integration (e.g., GECToR,
    self-hosted LanguageTool, or an approved API) implements behind
    `GrammarProviderAdapter`.
    """

    def correct(self, text: str, timeout_seconds: float) -> Any: ...


class UnconfiguredGrammarProvider:
    """
    Honest default `GrammarCorrectionProvider` used when no production GEC provider
    is configured (`grammar_provider_enabled=False`). Never fabricates corrections
    or scores; raises a controlled `GrammarProviderError`.
    """

    def __init__(
        self,
        provider_name: str = "unconfigured",
        provider_version: str = "none",
    ) -> None:
        self._provider_name = (provider_name or "unconfigured").strip()[:64]
        self._provider_version = (provider_version or "none").strip()[:64]

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def provider_version(self) -> str:
        return self._provider_version

    def correct_text(self, text: str) -> GrammarCorrectionResultSchema:
        raise GrammarProviderError(
            "No grammar correction provider is configured.",
            error_code="GRAMMAR_PROVIDER_UNCONFIGURED",
            is_timeout=False,
        )


def _validate_and_normalize_provider_edits(
    *,
    source_text: str,
    raw_edits: Any,
) -> list[ProviderGrammarEditSchema]:
    """
    Validates structured edits against `source_text` using 0-based Unicode character
    offsets `[start_offset, end_offset)`. Rejects invalid types, out-of-bounds or
    inverted offsets, mismatched source slices, and overlapping spans with a
    controlled `GrammarProviderError`.
    """
    if raw_edits is None:
        return []
    if not isinstance(raw_edits, list):
        raise GrammarProviderError(
            "Provider returned a non-list 'edits' payload.",
            error_code="GRAMMAR_PROVIDER_INVALID_RESPONSE",
        )

    validated: list[ProviderGrammarEditSchema] = []
    text_len = len(source_text)

    for item in raw_edits:
        try:
            edit = (
                item
                if isinstance(item, ProviderGrammarEditSchema)
                else ProviderGrammarEditSchema.model_validate(item)
            )
        except (ValidationError, TypeError, ValueError) as exc:
            raise GrammarProviderError(
                "Provider returned a malformed edit entry.",
                error_code="GRAMMAR_PROVIDER_INVALID_RESPONSE",
            ) from exc

        if (
            edit.start_offset < 0
            or edit.end_offset < edit.start_offset
            or edit.end_offset > text_len
        ):
            raise GrammarProviderError(
                "Provider returned out-of-bounds or inverted edit offsets.",
                error_code="GRAMMAR_PROVIDER_INVALID_OFFSETS",
            )

        actual_slice = source_text[edit.start_offset : edit.end_offset]
        if edit.original_text and actual_slice != edit.original_text:
            raise GrammarProviderError(
                "Provider edit original_text does not match source text at the given offsets.",
                error_code="GRAMMAR_PROVIDER_ALIGNMENT_MISMATCH",
            )

        # Normalize original_text from exact source slice if omitted for non-insertion edits
        if not edit.original_text and edit.end_offset > edit.start_offset:
            edit = edit.model_copy(update={"original_text": actual_slice})

        validated.append(edit)

    # Sort deterministically by (start_offset, end_offset) and reject overlapping spans
    validated.sort(key=lambda e: (e.start_offset, e.end_offset))
    last_end = -1
    for edit in validated:
        if edit.start_offset < last_end:
            raise GrammarProviderError(
                "Provider returned overlapping edit spans.",
                error_code="GRAMMAR_PROVIDER_OVERLAPPING_EDITS",
            )
        last_end = max(last_end, edit.end_offset)

    return validated


class GrammarProviderAdapter:
    """
    Controlled adapter conforming to `GrammarCorrectionProvider`.

    Responsibilities:
    - Single owner of the provider timeout contract: passes `timeout_seconds` directly
      to `RawGrammarProviderBackend.correct()` without spawning per-call worker threads.
      Backends are responsible for enforcing `timeout_seconds` cooperatively.
    - Converts raw backend responses into `GrammarCorrectionResultSchema`.
    - Validates coordinate alignment, ordering, and non-overlap of structured edits
      against the exact `text` passed to `correct_text(text)`.
    - Converts invalid responses, timeouts, and backend exceptions into
      `GrammarProviderError` without ever fabricating empty successful corrections.
    """

    def __init__(
        self,
        backend: RawGrammarProviderBackend,
        *,
        provider_name: str,
        provider_version: str,
        timeout_seconds: float = 10.0,
    ) -> None:
        clean_name = (provider_name or "").strip()
        clean_version = (provider_version or "").strip()
        if not clean_name or not clean_version:
            raise ValueError("provider_name and provider_version must be non-empty.")
        if timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive.")

        self._backend = backend
        self._provider_name = clean_name[:64]
        self._provider_version = clean_version[:64]
        self._timeout_seconds = float(timeout_seconds)

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def provider_version(self) -> str:
        active_version = getattr(self._backend, "active_provider_version", None)
        if isinstance(active_version, str) and active_version.strip():
            return active_version.strip()[:64]
        return self._provider_version

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    def _invoke_backend(self, text: str) -> Any:
        """
        Invokes the underlying backend directly with the configured `timeout_seconds`.
        Does not spawn per-call executor threads; backends must enforce `timeout_seconds`
        cooperatively (e.g., HTTP client timeouts or bounded inference execution).
        """
        try:
            return self._backend.correct(text, self._timeout_seconds)
        except GrammarProviderError:
            raise
        except TimeoutError as exc:
            raise GrammarProviderError(
                f"Grammar provider '{self._provider_name}' timed out after {self._timeout_seconds:.1f}s.",
                error_code="GRAMMAR_PROVIDER_TIMEOUT",
                is_timeout=True,
            ) from exc
        except Exception as exc:
            raise GrammarProviderError(
                f"Grammar provider '{self._provider_name}' failed: {type(exc).__name__}",
                error_code=f"GRAMMAR_PROVIDER_{type(exc).__name__.upper()}"[:64],
                is_timeout=False,
            ) from exc

    def correct_text(self, text: str) -> GrammarCorrectionResultSchema:
        if not isinstance(text, str):
            raise GrammarProviderError(
                "Input text to grammar provider must be a string.",
                error_code="GRAMMAR_PROVIDER_INVALID_INPUT",
            )

        raw = self._invoke_backend(text)

        if raw is None:
            raise GrammarProviderError(
                "Grammar provider returned an empty (None) response.",
                error_code="GRAMMAR_PROVIDER_EMPTY_RESPONSE",
            )

        if isinstance(raw, GrammarCorrectionResultSchema):
            raw_original: Optional[str] = raw.original_text
            raw_corrected: Any = raw.corrected_text
            raw_edits: Any = raw.edits
        elif isinstance(raw, dict):
            raw_original = raw.get("original_text")
            raw_corrected = raw.get("corrected_text")
            raw_edits = raw.get("edits", [])
        else:
            raise GrammarProviderError(
                "Grammar provider returned an unsupported response type.",
                error_code="GRAMMAR_PROVIDER_INVALID_RESPONSE",
            )

        if not isinstance(raw_corrected, str):
            raise GrammarProviderError(
                "Grammar provider response is missing a string 'corrected_text'.",
                error_code="GRAMMAR_PROVIDER_INVALID_RESPONSE",
            )

        if text.strip() and not raw_corrected.strip():
            raise GrammarProviderError(
                "Grammar provider returned empty corrected_text for non-empty input.",
                error_code="GRAMMAR_PROVIDER_EMPTY_RESPONSE",
            )

        if raw_original is not None:
            if not isinstance(raw_original, str) or raw_original != text:
                raise GrammarProviderError(
                    "Grammar provider response original_text does not match the submitted input text.",
                    error_code="GRAMMAR_PROVIDER_ALIGNMENT_MISMATCH",
                )

        validated_edits = _validate_and_normalize_provider_edits(
            source_text=text,
            raw_edits=raw_edits,
        )

        return GrammarCorrectionResultSchema(
            provider_name=self._provider_name,
            provider_version=self._provider_version,
            original_text=text,
            corrected_text=raw_corrected,
            edits=validated_edits,
        )
