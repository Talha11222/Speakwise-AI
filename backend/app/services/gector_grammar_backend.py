"""
Modular GECToR backend conforming to `RawGrammarProviderBackend` (Mission 3.4.7A).

Academic Prototype Notice:
- Model: `gotutiyan/gector-roberta-base-5k` (model weights are Non-Commercial Purposes Only;
  `gotutiyan/gector` code is MIT licensed).
- Runs lazy, cached CPU inference without downloading weights at application startup.
- Optional ML dependencies (`torch`, `transformers`, `gector`) are imported strictly on
  demand so the FastAPI backend starts and runs cleanly even when they are not installed.
- Uses `convert_corrected_text_to_offsets()` to produce exact, sorted, non-overlapping
  0-based character-offset edits aligned to the input text.

Timeout, Locking & Lease Compatibility Contract:
- `correct(text, timeout_seconds)` tracks a single overall deadline covering lock wait,
  synchronous cold model loading, and iterative inference steps.
- Lock acquisition is bounded by the remaining budget (`self._lock.acquire(timeout=...)`).
  If the lock cannot be acquired in time, `TimeoutError` is raised.
- Synchronous Python model loading cannot be forcibly cancelled mid-call, and this
  backend intentionally does NOT spawn unmanaged background threads to simulate a load
  timeout. Instead, after `_loader()` returns, the remaining budget is re-checked and
  inference is aborted with `TimeoutError` if the budget has expired (while preserving
  the loaded runtime for subsequent calls).
- Lease compatibility: observed offline CPU cold load is ~8.4s and warm per-turn
  inference averages ~138ms. Default `assessment_lease_seconds` is 60s (with lease
  renewal at `EVALUATING`, per-dimension checkpoints, and `AGGREGATING`). With default
  `grammar_provider_timeout_seconds=10.0`, cold load (~8.4s) + first turn (~0.14s) is
  close to 10s; setting `GRAMMAR_PROVIDER_TIMEOUT_SECONDS=15.0` to `20.0` is recommended
  when enabling lazy CPU GECToR so cold first turns succeed comfortably inside the 60s
  assessment lease without modifying `assessment_lease_seconds`.

Initialization Failure Policy:
- Permanent configuration errors (`GECTOR_DEPENDENCIES_MISSING`,
  `GECTOR_MODEL_NOT_CACHED`, `GECTOR_VOCAB_NOT_FOUND`) are cached so subsequent calls
  fail fast without repeating doomed imports or filesystem checks.
- Transient initialization errors (e.g., `GECTOR_INIT_FAILED`) are NOT cached
  permanently; they fail fast only during `transient_retry_cooldown_seconds` (default
  5.0s) and are automatically retried once the cooldown elapses.
"""

import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Optional

from app.services.grammar_evaluator import GrammarProviderError
from app.services.grammar_offset_converter import convert_corrected_text_to_offsets

logger = logging.getLogger(__name__)

DEFAULT_GECTOR_MODEL_ID = "gotutiyan/gector-roberta-base-5k"
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CACHED_MODEL_DIR = (
    _REPO_ROOT / "benchmarks" / "grammar_baseline" / "models" / "gector-roberta-base-5k"
)
_DEFAULT_CACHED_VOCAB_PATH = (
    _REPO_ROOT / "benchmarks" / "grammar_baseline" / "models" / "verb-form-vocab.txt"
)

_PERMANENT_INIT_ERROR_CODES: frozenset[str] = frozenset(
    {
        "GECTOR_DEPENDENCIES_MISSING",
        "GECTOR_MODEL_NOT_CACHED",
        "GECTOR_VOCAB_NOT_FOUND",
    }
)


def _default_gector_loader(
    *,
    model_source: str,
    vocab_path: Path,
    local_files_only: bool,
) -> dict[str, Any]:
    """
    Lazily imports optional GECToR dependencies and loads the model onto CPU.
    Raises controlled `GrammarProviderError` when optional dependencies or cached
    files are unavailable.
    """
    if local_files_only:
        # Prevent nested `AutoModel.from_pretrained("roberta-base")` inside GECToR
        # from issuing network HEAD requests when offline/local-cache mode is active.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    try:
        import torch
        from transformers import AutoTokenizer
        from gector import GECToR, load_verb_dict, predict
    except ImportError as exc:
        raise GrammarProviderError(
            "Optional GECToR dependencies (torch, transformers, gector) are not installed.",
            error_code="GECTOR_DEPENDENCIES_MISSING",
            is_timeout=False,
        ) from exc

    if local_files_only:
        model_path = Path(model_source)
        if not model_path.exists():
            raise GrammarProviderError(
                "Cached GECToR model directory was not found locally (downloads disabled).",
                error_code="GECTOR_MODEL_NOT_CACHED",
                is_timeout=False,
            )

    if not vocab_path.exists():
        raise GrammarProviderError(
            "GECToR verb-form vocabulary file was not found locally.",
            error_code="GECTOR_VOCAB_NOT_FOUND",
            is_timeout=False,
        )

    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        model_source,
        local_files_only=local_files_only,
    )
    model = GECToR.from_pretrained(
        model_source,
        local_files_only=local_files_only,
        low_cpu_mem_usage=False,
    ).to(device)
    model.eval()
    encode, decode = load_verb_dict(str(vocab_path))

    def _predict_step(text: str) -> str:
        with torch.inference_mode():
            preds = predict(
                model=model,
                tokenizer=tokenizer,
                srcs=[text],
                encode=encode,
                decode=decode,
                keep_confidence=0.0,
                min_error_prob=0.0,
                batch_size=1,
                n_iteration=1,
            )
            return preds[0] if preds else text

    return {
        "predict_step": _predict_step,
        "device": str(device),
    }


class GectorGrammarBackend:
    """
    Lazy, CPU-only `RawGrammarProviderBackend` backed by `gotutiyan/gector-roberta-base-5k`.

    Key guarantees:
    - Model weights are NOT loaded at construction or FastAPI startup.
    - Model is loaded at most once within one process (guarded by a bounded lock)
      and reused across turns.
    - `active_provider_version` reports `"uninitialized"` until model loading actually
      succeeds, then reports the resolved model version (e.g. `"gector-roberta-base-5k"`).
    - Enforces an overall request-time budget across lock waiting, post-load checks,
      and iterative refinement steps without spawning unmanaged background threads.
    """

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_GECTOR_MODEL_ID,
        model_path: Optional[str] = None,
        vocab_path: Optional[str] = None,
        local_files_only: bool = True,
        max_iterations: int = 5,
        transient_retry_cooldown_seconds: float = 5.0,
        loader: Optional[Callable[..., dict[str, Any]]] = None,
    ) -> None:
        clean_id = (model_id or DEFAULT_GECTOR_MODEL_ID).strip()
        if not clean_id:
            raise ValueError("model_id must be non-empty.")
        if max_iterations < 1 or max_iterations > 10:
            raise ValueError("max_iterations must be between 1 and 10.")
        if transient_retry_cooldown_seconds < 0.0:
            raise ValueError("transient_retry_cooldown_seconds must be non-negative.")

        self._model_id = clean_id
        self._resolved_version = clean_id.split("/")[-1][:64]
        self._model_path = (model_path or "").strip()
        self._vocab_path = (vocab_path or "").strip()
        self._local_files_only = bool(local_files_only)
        self._max_iterations = int(max_iterations)
        self._transient_retry_cooldown_seconds = float(transient_retry_cooldown_seconds)
        self._loader = loader or _default_gector_loader

        self._lock = threading.Lock()
        self._runtime: Optional[dict[str, Any]] = None
        self._load_time_seconds: Optional[float] = None
        self._permanent_init_error: Optional[GrammarProviderError] = None
        self._last_transient_error: Optional[GrammarProviderError] = None
        self._last_transient_error_at: Optional[float] = None

    @property
    def is_initialized(self) -> bool:
        return self._runtime is not None

    @property
    def load_time_seconds(self) -> Optional[float]:
        return self._load_time_seconds

    @property
    def active_provider_version(self) -> str:
        """
        Never reports the model version as active until lazy initialization succeeds.
        """
        return self._resolved_version if self._runtime is not None else "uninitialized"

    def _resolve_model_source(self) -> str:
        if self._model_path:
            candidate = Path(self._model_path)
            if not candidate.is_absolute() and not candidate.exists():
                repo_candidate = _REPO_ROOT / candidate
                if repo_candidate.exists():
                    return str(repo_candidate)
            return str(candidate)
        if self._local_files_only:
            return str(_DEFAULT_CACHED_MODEL_DIR)
        return self._model_id

    def _resolve_vocab_path(self) -> Path:
        if self._vocab_path:
            candidate = Path(self._vocab_path)
            if not candidate.is_absolute() and not candidate.exists():
                repo_candidate = _REPO_ROOT / candidate
                if repo_candidate.exists():
                    return repo_candidate
            return candidate
        return _DEFAULT_CACHED_VOCAB_PATH

    def _check_cached_init_failure(self, now: float) -> None:
        if self._permanent_init_error is not None:
            raise self._permanent_init_error
        if (
            self._last_transient_error is not None
            and self._last_transient_error_at is not None
            and (now - self._last_transient_error_at) < self._transient_retry_cooldown_seconds
        ):
            raise self._last_transient_error

    def _ensure_loaded(self, *, deadline: float) -> dict[str, Any]:
        """
        Loads the GECToR runtime at most once within one process using a bounded
        lock wait against `deadline`. Permanent configuration errors are cached;
        transient errors may be retried after `transient_retry_cooldown_seconds`.
        """
        if self._runtime is not None:
            return self._runtime

        self._check_cached_init_failure(time.perf_counter())

        remaining = deadline - time.perf_counter()
        if remaining <= 0.0:
            raise TimeoutError("GECToR request budget expired before model initialization.")

        acquired = self._lock.acquire(timeout=remaining)
        if not acquired:
            raise TimeoutError("Timed out waiting for GECToR model initialization lock.")

        try:
            if self._runtime is not None:
                return self._runtime

            self._check_cached_init_failure(time.perf_counter())

            if time.perf_counter() >= deadline:
                raise TimeoutError("GECToR request budget expired while waiting for model lock.")

            t0 = time.perf_counter()
            try:
                runtime = self._loader(
                    model_source=self._resolve_model_source(),
                    vocab_path=self._resolve_vocab_path(),
                    local_files_only=self._local_files_only,
                )
                if not isinstance(runtime, dict) or not callable(runtime.get("predict_step")):
                    raise GrammarProviderError(
                        "GECToR loader returned an invalid runtime object.",
                        error_code="GECTOR_INIT_FAILED",
                        is_timeout=False,
                    )
            except GrammarProviderError as exc:
                if exc.error_code in _PERMANENT_INIT_ERROR_CODES:
                    self._permanent_init_error = exc
                else:
                    self._last_transient_error = exc
                    self._last_transient_error_at = time.perf_counter()
                raise
            except Exception as exc:
                err = GrammarProviderError(
                    f"GECToR model initialization failed: {type(exc).__name__}",
                    error_code="GECTOR_INIT_FAILED",
                    is_timeout=False,
                )
                self._last_transient_error = err
                self._last_transient_error_at = time.perf_counter()
                raise err from exc

            self._load_time_seconds = round(time.perf_counter() - t0, 4)
            self._runtime = runtime
            self._permanent_init_error = None
            self._last_transient_error = None
            self._last_transient_error_at = None
            logger.info(
                "GECToR model '%s' initialized on %s in %.3fs",
                self._resolved_version,
                runtime.get("device", "cpu"),
                self._load_time_seconds,
            )
            return self._runtime
        finally:
            self._lock.release()

    def _run_inference(
        self,
        *,
        runtime: dict[str, Any],
        text: str,
        deadline: float,
    ) -> str:
        """
        Runs iterative GECToR refinement on `text`, stopping early when output
        stabilizes and checking `deadline` cooperatively before and after each step.
        """
        predict_step = runtime["predict_step"]
        current = text

        for _ in range(self._max_iterations):
            if time.perf_counter() > deadline:
                raise TimeoutError("GECToR inference exceeded timeout budget.")

            candidate = predict_step(current)
            if not isinstance(candidate, str):
                raise GrammarProviderError(
                    "GECToR inference returned a non-string prediction.",
                    error_code="GECTOR_INVALID_OUTPUT",
                    is_timeout=False,
                )
            if time.perf_counter() > deadline:
                raise TimeoutError("GECToR inference exceeded timeout budget.")

            if candidate == current:
                break
            current = candidate

        return current

    def correct(self, text: str, timeout_seconds: float) -> dict[str, Any]:
        """
        Conforms to `RawGrammarProviderBackend.correct(text, timeout_seconds)`.
        Applies a single overall budget across lock wait, model load check, and
        iterative inference, returning exact 0-based character-offset edits.
        """
        if not text or not text.strip():
            return {
                "original_text": text,
                "corrected_text": text,
                "edits": [],
            }

        deadline = time.perf_counter() + float(timeout_seconds)
        runtime = self._ensure_loaded(deadline=deadline)

        # Do not proceed to inference if cold loading consumed the entire request budget
        if time.perf_counter() > deadline:
            raise TimeoutError("GECToR request budget expired during model initialization.")

        corrected = self._run_inference(
            runtime=runtime,
            text=text,
            deadline=deadline,
        )

        # Preserve input verbatim when no correction is needed
        if corrected == text:
            return {
                "original_text": text,
                "corrected_text": text,
                "edits": [],
            }

        conversion = convert_corrected_text_to_offsets(text, corrected)
        return {
            "original_text": text,
            "corrected_text": corrected,
            "edits": [e.to_provider_edit_dict() for e in conversion.edits],
        }
