import threading
from typing import Any, Callable

import pytest

from app.core.config import Settings
from app.services.firestore_evidence_service import (
    CommittedTurnEvidence,
    FirestoreEvidenceService,
    SessionCommittedEvidenceResult,
)
from app.services.firestore_session_service import (
    COLLECTION_SESSION_OWNERS,
    COLLECTION_SESSIONS,
    COLLECTION_TURNS,
    COLLECTION_USERS,
    SessionNotFoundError,
    SessionOwnershipError,
)
from app.services.grammar_evaluator import GrammarEvaluator, GrammarProviderError
from app.services.grammar_provider_adapter import (
    GrammarProviderAdapter,
    UnconfiguredGrammarProvider,
)
from tests.conftest import FakeTransactionalFirestore


class DeterministicTestGrammarBackend:
    """
    Strictly test-only deterministic fake backend.
    NEVER a production GEC model and NEVER demonstrates real-world GEC accuracy.
    """

    def __init__(self, fn: Callable[[str, float], Any]) -> None:
        self._fn = fn
        self.calls: list[tuple[str, float]] = []

    def correct(self, text: str, timeout_seconds: float) -> Any:
        self.calls.append((text, timeout_seconds))
        return self._fn(text, timeout_seconds)


def _make_turn(
    turn_id: str,
    turn_number: int,
    transcript: str,
) -> CommittedTurnEvidence:
    return CommittedTurnEvidence(
        turn_id=turn_id,
        turn_number=turn_number,
        user_transcript=transcript,
        audio_duration_sec=4.0,
        user_created_at=1_700_000_000_000 + turn_number * 1000,
        ai_status="COMPLETED",
        evidence_state="MISSING",
        evidence=None,
    )


def _make_session(
    turns: list[CommittedTurnEvidence],
    session_id: str = "sess_adapter_001",
) -> SessionCommittedEvidenceResult:
    return SessionCommittedEvidenceResult(
        session_id=session_id,
        uid="uid_alice",
        session_status="COMPLETED",
        committed_turns=turns,
        orphan_evidence_count=0,
        missing_evidence_count=len(turns),
        malformed_evidence_count=0,
    )


# ---------------------------------------------------------------------------
# 1. Provider Adapter Tests
# ---------------------------------------------------------------------------


def test_adapter_valid_structured_response_and_metadata() -> None:
    text = "Yesterday I go to university and buy new laptop."
    backend = DeterministicTestGrammarBackend(
        lambda s, _t: {
            "original_text": s,
            "corrected_text": "Yesterday I went to university and bought a new laptop.",
            "edits": [
                # Intentionally unsorted to confirm deterministic ordering by start_offset
                {
                    "start_offset": 33,
                    "end_offset": 36,
                    "original_text": "buy",
                    "replacement_text": "bought",
                    "rule_category": "VERB_TENSE",
                },
                {
                    "start_offset": 12,
                    "end_offset": 14,
                    "original_text": "go",
                    "replacement_text": "went",
                    "rule_category": "VERB_TENSE",
                },
            ],
        }
    )
    adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="test-deterministic-adapter",
        provider_version="test-v1.0",
        timeout_seconds=5.0,
    )

    assert adapter.provider_name == "test-deterministic-adapter"
    assert adapter.provider_version == "test-v1.0"
    assert adapter.timeout_seconds == 5.0

    result = adapter.correct_text(text)
    assert result.provider_name == "test-deterministic-adapter"
    assert result.provider_version == "test-v1.0"
    assert result.original_text == text
    assert len(result.edits) == 2
    assert [e.start_offset for e in result.edits] == [12, 33]
    assert result.edits[0].original_text == "go"
    assert result.edits[1].original_text == "buy"


def test_adapter_rejects_empty_and_invalid_responses() -> None:
    text = "I enjoy practicing English."

    for raw_payload, expected_code in [
        (None, "GRAMMAR_PROVIDER_EMPTY_RESPONSE"),
        ({"corrected_text": "   "}, "GRAMMAR_PROVIDER_EMPTY_RESPONSE"),
        ("unexpected-string", "GRAMMAR_PROVIDER_INVALID_RESPONSE"),
        ({"edits": []}, "GRAMMAR_PROVIDER_INVALID_RESPONSE"),
        ({"corrected_text": text, "edits": "not-a-list"}, "GRAMMAR_PROVIDER_INVALID_RESPONSE"),
        ({"corrected_text": text, "edits": [{"bad": "edit"}]}, "GRAMMAR_PROVIDER_INVALID_RESPONSE"),
    ]:
        adapter = GrammarProviderAdapter(
            backend=DeterministicTestGrammarBackend(lambda _s, _t, p=raw_payload: p),
            provider_name="test-adapter",
            provider_version="1.0",
        )
        with pytest.raises(GrammarProviderError) as exc_info:
            adapter.correct_text(text)
        assert exc_info.value.error_code == expected_code


def test_adapter_rejects_invalid_offsets_alignment_mismatch_and_overlapping_edits() -> None:
    text = "Yesterday I go to work."

    # 1. Out-of-bounds offset
    bad_offset_adapter = GrammarProviderAdapter(
        backend=DeterministicTestGrammarBackend(
            lambda s, _t: {
                "corrected_text": "Yesterday I went to work.",
                "edits": [{"start_offset": 12, "end_offset": 999, "replacement_text": "went"}],
            }
        ),
        provider_name="test-adapter",
        provider_version="1.0",
    )
    with pytest.raises(GrammarProviderError) as exc_bounds:
        bad_offset_adapter.correct_text(text)
    assert exc_bounds.value.error_code == "GRAMMAR_PROVIDER_INVALID_OFFSETS"

    # 2. Incorrect source-text alignment at offsets
    bad_slice_adapter = GrammarProviderAdapter(
        backend=DeterministicTestGrammarBackend(
            lambda s, _t: {
                "corrected_text": "Yesterday I went to work.",
                "edits": [
                    {
                        "start_offset": 12,
                        "end_offset": 14,
                        "original_text": "NOPE",
                        "replacement_text": "went",
                    }
                ],
            }
        ),
        provider_name="test-adapter",
        provider_version="1.0",
    )
    with pytest.raises(GrammarProviderError) as exc_align:
        bad_slice_adapter.correct_text(text)
    assert exc_align.value.error_code == "GRAMMAR_PROVIDER_ALIGNMENT_MISMATCH"

    # 3. Response original_text mismatches input text
    bad_orig_adapter = GrammarProviderAdapter(
        backend=DeterministicTestGrammarBackend(
            lambda _s, _t: {
                "original_text": "Some completely different text.",
                "corrected_text": "Yesterday I went to work.",
                "edits": [],
            }
        ),
        provider_name="test-adapter",
        provider_version="1.0",
    )
    with pytest.raises(GrammarProviderError) as exc_orig:
        bad_orig_adapter.correct_text(text)
    assert exc_orig.value.error_code == "GRAMMAR_PROVIDER_ALIGNMENT_MISMATCH"

    # 4. Overlapping structured edits
    overlap_adapter = GrammarProviderAdapter(
        backend=DeterministicTestGrammarBackend(
            lambda s, _t: {
                "corrected_text": "Yesterday I went to work.",
                "edits": [
                    {"start_offset": 10, "end_offset": 15, "replacement_text": "I went"},
                    {"start_offset": 12, "end_offset": 14, "replacement_text": "went"},
                ],
            }
        ),
        provider_name="test-adapter",
        provider_version="1.0",
    )
    with pytest.raises(GrammarProviderError) as exc_overlap:
        overlap_adapter.correct_text(text)
    assert exc_overlap.value.error_code == "GRAMMAR_PROVIDER_OVERLAPPING_EDITS"


def test_adapter_passes_timeout_converts_backend_timeout_and_runs_without_executor_threads() -> None:
    caller_tid = threading.get_ident()
    observed_tids: list[int] = []

    def _timeout_backend(s: str, timeout_sec: float) -> dict[str, Any]:
        observed_tids.append(threading.get_ident())
        raise TimeoutError(f"Simulated cooperative HTTP timeout at {timeout_sec}s")

    backend = DeterministicTestGrammarBackend(_timeout_backend)
    timeout_adapter = GrammarProviderAdapter(
        backend=backend,
        provider_name="cooperative-timeout-backend",
        provider_version="1.0",
        timeout_seconds=7.5,
    )
    with pytest.raises(GrammarProviderError) as exc_timeout:
        timeout_adapter.correct_text("I practice speaking English.")
    assert exc_timeout.value.is_timeout is True
    assert exc_timeout.value.error_code == "GRAMMAR_PROVIDER_TIMEOUT"
    assert backend.calls == [("I practice speaking English.", 7.5)]
    assert observed_tids == [caller_tid]

    def _boom_backend(_s: str, _t: float) -> dict[str, Any]:
        raise RuntimeError("Simulated backend crash")

    error_adapter = GrammarProviderAdapter(
        backend=DeterministicTestGrammarBackend(_boom_backend),
        provider_name="boom-test-backend",
        provider_version="1.0",
    )
    with pytest.raises(GrammarProviderError) as exc_err:
        error_adapter.correct_text("I practice speaking English.")
    assert exc_err.value.is_timeout is False
    assert exc_err.value.error_code == "GRAMMAR_PROVIDER_RUNTIMEERROR"


def test_unconfigured_provider_metadata_is_always_honest_for_disabled_or_missing_backend() -> None:
    provider = UnconfiguredGrammarProvider()
    assert provider.provider_name == "unconfigured"
    assert provider.provider_version == "none"
    with pytest.raises(GrammarProviderError) as exc_info:
        provider.correct_text("I enjoy practicing English.")
    assert exc_info.value.error_code == "GRAMMAR_PROVIDER_UNCONFIGURED"

    turns = [
        _make_turn("t1", 1, "I usually wake up early and prepare breakfast for my family."),
        _make_turn("t2", 2, "Then I commute to university and study with my classmates."),
    ]

    # Case 1: Disabled in settings even with custom provider name/version -> honest unconfigured metadata
    disabled_settings = Settings(
        app_env="test",
        grammar_provider_enabled=False,
        grammar_provider_name="gector",
        grammar_provider_version="v1.0",
    )
    eval_disabled = GrammarEvaluator.from_settings(settings=disabled_settings)
    res_disabled = eval_disabled.evaluate_committed_evidence(_make_session(turns))
    assert res_disabled.status == "UNAVAILABLE"
    assert res_disabled.score is None
    assert res_disabled.confidence is None
    assert res_disabled.provider_name == "unconfigured"
    assert res_disabled.provider_version == "none"
    assert res_disabled.exclusion_reasons == {"PROVIDER_ERROR": 2}

    # Case 2: Enabled in settings without an injected provider -> UNAVAILABLE + honest unconfigured metadata
    enabled_no_backend_settings = Settings(
        app_env="test",
        grammar_provider_enabled=True,
        grammar_provider_name="languagetool",
        grammar_provider_version="6.4",
    )
    eval_missing = GrammarEvaluator.from_settings(
        settings=enabled_no_backend_settings, provider=None
    )
    res_missing = eval_missing.evaluate_committed_evidence(_make_session(turns))
    assert res_missing.status == "UNAVAILABLE"
    assert res_missing.score is None
    assert res_missing.confidence is None
    assert res_missing.provider_name == "unconfigured"
    assert res_missing.provider_version == "none"
    assert res_missing.exclusion_reasons == {"PROVIDER_ERROR": 2}


def test_evaluator_has_no_duplicate_timeout_executor_and_invokes_provider_on_caller_thread() -> None:
    caller_tid = threading.get_ident()
    observed_tids: list[int] = []

    def _same_thread_backend(normalized: str, _t: float) -> dict[str, Any]:
        observed_tids.append(threading.get_ident())
        return {"original_text": normalized, "corrected_text": normalized, "edits": []}

    adapter = GrammarProviderAdapter(
        backend=DeterministicTestGrammarBackend(_same_thread_backend),
        provider_name="direct-test-fake",
        provider_version="1.0",
        timeout_seconds=4.0,
    )
    settings = Settings(app_env="test", grammar_provider_enabled=True)
    evaluator = GrammarEvaluator.from_settings(settings=settings, provider=adapter)
    assert not hasattr(evaluator, "_call_provider")
    assert not hasattr(evaluator, "_provider_timeout_seconds")

    turns = [
        _make_turn("t1", 1, "I usually wake up early and prepare breakfast for my family."),
        _make_turn("t2", 2, "Then I commute to university and study with my classmates."),
        _make_turn("t3", 3, "In the evening I review my notes and practice speaking English."),
    ]
    res = evaluator.evaluate_committed_evidence(_make_session(turns))
    assert res.status == "SCORED"
    assert observed_tids == [caller_tid, caller_tid, caller_tid]


# ---------------------------------------------------------------------------
# 2. GrammarEvaluator Integration & Failure-Isolation Tests
# ---------------------------------------------------------------------------


def test_evaluator_with_adapter_preserves_original_separates_suggestions_and_scores() -> None:
    raw_t1 = "I, uh, yesterday I go to university and met my big friend."
    raw_t2 = "She walk to work every morning and enjoys her coffee."
    raw_t3 = "In the evening I review my notes and prepare for tomorrow."

    def _backend_fn(normalized: str, _t: float) -> dict[str, Any]:
        if "go to university" in normalized:
            idx_go = normalized.index("go")
            idx_big = normalized.index("big")
            return {
                "original_text": normalized,
                "corrected_text": normalized.replace("go", "went", 1).replace("big", "enormous", 1),
                "edits": [
                    # Genuine verb tense error
                    {
                        "start_offset": idx_go,
                        "end_offset": idx_go + 2,
                        "original_text": "go",
                        "replacement_text": "went",
                    },
                    # Stylistic synonym suggestion (must be rejected, NOT scored)
                    {
                        "start_offset": idx_big,
                        "end_offset": idx_big + 3,
                        "original_text": "big",
                        "replacement_text": "enormous",
                    },
                ],
            }
        if "She walk" in normalized:
            idx_walk = normalized.index("walk")
            return {
                "original_text": normalized,
                "corrected_text": normalized.replace("walk", "walks", 1),
                "edits": [
                    {
                        "start_offset": idx_walk,
                        "end_offset": idx_walk + 4,
                        "original_text": "walk",
                        "replacement_text": "walks",
                    }
                ],
            }
        return {"original_text": normalized, "corrected_text": normalized, "edits": []}

    adapter = GrammarProviderAdapter(
        backend=DeterministicTestGrammarBackend(_backend_fn),
        provider_name="deterministic-test-fake",
        provider_version="test-1.0",
        timeout_seconds=5.0,
    )
    evaluator = GrammarEvaluator(provider=adapter, isolate_provider_errors=True)
    result = evaluator.evaluate_committed_evidence(
        _make_session(
            [
                _make_turn("t1", 1, raw_t1),
                _make_turn("t2", 2, raw_t2),
                _make_turn("t3", 3, raw_t3),
            ]
        )
    )

    assert result.status == "SCORED"
    assert result.score is not None
    assert result.confidence is not None and result.confidence >= 0.60
    # Original transcript with "uh" preserved verbatim
    assert result.turn_evaluations[0].original_transcript == raw_t1
    assert "uh" not in result.turn_evaluations[0].normalized_transcript.lower().split()
    # 3 provider suggestions total, but only 2 accepted grammatical errors (synonym rejected)
    assert result.metrics.provider_suggested_edit_count == 3
    assert result.metrics.accepted_error_count == 2
    assert result.metrics.excluded_or_uncertain_edit_count == 1


def test_evaluator_isolates_mixed_valid_and_failing_turns_independently() -> None:
    def _mixed_backend(normalized: str, _t: float) -> dict[str, Any]:
        if "trigger_timeout" in normalized:
            raise TimeoutError("Simulated cooperative backend timeout")
        if "trigger_malformed" in normalized:
            return {"edits": "corrupt"}  # type: ignore[return-value]
        return {"original_text": normalized, "corrected_text": normalized, "edits": []}

    adapter = GrammarProviderAdapter(
        backend=DeterministicTestGrammarBackend(_mixed_backend),
        provider_name="mixed-test-fake",
        provider_version="1.0",
        timeout_seconds=0.05,
    )
    evaluator = GrammarEvaluator(provider=adapter, isolate_provider_errors=True)

    turns = [
        _make_turn(
            "t1",
            1,
            "I enjoy practicing English every single morning with clear, calm, and steady sentences.",
        ),
        _make_turn("t2", 2, "This turn will trigger_timeout on the grammar provider."),
        _make_turn("t3", 3, "This turn will trigger_malformed on the grammar provider."),
        _make_turn("t4", 4, "   "),
    ]
    result = evaluator.evaluate_committed_evidence(_make_session(turns))

    assert result.committed_turn_count == 4
    assert result.usable_turn_count == 1
    assert result.excluded_turn_count == 3
    assert result.exclusion_reasons == {"PROVIDER_ERROR": 2, "EMPTY_TRANSCRIPT": 1}
    # Single usable turn out of 4 -> LOW_CONFIDENCE, never crashes
    assert result.status == "LOW_CONFIDENCE"
    assert result.confidence is not None and result.confidence <= 0.55


def test_evaluator_propagates_ownership_and_not_found_errors_even_with_isolation_enabled() -> None:
    db = FakeTransactionalFirestore()
    db.collection(COLLECTION_SESSION_OWNERS).document("sess_owned_by_alice").set(
        {"uid": "uid_alice", "sessionId": "sess_owned_by_alice"}
    )
    db.collection(COLLECTION_USERS).document("uid_alice").collection(COLLECTION_SESSIONS).document(
        "sess_owned_by_alice"
    ).set({"sessionId": "sess_owned_by_alice", "uid": "uid_alice", "status": "COMPLETED"})

    evidence_service = FirestoreEvidenceService(db=db)
    evaluator = GrammarEvaluator(
        provider=UnconfiguredGrammarProvider(),
        evidence_service=evidence_service,
        isolate_provider_errors=True,
    )

    with pytest.raises(SessionOwnershipError):
        evaluator.evaluate_session(
            verified_uid="uid_bob", session_id="sess_owned_by_alice"
        )

    with pytest.raises(SessionNotFoundError):
        evaluator.evaluate_session(
            verified_uid="uid_alice", session_id="sess_does_not_exist"
        )
