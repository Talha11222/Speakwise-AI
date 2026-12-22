"""
Multi-dimension AssessmentPipelineRunner connecting Mission 3.2's `AssessmentRunner`
execution contract to Mission 3.3's `FluencyEvaluator` and Mission 3.4's
`GrammarEvaluator`.

Responsibilities:
- Loads committed session evidence once via `FirestoreEvidenceService` when shared
  across evaluators, avoiding duplicate Firestore reads.
- Evaluates `fluency` and `grammar` independently, preserving all unrelated entries
  in `dimensionResults` and `modelVersions`.
- Reuses valid matching-version results per dimension so a version change in one
  dimension never invalidates another.
- Renews leases and persists lease-fenced partial dimension checkpoints between
  dimensions through `AssessmentJobManager`'s `renew_lease` callback (never writing
  directly to Firestore).
- Isolates `GrammarProviderError` into an honest `UNAVAILABLE` grammar result without
  destroying a completed fluency result, while always propagating ownership, lease,
  and Firestore/infrastructure failures.
"""

import inspect
import logging
from typing import Any, Callable, Optional

from pydantic import ValidationError

from app.schemas.assessment import AssessmentProgressStage, DimensionResultSchema
from app.schemas.conversation import validate_safe_doc_id
from app.schemas.fluency_evaluation import FLUENCY_EVALUATOR_VERSION
from app.schemas.grammar_evaluation import GRAMMAR_EVALUATOR_VERSION
from app.services.assessment_job_manager import AssessmentExecutionResult
from app.services.firestore_assessment_service import (
    AssessmentLeaseConflictError,
    ClaimedAssessmentJob,
)
from app.services.firestore_evidence_service import (
    FirestoreEvidenceService,
    SessionCommittedEvidenceResult,
)
from app.services.firestore_session_service import (
    SessionNotFoundError,
    SessionOwnershipError,
)
from app.services.fluency_evaluator import (
    FluencyEvaluator,
    evaluate_committed_turn_evidence,
)
from app.services.grammar_evaluator import GrammarEvaluator, GrammarProviderError
from app.services.overall_scorecard import compute_overall_scorecard
from app.services.pronunciation_evaluator import (
    PRONUNCIATION_EVALUATOR_VERSION,
    PronunciationEvaluator,
)
from app.services.coherence_evaluator import (
    COHERENCE_EVALUATOR_VERSION,
    CoherenceEvaluator,
)
from app.services.vocabulary_evaluator import (
    VOCABULARY_EVALUATOR_VERSION,
    VocabularyEvaluator,
)

logger = logging.getLogger(__name__)

DIMENSION_FLUENCY = "fluency"
DIMENSION_GRAMMAR = "grammar"
DIMENSION_PRONUNCIATION = "pronunciation"
DIMENSION_VOCABULARY = "vocabulary"
DIMENSION_COHERENCE = "coherence"
VALID_REUSABLE_DIMENSION_STATUSES = frozenset({"SCORED", "LOW_CONFIDENCE"})
_NON_MODEL_PROVIDER_VERSIONS = frozenset({"none", "uninitialized"})


def _resolve_grammar_model_version(
    provider_version: Optional[str],
    evaluator_version: str,
) -> str:
    """
    Returns the active grammar provider/model version when initialized, falling
    back to `evaluator_version` when unconfigured, uninitialized, or empty.
    Never returns `"none"` or `"uninitialized"`.
    """
    clean = (provider_version or "").strip()
    if clean and clean.lower() not in _NON_MODEL_PROVIDER_VERSIONS:
        return clean[:64]
    return evaluator_version


def _dimension_result_to_firestore_dict(result: DimensionResultSchema) -> dict[str, Any]:
    """
    Explicitly serializes `DimensionResultSchema` into the exact camelCase keys
    expected by `FirestoreAssessmentService` / `report_dict_to_report_schema()`.
    """
    return {
        "score": result.score,
        "confidence": result.confidence,
        "status": result.status,
        "evidenceSummary": result.evidence_summary,
        "strengths": list(result.strengths),
        "areasToImprove": list(result.areas_to_improve),
        "evaluatorVersion": result.evaluator_version,
    }


def _extract_valid_existing_dimension(raw_entry: Any) -> Optional[dict[str, Any]]:
    """
    Validates an existing Firestore camelCase dimension entry from `job.job_data` and
    returns a normalized camelCase dict only if it represents a valid scored or
    low-confidence result with numeric score, confidence, and non-empty evaluator version.
    """
    if not isinstance(raw_entry, dict):
        return None
    try:
        parsed = DimensionResultSchema(
            score=raw_entry.get("score"),
            confidence=raw_entry.get("confidence"),
            status=raw_entry.get("status", "UNAVAILABLE"),
            evidence_summary=str(raw_entry.get("evidenceSummary", "")),
            strengths=list(raw_entry.get("strengths") or []),
            areas_to_improve=list(raw_entry.get("areasToImprove") or []),
            evaluator_version=str(raw_entry.get("evaluatorVersion", "")),
        )
    except (ValidationError, TypeError, ValueError):
        return None

    if (
        parsed.status not in VALID_REUSABLE_DIMENSION_STATUSES
        or parsed.score is None
        or parsed.confidence is None
        or not parsed.evaluator_version.strip()
    ):
        return None

    return _dimension_result_to_firestore_dict(parsed)


def _supports_checkpoint_kwargs(renew_lease: Callable[..., dict[str, Any]]) -> bool:
    try:
        sig = inspect.signature(renew_lease)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    return "partial_dimension_results" in params and "partial_model_versions" in params


def _renew_with_optional_checkpoint(
    renew_lease: Callable[..., dict[str, Any]],
    stage: AssessmentProgressStage,
    *,
    partial_dimension_results: Optional[dict[str, Any]] = None,
    partial_model_versions: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    if (
        (partial_dimension_results or partial_model_versions)
        and _supports_checkpoint_kwargs(renew_lease)
    ):
        return renew_lease(
            stage,
            partial_dimension_results=partial_dimension_results,
            partial_model_versions=partial_model_versions,
        )
    return renew_lease(stage)


class AssessmentPipelineRunner:
    """
    Pluggable `AssessmentRunner` implementation executing independent speaking
    dimension evaluators (`fluency` and `grammar`) under Mission 3.2's
    lease-fenced job execution lifecycle.
    """

    def __init__(
        self,
        fluency_evaluator: FluencyEvaluator,
        grammar_evaluator: Optional[GrammarEvaluator] = None,
        evidence_service: Optional[FirestoreEvidenceService] = None,
        fluency_evaluator_version: str = FLUENCY_EVALUATOR_VERSION,
        grammar_evaluator_version: str = GRAMMAR_EVALUATOR_VERSION,
        pronunciation_evaluator: Optional[PronunciationEvaluator] = None,
        pronunciation_evaluator_version: str = PRONUNCIATION_EVALUATOR_VERSION,
        vocabulary_evaluator: Optional[VocabularyEvaluator] = None,
        vocabulary_evaluator_version: str = VOCABULARY_EVALUATOR_VERSION,
        coherence_evaluator: Optional[CoherenceEvaluator] = None,
        coherence_evaluator_version: str = COHERENCE_EVALUATOR_VERSION,
    ) -> None:
        self._fluency_evaluator = fluency_evaluator
        self._grammar_evaluator = grammar_evaluator
        self._evidence_service = evidence_service
        self._fluency_evaluator_version = fluency_evaluator_version
        self._grammar_evaluator_version = grammar_evaluator_version
        self._pronunciation_evaluator = pronunciation_evaluator
        self._pronunciation_evaluator_version = pronunciation_evaluator_version
        self._vocabulary_evaluator = vocabulary_evaluator
        self._vocabulary_evaluator_version = vocabulary_evaluator_version
        self._coherence_evaluator = coherence_evaluator
        self._coherence_evaluator_version = coherence_evaluator_version

    def _resolve_evidence_service(self) -> Optional[FirestoreEvidenceService]:
        if self._evidence_service is not None:
            return self._evidence_service
        ev_svc = getattr(self._fluency_evaluator, "_evidence_service", None)
        if isinstance(ev_svc, FirestoreEvidenceService):
            return ev_svc
        return None

    def run(
        self,
        job: ClaimedAssessmentJob,
        renew_lease: Callable[..., dict[str, Any]],
    ) -> AssessmentExecutionResult:
        """
        Executes independent fluency and grammar evaluations for the claimed job,
        renewing and fencing the worker lease between dimensions and returning a
        whitelisted report payload for fenced completion by `AssessmentJobManager`.
        """
        clean_uid = (job.uid or "").strip()
        if not clean_uid:
            raise ValueError("Claimed assessment job is missing a valid uid.")
        clean_session_id = validate_safe_doc_id(job.session_id, "session_id")

        # 1. Advance lease to EVALUATING before running dimension evaluators.
        renew_lease("EVALUATING")

        # 2. Read existing report dictionaries from claimed job snapshot so retries
        #    preserve unrelated dimensions and valid completed results.
        existing_job_data = job.job_data if isinstance(job.job_data, dict) else {}
        raw_existing_dims = existing_job_data.get("dimensionResults")
        merged_dimensions: dict[str, Any] = (
            dict(raw_existing_dims) if isinstance(raw_existing_dims, dict) else {}
        )
        raw_existing_models = existing_job_data.get("modelVersions")
        merged_model_versions: dict[str, str] = (
            {str(k): str(v) for k, v in raw_existing_models.items()}
            if isinstance(raw_existing_models, dict)
            else {}
        )

        existing_valid_fluency = _extract_valid_existing_dimension(
            merged_dimensions.get(DIMENSION_FLUENCY)
        )
        reuse_fluency = (
            existing_valid_fluency is not None
            and existing_valid_fluency["evaluatorVersion"] == self._fluency_evaluator_version
        )

        existing_valid_grammar = _extract_valid_existing_dimension(
            merged_dimensions.get(DIMENSION_GRAMMAR)
        )
        reuse_grammar = (
            self._grammar_evaluator is None
            or (
                existing_valid_grammar is not None
                and existing_valid_grammar["evaluatorVersion"] == self._grammar_evaluator_version
            )
        )

        existing_valid_pronunciation = _extract_valid_existing_dimension(
            merged_dimensions.get(DIMENSION_PRONUNCIATION)
        )
        reuse_pronunciation = (
            self._pronunciation_evaluator is None
            or (
                existing_valid_pronunciation is not None
                and existing_valid_pronunciation["evaluatorVersion"]
                == self._pronunciation_evaluator_version
            )
        )

        existing_valid_vocabulary = _extract_valid_existing_dimension(
            merged_dimensions.get(DIMENSION_VOCABULARY)
        )
        reuse_vocabulary = (
            self._vocabulary_evaluator is None
            or (
                existing_valid_vocabulary is not None
                and existing_valid_vocabulary["evaluatorVersion"]
                == self._vocabulary_evaluator_version
            )
        )

        existing_valid_coherence = _extract_valid_existing_dimension(
            merged_dimensions.get(DIMENSION_COHERENCE)
        )
        reuse_coherence = (
            self._coherence_evaluator is None
            or (
                existing_valid_coherence is not None
                and existing_valid_coherence["evaluatorVersion"]
                == self._coherence_evaluator_version
            )
        )

        # Load committed session evidence ONCE when needed by any real evaluator.
        shared_evidence: Optional[SessionCommittedEvidenceResult] = None
        evidence_service = self._resolve_evidence_service()
        need_fluency = not reuse_fluency
        need_grammar = self._grammar_evaluator is not None and not reuse_grammar
        need_pronunciation = (
            self._pronunciation_evaluator is not None and not reuse_pronunciation
        )
        need_vocabulary = (
            self._vocabulary_evaluator is not None and not reuse_vocabulary
        )
        need_coherence = (
            self._coherence_evaluator is not None and not reuse_coherence
        )
        use_shared_for_fluency = (
            need_fluency
            and type(self._fluency_evaluator) is FluencyEvaluator
            and evidence_service is not None
        )
        if (
            use_shared_for_fluency
            or need_grammar
            or need_pronunciation
            or need_vocabulary
            or need_coherence
        ) and evidence_service is not None:
            # Ownership/not-found/Firestore errors propagate immediately.
            shared_evidence = evidence_service.load_committed_turn_evidence(
                verified_uid=clean_uid,
                session_id=clean_session_id,
            )

        # 3. Dimension 1: Fluency
        if reuse_fluency:
            assert existing_valid_fluency is not None
            fluency_dict = existing_valid_fluency
            fluency_version = existing_valid_fluency["evaluatorVersion"]
        else:
            if use_shared_for_fluency and shared_evidence is not None:
                fluency_result = evaluate_committed_turn_evidence(shared_evidence)
            else:
                fluency_result = self._fluency_evaluator.evaluate_session(
                    verified_uid=clean_uid,
                    session_id=clean_session_id,
                )
            candidate_fluency = _dimension_result_to_firestore_dict(
                fluency_result.to_dimension_result()
            )
            if (
                candidate_fluency["status"] == "UNAVAILABLE"
                and existing_valid_fluency is not None
            ):
                fluency_dict = existing_valid_fluency
                fluency_version = existing_valid_fluency["evaluatorVersion"]
            else:
                fluency_dict = candidate_fluency
                fluency_version = fluency_result.evaluator_version

        merged_dimensions[DIMENSION_FLUENCY] = fluency_dict
        if fluency_version:
            merged_model_versions[DIMENSION_FLUENCY] = fluency_version

        # 4. Dimension 2: Grammar (if configured in runner)
        if self._grammar_evaluator is not None:
            # Renew lease & durably checkpoint fluency before starting grammar evaluation
            # so a subsequent crash or lease loss never discards completed fluency work.
            _renew_with_optional_checkpoint(
                renew_lease,
                "EVALUATING",
                partial_dimension_results={DIMENSION_FLUENCY: fluency_dict},
                partial_model_versions=(
                    {DIMENSION_FLUENCY: fluency_version} if fluency_version else None
                ),
            )

            if reuse_grammar:
                assert existing_valid_grammar is not None
                grammar_dict = existing_valid_grammar
                grammar_model_version = (
                    merged_model_versions.get(DIMENSION_GRAMMAR)
                    or existing_valid_grammar["evaluatorVersion"]
                )
            else:
                try:
                    if shared_evidence is not None:
                        grammar_result = self._grammar_evaluator.evaluate_committed_evidence(
                            shared_evidence
                        )
                    else:
                        grammar_result = self._grammar_evaluator.evaluate_session(
                            verified_uid=clean_uid,
                            session_id=clean_session_id,
                        )
                    candidate_grammar = _dimension_result_to_firestore_dict(
                        grammar_result.to_dimension_result()
                    )
                    candidate_grammar_model_version = _resolve_grammar_model_version(
                        grammar_result.provider_version,
                        grammar_result.evaluator_version,
                    )
                except GrammarProviderError as exc:
                    # Isolate provider failures to grammar only; preserve fluency!
                    logger.warning(
                        "Grammar provider error isolated in runner for session=%s code=%s timeout=%s",
                        clean_session_id,
                        exc.error_code,
                        exc.is_timeout,
                    )
                    candidate_grammar = _dimension_result_to_firestore_dict(
                        DimensionResultSchema(
                            score=None,
                            confidence=None,
                            status="UNAVAILABLE",
                            evidence_summary=(
                                "Grammar evaluation unavailable due to a grammar provider error."
                            ),
                            strengths=[],
                            areas_to_improve=[],
                            evaluator_version=self._grammar_evaluator_version,
                        )
                    )
                    candidate_grammar_model_version = self._grammar_evaluator_version

                if (
                    candidate_grammar["status"] == "UNAVAILABLE"
                    and existing_valid_grammar is not None
                ):
                    grammar_dict = existing_valid_grammar
                    grammar_model_version = (
                        merged_model_versions.get(DIMENSION_GRAMMAR)
                        or existing_valid_grammar["evaluatorVersion"]
                    )
                else:
                    grammar_dict = candidate_grammar
                    grammar_model_version = candidate_grammar_model_version

            merged_dimensions[DIMENSION_GRAMMAR] = grammar_dict
            if grammar_model_version:
                merged_model_versions[DIMENSION_GRAMMAR] = grammar_model_version

        # 5. Dimension 3: Pronunciation (if configured in runner)
        if self._pronunciation_evaluator is not None:
            partial_dims: dict[str, Any] = {DIMENSION_FLUENCY: fluency_dict}
            partial_vers: dict[str, str] = {}
            if fluency_version:
                partial_vers[DIMENSION_FLUENCY] = fluency_version
            if DIMENSION_GRAMMAR in merged_dimensions:
                partial_dims[DIMENSION_GRAMMAR] = merged_dimensions[DIMENSION_GRAMMAR]
            if DIMENSION_GRAMMAR in merged_model_versions:
                partial_vers[DIMENSION_GRAMMAR] = merged_model_versions[DIMENSION_GRAMMAR]

            _renew_with_optional_checkpoint(
                renew_lease,
                "EVALUATING",
                partial_dimension_results=partial_dims,
                partial_model_versions=partial_vers or None,
            )

            if reuse_pronunciation:
                assert existing_valid_pronunciation is not None
                pron_dict = existing_valid_pronunciation
                pron_model_version = (
                    merged_model_versions.get(DIMENSION_PRONUNCIATION)
                    or existing_valid_pronunciation["evaluatorVersion"]
                )
            else:
                try:
                    if shared_evidence is not None:
                        pron_result = self._pronunciation_evaluator.evaluate_committed_evidence(
                            shared_evidence
                        )
                    else:
                        pron_result = self._pronunciation_evaluator.evaluate_session(
                            verified_uid=clean_uid,
                            session_id=clean_session_id,
                        )
                    candidate_pron = _dimension_result_to_firestore_dict(
                        pron_result.to_dimension_result()
                    )
                    candidate_pron_model_version = (
                        getattr(pron_result, "model_version", None)
                        or pron_result.evaluator_version
                    )
                except (
                    SessionNotFoundError,
                    SessionOwnershipError,
                    AssessmentLeaseConflictError,
                ):
                    raise
                except Exception as exc:
                    logger.warning(
                        "Pronunciation evaluator error isolated in runner for session=%s error=%s",
                        clean_session_id,
                        type(exc).__name__,
                    )
                    candidate_pron = _dimension_result_to_firestore_dict(
                        DimensionResultSchema(
                            score=None,
                            confidence=None,
                            status="UNAVAILABLE",
                            evidence_summary=(
                                "Pronunciation evaluation unavailable due to an evaluator error."
                            ),
                            strengths=[],
                            areas_to_improve=[],
                            evaluator_version=self._pronunciation_evaluator_version,
                        )
                    )
                    candidate_pron_model_version = self._pronunciation_evaluator_version

                if (
                    candidate_pron["status"] == "UNAVAILABLE"
                    and existing_valid_pronunciation is not None
                ):
                    pron_dict = existing_valid_pronunciation
                    pron_model_version = (
                        merged_model_versions.get(DIMENSION_PRONUNCIATION)
                        or existing_valid_pronunciation["evaluatorVersion"]
                    )
                else:
                    pron_dict = candidate_pron
                    pron_model_version = candidate_pron_model_version

            merged_dimensions[DIMENSION_PRONUNCIATION] = pron_dict
            if pron_model_version:
                merged_model_versions[DIMENSION_PRONUNCIATION] = pron_model_version

        # 6. Dimension 4: Vocabulary (if configured in runner)
        if self._vocabulary_evaluator is not None:
            partial_dims_vocab: dict[str, Any] = {DIMENSION_FLUENCY: fluency_dict}
            partial_vers_vocab: dict[str, str] = {}
            if fluency_version:
                partial_vers_vocab[DIMENSION_FLUENCY] = fluency_version
            for dim_key in (DIMENSION_GRAMMAR, DIMENSION_PRONUNCIATION):
                if dim_key in merged_dimensions:
                    partial_dims_vocab[dim_key] = merged_dimensions[dim_key]
                if dim_key in merged_model_versions:
                    partial_vers_vocab[dim_key] = merged_model_versions[dim_key]

            _renew_with_optional_checkpoint(
                renew_lease,
                "EVALUATING",
                partial_dimension_results=partial_dims_vocab,
                partial_model_versions=partial_vers_vocab or None,
            )

            if reuse_vocabulary:
                assert existing_valid_vocabulary is not None
                vocab_dict = existing_valid_vocabulary
                vocab_version = existing_valid_vocabulary["evaluatorVersion"]
            else:
                try:
                    if shared_evidence is not None:
                        vocab_result = self._vocabulary_evaluator.evaluate_committed_evidence(
                            shared_evidence
                        )
                    else:
                        vocab_result = self._vocabulary_evaluator.evaluate_session(
                            verified_uid=clean_uid,
                            session_id=clean_session_id,
                        )
                    candidate_vocab = _dimension_result_to_firestore_dict(
                        vocab_result.to_dimension_result()
                    )
                    candidate_vocab_version = vocab_result.evaluator_version
                except (
                    SessionNotFoundError,
                    SessionOwnershipError,
                    AssessmentLeaseConflictError,
                ):
                    raise
                except Exception as exc:
                    logger.warning(
                        "Vocabulary evaluator error isolated in runner for session=%s error=%s",
                        clean_session_id,
                        type(exc).__name__,
                    )
                    candidate_vocab = _dimension_result_to_firestore_dict(
                        DimensionResultSchema(
                            score=None,
                            confidence=None,
                            status="UNAVAILABLE",
                            evidence_summary=(
                                "Vocabulary evaluation unavailable due to an evaluator error."
                            ),
                            strengths=[],
                            areas_to_improve=[],
                            evaluator_version=self._vocabulary_evaluator_version,
                        )
                    )
                    candidate_vocab_version = self._vocabulary_evaluator_version

                if (
                    candidate_vocab["status"] == "UNAVAILABLE"
                    and existing_valid_vocabulary is not None
                ):
                    vocab_dict = existing_valid_vocabulary
                    vocab_version = existing_valid_vocabulary["evaluatorVersion"]
                else:
                    vocab_dict = candidate_vocab
                    vocab_version = candidate_vocab_version

            merged_dimensions[DIMENSION_VOCABULARY] = vocab_dict
            if vocab_version:
                merged_model_versions[DIMENSION_VOCABULARY] = vocab_version

        # 7. Dimension 5: Coherence (if configured in runner)
        if self._coherence_evaluator is not None:
            partial_dims_coh: dict[str, Any] = {DIMENSION_FLUENCY: fluency_dict}
            partial_vers_coh: dict[str, str] = {}
            if fluency_version:
                partial_vers_coh[DIMENSION_FLUENCY] = fluency_version
            for dim_key in (
                DIMENSION_GRAMMAR,
                DIMENSION_PRONUNCIATION,
                DIMENSION_VOCABULARY,
            ):
                if dim_key in merged_dimensions:
                    partial_dims_coh[dim_key] = merged_dimensions[dim_key]
                if dim_key in merged_model_versions:
                    partial_vers_coh[dim_key] = merged_model_versions[dim_key]

            _renew_with_optional_checkpoint(
                renew_lease,
                "EVALUATING",
                partial_dimension_results=partial_dims_coh,
                partial_model_versions=partial_vers_coh or None,
            )

            if reuse_coherence:
                assert existing_valid_coherence is not None
                coh_dict = existing_valid_coherence
                coh_version = existing_valid_coherence["evaluatorVersion"]
            else:
                try:
                    if shared_evidence is not None:
                        coh_result = self._coherence_evaluator.evaluate_committed_evidence(
                            shared_evidence
                        )
                    else:
                        coh_result = self._coherence_evaluator.evaluate_session(
                            verified_uid=clean_uid,
                            session_id=clean_session_id,
                        )
                    candidate_coh = _dimension_result_to_firestore_dict(
                        coh_result.to_dimension_result()
                    )
                    candidate_coh_version = coh_result.evaluator_version
                except (
                    SessionNotFoundError,
                    SessionOwnershipError,
                    AssessmentLeaseConflictError,
                ):
                    raise
                except Exception as exc:
                    logger.warning(
                        "Coherence evaluator error isolated in runner for session=%s error=%s",
                        clean_session_id,
                        type(exc).__name__,
                    )
                    candidate_coh = _dimension_result_to_firestore_dict(
                        DimensionResultSchema(
                            score=None,
                            confidence=None,
                            status="UNAVAILABLE",
                            evidence_summary=(
                                "Coherence evaluation unavailable due to an evaluator error."
                            ),
                            strengths=[],
                            areas_to_improve=[],
                            evaluator_version=self._coherence_evaluator_version,
                        )
                    )
                    candidate_coh_version = self._coherence_evaluator_version

                if (
                    candidate_coh["status"] == "UNAVAILABLE"
                    and existing_valid_coherence is not None
                ):
                    coh_dict = existing_valid_coherence
                    coh_version = existing_valid_coherence["evaluatorVersion"]
                else:
                    coh_dict = candidate_coh
                    coh_version = candidate_coh_version

            merged_dimensions[DIMENSION_COHERENCE] = coh_dict
            if coh_version:
                merged_model_versions[DIMENSION_COHERENCE] = coh_version

        # 8. Advance lease to AGGREGATING before returning whitelisted report payload.
        renew_lease("AGGREGATING")

        expected_dimensions: list[str] = [DIMENSION_FLUENCY]
        if self._grammar_evaluator is not None:
            expected_dimensions.append(DIMENSION_GRAMMAR)
        if self._pronunciation_evaluator is not None:
            expected_dimensions.append(DIMENSION_PRONUNCIATION)
        if self._vocabulary_evaluator is not None:
            expected_dimensions.append(DIMENSION_VOCABULARY)
        if self._coherence_evaluator is not None:
            expected_dimensions.append(DIMENSION_COHERENCE)

        scorecard = compute_overall_scorecard(
            merged_dimensions,
            expected_dimensions=expected_dimensions,
        )
        report_payload: dict[str, Any] = {
            "dimensionResults": merged_dimensions,
            "modelVersions": merged_model_versions,
            "overallScore": scorecard.overall_score,
            "overallConfidence": scorecard.overall_confidence,
            "learningTierRecommendation": scorecard.learning_tier_recommendation,
            "strengths": scorecard.strengths,
            "areasToImprove": scorecard.areas_to_improve,
        }
        return AssessmentExecutionResult(report_payload=report_payload)
