from functools import lru_cache
import json
import logging
import os
import tempfile
from pathlib import Path as FilePath
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Path, Request, Response, UploadFile, status

from app.core.config import Settings, get_settings
from app.core.security import VerifiedUser, get_firestore_client, verify_firebase_token
from app.schemas.assessment import (
    AssessmentReportResponse,
    AssessmentStatusResponse,
    AssessmentTriggerResponse,
)
from app.schemas.exercises import (
    PersonalizedExercisePlanResponseSchema,
    SpeakingDrillEvaluationResponseSchema,
)
from app.schemas.conversation import validate_safe_doc_id
from app.services.assessment_dispatcher import SingleWorkerAssessmentDispatcher
from app.services.assessment_job_manager import (
    AssessmentJobManager,
    AssessmentRunner,
    JobDispatcher,
)
from app.services.assessment_pipeline_runner import AssessmentPipelineRunner
from app.services.firestore_assessment_service import (
    AssessmentLeaseConflictError,
    AssessmentMaxAttemptsExceededError,
    AssessmentNotFoundError,
    AssessmentNotReadyError,
    FirestoreAssessmentService,
    SessionHasNoSpokenTurnsError,
    SessionNotCompletedError,
    report_dict_to_report_schema,
    report_dict_to_status_schema,
)
from app.services.firestore_evidence_service import FirestoreEvidenceService
from app.services.firestore_session_service import (
    SessionNotFoundError,
    SessionOwnershipError,
)
from app.services.fluency_evaluator import FluencyEvaluator
from app.services.gector_grammar_backend import GectorGrammarBackend
from app.services.grammar_evaluator import GrammarCorrectionProvider, GrammarEvaluator
from app.services.grammar_provider_adapter import (
    GrammarProviderAdapter,
    UnconfiguredGrammarProvider,
)
from app.services.coherence_evaluator import CoherenceEvaluator
from app.services.exercise_generator import PersonalizedExerciseGenerator
from app.services.pronunciation_evaluator import PronunciationEvaluator
from app.services.speaking_drill_evaluator import evaluate_speaking_drill
from app.services.stt_service import GroqSpeechToTextService
from app.services.vocabulary_evaluator import VocabularyEvaluator

logger = logging.getLogger(__name__)
router = APIRouter(tags=["assessment"])


def get_assessment_service(
    db: Annotated[object, Depends(get_firestore_client)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> FirestoreAssessmentService:
    return FirestoreAssessmentService.from_settings(db=db, settings=settings)


def get_evidence_service(
    db: Annotated[object, Depends(get_firestore_client)],
) -> FirestoreEvidenceService:
    return FirestoreEvidenceService(db=db)


def get_fluency_evaluator(
    evidence_service: Annotated[
        FirestoreEvidenceService, Depends(get_evidence_service)
    ],
) -> FluencyEvaluator:
    return FluencyEvaluator(evidence_service=evidence_service)


@lru_cache(maxsize=4)
def _get_cached_gector_provider(
    *,
    model_id: str,
    model_path: str,
    vocab_path: str,
    local_files_only: bool,
    max_iterations: int,
    timeout_seconds: float,
    provider_version: str = "",
) -> GrammarProviderAdapter:
    """
    Returns a process-shared lazy GECToR provider instance so model weights are
    loaded at most once across turns and never duplicated per request.
    """
    resolved_version = (
        provider_version.strip()[:64]
        if (provider_version.strip() and provider_version.strip().lower() != "none")
        else model_id.split("/")[-1][:64]
    )
    backend = GectorGrammarBackend(
        model_id=resolved_version if model_path else model_id,
        model_path=model_path or None,
        vocab_path=vocab_path or None,
        local_files_only=local_files_only,
        max_iterations=max_iterations,
    )
    return GrammarProviderAdapter(
        backend=backend,
        provider_name="gector",
        provider_version=resolved_version,
        timeout_seconds=timeout_seconds,
    )


def get_grammar_provider(
    settings: Annotated[Settings, Depends(get_settings)],
) -> GrammarCorrectionProvider:
    if not settings.grammar_provider_enabled:
        return UnconfiguredGrammarProvider()

    if settings.grammar_provider_name.strip().lower() == "gector":
        return _get_cached_gector_provider(
            model_id=settings.gector_model_id,
            model_path=settings.gector_model_path,
            vocab_path=settings.gector_vocab_path,
            local_files_only=settings.gector_local_files_only,
            max_iterations=settings.gector_max_iterations,
            timeout_seconds=settings.grammar_provider_timeout_seconds,
            provider_version=settings.grammar_provider_version,
        )

    return UnconfiguredGrammarProvider()


def get_grammar_evaluator(
    settings: Annotated[Settings, Depends(get_settings)],
    evidence_service: Annotated[
        FirestoreEvidenceService, Depends(get_evidence_service)
    ],
    grammar_provider: Annotated[
        GrammarCorrectionProvider, Depends(get_grammar_provider)
    ],
) -> GrammarEvaluator:
    return GrammarEvaluator.from_settings(
        settings=settings,
        provider=grammar_provider,
        evidence_service=evidence_service,
        isolate_provider_errors=True,
    )


def get_pronunciation_evaluator(
    settings: Annotated[Settings, Depends(get_settings)],
    evidence_service: Annotated[
        FirestoreEvidenceService, Depends(get_evidence_service)
    ],
) -> Optional[PronunciationEvaluator]:
    if not settings.pronunciation_provider_enabled:
        return None
    return PronunciationEvaluator(evidence_service=evidence_service)


def get_vocabulary_evaluator(
    evidence_service: Annotated[
        FirestoreEvidenceService, Depends(get_evidence_service)
    ],
) -> VocabularyEvaluator:
    return VocabularyEvaluator(evidence_service=evidence_service)


def get_coherence_evaluator(
    evidence_service: Annotated[
        FirestoreEvidenceService, Depends(get_evidence_service)
    ],
) -> CoherenceEvaluator:
    return CoherenceEvaluator(evidence_service=evidence_service)


def get_assessment_runner(
    fluency_evaluator: Annotated[
        FluencyEvaluator, Depends(get_fluency_evaluator)
    ],
    grammar_evaluator: Annotated[
        Optional[GrammarEvaluator], Depends(get_grammar_evaluator)
    ] = None,
    evidence_service: Annotated[
        Optional[FirestoreEvidenceService], Depends(get_evidence_service)
    ] = None,
    pronunciation_evaluator: Annotated[
        Optional[PronunciationEvaluator], Depends(get_pronunciation_evaluator)
    ] = None,
    vocabulary_evaluator: Annotated[
        Optional[VocabularyEvaluator], Depends(get_vocabulary_evaluator)
    ] = None,
    coherence_evaluator: Annotated[
        Optional[CoherenceEvaluator], Depends(get_coherence_evaluator)
    ] = None,
) -> AssessmentRunner:
    return AssessmentPipelineRunner(
        fluency_evaluator=fluency_evaluator,
        grammar_evaluator=grammar_evaluator,
        evidence_service=evidence_service,
        pronunciation_evaluator=pronunciation_evaluator,
        vocabulary_evaluator=vocabulary_evaluator,
        coherence_evaluator=coherence_evaluator,
    )


def get_assessment_dispatcher(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> SingleWorkerAssessmentDispatcher:
    app_dispatcher = getattr(request.app.state, "assessment_dispatcher", None)
    if isinstance(app_dispatcher, SingleWorkerAssessmentDispatcher):
        return app_dispatcher
    return SingleWorkerAssessmentDispatcher(
        max_queue_size=settings.assessment_queue_capacity
    )


def get_assessment_job_manager(
    assessment_service: Annotated[
        FirestoreAssessmentService, Depends(get_assessment_service)
    ],
    runner: Annotated[AssessmentRunner, Depends(get_assessment_runner)],
    dispatcher: Annotated[
        Optional[JobDispatcher], Depends(get_assessment_dispatcher)
    ] = None,
) -> AssessmentJobManager:
    resolved_dispatcher: JobDispatcher = (
        dispatcher if dispatcher is not None else SingleWorkerAssessmentDispatcher()
    )
    return AssessmentJobManager(
        assessment_service=assessment_service,
        runner=runner,
        dispatcher=resolved_dispatcher,
    )


def run_startup_assessment_recovery(
    job_manager: AssessmentJobManager,
    *,
    batch_size: int = 25,
    max_pages: int = 20,
) -> dict[str, int]:
    """
    Bounded startup recovery sweeping durable PENDING and expired PROCESSING
    assessment jobs without stealing actively leased jobs.
    """
    totals = {
        "pages": 0,
        "scanned": 0,
        "discovered": 0,
        "eligible_pending": 0,
        "eligible_expired_processing": 0,
        "failed_max_attempts": 0,
        "cleaned_terminal": 0,
        "dispatched": 0,
        "skipped_invalid": 0,
    }
    cursor: Optional[str] = None
    for _ in range(max_pages):
        batch = job_manager.recover_stale_jobs(
            batch_size=batch_size,
            cursor=cursor,
            include_fresh_pending=True,
        )
        totals["pages"] += 1
        totals["scanned"] += batch.scanned_count
        totals["discovered"] += batch.discovered_count
        totals["eligible_pending"] += batch.eligible_pending_count
        totals["eligible_expired_processing"] += batch.eligible_expired_processing_count
        totals["failed_max_attempts"] += batch.failed_max_attempts_count
        totals["cleaned_terminal"] += batch.cleaned_terminal_count
        totals["dispatched"] += batch.dispatched_count
        totals["skipped_invalid"] += batch.skipped_invalid_count
        if not batch.has_more or not batch.next_cursor:
            break
        cursor = batch.next_cursor

    logger.info(
        "Assessment startup recovery completed: scanned=%d discovered=%d pending=%d "
        "expired_processing=%d dispatched=%d failed_max_attempts=%d",
        totals["scanned"],
        totals["discovered"],
        totals["eligible_pending"],
        totals["eligible_expired_processing"],
        totals["dispatched"],
        totals["failed_max_attempts"],
    )
    return totals


def _validate_session_id_or_422(session_id: str) -> str:
    try:
        return validate_safe_doc_id(session_id, "session_id")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        )


def _raise_for_assessment_error(exc: Exception) -> None:
    if isinstance(exc, SessionOwnershipError):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        )
    if isinstance(exc, (SessionNotFoundError, AssessmentNotFoundError)):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    if isinstance(
        exc,
        (
            SessionNotCompletedError,
            AssessmentNotReadyError,
            AssessmentMaxAttemptsExceededError,
            AssessmentLeaseConflictError,
        ),
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        )
    if isinstance(exc, SessionHasNoSpokenTurnsError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        )
    raise exc


@router.post(
    "/assessment/session/{session_id}",
    response_model=AssessmentTriggerResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def request_session_assessment(
    session_id: Annotated[str, Path(...)],
    response: Response,
    current_user: Annotated[VerifiedUser, Depends(verify_firebase_token)],
    assessment_service: Annotated[
        FirestoreAssessmentService, Depends(get_assessment_service)
    ],
    job_manager: Annotated[AssessmentJobManager, Depends(get_assessment_job_manager)],
) -> AssessmentTriggerResponse:
    clean_session_id = _validate_session_id_or_422(session_id)

    try:
        outcome = assessment_service.request_or_reuse_assessment(
            verified_uid=current_user.uid,
            session_id=clean_session_id,
        )
    except (
        SessionOwnershipError,
        SessionNotFoundError,
        SessionNotCompletedError,
        SessionHasNoSpokenTurnsError,
        AssessmentMaxAttemptsExceededError,
    ) as exc:
        _raise_for_assessment_error(exc)

    if outcome.should_dispatch:
        job_manager.submit_job(
            verified_uid=current_user.uid,
            session_id=clean_session_id,
            outcome=outcome,
        )

    response.status_code = (
        status.HTTP_200_OK if outcome.is_completed else status.HTTP_202_ACCEPTED
    )
    job = outcome.job_data
    return AssessmentTriggerResponse(
        assessment_id=str(job["assessmentId"]),
        session_id=str(job["sessionId"]),
        status=job["status"],
        progress_stage=job["progressStage"],
        attempt_count=int(job.get("attemptCount", 0)),
        idempotent_replay=outcome.idempotent_replay,
        requested_at=int(job.get("requestedAt", 0)),
        updated_at=int(job.get("updatedAt", 0)),
    )


@router.get(
    "/assessment/session/{session_id}/status",
    response_model=AssessmentStatusResponse,
)
def get_assessment_status(
    session_id: Annotated[str, Path(...)],
    current_user: Annotated[VerifiedUser, Depends(verify_firebase_token)],
    assessment_service: Annotated[
        FirestoreAssessmentService, Depends(get_assessment_service)
    ],
) -> AssessmentStatusResponse:
    clean_session_id = _validate_session_id_or_422(session_id)

    try:
        job_data = assessment_service.get_assessment_job(
            verified_uid=current_user.uid,
            session_id=clean_session_id,
        )
    except (
        SessionOwnershipError,
        SessionNotFoundError,
        AssessmentNotFoundError,
    ) as exc:
        _raise_for_assessment_error(exc)

    return report_dict_to_status_schema(job_data)


@router.get(
    "/assessment/session/{session_id}",
    response_model=AssessmentReportResponse,
)
def get_assessment_report(
    session_id: Annotated[str, Path(...)],
    current_user: Annotated[VerifiedUser, Depends(verify_firebase_token)],
    assessment_service: Annotated[
        FirestoreAssessmentService, Depends(get_assessment_service)
    ],
) -> AssessmentReportResponse:
    clean_session_id = _validate_session_id_or_422(session_id)

    try:
        job_data = assessment_service.get_assessment_job(
            verified_uid=current_user.uid,
            session_id=clean_session_id,
        )
    except (
        SessionOwnershipError,
        SessionNotFoundError,
        AssessmentNotFoundError,
    ) as exc:
        _raise_for_assessment_error(exc)

    job_status = job_data.get("status")
    if job_status in ("PENDING", "PROCESSING"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Assessment is still in progress.",
        )
    if job_status == "FAILED":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Assessment failed. Request a new assessment to retry.",
        )
    if job_status != "COMPLETED":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Assessment report is not ready.",
        )

    return report_dict_to_report_schema(job_data)


def get_exercise_generator() -> PersonalizedExerciseGenerator:
    return PersonalizedExerciseGenerator()


def get_exercise_stt_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> GroqSpeechToTextService:
    return GroqSpeechToTextService(settings)


_ALLOWED_EXERCISE_AUDIO_SUFFIXES = frozenset({".wav", ".m4a", ".mp3", ".webm"})


@router.get(
    "/assessment/session/{session_id}/exercises",
    response_model=PersonalizedExercisePlanResponseSchema,
)
def get_session_personalized_exercises(
    session_id: Annotated[str, Path(...)],
    current_user: Annotated[VerifiedUser, Depends(verify_firebase_token)],
    assessment_service: Annotated[
        FirestoreAssessmentService, Depends(get_assessment_service)
    ],
    generator: Annotated[
        PersonalizedExerciseGenerator, Depends(get_exercise_generator)
    ],
) -> PersonalizedExercisePlanResponseSchema:
    clean_session_id = _validate_session_id_or_422(session_id)

    try:
        job_data = assessment_service.get_assessment_job(
            verified_uid=current_user.uid,
            session_id=clean_session_id,
        )
    except (
        SessionOwnershipError,
        SessionNotFoundError,
        AssessmentNotFoundError,
    ) as exc:
        _raise_for_assessment_error(exc)

    job_status = job_data.get("status")
    if job_status != "COMPLETED":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Assessment report is not completed yet.",
        )

    report = report_dict_to_report_schema(job_data)
    try:
        return generator.generate(report)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        )


@router.post(
    "/assessment/exercises/evaluate-speaking",
    response_model=SpeakingDrillEvaluationResponseSchema,
)
async def evaluate_speaking_exercise(
    current_user: Annotated[VerifiedUser, Depends(verify_firebase_token)],
    settings: Annotated[Settings, Depends(get_settings)],
    stt_service: Annotated[
        GroqSpeechToTextService, Depends(get_exercise_stt_service)
    ],
    audio: Annotated[UploadFile, File(...)],
    exercise_id: Annotated[str, Form(...)],
    target_dimension: Annotated[str, Form(...)],
    practice_targets_json: Annotated[str, Form()] = "[]",
    min_words: Annotated[int, Form()] = 8,
) -> SpeakingDrillEvaluationResponseSchema:
    _ = current_user
    clean_exercise_id = exercise_id.strip()
    clean_dimension = target_dimension.strip()
    if not clean_exercise_id or not clean_dimension:
        await audio.close()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="exercise_id and target_dimension are required.",
        )

    try:
        parsed_targets = json.loads(practice_targets_json)
    except (json.JSONDecodeError, TypeError, ValueError):
        await audio.close()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="practice_targets_json must be a valid JSON array of strings.",
        )
    if not isinstance(parsed_targets, list) or not all(
        isinstance(item, str) for item in parsed_targets
    ):
        await audio.close()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="practice_targets_json must be a JSON array of strings.",
        )

    try:
        audio_bytes = await audio.read()
    finally:
        await audio.close()

    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Uploaded audio file is empty.",
        )
    if len(audio_bytes) > settings.max_audio_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Uploaded audio file exceeds maximum allowed size.",
        )

    raw_suffix = FilePath(audio.filename or "drill.wav").suffix.lower()
    suffix = raw_suffix if raw_suffix in _ALLOWED_EXERCISE_AUDIO_SUFFIXES else ".wav"

    temp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            temp_path = tmp.name

        stt_result = stt_service.transcribe_wav_bytes(
            wav_bytes=audio_bytes,
            fallback_duration_sec=0.0,
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                logger.warning("Failed to delete temporary drill audio file: %s", temp_path)

    return evaluate_speaking_drill(
        exercise_id=clean_exercise_id,
        target_dimension=clean_dimension,
        transcript=stt_result.transcript,
        practice_targets=parsed_targets,
        min_words=min_words,
    )
