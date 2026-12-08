from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Response, status

from app.core.config import Settings, get_settings
from app.core.security import VerifiedUser, get_firestore_client, verify_firebase_token
from app.schemas.assessment import (
    AssessmentReportResponse,
    AssessmentStatusResponse,
    AssessmentTriggerResponse,
)
from app.schemas.conversation import validate_safe_doc_id
from app.services.assessment_job_manager import (
    AssessmentJobManager,
    AssessmentRunner,
    DeferredJobDispatcher,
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


def get_assessment_runner(
    fluency_evaluator: Annotated[
        FluencyEvaluator, Depends(get_fluency_evaluator)
    ],
) -> AssessmentRunner:
    return AssessmentPipelineRunner(fluency_evaluator=fluency_evaluator)


def get_assessment_job_manager(
    assessment_service: Annotated[
        FirestoreAssessmentService, Depends(get_assessment_service)
    ],
    runner: Annotated[AssessmentRunner, Depends(get_assessment_runner)],
) -> AssessmentJobManager:
    # Keeps DeferredJobDispatcher intentionally: HTTP trigger durably queues PENDING
    # jobs until an explicit worker/scheduler invokes execute_job() or recover_stale_jobs().
    return AssessmentJobManager(
        assessment_service=assessment_service,
        runner=runner,
        dispatcher=DeferredJobDispatcher(),
    )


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
