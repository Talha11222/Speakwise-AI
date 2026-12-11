"""
Replaceable assessment job orchestration, deferred dispatching, and proactive stale-job
recovery entry point.

Proactive Recovery Contract (for Future Scheduler / Dedicated Worker):
1. Firestore does NOT automatically schedule or run recovery. A future Cloud Scheduler
   trigger, cron endpoint, or dedicated worker loop must invoke
   `AssessmentJobManager.recover_stale_jobs(batch_size=..., cursor=...)` periodically
   and after backend restart.
2. Discovery queries `assessment_job_queue` ordered by `sessionId` in bounded pages
   (`batch_size` <= 100) using `next_cursor` until `has_more` is False.
3. Each candidate is verified against the canonical `users/{uid}/reports/{sessionId}`
   document before recovery:
   - Stale `PENDING` jobs remain `PENDING` without incrementing `attemptCount` and are
     passed to the configured `JobDispatcher`.
   - Expired `PROCESSING` jobs with remaining attempts are passed to the dispatcher so
     a worker claims them atomically via `claim_job_lease()`.
   - Expired `PROCESSING` (or stale `PENDING`) jobs that exhausted `max_attempts` are
     atomically transitioned to `FAILED` with queue-index cleanup.
"""

import logging
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol

from pydantic import ValidationError

from app.schemas.assessment import AssessmentProgressStage
from app.services.firestore_assessment_service import (
    AssessmentLeaseConflictError,
    AssessmentMaxAttemptsExceededError,
    AssessmentRequestOutcome,
    ClaimedAssessmentJob,
    FirestoreAssessmentService,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AssessmentExecutionResult:
    """Whitelisted report-content output returned by a pluggable `AssessmentRunner`."""

    report_payload: Optional[dict[str, Any]] = None


class AssessmentRunner(Protocol):
    """
    Replaceable execution protocol for assessment evaluators (Missions 3.3–3.6).
    Decoupled from Gemini, Groq, audio extraction, and specific scoring dimensions.
    """

    def run(
        self,
        job: ClaimedAssessmentJob,
        renew_lease: Callable[[Optional[AssessmentProgressStage]], dict[str, Any]],
    ) -> AssessmentExecutionResult: ...


class JobDispatcher(Protocol):
    """Replaceable dispatch interface (deferred no-op now; durable queue/worker later)."""

    def dispatch(self, verified_uid: str, session_id: str) -> bool: ...


class DeferredJobDispatcher:
    """
    No-op / deferred dispatcher used while no real assessment runner is configured.
    Never claims jobs, never fabricates scores or COMPLETED reports, and is safe to repeat.
    """

    def dispatch(self, verified_uid: str, session_id: str) -> bool:
        return False


@dataclass(frozen=True)
class RecoveryBatchSummary:
    scanned_count: int
    discovered_count: int
    eligible_pending_count: int
    eligible_expired_processing_count: int
    failed_max_attempts_count: int
    cleaned_terminal_count: int
    dispatched_count: int
    skipped_invalid_count: int
    next_cursor: Optional[str]
    has_more: bool


def _default_worker_id() -> str:
    return f"worker_{uuid.uuid4().hex}"


class AssessmentJobManager:
    """
    Coordinates transactional lease claiming, pluggable runner execution, lease renewal,
    fenced completion/failure transitions, and bounded stale-job recovery.
    """

    def __init__(
        self,
        assessment_service: FirestoreAssessmentService,
        runner: Optional[AssessmentRunner] = None,
        dispatcher: Optional[JobDispatcher] = None,
        worker_id_factory: Callable[[], str] = _default_worker_id,
    ) -> None:
        self._service = assessment_service
        self._runner = runner
        self._dispatcher: JobDispatcher = (
            dispatcher if dispatcher is not None else DeferredJobDispatcher()
        )
        self._worker_id_factory = worker_id_factory

    def submit_job(
        self,
        verified_uid: str,
        session_id: str,
        outcome: AssessmentRequestOutcome,
    ) -> bool:
        """
        Dispatches an eligible job if `outcome.should_dispatch` is True.
        With the default `DeferredJobDispatcher`, jobs remain durably `PENDING`
        without fabricating results.
        """
        if not outcome.should_dispatch:
            return False
        return self._dispatcher.dispatch(verified_uid, session_id)

    def execute_job(
        self,
        verified_uid: str,
        session_id: str,
        worker_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """
        Claims a lease, invokes the configured `AssessmentRunner` with a fenced lease-renewal
        callback, and commits completion or sanitized failure through fenced service methods.
        Returns `None` if no runner is configured or if another worker already holds the lease.
        """
        if self._runner is None:
            return None

        active_worker_id = worker_id if worker_id is not None else self._worker_id_factory()

        try:
            claimed = self._service.claim_job_lease(
                verified_uid=verified_uid,
                session_id=session_id,
                worker_id=active_worker_id,
            )
        except (AssessmentLeaseConflictError, AssessmentMaxAttemptsExceededError):
            return None

        def _renew_lease(
            progress_stage: Optional[AssessmentProgressStage] = None,
            *,
            partial_dimension_results: Optional[dict[str, Any]] = None,
            partial_model_versions: Optional[dict[str, str]] = None,
        ) -> dict[str, Any]:
            return self._service.renew_job_lease(
                verified_uid=verified_uid,
                session_id=session_id,
                worker_id=active_worker_id,
                expected_attempt=claimed.attempt_count,
                progress_stage=progress_stage,
                partial_dimension_results=partial_dimension_results,
                partial_model_versions=partial_model_versions,
            )

        try:
            exec_result = self._runner.run(claimed, _renew_lease)
        except AssessmentLeaseConflictError:
            # This worker lost its lease during execution; do NOT overwrite the newer worker.
            logger.warning(
                "Worker '%s' lost lease during execution for session '%s'.",
                active_worker_id,
                session_id,
            )
            return None
        except Exception as exc:
            logger.error(
                "Assessment runner failed for session '%s': %s",
                session_id,
                type(exc).__name__,
            )
            sanitized_code = f"RUNNER_{type(exc).__name__.upper()}"[:64]
            try:
                return self._service.mark_job_failed(
                    verified_uid=verified_uid,
                    session_id=session_id,
                    worker_id=active_worker_id,
                    expected_attempt=claimed.attempt_count,
                    error_code=sanitized_code,
                )
            except AssessmentLeaseConflictError:
                return None

        payload = exec_result.report_payload if exec_result is not None else None
        try:
            return self._service.mark_job_completed(
                verified_uid=verified_uid,
                session_id=session_id,
                worker_id=active_worker_id,
                expected_attempt=claimed.attempt_count,
                report_payload=payload,
            )
        except AssessmentLeaseConflictError:
            # Another worker took over after lease expiry; never clobber its state.
            logger.warning(
                "Worker '%s' fenced out on completion for session '%s'.",
                active_worker_id,
                session_id,
            )
            return None
        except (ValueError, ValidationError) as exc:
            logger.error(
                "Assessment runner produced invalid report payload for session '%s': %s",
                session_id,
                type(exc).__name__,
            )
            try:
                return self._service.mark_job_failed(
                    verified_uid=verified_uid,
                    session_id=session_id,
                    worker_id=active_worker_id,
                    expected_attempt=claimed.attempt_count,
                    error_code="RUNNER_INVALID_PAYLOAD",
                )
            except AssessmentLeaseConflictError:
                return None

    def recover_stale_jobs(
        self,
        batch_size: int = 25,
        cursor: Optional[str] = None,
        *,
        include_fresh_pending: bool = False,
    ) -> RecoveryBatchSummary:
        """
        Callable recovery entry point for startup recovery, a periodic scheduler, or a worker.
        Discovers one bounded page of stale jobs, runs idempotent transactional recovery on
        each candidate, and dispatches eligible jobs via the configured `JobDispatcher`.
        When `include_fresh_pending=True` (startup recovery after process restart), all durable
        PENDING jobs are recovered regardless of age while active PROCESSING leases are untouched.
        """
        page = self._service.discover_stale_jobs(
            batch_size=batch_size,
            cursor=cursor,
            include_fresh_pending=include_fresh_pending,
        )

        eligible_pending = 0
        eligible_expired_processing = 0
        failed_max_attempts = 0
        cleaned_terminal = 0
        dispatched = 0
        skipped_invalid = page.skipped_invalid_count

        for candidate in page.candidates:
            outcome = self._service.recover_stale_job(
                verified_uid=candidate.uid,
                session_id=candidate.session_id,
                include_fresh_pending=include_fresh_pending,
            )
            if outcome.action == "ELIGIBLE_PENDING":
                eligible_pending += 1
            elif outcome.action == "ELIGIBLE_EXPIRED_PROCESSING":
                eligible_expired_processing += 1
            elif outcome.action == "FAILED_MAX_ATTEMPTS":
                failed_max_attempts += 1
            elif outcome.action == "CLEANED_TERMINAL_INDEX":
                cleaned_terminal += 1
            elif outcome.action == "SKIPPED_INVALID":
                skipped_invalid += 1

            if outcome.should_dispatch:
                if self._dispatcher.dispatch(candidate.uid, candidate.session_id):
                    dispatched += 1

        return RecoveryBatchSummary(
            scanned_count=page.scanned_count,
            discovered_count=len(page.candidates),
            eligible_pending_count=eligible_pending,
            eligible_expired_processing_count=eligible_expired_processing,
            failed_max_attempts_count=failed_max_attempts,
            cleaned_terminal_count=cleaned_terminal,
            dispatched_count=dispatched,
            skipped_invalid_count=skipped_invalid,
            next_cursor=page.next_cursor,
            has_more=page.has_more,
        )
