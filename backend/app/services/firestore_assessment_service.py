import uuid
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional

from google.cloud import firestore

from app.core.config import Settings
from app.schemas.assessment import (
    AssessmentProgressStage,
    AssessmentReportResponse,
    AssessmentStatusResponse,
    DimensionResultSchema,
)
from app.services.firestore_session_service import (
    COLLECTION_ASSESSMENT_JOB_QUEUE,
    COLLECTION_REPORTS,
    COLLECTION_SESSION_OWNERS,
    COLLECTION_SESSIONS,
    COLLECTION_TURNS,
    COLLECTION_USERS,
    SessionNotFoundError,
    SessionOwnershipError,
    _now_ms,
)


class SessionNotCompletedError(Exception):
    pass


class SessionHasNoSpokenTurnsError(Exception):
    pass


class AssessmentNotFoundError(Exception):
    pass


class AssessmentNotReadyError(Exception):
    pass


class AssessmentLeaseConflictError(Exception):
    pass


class AssessmentMaxAttemptsExceededError(Exception):
    pass


@dataclass(frozen=True)
class AssessmentRequestOutcome:
    job_data: dict[str, Any]
    idempotent_replay: bool
    should_dispatch: bool
    is_completed: bool


@dataclass(frozen=True)
class ClaimedAssessmentJob:
    assessment_id: str
    session_id: str
    uid: str
    attempt_count: int
    lease_owner: str
    lease_expires_at: int
    job_data: dict[str, Any]


@dataclass(frozen=True)
class StaleJobCandidate:
    session_id: str
    uid: str
    status: Literal["PENDING", "PROCESSING"]
    reason: Literal["STALE_PENDING", "EXPIRED_PROCESSING"]
    attempt_count: int
    requested_at: int
    lease_expires_at: int


@dataclass(frozen=True)
class StaleJobDiscoveryPage:
    candidates: list[StaleJobCandidate]
    next_cursor: Optional[str]
    has_more: bool
    scanned_count: int
    skipped_invalid_count: int


@dataclass(frozen=True)
class JobRecoveryOutcome:
    session_id: str
    uid: str
    action: Literal[
        "ELIGIBLE_PENDING",
        "ELIGIBLE_EXPIRED_PROCESSING",
        "FAILED_MAX_ATTEMPTS",
        "CLEANED_TERMINAL_INDEX",
        "SKIPPED_INVALID",
        "NO_OP",
    ]
    should_dispatch: bool
    job_data: Optional[dict[str, Any]] = None


def _build_queue_entry(report_doc: dict[str, Any]) -> dict[str, Any]:
    """Builds lightweight backend-only discovery metadata for `assessment_job_queue/{sessionId}`."""
    return {
        "sessionId": str(report_doc["sessionId"]),
        "uid": str(report_doc["uid"]),
        "status": str(report_doc["status"]),
        "requestedAt": int(report_doc.get("requestedAt", 0)),
        "updatedAt": int(report_doc.get("updatedAt", 0)),
        "leaseExpiresAt": int(report_doc.get("leaseExpiresAt", 0)),
        "attemptCount": int(report_doc.get("attemptCount", 0)),
    }


@dataclass(frozen=True)
class _RequestTxResult:
    outcome: AssessmentRequestOutcome | None
    max_attempts_exhausted: bool = False


@dataclass(frozen=True)
class _ClaimTxResult:
    claimed: ClaimedAssessmentJob | None
    max_attempts_exhausted: bool = False


ALLOWED_REPORT_PAYLOAD_FIELDS: frozenset[str] = frozenset(
    {
        "overallScore",
        "overallConfidence",
        "learningTierRecommendation",
        "dimensionResults",
        "strengths",
        "areasToImprove",
        "modelVersions",
    }
)

ACTIVE_RENEWAL_PROGRESS_STAGES: frozenset[str] = frozenset(
    {
        "LOADING_SESSION",
        "EVALUATING",
        "AGGREGATING",
    }
)


def _validate_worker_id(worker_id: str) -> str:
    if not isinstance(worker_id, str) or not worker_id.strip():
        raise ValueError("worker_id must be a non-empty string.")
    cleaned = worker_id.strip()
    if len(cleaned) > 128:
        raise ValueError("worker_id must not exceed 128 characters.")
    return cleaned


def _validate_and_filter_report_payload(
    report_payload: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """
    Strictly whitelists permitted report-content fields so evaluator outputs can never
    overwrite protected job-control metadata (`uid`, `sessionId`, `assessmentId`, `status`,
    `attemptCount`, `leaseOwner`, `leaseExpiresAt`, timestamps, etc.).
    """
    if report_payload is None:
        return {}
    if not isinstance(report_payload, dict):
        raise ValueError("report_payload must be a dictionary.")

    disallowed = sorted(set(report_payload.keys()) - ALLOWED_REPORT_PAYLOAD_FIELDS)
    if disallowed:
        raise ValueError(
            f"Disallowed report payload field(s): {', '.join(disallowed)}."
        )
    return dict(report_payload)


def report_dict_to_status_schema(data: dict[str, Any]) -> AssessmentStatusResponse:
    """Maps a Firestore `users/{uid}/reports/{sessionId}` document to `AssessmentStatusResponse`."""
    raw_error = data.get("lastErrorCode")
    return AssessmentStatusResponse(
        assessment_id=str(data["assessmentId"]),
        session_id=str(data["sessionId"]),
        status=data["status"],
        progress_stage=data["progressStage"],
        attempt_count=int(data.get("attemptCount", 0)),
        requested_at=int(data.get("requestedAt", 0)),
        started_at=int(data.get("startedAt", 0)),
        completed_at=int(data.get("completedAt", 0)),
        updated_at=int(data.get("updatedAt", 0)),
        last_error_code=str(raw_error) if isinstance(raw_error, str) and raw_error else None,
        last_error_at=int(data.get("lastErrorAt", 0)),
    )


def report_dict_to_report_schema(data: dict[str, Any]) -> AssessmentReportResponse:
    """
    Maps a Firestore `users/{uid}/reports/{sessionId}` document to `AssessmentReportResponse`.
    Preserves `None`/empty containers so missing evaluator results are never fabricated.
    """
    raw_dimensions = data.get("dimensionResults") or {}
    parsed_dimensions: dict[str, DimensionResultSchema] = {}
    if isinstance(raw_dimensions, dict):
        for dim_name, dim_payload in raw_dimensions.items():
            if isinstance(dim_name, str) and isinstance(dim_payload, dict):
                parsed_dimensions[dim_name] = DimensionResultSchema(
                    score=dim_payload.get("score"),
                    confidence=dim_payload.get("confidence"),
                    status=dim_payload.get("status", "UNAVAILABLE"),
                    evidence_summary=str(dim_payload.get("evidenceSummary", "")),
                    strengths=list(dim_payload.get("strengths") or []),
                    areas_to_improve=list(dim_payload.get("areasToImprove") or []),
                    evaluator_version=str(dim_payload.get("evaluatorVersion", "")),
                )

    raw_models = data.get("modelVersions") or {}
    model_versions = (
        {str(k): str(v) for k, v in raw_models.items()}
        if isinstance(raw_models, dict)
        else {}
    )

    return AssessmentReportResponse(
        assessment_id=str(data["assessmentId"]),
        session_id=str(data["sessionId"]),
        status=data["status"],
        schema_version=str(data.get("schemaVersion", "1.0")),
        rubric_version=str(data.get("rubricVersion", "rubric-v1.0")),
        pipeline_version=str(data.get("pipelineVersion", "assessment-v0.1")),
        evaluated_turn_count=int(data.get("evaluatedTurnCount", 0)),
        overall_score=data.get("overallScore"),
        overall_confidence=data.get("overallConfidence"),
        learning_tier_recommendation=data.get("learningTierRecommendation"),
        dimension_results=parsed_dimensions,
        strengths=list(data.get("strengths") or []),
        areas_to_improve=list(data.get("areasToImprove") or []),
        model_versions=model_versions,
        requested_at=int(data.get("requestedAt", 0)),
        started_at=int(data.get("startedAt", 0)),
        completed_at=int(data.get("completedAt", 0)),
        updated_at=int(data.get("updatedAt", 0)),
    )


class FirestoreAssessmentService:
    """
    Authoritative Firestore persistence service for assessment jobs and reports under
    `users/{uid}/reports/{sessionId}`. Enforces dual ownership against `verified_uid`
    because Firebase Admin SDK bypasses client Firestore Security Rules.

    Clock & Fencing Assumptions:
    - All lease expiration checks rely on a consistent UTC epoch-millisecond clock
      across workers (`clock_ms_fn`, defaulting to `_now_ms()` / UTC wall clock).
    - Lease durations (`lease_seconds`) should comfortably exceed expected NTP clock
      skew between backend instances.
    - Even if clock skew triggers an early lease takeover, every lease-sensitive
      write (`renew_job_lease`, `mark_job_completed`, `mark_job_failed`) is fenced
      by BOTH `leaseOwner` and the monotonic `attemptCount` fencing token so a stale
      worker can never overwrite a newer attempt.
    """

    def __init__(
        self,
        db: Any,
        lease_seconds: int = 60,
        pending_stale_seconds: int = 30,
        max_attempts: int = 3,
        schema_version: str = "1.0",
        rubric_version: str = "rubric-v1.0",
        pipeline_version: str = "assessment-v0.1",
        clock_ms_fn: Callable[[], int] = _now_ms,
    ) -> None:
        self._db = db
        self._lease_ms = max(10, lease_seconds) * 1000
        self._pending_stale_ms = max(5, pending_stale_seconds) * 1000
        self._max_attempts = max(1, max_attempts)
        self._schema_version = schema_version
        self._rubric_version = rubric_version
        self._pipeline_version = pipeline_version
        self._clock_ms_fn = clock_ms_fn

    @classmethod
    def from_settings(
        cls,
        db: Any,
        settings: Settings,
        clock_ms_fn: Callable[[], int] = _now_ms,
    ) -> "FirestoreAssessmentService":
        return cls(
            db=db,
            lease_seconds=settings.assessment_lease_seconds,
            pending_stale_seconds=settings.assessment_pending_stale_seconds,
            max_attempts=settings.assessment_max_attempts,
            schema_version=settings.assessment_schema_version,
            rubric_version=settings.assessment_rubric_version,
            pipeline_version=settings.assessment_pipeline_version,
            clock_ms_fn=clock_ms_fn,
        )

    def _user_ref(self, uid: str):
        return self._db.collection(COLLECTION_USERS).document(uid)

    def _session_ref(self, uid: str, session_id: str):
        return (
            self._user_ref(uid)
            .collection(COLLECTION_SESSIONS)
            .document(session_id)
        )

    def _report_ref(self, uid: str, session_id: str):
        return (
            self._user_ref(uid)
            .collection(COLLECTION_REPORTS)
            .document(session_id)
        )

    def _owner_ref(self, session_id: str):
        return self._db.collection(COLLECTION_SESSION_OWNERS).document(session_id)

    def _queue_ref(self, session_id: str):
        return self._db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE).document(session_id)

    def count_committed_spoken_turns(self, verified_uid: str, session_id: str) -> int:
        """
        Counts committed spoken user turns (`turnNumber >= 1` with non-blank `userTranscript`).
        Excludes the opening AI turn (`turnNumber == 0`).
        """
        turns_col = self._session_ref(verified_uid, session_id).collection(COLLECTION_TURNS)
        count = 0
        for snap in turns_col.stream():
            doc = snap.to_dict() or {}
            turn_number = int(doc.get("turnNumber", 0))
            transcript = doc.get("userTranscript")
            if turn_number >= 1 and isinstance(transcript, str) and transcript.strip():
                count += 1
        return count

    def request_or_reuse_assessment(
        self,
        verified_uid: str,
        session_id: str,
    ) -> AssessmentRequestOutcome:
        """
        Transactionally creates one persistent `PENDING` assessment job per completed session,
        reuses an existing active or completed job, or retries an eligible `FAILED` job.
        All transaction reads strictly precede all transaction writes.
        """
        owner_ref = self._owner_ref(session_id)
        session_ref = self._session_ref(verified_uid, session_id)
        report_ref = self._report_ref(verified_uid, session_id)
        queue_ref = self._queue_ref(session_id)

        # Pre-transaction read of immutable turns (validated against COMPLETED session inside tx)
        committed_spoken_turns = self.count_committed_spoken_turns(verified_uid, session_id)

        pending_stale_ms = self._pending_stale_ms
        max_attempts = self._max_attempts
        schema_version = self._schema_version
        rubric_version = self._rubric_version
        pipeline_version = self._pipeline_version
        clock_ms_fn = self._clock_ms_fn

        @firestore.transactional
        def _tx_request(transaction) -> _RequestTxResult:
            # --- READ PHASE (strictly before any writes) ---
            owner_snap = owner_ref.get(transaction=transaction)
            session_snap = session_ref.get(transaction=transaction)
            report_snap = report_ref.get(transaction=transaction)

            # --- OWNERSHIP & ELIGIBILITY CHECKS ---
            if owner_snap.exists:
                owner_uid = (owner_snap.to_dict() or {}).get("uid")
                if owner_uid != verified_uid:
                    raise SessionOwnershipError(
                        "You do not have permission to access this conversation session."
                    )

            if not session_snap.exists:
                raise SessionNotFoundError("Conversation session not found.")

            session_data = dict(session_snap.to_dict() or {})
            if session_data.get("uid") != verified_uid:
                raise SessionOwnershipError(
                    "You do not have permission to access this conversation session."
                )

            if session_data.get("status") != "COMPLETED":
                raise SessionNotCompletedError(
                    "Conversation session must be completed before requesting assessment."
                )

            turn_count = int(session_data.get("turnCount", 0))
            if turn_count < 1 or committed_spoken_turns < 1:
                raise SessionHasNoSpokenTurnsError(
                    "At least one committed spoken turn is required to assess a session."
                )

            now_ms = int(clock_ms_fn())

            # --- STATE MACHINE / WRITE PHASE ---
            if report_snap.exists:
                report_data = dict(report_snap.to_dict() or {})
                if report_data.get("uid") != verified_uid:
                    raise SessionOwnershipError(
                        "You do not have permission to access this assessment report."
                    )

                status = report_data.get("status")
                attempt_count = int(report_data.get("attemptCount", 0))

                if status == "COMPLETED":
                    return _RequestTxResult(
                        outcome=AssessmentRequestOutcome(
                            job_data=report_data,
                            idempotent_replay=True,
                            should_dispatch=False,
                            is_completed=True,
                        )
                    )

                if status == "PENDING":
                    requested_at = int(report_data.get("requestedAt", 0))
                    is_stale = (now_ms - requested_at) >= pending_stale_ms
                    return _RequestTxResult(
                        outcome=AssessmentRequestOutcome(
                            job_data=report_data,
                            idempotent_replay=True,
                            should_dispatch=is_stale,
                            is_completed=False,
                        )
                    )

                if status == "PROCESSING":
                    lease_expires_at = int(report_data.get("leaseExpiresAt", 0))
                    if lease_expires_at > now_ms:
                        return _RequestTxResult(
                            outcome=AssessmentRequestOutcome(
                                job_data=report_data,
                                idempotent_replay=True,
                                should_dispatch=False,
                                is_completed=False,
                            )
                        )

                    # Expired PROCESSING lease
                    if attempt_count >= max_attempts:
                        # Persist FAILED state and allow transaction to commit before raising
                        failed_updates = {
                            "status": "FAILED",
                            "progressStage": "FAILED",
                            "leaseOwner": None,
                            "leaseExpiresAt": 0,
                            "lastErrorCode": "LEASE_EXPIRED_MAX_ATTEMPTS",
                            "lastErrorAt": now_ms,
                            "updatedAt": now_ms,
                        }
                        transaction.update(report_ref, failed_updates)
                        transaction.delete(queue_ref)
                        return _RequestTxResult(
                            outcome=None,
                            max_attempts_exhausted=True,
                        )

                    return _RequestTxResult(
                        outcome=AssessmentRequestOutcome(
                            job_data=report_data,
                            idempotent_replay=True,
                            should_dispatch=True,
                            is_completed=False,
                        )
                    )

                if status == "FAILED":
                    if attempt_count >= max_attempts:
                        return _RequestTxResult(
                            outcome=None,
                            max_attempts_exhausted=True,
                        )

                    retry_updates = {
                        "status": "PENDING",
                        "progressStage": "QUEUED",
                        "leaseOwner": None,
                        "leaseExpiresAt": 0,
                        "lastErrorCode": None,
                        "requestedAt": now_ms,
                        "updatedAt": now_ms,
                    }
                    transaction.update(report_ref, retry_updates)
                    updated_retry_doc = {**report_data, **retry_updates}
                    transaction.set(queue_ref, _build_queue_entry(updated_retry_doc))
                    return _RequestTxResult(
                        outcome=AssessmentRequestOutcome(
                            job_data=updated_retry_doc,
                            idempotent_replay=False,
                            should_dispatch=True,
                            is_completed=False,
                        )
                    )

                raise AssessmentLeaseConflictError(
                    f"Assessment job is in an unexpected state '{status}'."
                )

            # Create new PENDING assessment job (zero fabricated scores)
            assessment_id = f"asmt_{uuid.uuid4().hex}"
            new_job = {
                "assessmentId": assessment_id,
                "sessionId": session_id,
                "uid": verified_uid,
                "status": "PENDING",
                "progressStage": "QUEUED",
                "attemptCount": 0,
                "leaseOwner": None,
                "leaseExpiresAt": 0,
                "requestedAt": now_ms,
                "startedAt": 0,
                "completedAt": 0,
                "updatedAt": now_ms,
                "lastErrorCode": None,
                "lastErrorAt": 0,
                "schemaVersion": schema_version,
                "rubricVersion": rubric_version,
                "pipelineVersion": pipeline_version,
                "evaluatedTurnCount": committed_spoken_turns,
                "overallScore": None,
                "overallConfidence": None,
                "learningTierRecommendation": None,
                "dimensionResults": {},
                "strengths": [],
                "areasToImprove": [],
                "modelVersions": {},
            }
            transaction.set(report_ref, new_job)
            transaction.set(queue_ref, _build_queue_entry(new_job))
            return _RequestTxResult(
                outcome=AssessmentRequestOutcome(
                    job_data=new_job,
                    idempotent_replay=False,
                    should_dispatch=True,
                    is_completed=False,
                )
            )

        transaction = self._db.transaction()
        tx_result = _tx_request(transaction)
        if tx_result.max_attempts_exhausted:
            raise AssessmentMaxAttemptsExceededError(
                "Maximum assessment retry attempts have been exhausted for this session."
            )
        assert tx_result.outcome is not None
        return tx_result.outcome

    def claim_job_lease(
        self,
        verified_uid: str,
        session_id: str,
        worker_id: str,
    ) -> ClaimedAssessmentJob:
        """
        Transactionally claims an eligible `PENDING` job or takes over a `PROCESSING`
        job whose lease has expired (`leaseExpiresAt <= now_ms`).
        Increments `attemptCount` as a monotonic fencing token on every successful claim.
        """
        clean_worker_id = _validate_worker_id(worker_id)
        report_ref = self._report_ref(verified_uid, session_id)
        queue_ref = self._queue_ref(session_id)
        lease_ms = self._lease_ms
        max_attempts = self._max_attempts
        clock_ms_fn = self._clock_ms_fn

        @firestore.transactional
        def _tx_claim(transaction) -> _ClaimTxResult:
            # --- READ PHASE (strictly before any writes) ---
            report_snap = report_ref.get(transaction=transaction)

            if not report_snap.exists:
                raise AssessmentNotFoundError(
                    "No assessment has been requested for this conversation session."
                )

            report_data = dict(report_snap.to_dict() or {})
            if report_data.get("uid") != verified_uid:
                raise SessionOwnershipError(
                    "You do not have permission to access this assessment report."
                )

            status = report_data.get("status")
            attempt_count = int(report_data.get("attemptCount", 0))
            now_ms = int(clock_ms_fn())

            if status in ("COMPLETED", "FAILED"):
                raise AssessmentLeaseConflictError(
                    f"Assessment job cannot be claimed in status '{status}'."
                )

            if status == "PROCESSING":
                lease_expires_at = int(report_data.get("leaseExpiresAt", 0))
                if lease_expires_at > now_ms:
                    raise AssessmentLeaseConflictError(
                        "Assessment job is currently leased by another active worker."
                    )
                if attempt_count >= max_attempts:
                    # Persist FAILED state and allow transaction to commit before raising
                    failed_updates = {
                        "status": "FAILED",
                        "progressStage": "FAILED",
                        "leaseOwner": None,
                        "leaseExpiresAt": 0,
                        "lastErrorCode": "LEASE_EXPIRED_MAX_ATTEMPTS",
                        "lastErrorAt": now_ms,
                        "updatedAt": now_ms,
                    }
                    transaction.update(report_ref, failed_updates)
                    transaction.delete(queue_ref)
                    return _ClaimTxResult(claimed=None, max_attempts_exhausted=True)
            elif status == "PENDING":
                if attempt_count >= max_attempts:
                    failed_updates = {
                        "status": "FAILED",
                        "progressStage": "FAILED",
                        "leaseOwner": None,
                        "leaseExpiresAt": 0,
                        "lastErrorCode": "MAX_ATTEMPTS_EXCEEDED",
                        "lastErrorAt": now_ms,
                        "updatedAt": now_ms,
                    }
                    transaction.update(report_ref, failed_updates)
                    transaction.delete(queue_ref)
                    return _ClaimTxResult(claimed=None, max_attempts_exhausted=True)
            else:
                raise AssessmentLeaseConflictError(
                    f"Assessment job is in an unexpected state '{status}'."
                )

            # --- WRITE PHASE ---
            next_attempt = attempt_count + 1
            new_lease_expires_at = now_ms + lease_ms
            claim_updates = {
                "status": "PROCESSING",
                "progressStage": "LOADING_SESSION",
                "attemptCount": next_attempt,
                "leaseOwner": clean_worker_id,
                "leaseExpiresAt": new_lease_expires_at,
                "startedAt": now_ms,
                "updatedAt": now_ms,
            }
            transaction.update(report_ref, claim_updates)
            updated_doc = {**report_data, **claim_updates}
            transaction.set(queue_ref, _build_queue_entry(updated_doc))
            return _ClaimTxResult(
                claimed=ClaimedAssessmentJob(
                    assessment_id=str(updated_doc["assessmentId"]),
                    session_id=session_id,
                    uid=verified_uid,
                    attempt_count=next_attempt,
                    lease_owner=clean_worker_id,
                    lease_expires_at=new_lease_expires_at,
                    job_data=updated_doc,
                ),
                max_attempts_exhausted=False,
            )

        transaction = self._db.transaction()
        tx_result = _tx_claim(transaction)
        if tx_result.max_attempts_exhausted:
            raise AssessmentMaxAttemptsExceededError(
                "Maximum assessment retry attempts have been exhausted for this session."
            )
        assert tx_result.claimed is not None
        return tx_result.claimed

    def renew_job_lease(
        self,
        verified_uid: str,
        session_id: str,
        worker_id: str,
        expected_attempt: int,
        progress_stage: Optional[AssessmentProgressStage] = None,
        partial_dimension_results: Optional[dict[str, Any]] = None,
        partial_model_versions: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        """
        Transactionally extends `leaseExpiresAt` for the current active lease owner,
        optionally checkpointing independently completed dimension results and model
        versions under the same lease/attempt fencing token.
        Fenced by `status == "PROCESSING"`, `leaseOwner == worker_id`,
        `attemptCount == expected_attempt`, and `leaseExpiresAt > now_ms`.
        """
        clean_worker_id = _validate_worker_id(worker_id)
        if expected_attempt < 1:
            raise ValueError("expected_attempt must be >= 1.")
        if progress_stage is not None and progress_stage not in ACTIVE_RENEWAL_PROGRESS_STAGES:
            raise ValueError(
                f"Invalid progress_stage '{progress_stage}' for active lease renewal."
            )
        if partial_dimension_results is not None and not isinstance(
            partial_dimension_results, dict
        ):
            raise ValueError("partial_dimension_results must be a dictionary.")
        if partial_model_versions is not None and not isinstance(
            partial_model_versions, dict
        ):
            raise ValueError("partial_model_versions must be a dictionary.")

        report_ref = self._report_ref(verified_uid, session_id)
        queue_ref = self._queue_ref(session_id)
        lease_ms = self._lease_ms
        clock_ms_fn = self._clock_ms_fn

        @firestore.transactional
        def _tx_renew(transaction) -> dict[str, Any]:
            # --- READ PHASE ---
            report_snap = report_ref.get(transaction=transaction)
            if not report_snap.exists:
                raise AssessmentNotFoundError(
                    "No assessment has been requested for this conversation session."
                )

            report_data = dict(report_snap.to_dict() or {})
            if report_data.get("uid") != verified_uid:
                raise SessionOwnershipError(
                    "You do not have permission to access this assessment report."
                )

            now_ms = int(clock_ms_fn())
            if (
                report_data.get("status") != "PROCESSING"
                or report_data.get("leaseOwner") != clean_worker_id
                or int(report_data.get("attemptCount", 0)) != expected_attempt
                or int(report_data.get("leaseExpiresAt", 0)) <= now_ms
            ):
                raise AssessmentLeaseConflictError(
                    "Lease renewal rejected: caller does not hold a valid active lease."
                )

            # --- WRITE PHASE ---
            updates: dict[str, Any] = {
                "leaseExpiresAt": now_ms + lease_ms,
                "updatedAt": now_ms,
            }
            if progress_stage is not None:
                updates["progressStage"] = progress_stage

            if partial_dimension_results:
                existing_dims = report_data.get("dimensionResults")
                merged_dims = dict(existing_dims) if isinstance(existing_dims, dict) else {}
                merged_dims.update(partial_dimension_results)
                updates["dimensionResults"] = merged_dims

            if partial_model_versions:
                existing_models = report_data.get("modelVersions")
                merged_models = (
                    {str(k): str(v) for k, v in existing_models.items()}
                    if isinstance(existing_models, dict)
                    else {}
                )
                for k, v in partial_model_versions.items():
                    merged_models[str(k)] = str(v)
                updates["modelVersions"] = merged_models

            updated_doc = {**report_data, **updates}
            transaction.update(report_ref, updates)
            transaction.set(queue_ref, _build_queue_entry(updated_doc))
            return updated_doc

        transaction = self._db.transaction()
        return _tx_renew(transaction)

    def mark_job_completed(
        self,
        verified_uid: str,
        session_id: str,
        worker_id: str,
        expected_attempt: int,
        report_payload: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """
        Transactionally transitions a `PROCESSING` job to `COMPLETED`.
        Fenced by `leaseOwner`, `attemptCount`, and active lease expiry.
        Whitelists report-content fields and validates the resulting report before commit.
        """
        clean_worker_id = _validate_worker_id(worker_id)
        if expected_attempt < 1:
            raise ValueError("expected_attempt must be >= 1.")
        filtered_payload = _validate_and_filter_report_payload(report_payload)

        report_ref = self._report_ref(verified_uid, session_id)
        queue_ref = self._queue_ref(session_id)
        clock_ms_fn = self._clock_ms_fn

        @firestore.transactional
        def _tx_complete(transaction) -> dict[str, Any]:
            # --- READ PHASE ---
            report_snap = report_ref.get(transaction=transaction)
            if not report_snap.exists:
                raise AssessmentNotFoundError(
                    "No assessment has been requested for this conversation session."
                )

            report_data = dict(report_snap.to_dict() or {})
            if report_data.get("uid") != verified_uid:
                raise SessionOwnershipError(
                    "You do not have permission to access this assessment report."
                )

            now_ms = int(clock_ms_fn())
            if (
                report_data.get("status") != "PROCESSING"
                or report_data.get("leaseOwner") != clean_worker_id
                or int(report_data.get("attemptCount", 0)) != expected_attempt
                or int(report_data.get("leaseExpiresAt", 0)) <= now_ms
            ):
                raise AssessmentLeaseConflictError(
                    "Job completion rejected: caller does not hold a valid active lease."
                )

            # Protected job-control metadata applied strictly separate from report fields
            job_control_updates: dict[str, Any] = {
                "status": "COMPLETED",
                "progressStage": "DONE",
                "leaseOwner": None,
                "leaseExpiresAt": 0,
                "completedAt": now_ms,
                "updatedAt": now_ms,
                "lastErrorCode": None,
            }
            merged_updates = {**filtered_payload, **job_control_updates}
            candidate_doc = {**report_data, **merged_updates}

            # Validate complete report structure before committing
            report_dict_to_report_schema(candidate_doc)

            # --- WRITE PHASE ---
            transaction.update(report_ref, merged_updates)
            transaction.delete(queue_ref)
            return candidate_doc

        transaction = self._db.transaction()
        return _tx_complete(transaction)

    def mark_job_failed(
        self,
        verified_uid: str,
        session_id: str,
        worker_id: str,
        expected_attempt: int,
        error_code: str,
    ) -> dict[str, Any]:
        """
        Transactionally transitions a `PROCESSING` job to `FAILED` with a sanitized error code.
        Fenced by `leaseOwner`, `attemptCount`, and active lease expiry.
        """
        clean_worker_id = _validate_worker_id(worker_id)
        if expected_attempt < 1:
            raise ValueError("expected_attempt must be >= 1.")
        clean_error_code = (
            error_code.strip()[:64]
            if isinstance(error_code, str) and error_code.strip()
            else "ASSESSMENT_ERROR"
        )

        report_ref = self._report_ref(verified_uid, session_id)
        queue_ref = self._queue_ref(session_id)
        clock_ms_fn = self._clock_ms_fn

        @firestore.transactional
        def _tx_fail(transaction) -> dict[str, Any]:
            # --- READ PHASE ---
            report_snap = report_ref.get(transaction=transaction)
            if not report_snap.exists:
                raise AssessmentNotFoundError(
                    "No assessment has been requested for this conversation session."
                )

            report_data = dict(report_snap.to_dict() or {})
            if report_data.get("uid") != verified_uid:
                raise SessionOwnershipError(
                    "You do not have permission to access this assessment report."
                )

            now_ms = int(clock_ms_fn())
            if (
                report_data.get("status") != "PROCESSING"
                or report_data.get("leaseOwner") != clean_worker_id
                or int(report_data.get("attemptCount", 0)) != expected_attempt
                or int(report_data.get("leaseExpiresAt", 0)) <= now_ms
            ):
                raise AssessmentLeaseConflictError(
                    "Job failure transition rejected: caller does not hold a valid active lease."
                )

            # --- WRITE PHASE ---
            fail_updates: dict[str, Any] = {
                "status": "FAILED",
                "progressStage": "FAILED",
                "leaseOwner": None,
                "leaseExpiresAt": 0,
                "lastErrorCode": clean_error_code,
                "lastErrorAt": now_ms,
                "updatedAt": now_ms,
            }
            transaction.update(report_ref, fail_updates)
            transaction.delete(queue_ref)
            return {**report_data, **fail_updates}

        transaction = self._db.transaction()
        return _tx_fail(transaction)

    def discover_stale_jobs(
        self,
        batch_size: int = 25,
        cursor: Optional[str] = None,
        *,
        include_fresh_pending: bool = False,
    ) -> StaleJobDiscoveryPage:
        """
        Bounded, cursor-paginated discovery over `assessment_job_queue` ordered by `sessionId`.
        Verifies each index entry against the canonical report (`users/{uid}/reports/{sessionId}`)
        and session ownership before classifying it as `STALE_PENDING` or `EXPIRED_PROCESSING`.
        Read-only: never grants a worker lease and never mutates state.
        """
        if batch_size < 1 or batch_size > 100:
            raise ValueError("batch_size must be between 1 and 100.")

        queue_col = self._db.collection(COLLECTION_ASSESSMENT_JOB_QUEUE)
        query = queue_col.order_by("sessionId")
        if cursor is not None and cursor.strip():
            query = query.start_after({"sessionId": cursor.strip()})
        raw_snaps = list(query.limit(batch_size + 1).stream())

        has_more = len(raw_snaps) > batch_size
        page_snaps = raw_snaps[:batch_size]
        next_cursor: Optional[str] = None
        if has_more and page_snaps:
            last_data = page_snaps[-1].to_dict() or {}
            raw_last_sid = last_data.get("sessionId")
            next_cursor = (
                raw_last_sid.strip()
                if isinstance(raw_last_sid, str) and raw_last_sid.strip()
                else page_snaps[-1].id
            )

        now_ms = int(self._clock_ms_fn())
        candidates: list[StaleJobCandidate] = []
        skipped_invalid = 0

        for snap in page_snaps:
            entry = snap.to_dict()
            if not isinstance(entry, dict):
                skipped_invalid += 1
                continue

            raw_sid = entry.get("sessionId")
            raw_uid = entry.get("uid")
            if (
                not isinstance(raw_sid, str)
                or not raw_sid.strip()
                or raw_sid.strip() != snap.id
                or not isinstance(raw_uid, str)
                or not raw_uid.strip()
            ):
                skipped_invalid += 1
                continue

            session_id = raw_sid.strip()
            uid = raw_uid.strip()

            # Verify canonical ownership and report consistency (queue index is not authoritative)
            owner_snap = self._owner_ref(session_id).get()
            if owner_snap.exists:
                owner_uid = (owner_snap.to_dict() or {}).get("uid")
                if owner_uid != uid:
                    skipped_invalid += 1
                    continue

            session_snap = self._session_ref(uid, session_id).get()
            if not session_snap.exists:
                skipped_invalid += 1
                continue
            session_data = session_snap.to_dict() or {}
            if session_data.get("uid") != uid:
                skipped_invalid += 1
                continue

            report_snap = self._report_ref(uid, session_id).get()
            if not report_snap.exists:
                skipped_invalid += 1
                continue
            report_data = report_snap.to_dict() or {}
            if report_data.get("uid") != uid or report_data.get("sessionId") != session_id:
                skipped_invalid += 1
                continue

            canonical_status = report_data.get("status")
            attempt_count = int(report_data.get("attemptCount", 0))
            requested_at = int(report_data.get("requestedAt", 0))
            lease_expires_at = int(report_data.get("leaseExpiresAt", 0))

            if canonical_status == "PENDING":
                if include_fresh_pending or (now_ms - requested_at) >= self._pending_stale_ms:
                    candidates.append(
                        StaleJobCandidate(
                            session_id=session_id,
                            uid=uid,
                            status="PENDING",
                            reason="STALE_PENDING",
                            attempt_count=attempt_count,
                            requested_at=requested_at,
                            lease_expires_at=0,
                        )
                    )
            elif canonical_status == "PROCESSING":
                if lease_expires_at <= now_ms:
                    candidates.append(
                        StaleJobCandidate(
                            session_id=session_id,
                            uid=uid,
                            status="PROCESSING",
                            reason="EXPIRED_PROCESSING",
                            attempt_count=attempt_count,
                            requested_at=requested_at,
                            lease_expires_at=lease_expires_at,
                        )
                    )
            else:
                # Terminal or unrecognized canonical status with lingering queue entry
                skipped_invalid += 1

        return StaleJobDiscoveryPage(
            candidates=candidates,
            next_cursor=next_cursor,
            has_more=has_more,
            scanned_count=len(page_snaps),
            skipped_invalid_count=skipped_invalid,
        )

    def recover_stale_job(
        self,
        verified_uid: str,
        session_id: str,
        *,
        include_fresh_pending: bool = False,
    ) -> JobRecoveryOutcome:
        """
        Idempotent transactional recovery for a discovered candidate.
        - Stale PENDING (< max_attempts): keeps PENDING, does NOT increment attemptCount.
        - Expired PROCESSING (< max_attempts): keeps expired lease claimable by `claim_job_lease()`.
        - Exhausted (>= max_attempts): atomically marks canonical report FAILED and removes queue index.
        - Active PROCESSING / fresh PENDING: NO_OP (never disturbs active worker leases).
        """
        owner_ref = self._owner_ref(session_id)
        session_ref = self._session_ref(verified_uid, session_id)
        report_ref = self._report_ref(verified_uid, session_id)
        queue_ref = self._queue_ref(session_id)
        pending_stale_ms = self._pending_stale_ms
        max_attempts = self._max_attempts
        clock_ms_fn = self._clock_ms_fn

        @firestore.transactional
        def _tx_recover(transaction) -> JobRecoveryOutcome:
            # --- READ PHASE (strictly before any writes) ---
            owner_snap = owner_ref.get(transaction=transaction)
            session_snap = session_ref.get(transaction=transaction)
            report_snap = report_ref.get(transaction=transaction)

            if owner_snap.exists:
                owner_uid = (owner_snap.to_dict() or {}).get("uid")
                if owner_uid != verified_uid:
                    return JobRecoveryOutcome(
                        session_id=session_id,
                        uid=verified_uid,
                        action="SKIPPED_INVALID",
                        should_dispatch=False,
                    )

            if not session_snap.exists or not report_snap.exists:
                return JobRecoveryOutcome(
                    session_id=session_id,
                    uid=verified_uid,
                    action="SKIPPED_INVALID",
                    should_dispatch=False,
                )

            session_data = session_snap.to_dict() or {}
            report_data = dict(report_snap.to_dict() or {})
            if (
                session_data.get("uid") != verified_uid
                or report_data.get("uid") != verified_uid
                or report_data.get("sessionId") != session_id
            ):
                return JobRecoveryOutcome(
                    session_id=session_id,
                    uid=verified_uid,
                    action="SKIPPED_INVALID",
                    should_dispatch=False,
                )

            now_ms = int(clock_ms_fn())
            status = report_data.get("status")
            attempt_count = int(report_data.get("attemptCount", 0))

            if status == "PENDING":
                requested_at = int(report_data.get("requestedAt", 0))
                if not include_fresh_pending and (now_ms - requested_at) < pending_stale_ms:
                    return JobRecoveryOutcome(
                        session_id=session_id,
                        uid=verified_uid,
                        action="NO_OP",
                        should_dispatch=False,
                        job_data=report_data,
                    )
                if attempt_count >= max_attempts:
                    failed_updates = {
                        "status": "FAILED",
                        "progressStage": "FAILED",
                        "leaseOwner": None,
                        "leaseExpiresAt": 0,
                        "lastErrorCode": "MAX_ATTEMPTS_EXCEEDED",
                        "lastErrorAt": now_ms,
                        "updatedAt": now_ms,
                    }
                    transaction.update(report_ref, failed_updates)
                    transaction.delete(queue_ref)
                    return JobRecoveryOutcome(
                        session_id=session_id,
                        uid=verified_uid,
                        action="FAILED_MAX_ATTEMPTS",
                        should_dispatch=False,
                        job_data={**report_data, **failed_updates},
                    )
                # Keep PENDING and do NOT increment attemptCount merely for recovery
                transaction.set(queue_ref, _build_queue_entry(report_data))
                return JobRecoveryOutcome(
                    session_id=session_id,
                    uid=verified_uid,
                    action="ELIGIBLE_PENDING",
                    should_dispatch=True,
                    job_data=report_data,
                )

            if status == "PROCESSING":
                lease_expires_at = int(report_data.get("leaseExpiresAt", 0))
                if lease_expires_at > now_ms:
                    return JobRecoveryOutcome(
                        session_id=session_id,
                        uid=verified_uid,
                        action="NO_OP",
                        should_dispatch=False,
                        job_data=report_data,
                    )
                if attempt_count >= max_attempts:
                    failed_updates = {
                        "status": "FAILED",
                        "progressStage": "FAILED",
                        "leaseOwner": None,
                        "leaseExpiresAt": 0,
                        "lastErrorCode": "LEASE_EXPIRED_MAX_ATTEMPTS",
                        "lastErrorAt": now_ms,
                        "updatedAt": now_ms,
                    }
                    transaction.update(report_ref, failed_updates)
                    transaction.delete(queue_ref)
                    return JobRecoveryOutcome(
                        session_id=session_id,
                        uid=verified_uid,
                        action="FAILED_MAX_ATTEMPTS",
                        should_dispatch=False,
                        job_data={**report_data, **failed_updates},
                    )
                # Leave expired lease intact for `claim_job_lease()` atomic takeover
                transaction.set(queue_ref, _build_queue_entry(report_data))
                return JobRecoveryOutcome(
                    session_id=session_id,
                    uid=verified_uid,
                    action="ELIGIBLE_EXPIRED_PROCESSING",
                    should_dispatch=True,
                    job_data=report_data,
                )

            if status in ("COMPLETED", "FAILED"):
                transaction.delete(queue_ref)
                return JobRecoveryOutcome(
                    session_id=session_id,
                    uid=verified_uid,
                    action="CLEANED_TERMINAL_INDEX",
                    should_dispatch=False,
                    job_data=report_data,
                )

            return JobRecoveryOutcome(
                session_id=session_id,
                uid=verified_uid,
                action="SKIPPED_INVALID",
                should_dispatch=False,
            )

        transaction = self._db.transaction()
        return _tx_recover(transaction)

    def get_assessment_job(
        self,
        verified_uid: str,
        session_id: str,
    ) -> dict[str, Any]:
        """
        Verifies dual session ownership and retrieves `users/{uid}/reports/{sessionId}`.
        """
        owner_snap = self._owner_ref(session_id).get()
        if owner_snap.exists:
            owner_uid = (owner_snap.to_dict() or {}).get("uid")
            if owner_uid != verified_uid:
                raise SessionOwnershipError(
                    "You do not have permission to access this conversation session."
                )

        session_snap = self._session_ref(verified_uid, session_id).get()
        if not session_snap.exists:
            raise SessionNotFoundError("Conversation session not found.")

        session_data = session_snap.to_dict() or {}
        if session_data.get("uid") != verified_uid:
            raise SessionOwnershipError(
                "You do not have permission to access this conversation session."
            )

        report_snap = self._report_ref(verified_uid, session_id).get()
        if not report_snap.exists:
            raise AssessmentNotFoundError(
                "No assessment has been requested for this conversation session."
            )

        report_data = dict(report_snap.to_dict() or {})
        if report_data.get("uid") != verified_uid:
            raise SessionOwnershipError(
                "You do not have permission to access this assessment report."
            )
        return report_data

    @staticmethod
    def report_dict_to_status_schema(data: dict[str, Any]) -> AssessmentStatusResponse:
        return report_dict_to_status_schema(data)

    @staticmethod
    def report_dict_to_report_schema(data: dict[str, Any]) -> AssessmentReportResponse:
        return report_dict_to_report_schema(data)
