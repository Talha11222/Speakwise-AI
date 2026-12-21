import asyncio
import logging
from pathlib import Path
import threading
from typing import Annotated, Any, Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Path,
    UploadFile,
    status,
)
from fastapi.responses import JSONResponse

from app.core.config import Settings, get_settings
from app.core.security import VerifiedUser, get_firestore_client, verify_firebase_token
from app.schemas.conversation import (
    ConversationTurnRequest,
    ConversationTurnResponse,
    EndSessionResponse,
    StartSessionRequest,
    StartSessionResponse,
    TopicsResponse,
    TranscribeResponse,
    validate_safe_doc_id,
)
from app.schemas.turn_evidence import (
    PronunciationBoundaryIssueSchema,
    PronunciationPhoneIssueSchema,
    TurnPronunciationMetricsSchema,
)
from app.services.audio_evidence_extractor import extract_turn_evidence
from app.services.audio_validator import read_and_validate_wav_upload
from app.services.firestore_evidence_service import FirestoreEvidenceService
from app.services.firestore_session_service import (
    FirestoreSessionService,
    SessionClosedError,
    SessionNotFoundError,
    SessionOwnershipError,
    TurnInFlightError,
    build_turn_messages,
)
from app.services.gemini_conversation_service import (
    GeminiConversationService,
    GeminiServiceError,
)
from app.services.stt_service import GroqSpeechToTextService
from app.services.topic_catalog import list_curated_topics, resolve_topic

router = APIRouter(tags=["conversation"])
logger = logging.getLogger(__name__)

_PRONUNCIATION_SERVICE_LOCK = threading.Lock()
_PRONUNCIATION_SERVICE_CACHE: dict[tuple[str, str, str, float], Any] = {}


def _get_pronunciation_service(settings: Settings) -> Any:
    key = (
        settings.pronunciation_ctc_model_dir.strip(),
        settings.pronunciation_bilstm_dir.strip(),
        settings.pronunciation_task_a_dir.strip(),
        float(settings.pronunciation_min_error_prob),
    )
    with _PRONUNCIATION_SERVICE_LOCK:
        cached = _PRONUNCIATION_SERVICE_CACHE.get(key)
        if cached is not None:
            return cached
        from app.services.pronunciation_inference import TaskBPronunciationService

        service = TaskBPronunciationService(
            ctc_model_dir=Path(key[0]) if key[0] else None,
            bilstm_dir=Path(key[1]) if key[1] else None,
            task_a_dir=Path(key[2]) if key[2] else None,
            min_error_prob=key[3],
        )
        _PRONUNCIATION_SERVICE_CACHE[key] = service
        return service


def _boundary_time_sec(phones: list[Any], boundary_idx: int) -> float:
    if not phones:
        return 0.0
    if boundary_idx <= 0:
        return max(0.0, float(phones[0].start_sec))
    if boundary_idx >= len(phones):
        return max(0.0, float(phones[-1].end_sec))
    return max(0.0, round(0.5 * (float(phones[boundary_idx - 1].end_sec) + float(phones[boundary_idx].start_sec)), 3))


def _map_pronunciation_result_to_schema(
    result: Any, min_error_prob: float
) -> TurnPronunciationMetricsSchema:
    latency_ms = None
    if isinstance(getattr(result, "timings_ms", None), dict):
        raw_lat = result.timings_ms.get("total_ms")
        if raw_lat is not None:
            latency_ms = max(0.0, float(raw_lat))

    if getattr(result, "status", None) != "SCORED":
        reason = getattr(result, "reason", None) or "Pronunciation inference unavailable"
        return TurnPronunciationMetricsSchema(
            status="UNAVAILABLE",
            unavailable_reason=str(reason)[:256],
            min_error_prob=min_error_prob,
            inference_latency_ms=latency_ms,
        )

    phones = list(getattr(result, "phones", []) or [])
    boundaries = list(getattr(result, "boundaries", []) or [])
    phone_count = len(phones)

    gated_phone_issues: list[PronunciationPhoneIssueSchema] = []
    flagged_words_ordered: list[str] = []
    seen_words: set[str] = set()
    sub_count = 0
    del_count = 0

    for p in phones:
        if p.gated_label in ("substitution", "deletion"):
            if p.gated_label == "substitution":
                sub_count += 1
            else:
                del_count += 1
            if p.word and p.word not in seen_words:
                seen_words.add(p.word)
                flagged_words_ordered.append(p.word[:128])
            gated_phone_issues.append(
                PronunciationPhoneIssueSchema(
                    word_index=p.word_index,
                    word=p.word[:128] if p.word else None,
                    phone=p.canonical_phone[:16],
                    start_sec=max(0.0, float(p.start_sec)),
                    end_sec=max(0.0, float(p.end_sec)),
                    error_type=p.gated_label,
                    error_prob=min(1.0, max(0.0, float(p.error_prob))),
                    alt_phone=p.top_alternative_phone[:16] if p.top_alternative_phone else None,
                )
            )

    gated_phone_issues.sort(key=lambda item: item.error_prob, reverse=True)
    capped_phone_issues = gated_phone_issues[:64]

    gated_boundary_issues = [
        PronunciationBoundaryIssueSchema(
            boundary_index=b.boundary_index,
            time_sec=_boundary_time_sec(phones, b.boundary_index),
            addition_prob=min(1.0, max(0.0, float(b.addition_prob))),
        )
        for b in boundaries
        if b.is_addition
    ]
    add_count = len(gated_boundary_issues)
    gated_boundary_issues.sort(key=lambda item: item.addition_prob, reverse=True)
    capped_boundary_issues = gated_boundary_issues[:32]

    mean_err = (
        round(sum(float(p.error_prob) for p in phones) / phone_count, 4)
        if phone_count > 0
        else None
    )
    max_err = max((float(p.error_prob) for p in phones), default=None)
    max_add = max((float(b.addition_prob) for b in boundaries), default=None)
    provisional_acc = (
        round(
            max(0.0, min(100.0, 100.0 * (1.0 - (sub_count + del_count + 0.5 * add_count) / phone_count))),
            2,
        )
        if phone_count > 0
        else None
    )

    return TurnPronunciationMetricsSchema(
        status="SCORED",
        min_error_prob=min_error_prob,
        phone_count=phone_count,
        substitution_count=sub_count,
        deletion_count=del_count,
        addition_count=add_count,
        flagged_word_count=len(flagged_words_ordered),
        mean_phone_error_prob=mean_err,
        max_phone_error_prob=max_err,
        max_addition_prob=max_add,
        provisional_accuracy_score=provisional_acc,
        task_a_accuracy_score=getattr(result, "task_a_accuracy_score", None),
        task_a_prosodic_score=getattr(result, "task_a_prosodic_score", None),
        task_a_total_score=getattr(result, "task_a_total_score", None),
        task_a_model_version=getattr(result, "task_a_model_version", None),
        inference_latency_ms=latency_ms,
        phone_issues=capped_phone_issues,
        boundary_issues=capped_boundary_issues,
        flagged_words=flagged_words_ordered[:64],
    )


def get_session_service(
    db: Annotated[object, Depends(get_firestore_client)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> FirestoreSessionService:
    return FirestoreSessionService(
        db=db,
        pending_turn_stale_seconds=settings.pending_turn_stale_seconds,
    )


def get_evidence_service(
    db: Annotated[object, Depends(get_firestore_client)],
) -> FirestoreEvidenceService:
    return FirestoreEvidenceService(db=db)


def get_stt_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> GroqSpeechToTextService:
    return GroqSpeechToTextService(settings=settings)


def get_gemini_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> GeminiConversationService:
    return GeminiConversationService(settings=settings)


def _raise_for_session_error(exc: Exception) -> None:
    if isinstance(exc, SessionOwnershipError):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        )
    if isinstance(exc, SessionNotFoundError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    if isinstance(exc, SessionClosedError):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        )
    if isinstance(exc, TurnInFlightError):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        )
    raise exc


@router.get("/topics", response_model=TopicsResponse)
def get_conversation_topics(
    _current_user: Annotated[VerifiedUser, Depends(verify_firebase_token)],
) -> TopicsResponse:
    return TopicsResponse(
        topics=list_curated_topics(),
        supports_surprise_topic=True,
    )


@router.post(
    "/conversation/session/start",
    response_model=StartSessionResponse,
    status_code=status.HTTP_201_CREATED,
)
def start_conversation_session(
    payload: StartSessionRequest,
    current_user: Annotated[VerifiedUser, Depends(verify_firebase_token)],
    session_service: Annotated[FirestoreSessionService, Depends(get_session_service)],
    gemini_service: Annotated[GeminiConversationService, Depends(get_gemini_service)],
) -> StartSessionResponse:
    learner_ctx = session_service.get_user_learner_context(current_user.uid)

    try:
        topic = resolve_topic(
            topic_id=payload.topic_id,
            learning_tier=learner_ctx.learning_tier,
            seed_hint=f"{current_user.uid}:{payload.topic_id}",
            custom_topic=payload.custom_topic,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )

    try:
        opening_question = gemini_service.generate_opening_question(
            topic_title=topic.title,
            topic_description=topic.description,
            learning_tier=learner_ctx.learning_tier,
            speaking_goal=learner_ctx.speaking_goal,
        )
    except GeminiServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
        )

    session_summary, opening_msg = session_service.create_session_with_opening(
        verified_uid=current_user.uid,
        topic=topic,
        learning_tier=learner_ctx.learning_tier,
        opening_text=opening_question,
    )
    return StartSessionResponse(
        session=session_summary,
        opening_message=opening_msg,
    )


@router.post("/stt/transcribe", response_model=TranscribeResponse)
async def transcribe_spoken_turn(
    session_id: Annotated[str, Form(...)],
    audio_file: Annotated[UploadFile, File(...)],
    current_user: Annotated[VerifiedUser, Depends(verify_firebase_token)],
    settings: Annotated[Settings, Depends(get_settings)],
    session_service: Annotated[FirestoreSessionService, Depends(get_session_service)],
    evidence_service: Annotated[FirestoreEvidenceService, Depends(get_evidence_service)],
    stt_service: Annotated[GroqSpeechToTextService, Depends(get_stt_service)],
    client_turn_id: Annotated[Optional[str], Form()] = None,
) -> TranscribeResponse:
    try:
        clean_session_id = validate_safe_doc_id(session_id, "session_id")
        clean_turn_id = (
            validate_safe_doc_id(client_turn_id, "client_turn_id")
            if client_turn_id is not None and client_turn_id.strip()
            else None
        )
    except ValueError as exc:
        await audio_file.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )

    # Validate audio size and WAV headers (always closes upload_file in finally)
    validated_audio = await read_and_validate_wav_upload(
        upload_file=audio_file,
        min_bytes=settings.min_audio_upload_bytes,
        max_bytes=settings.max_audio_upload_bytes,
    )

    try:
        session_service.verify_active_session_ownership(
            verified_uid=current_user.uid,
            session_id=clean_session_id,
            require_active=True,
        )
    except (SessionOwnershipError, SessionNotFoundError, SessionClosedError) as exc:
        _raise_for_session_error(exc)

    stt_result = stt_service.transcribe_wav_bytes(
        wav_bytes=validated_audio.raw_bytes,
        fallback_duration_sec=validated_audio.duration_sec,
    )

    # Supplementary evidence extraction & persistence when client_turn_id is provided.
    # Never fails an otherwise successful transcription; logs safe metadata only.
    if clean_turn_id is not None:
        try:
            evidence_doc = extract_turn_evidence(
                session_id=clean_session_id,
                turn_id=clean_turn_id,
                uid=current_user.uid,
                wav_bytes=validated_audio.raw_bytes,
                transcript=stt_result.transcript,
                duration_sec=stt_result.duration_sec,
                words=stt_result.words,
            )
            if settings.pronunciation_provider_enabled:
                if not stt_result.transcript or not stt_result.transcript.strip():
                    evidence_doc.pronunciation_metrics = TurnPronunciationMetricsSchema(
                        status="UNAVAILABLE",
                        unavailable_reason="Empty transcript",
                        min_error_prob=settings.pronunciation_min_error_prob,
                    )
                else:
                    try:
                        pron_service = _get_pronunciation_service(settings)
                        pron_result = await asyncio.wait_for(
                            asyncio.to_thread(
                                pron_service.infer_wav_bytes,
                                wav_bytes=validated_audio.raw_bytes,
                                transcript=stt_result.transcript,
                                min_error_prob=settings.pronunciation_min_error_prob,
                            ),
                            timeout=settings.pronunciation_timeout_seconds,
                        )
                        evidence_doc.pronunciation_metrics = _map_pronunciation_result_to_schema(
                            pron_result,
                            min_error_prob=settings.pronunciation_min_error_prob,
                        )
                    except asyncio.TimeoutError:
                        logger.warning(
                            "Pronunciation inference timed out for session=%s turn=%s",
                            clean_session_id,
                            clean_turn_id,
                        )
                        evidence_doc.pronunciation_metrics = TurnPronunciationMetricsSchema(
                            status="FAILED",
                            unavailable_reason="Pronunciation inference timed out",
                            min_error_prob=settings.pronunciation_min_error_prob,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Pronunciation inference failed for session=%s turn=%s error=%s",
                            clean_session_id,
                            clean_turn_id,
                            type(exc).__name__,
                        )
                        evidence_doc.pronunciation_metrics = TurnPronunciationMetricsSchema(
                            status="FAILED",
                            unavailable_reason=f"Pronunciation error: {type(exc).__name__}"[:256],
                            min_error_prob=settings.pronunciation_min_error_prob,
                        )
            evidence_service.save_turn_evidence(
                verified_uid=current_user.uid,
                session_id=clean_session_id,
                client_turn_id=clean_turn_id,
                evidence=evidence_doc,
            )
        except Exception as exc:
            logger.warning(
                "Turn evidence extraction or persistence degraded for session=%s turn=%s error=%s",
                clean_session_id,
                clean_turn_id,
                type(exc).__name__,
            )

    return TranscribeResponse(
        session_id=clean_session_id,
        transcript=stt_result.transcript,
        duration_sec=stt_result.duration_sec,
        words=stt_result.words,
    )


@router.post("/conversation/turn", response_model=ConversationTurnResponse)
def process_conversation_turn(
    payload: ConversationTurnRequest,
    current_user: Annotated[VerifiedUser, Depends(verify_firebase_token)],
    session_service: Annotated[FirestoreSessionService, Depends(get_session_service)],
    gemini_service: Annotated[GeminiConversationService, Depends(get_gemini_service)],
):
    # Phase 1: Transactionally verify ownership, handle idempotency, and persist user transcript FIRST.
    try:
        reservation = session_service.reserve_or_replay_user_turn(
            verified_uid=current_user.uid,
            session_id=payload.session_id,
            client_turn_id=payload.client_turn_id,
            user_transcript=payload.user_transcript,
            duration_sec=payload.duration_sec,
        )
    except (
        SessionOwnershipError,
        SessionNotFoundError,
        SessionClosedError,
        TurnInFlightError,
    ) as exc:
        _raise_for_session_error(exc)

    if reservation.action == "REPLAY_COMPLETED":
        user_msg, ai_msg = build_turn_messages(
            payload.client_turn_id, reservation.turn_data
        )
        assert ai_msg is not None
        return ConversationTurnResponse(
            session_id=payload.session_id,
            turn_id=payload.client_turn_id,
            turn_number=int(reservation.turn_data["turnNumber"]),
            turn_count=int(reservation.session_data.get("turnCount", 1)),
            idempotent_replay=True,
            user_message=user_msg,
            ai_message=ai_msg,
        )

    # Phase 2: Request Gemini response using the persisted turn context.
    turn_number = int(reservation.turn_data["turnNumber"])
    persisted_transcript = str(reservation.turn_data["userTranscript"])
    session_data = reservation.session_data
    learner_ctx = session_service.get_user_learner_context(current_user.uid)

    prior_history = session_service.load_history_before_turn(
        verified_uid=current_user.uid,
        session_id=payload.session_id,
        before_turn_number=turn_number,
    )

    try:
        ai_reply = gemini_service.generate_turn_reply(
            topic_title=str(session_data.get("topicTitle", "General English")),
            topic_description=str(session_data.get("topicDescription", "")),
            learning_tier=str(
                session_data.get("learningTier", learner_ctx.learning_tier)
            ),
            speaking_goal=learner_ctx.speaking_goal,
            prior_messages=prior_history,
            current_user_transcript=persisted_transcript,
        )
    except GeminiServiceError as exc:
        session_service.mark_turn_failed(
            verified_uid=current_user.uid,
            session_id=payload.session_id,
            client_turn_id=payload.client_turn_id,
            error_code=exc.error_code,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.message,
                "turn_id": payload.client_turn_id,
                "turn_number": turn_number,
                "transcript_saved": True,
            },
        )

    completed_turn = session_service.mark_turn_completed(
        verified_uid=current_user.uid,
        session_id=payload.session_id,
        client_turn_id=payload.client_turn_id,
        ai_reply=ai_reply,
    )
    user_msg, ai_msg = build_turn_messages(payload.client_turn_id, completed_turn)
    assert ai_msg is not None

    return ConversationTurnResponse(
        session_id=payload.session_id,
        turn_id=payload.client_turn_id,
        turn_number=turn_number,
        turn_count=int(session_data.get("turnCount", turn_number)),
        idempotent_replay=False,
        user_message=user_msg,
        ai_message=ai_msg,
    )


@router.post(
    "/conversation/session/{session_id}/end",
    response_model=EndSessionResponse,
)
def end_conversation_session(
    session_id: Annotated[str, Path(...)],
    current_user: Annotated[VerifiedUser, Depends(verify_firebase_token)],
    session_service: Annotated[FirestoreSessionService, Depends(get_session_service)],
) -> EndSessionResponse:
    try:
        clean_session_id = validate_safe_doc_id(session_id, "session_id")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )

    try:
        ended_summary = session_service.end_session(
            verified_uid=current_user.uid,
            session_id=clean_session_id,
        )
    except (SessionOwnershipError, SessionNotFoundError) as exc:
        _raise_for_session_error(exc)

    return EndSessionResponse(session=ended_summary)
