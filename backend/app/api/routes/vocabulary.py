from typing import Annotated, Optional

from fastapi import APIRouter, Body, Depends

from app.core.security import VerifiedUser, get_firestore_client, verify_firebase_token
from app.schemas.word_of_five_hours import (
    AcknowledgeWordRequestSchema,
    WordOfFiveHoursResponseSchema,
)
from app.services.word_of_five_hours_service import WordOfFiveHoursService

router = APIRouter(tags=["vocabulary"])


def get_word_of_five_hours_service(
    db: Annotated[object, Depends(get_firestore_client)],
) -> WordOfFiveHoursService:
    return WordOfFiveHoursService(db=db)


@router.get(
    "/vocabulary/word-of-five-hours",
    response_model=WordOfFiveHoursResponseSchema,
)
def get_word_of_five_hours(
    current_user: Annotated[VerifiedUser, Depends(verify_firebase_token)],
    service: Annotated[
        WordOfFiveHoursService, Depends(get_word_of_five_hours_service)
    ],
) -> WordOfFiveHoursResponseSchema:
    return service.get_current_word(uid=current_user.uid)


@router.post(
    "/vocabulary/word-of-five-hours/acknowledge",
    response_model=WordOfFiveHoursResponseSchema,
)
def acknowledge_word_of_five_hours(
    current_user: Annotated[VerifiedUser, Depends(verify_firebase_token)],
    service: Annotated[
        WordOfFiveHoursService, Depends(get_word_of_five_hours_service)
    ],
    payload: Annotated[Optional[AcknowledgeWordRequestSchema], Body()] = None,
) -> WordOfFiveHoursResponseSchema:
    return service.acknowledge_current_word(
        uid=current_user.uid,
        slot_id=payload.slot_id if payload is not None else None,
        word=payload.word if payload is not None else None,
    )
