import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

SAFE_DOC_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{4,128}$")


def validate_safe_doc_id(value: str, field_label: str) -> str:
    cleaned = value.strip()
    if not SAFE_DOC_ID_PATTERN.match(cleaned):
        raise ValueError(
            f"{field_label} must be 4-128 characters using letters, digits, '_' or '-'."
        )
    return cleaned


class HealthResponse(BaseModel):
    """Minimal non-sensitive health payload."""

    status: Literal["ok"] = "ok"
    service: str
    version: str


class TopicItem(BaseModel):
    topic_id: str
    title: str
    category: str
    description: str
    recommended_tiers: list[str]


class TopicsResponse(BaseModel):
    topics: list[TopicItem]
    supports_surprise_topic: bool = True


class StartSessionRequest(BaseModel):
    topic_id: str = Field(..., min_length=2, max_length=64)
    custom_topic: Optional[str] = Field(default=None, max_length=120)

    @field_validator("topic_id")
    @classmethod
    def clean_topic_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or "/" in cleaned:
            raise ValueError("Invalid topic_id.")
        return cleaned

    @field_validator("custom_topic")
    @classmethod
    def clean_custom_topic(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None


class ConversationMessageSchema(BaseModel):
    message_id: str
    turn_number: int = Field(..., ge=0)
    sequence_index: int = Field(..., ge=0)
    role: Literal["assistant", "user"]
    text: str
    audio_duration_sec: float = Field(default=0.0, ge=0.0)
    created_at: int = Field(..., ge=0)


class SessionSummarySchema(BaseModel):
    session_id: str
    topic_id: str
    topic_title: str
    topic_category: str
    learning_tier: str
    status: Literal["ACTIVE", "COMPLETED"]
    turn_count: int = Field(..., ge=0)
    last_message_preview: str = ""
    started_at: int = Field(..., ge=0)
    updated_at: int = Field(..., ge=0)
    ended_at: int = Field(default=0, ge=0)


class StartSessionResponse(BaseModel):
    session: SessionSummarySchema
    opening_message: ConversationMessageSchema


class WordTimestampSchema(BaseModel):
    word: str
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)


class TranscribeResponse(BaseModel):
    session_id: str
    transcript: str
    duration_sec: float = Field(default=0.0, ge=0.0)
    words: list[WordTimestampSchema] = Field(default_factory=list)


class ConversationTurnRequest(BaseModel):
    session_id: str
    client_turn_id: str
    user_transcript: str = Field(..., min_length=1, max_length=4000)
    duration_sec: float = Field(default=0.0, ge=0.0, le=300.0)

    @field_validator("session_id")
    @classmethod
    def check_session_id(cls, value: str) -> str:
        return validate_safe_doc_id(value, "session_id")

    @field_validator("client_turn_id")
    @classmethod
    def check_client_turn_id(cls, value: str) -> str:
        return validate_safe_doc_id(value, "client_turn_id")

    @field_validator("user_transcript")
    @classmethod
    def check_non_blank_transcript(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("user_transcript must not be empty or whitespace.")
        return cleaned


class ConversationTurnResponse(BaseModel):
    session_id: str
    turn_id: str
    turn_number: int = Field(..., ge=1)
    turn_count: int = Field(..., ge=1)
    idempotent_replay: bool = False
    user_message: ConversationMessageSchema
    ai_message: ConversationMessageSchema


class EndSessionResponse(BaseModel):
    session: SessionSummarySchema
