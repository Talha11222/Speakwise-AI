from typing import Literal, Optional

from pydantic import BaseModel, Field


class LearntWordSchema(BaseModel):
    """A single vocabulary item acknowledged/learnt by the user."""

    word: str = Field(..., min_length=1, max_length=64)
    phonetic: Optional[str] = Field(default=None, max_length=64)
    part_of_speech: str = Field(..., min_length=1, max_length=32)
    definition: str = Field(..., min_length=1, max_length=500)
    example: str = Field(..., min_length=1, max_length=500)
    learned_at: int = Field(..., ge=0)


class WordOfFiveHoursResponseSchema(BaseModel):
    """Response payload for `GET` and `POST` `/api/v1/vocabulary/word-of-five-hours`."""

    slot_id: str = Field(..., min_length=1, max_length=64)
    word: str = Field(..., min_length=1, max_length=64)
    phonetic: Optional[str] = Field(default=None, max_length=64)
    part_of_speech: str = Field(..., min_length=1, max_length=32)
    definition: str = Field(..., min_length=1, max_length=500)
    example: str = Field(..., min_length=1, max_length=500)
    window_hours: int = Field(default=5, ge=1)
    next_word_at: int = Field(..., ge=0)
    seconds_until_next: int = Field(..., ge=0)
    acknowledged: bool
    source: Literal["dictionary_api", "curated_fallback"]
    learnt_words_count: int = Field(..., ge=0)
    learnt_words: list[LearntWordSchema] = Field(default_factory=list)


class AcknowledgeWordRequestSchema(BaseModel):
    """Optional validation payload when acknowledging the active 5-hour word."""

    slot_id: Optional[str] = Field(default=None, max_length=64)
    word: Optional[str] = Field(default=None, max_length=64)
