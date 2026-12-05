import logging
from dataclasses import dataclass
from typing import Any, Optional

import groq
from fastapi import HTTPException, status
from groq import Groq

from app.core.config import Settings
from app.schemas.conversation import WordTimestampSchema

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SttTranscriptionResult:
    transcript: str
    duration_sec: float
    words: list[WordTimestampSchema]


class GroqSpeechToTextService:
    """Speech-to-Text service backed by Groq Whisper (`whisper-large-v3-turbo`)."""

    def __init__(self, settings: Settings, client: Optional[Any] = None) -> None:
        self._settings = settings
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._settings.groq_api_key or not self._settings.groq_api_key.strip():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Speech recognition service is not configured on the server.",
            )
        self._client = Groq(
            api_key=self._settings.groq_api_key.strip(),
            timeout=float(self._settings.groq_timeout_seconds),
            max_retries=1,
        )
        return self._client

    def transcribe_wav_bytes(
        self,
        wav_bytes: bytes,
        fallback_duration_sec: float,
    ) -> SttTranscriptionResult:
        """
        Sends bounded WAV bytes in memory to Groq Whisper without leaving temp files on disk.
        """
        client = self._get_client()
        try:
            response = client.audio.transcriptions.create(
                model=self._settings.groq_stt_model,
                file=("utterance.wav", wav_bytes),
                language="en",
                response_format="verbose_json",
                timestamp_granularities=["word"],
            )
        except groq.RateLimitError:
            logger.warning("Groq STT rate limit reached.")
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Speech recognition rate limit reached. Please wait a moment and retry.",
            )
        except groq.AuthenticationError:
            logger.error("Groq STT authentication failed due to invalid server API key.")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Speech recognition service configuration error.",
            )
        except (groq.APITimeoutError, groq.APIConnectionError, groq.APIStatusError) as exc:
            logger.error("Groq STT upstream failure: %s", type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Speech recognition service is temporarily unavailable.",
            )
        except Exception as exc:
            logger.error("Unexpected Groq STT error: %s", type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to transcribe audio recording.",
            )

        raw_text = (
            response.get("text")
            if isinstance(response, dict)
            else getattr(response, "text", "")
        )
        cleaned_text = (raw_text or "").strip()
        if not cleaned_text:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="No clear speech was detected. Please speak clearly and try again.",
            )

        raw_duration = (
            response.get("duration")
            if isinstance(response, dict)
            else getattr(response, "duration", None)
        )
        duration_sec = (
            round(float(raw_duration), 2)
            if isinstance(raw_duration, (int, float)) and raw_duration > 0
            else fallback_duration_sec
        )

        raw_words = (
            response.get("words")
            if isinstance(response, dict)
            else getattr(response, "words", None)
        ) or []

        parsed_words: list[WordTimestampSchema] = []
        for item in raw_words:
            word_str = (
                item.get("word") if isinstance(item, dict) else getattr(item, "word", None)
            )
            start_val = (
                item.get("start") if isinstance(item, dict) else getattr(item, "start", None)
            )
            end_val = (
                item.get("end") if isinstance(item, dict) else getattr(item, "end", None)
            )
            if (
                isinstance(word_str, str)
                and word_str.strip()
                and isinstance(start_val, (int, float))
                and isinstance(end_val, (int, float))
            ):
                parsed_words.append(
                    WordTimestampSchema(
                        word=word_str.strip(),
                        start_sec=max(0.0, round(float(start_val), 3)),
                        end_sec=max(0.0, round(float(end_val), 3)),
                    )
                )

        return SttTranscriptionResult(
            transcript=cleaned_text,
            duration_sec=duration_sec,
            words=parsed_words,
        )
