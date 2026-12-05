import logging
from typing import Any, Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.core.config import Settings

logger = logging.getLogger(__name__)


class GeminiServiceError(Exception):
    """Raised when Gemini fails to produce a valid conversational response."""

    def __init__(self, message: str, status_code: int = 502, error_code: str = "GEMINI_ERROR") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


TIER_GUIDANCE: dict[str, str] = {
    "FOUNDATION": (
        "Use clear, simple everyday vocabulary and short, friendly sentences. "
        "Ask concrete, easy-to-understand follow-up questions."
    ),
    "DEVELOPING": (
        "Use natural everyday English with moderate sentence variety. "
        "Encourage the learner to share reasons or short personal examples."
    ),
    "COMPETENT": (
        "Use natural, idiomatic conversational English. "
        "Ask thoughtful follow-up questions that invite comparisons, opinions, or explanations."
    ),
    "ADVANCED": (
        "Engage at a rich, nuanced conversational level with varied vocabulary. "
        "Challenge the learner gently with deeper perspective or trade-off questions."
    ),
}


def _build_system_instruction(
    topic_title: str,
    topic_description: str,
    learning_tier: str,
    speaking_goal: Optional[str],
) -> str:
    tier_key = (learning_tier or "FOUNDATION").upper()
    tier_hint = TIER_GUIDANCE.get(tier_key, TIER_GUIDANCE["FOUNDATION"])
    goal_clause = (
        f" Learner's personal speaking goal: {speaking_goal.strip()}."
        if speaking_goal and speaking_goal.strip()
        else ""
    )
    return (
        "You are SpeakWise AI, a warm, attentive human-like English speaking practice partner. "
        f"Current conversation topic: '{topic_title}' ({topic_description}). "
        f"Learner's internal SpeakWise Learning Tier: {tier_key}. {tier_hint}{goal_clause}\n"
        "Conversation rules:\n"
        "1. Keep every response concise and natural for spoken aloud audio (2 to 4 sentences, under 75 words).\n"
        "2. Output plain spoken English only—no markdown formatting, bullet points, asterisks, emojis, or stage directions.\n"
        "3. Acknowledge what the learner specifically said, add a brief natural thought, and end with ONE clear open-ended question to keep them speaking.\n"
        "4. Do NOT output numeric grades, rubric scores, or interrupt the flow with grammar lectures."
    )


class GeminiConversationService:
    """Turn-based conversational engine powered by `gemini-3.5-flash-lite`."""

    def __init__(self, settings: Settings, client: Optional[Any] = None) -> None:
        self._settings = settings
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._settings.gemini_api_key or not self._settings.gemini_api_key.strip():
            raise GeminiServiceError(
                message="Conversational AI service is not configured on the server.",
                status_code=503,
                error_code="GEMINI_NOT_CONFIGURED",
            )
        self._client = genai.Client(
            api_key=self._settings.gemini_api_key.strip(),
            http_options={"timeout": self._settings.gemini_timeout_seconds * 1000},
        )
        return self._client

    def generate_opening_question(
        self,
        topic_title: str,
        topic_description: str,
        learning_tier: str,
        speaking_goal: Optional[str] = None,
    ) -> str:
        system_instruction = _build_system_instruction(
            topic_title=topic_title,
            topic_description=topic_description,
            learning_tier=learning_tier,
            speaking_goal=speaking_goal,
        )
        prompt = (
            f"Start a new English speaking practice conversation on the topic '{topic_title}'. "
            "Greet the learner briefly in one warm sentence and ask an engaging opening question."
        )
        return self._invoke_gemini(
            system_instruction=system_instruction,
            contents=[
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=prompt)],
                )
            ],
        )

    def generate_turn_reply(
        self,
        topic_title: str,
        topic_description: str,
        learning_tier: str,
        speaking_goal: Optional[str],
        prior_messages: list[tuple[str, str]],
        current_user_transcript: str,
    ) -> str:
        """
        Generates a contextual reply given prior `(role, text)` turns (`role` in {'assistant', 'user'})
        and the newly persisted `current_user_transcript`.
        """
        system_instruction = _build_system_instruction(
            topic_title=topic_title,
            topic_description=topic_description,
            learning_tier=learning_tier,
            speaking_goal=speaking_goal,
        )

        max_history_messages = self._settings.max_context_turns * 2
        trimmed_history = prior_messages[-max_history_messages:]

        contents: list[types.Content] = []
        # Gemini multi-turn contents work cleanly when starting with a user turn or framing context
        if trimmed_history and trimmed_history[0][0] == "assistant":
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=f"Let's begin our English speaking session about {topic_title}."
                        )
                    ],
                )
            )

        for role, text in trimmed_history:
            if not text or not text.strip():
                continue
            gemini_role = "model" if role == "assistant" else "user"
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=text.strip())],
                )
            )

        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=current_user_transcript.strip())],
            )
        )

        return self._invoke_gemini(
            system_instruction=system_instruction,
            contents=contents,
        )

    def _invoke_gemini(
        self,
        system_instruction: str,
        contents: list[Any],
    ) -> str:
        client = self._get_client()
        try:
            response = client.models.generate_content(
                model=self._settings.gemini_model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.65,
                    max_output_tokens=280,
                ),
            )
        except genai_errors.APIError as exc:
            code = getattr(exc, "code", None)
            if code == 429:
                logger.warning("Gemini API rate limit reached.")
                raise GeminiServiceError(
                    message="AI conversation partner is busy due to rate limits. Please retry in a few seconds.",
                    status_code=429,
                    error_code="GEMINI_RATE_LIMITED",
                )
            if code in (401, 403):
                logger.error("Gemini API key authentication/permission error (HTTP %s).", code)
                raise GeminiServiceError(
                    message="Conversational AI service configuration error.",
                    status_code=503,
                    error_code="GEMINI_AUTH_ERROR",
                )
            logger.error("Gemini API error (code=%s).", code)
            raise GeminiServiceError(
                message="AI conversation partner is temporarily unavailable.",
                status_code=502,
                error_code="GEMINI_UPSTREAM_ERROR",
            )
        except GeminiServiceError:
            raise
        except Exception as exc:
            logger.error("Unexpected Gemini invocation failure: %s", type(exc).__name__)
            raise GeminiServiceError(
                message="Failed to reach AI conversation partner.",
                status_code=502,
                error_code="GEMINI_UNREACHABLE",
            )

        reply_text = (getattr(response, "text", None) or "").strip()
        if not reply_text:
            raise GeminiServiceError(
                message="AI conversation partner returned an empty response.",
                status_code=502,
                error_code="GEMINI_EMPTY_RESPONSE",
            )
        return reply_text
