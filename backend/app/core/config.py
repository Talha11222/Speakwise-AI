from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = BACKEND_ROOT / ".env"


class Settings(BaseSettings):
    """Environment-backed application configuration. Never hardcode secrets here."""

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_PATH),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_env: str = Field(default="development")
    app_version: str = Field(default="0.2.0")
    service_name: str = Field(default="speakwise-ai-backend")

    # Gemini Conversational AI
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_timeout_seconds: int = Field(default=30, ge=5, le=120)

    # Groq Speech-to-Text
    groq_api_key: str = Field(default="")
    groq_stt_model: str = Field(default="whisper-large-v3-turbo")
    groq_timeout_seconds: int = Field(default=30, ge=5, le=120)

    # Firebase Admin SDK
    firebase_credentials_path: str = Field(
        default="secrets/firebase-service-account.json"
    )
    firebase_project_id: str = Field(default="speakwise-ai-aa74c")

    # Audio & Turn Limits
    max_audio_upload_bytes: int = Field(default=5 * 1024 * 1024, ge=65536)
    min_audio_upload_bytes: int = Field(default=1024, ge=44)
    pending_turn_stale_seconds: int = Field(default=30, ge=5, le=300)
    max_context_turns: int = Field(default=12, ge=2, le=40)

    # Assessment Foundation
    assessment_lease_seconds: int = Field(default=60, ge=10, le=600)
    assessment_pending_stale_seconds: int = Field(default=30, ge=5, le=300)
    assessment_max_attempts: int = Field(default=3, ge=1, le=10)
    assessment_queue_capacity: int = Field(default=64, ge=1, le=500)
    assessment_shutdown_timeout_seconds: float = Field(default=10.0, ge=0.5, le=60.0)
    assessment_startup_recovery_enabled: bool = Field(default=True)
    assessment_periodic_recovery_enabled: bool = Field(default=True)
    assessment_periodic_recovery_interval_seconds: float = Field(
        default=15.0, ge=0.05, le=300.0
    )
    assessment_periodic_recovery_batch_size: int = Field(default=25, ge=1, le=100)
    assessment_schema_version: str = Field(default="1.0", min_length=1, max_length=32)
    assessment_rubric_version: str = Field(
        default="rubric-v1.0", min_length=1, max_length=64
    )
    assessment_pipeline_version: str = Field(
        default="assessment-v0.1", min_length=1, max_length=64
    )

    # Grammar Assessment Provider (disabled by default; enable with GRAMMAR_PROVIDER_ENABLED=true)
    grammar_provider_enabled: bool = Field(default=False)
    grammar_provider_name: str = Field(
        default="unconfigured", min_length=1, max_length=64
    )
    grammar_provider_version: str = Field(
        default="none", min_length=1, max_length=64
    )
    grammar_provider_timeout_seconds: float = Field(default=10.0, ge=1.0, le=60.0)

    # Optional local GECToR provider settings (academic prototype; weights non-commercial)
    gector_model_id: str = Field(
        default="gotutiyan/gector-roberta-base-5k", min_length=1, max_length=128
    )
    gector_model_path: str = Field(default="")
    gector_vocab_path: str = Field(default="")
    gector_local_files_only: bool = Field(default=True)
    gector_max_iterations: int = Field(default=5, ge=1, le=10)

    # Optional local Task B / Task A pronunciation inference settings (disabled by default)
    pronunciation_provider_enabled: bool = Field(default=False)
    pronunciation_ctc_model_dir: str = Field(default="")
    pronunciation_bilstm_dir: str = Field(default="")
    pronunciation_task_a_dir: str = Field(default="")
    pronunciation_min_error_prob: float = Field(default=0.55, ge=0.0, le=1.0)
    pronunciation_timeout_seconds: float = Field(default=10.0, ge=1.0, le=60.0)

    def resolve_firebase_credentials_path(self) -> Path:
        raw_path = Path(self.firebase_credentials_path)
        if raw_path.is_absolute():
            return raw_path
        return (BACKEND_ROOT / raw_path).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
