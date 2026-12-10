from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the Eduvia AI service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: Literal["development", "test", "staging", "production"] = "development"
    app_name: str = "eduvia-ai"
    app_port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"
    log_json: bool = False

    eduvia_backend_internal_url: str = "http://localhost:3000"
    eduvia_backend_timeout_seconds: float = Field(default=15.0, gt=0.1, le=120.0)
    eduvia_backend_http2: bool = True

    ai_service_auth_secret: SecretStr = SecretStr("dev-service-auth-secret-please-rotate-32ch")
    ai_service_hmac_secret: SecretStr = SecretStr("dev-service-hmac-secret-please-rotate-32ch")
    ai_teacher_context_secret: SecretStr = SecretStr("dev-teacher-context-secret-rotate-32ch")
    ai_service_issuer: str = "eduvia-ai"
    ai_expected_peer_issuer: str = "eduvia-backend"
    ai_service_audience: str = "eduvia-ai"
    ai_backend_audience: str = "eduvia-backend"
    ai_service_jwt_ttl_seconds: int = Field(default=60, ge=10, le=300)
    ai_signature_max_skew_seconds: int = Field(default=30, ge=5, le=300)
    ai_replay_ttl_seconds: int = Field(default=120, ge=30, le=600)

    redis_url: str = "redis://localhost:6379/0"
    redis_checkpoint_ttl_minutes: int = Field(default=1440, ge=5, le=43200)
    elasticsearch_url: str = "http://localhost:9200"
    elasticsearch_api_key: SecretStr | None = None

    default_llm_provider: Literal["gemini", "groq", "openai"] = "gemini"
    fallback_llm_provider: Literal["gemini", "groq", "openai"] | None = "groq"
    allow_mock_llm: bool = False
    allow_paid_models: bool = False
    model_registry_path: str = "config/model_tiers.json"

    gemini_api_key: SecretStr | None = None
    gemini_default_model: str = "gemini-4-hydrogen"
    gemini_timeout_seconds: float = Field(default=90.0, gt=0.5, le=300.0)
    gemini_max_retries: int = Field(default=2, ge=0, le=5)

    groq_api_key: SecretStr | None = None
    groq_default_model: str = "openai/gpt-oss-120b"
    groq_timeout_seconds: float = Field(default=30.0, gt=0.5, le=120.0)
    groq_max_retries: int = Field(default=2, ge=0, le=5)

    openai_api_key: SecretStr | None = None
    openai_default_model: str = "gpt-6.2-sol"
    openai_timeout_seconds: float = Field(default=30.0, gt=0.5, le=120.0)
    openai_max_retries: int = Field(default=2, ge=0, le=5)

    agent_max_steps: int = Field(default=30, ge=1, le=100)
    agent_max_tool_calls: int = Field(default=50, ge=1, le=200)
    agent_max_duration_seconds: float = Field(default=300.0, gt=1.0, le=600.0)
    agent_max_tokens_per_turn: int = Field(default=128000, ge=256, le=500000)
    agent_summary_trigger_tokens: int = Field(default=48000, ge=500, le=200000)
    agent_summary_keep_messages: int = Field(default=12, ge=2, le=50)

    @property
    def is_production_like(self) -> bool:
        return self.app_env in ("staging", "production")

    @model_validator(mode="after")
    def validate_production_safety(self) -> "Settings":
        if not self.is_production_like:
            return self

        if self.allow_mock_llm:
            raise ValueError("ALLOW_MOCK_LLM must be false in staging/production environments.")

        for name, secret in (
            ("AI_SERVICE_AUTH_SECRET", self.ai_service_auth_secret),
            ("AI_SERVICE_HMAC_SECRET", self.ai_service_hmac_secret),
            ("AI_TEACHER_CONTEXT_SECRET", self.ai_teacher_context_secret),
        ):
            raw = secret.get_secret_value()
            if len(raw) < 32 or raw.startswith(("dev-", "change-me")):
                raise ValueError(
                    f"{name} must be a strong non-default secret (>= 32 chars) in {self.app_env}."
                )

        has_gemini = bool(self.gemini_api_key and self.gemini_api_key.get_secret_value().strip())
        has_groq = bool(self.groq_api_key and self.groq_api_key.get_secret_value().strip())
        has_openai = bool(self.openai_api_key and self.openai_api_key.get_secret_value().strip())
        if not (has_gemini or has_groq or has_openai):
            raise ValueError(
                "At least one real LLM API key "
                "(GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY) "
                f"must be configured in {self.app_env}."
            )

        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
