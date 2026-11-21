import pytest
from pydantic import SecretStr, ValidationError

from eduvia_ai.shared.infrastructure.config import Settings


def test_production_rejects_mock_llm() -> None:
    with pytest.raises(ValidationError, match="ALLOW_MOCK_LLM"):
        Settings(
            app_env="production",
            allow_mock_llm=True,
            ai_service_auth_secret=SecretStr("prod-service-auth-secret-very-strong-123456"),
            ai_service_hmac_secret=SecretStr("prod-service-hmac-secret-very-strong-123456"),
            ai_teacher_context_secret=SecretStr("prod-teacher-ctx-secret-very-strong-123456"),
            openai_api_key=SecretStr("sk-live-real-key"),
        )


def test_production_rejects_default_or_short_secrets() -> None:
    with pytest.raises(ValidationError, match="AI_SERVICE_AUTH_SECRET"):
        Settings(
            app_env="staging",
            allow_mock_llm=False,
            ai_service_auth_secret=SecretStr("dev-too-weak"),
            ai_service_hmac_secret=SecretStr("prod-service-hmac-secret-very-strong-123456"),
            ai_teacher_context_secret=SecretStr("prod-teacher-ctx-secret-very-strong-123456"),
            openai_api_key=SecretStr("sk-live-real-key"),
        )


def test_production_requires_real_llm_key() -> None:
    with pytest.raises(ValidationError, match="At least one real LLM API key"):
        Settings(
            app_env="production",
            allow_mock_llm=False,
            ai_service_auth_secret=SecretStr("prod-service-auth-secret-very-strong-123456"),
            ai_service_hmac_secret=SecretStr("prod-service-hmac-secret-very-strong-123456"),
            ai_teacher_context_secret=SecretStr("prod-teacher-ctx-secret-very-strong-123456"),
            openai_api_key=None,
            gemini_api_key=None,
            groq_api_key=None,
        )


def test_production_accepts_valid_groq_or_gemini_config() -> None:
    cfg = Settings(
        app_env="production",
        allow_mock_llm=False,
        ai_service_auth_secret=SecretStr("prod-service-auth-secret-very-strong-123456"),
        ai_service_hmac_secret=SecretStr("prod-service-hmac-secret-very-strong-123456"),
        ai_teacher_context_secret=SecretStr("prod-teacher-ctx-secret-very-strong-123456"),
        groq_api_key=SecretStr("gsk-live-key"),
    )
    assert cfg.is_production_like is True
