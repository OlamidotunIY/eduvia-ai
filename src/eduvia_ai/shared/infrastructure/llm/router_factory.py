from eduvia_ai.shared.domain.ports import LLMProviderPort
from eduvia_ai.shared.infrastructure.config import Settings
from eduvia_ai.shared.infrastructure.llm.gemini_provider import GeminiProvider
from eduvia_ai.shared.infrastructure.llm.groq_provider import GroqProvider
from eduvia_ai.shared.infrastructure.llm.mock_provider import MockLLMProvider
from eduvia_ai.shared.infrastructure.llm.model_registry import ModelRegistry
from eduvia_ai.shared.infrastructure.llm.openai_provider import OpenAIProvider
from eduvia_ai.shared.infrastructure.llm.tiered_llm_router import TieredLLMRouter


def build_llm_router(
    settings: Settings,
    *,
    registry: ModelRegistry | None = None,
) -> TieredLLMRouter:
    providers: dict[str, LLMProviderPort] = {}

    if settings.gemini_api_key and settings.gemini_api_key.get_secret_value().strip():
        providers["gemini"] = GeminiProvider(
            api_key=settings.gemini_api_key.get_secret_value(),
            default_model=settings.gemini_default_model,
            timeout_seconds=settings.gemini_timeout_seconds,
            max_retries=settings.gemini_max_retries,
        )

    if settings.groq_api_key and settings.groq_api_key.get_secret_value().strip():
        providers["groq"] = GroqProvider(
            api_key=settings.groq_api_key.get_secret_value(),
            default_model=settings.groq_default_model,
            timeout_seconds=settings.groq_timeout_seconds,
            max_retries=settings.groq_max_retries,
        )

    if settings.openai_api_key and settings.openai_api_key.get_secret_value().strip():
        providers["openai"] = OpenAIProvider(
            api_key=settings.openai_api_key.get_secret_value(),
            default_model=settings.openai_default_model,
            timeout_seconds=settings.openai_timeout_seconds,
            max_retries=settings.openai_max_retries,
        )

    resolved_registry = registry or ModelRegistry.from_file(
        settings.model_registry_path,
        allow_paid_models=settings.allow_paid_models,
    )

    fallback_mock: LLMProviderPort | None = (
        MockLLMProvider()
        if not providers and settings.allow_mock_llm and not settings.is_production_like
        else None
    )

    return TieredLLMRouter(
        providers=providers,
        registry=resolved_registry,
        fallback_mock=fallback_mock,
        preferred_provider=settings.default_llm_provider,
    )
