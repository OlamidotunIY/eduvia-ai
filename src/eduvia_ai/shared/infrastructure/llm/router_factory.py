from eduvia_ai.shared.domain.ports import LLMProviderPort
from eduvia_ai.shared.infrastructure.config import Settings
from eduvia_ai.shared.infrastructure.llm.gemini_provider import GeminiProvider
from eduvia_ai.shared.infrastructure.llm.groq_provider import GroqProvider
from eduvia_ai.shared.infrastructure.llm.mock_provider import MockLLMProvider
from eduvia_ai.shared.infrastructure.llm.openai_provider import OpenAIProvider
from eduvia_ai.shared.infrastructure.llm.resilient_router import ResilientLLMRouter


def build_llm_router(settings: Settings) -> ResilientLLMRouter:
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

    primary = providers.get(settings.default_llm_provider)
    fallback = (
        providers.get(settings.fallback_llm_provider)
        if settings.fallback_llm_provider
        and settings.fallback_llm_provider != settings.default_llm_provider
        else None
    )

    if primary is None and fallback is not None:
        primary, fallback = fallback, None

    if primary is None and providers:
        primary = next(iter(providers.values()))

    if primary is None and settings.allow_mock_llm and not settings.is_production_like:
        primary = MockLLMProvider()

    return ResilientLLMRouter(primary=primary, fallback=fallback)
