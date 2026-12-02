from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from eduvia_ai.core.config import Settings
from eduvia_ai.core.errors import ProviderUnavailableError
from eduvia_ai.models.catalog import ModelSpec


class ModelFactory:
    """Instantiates native LangChain BaseChatModel clients from Eduvia Settings."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._cache: dict[tuple[str, str, int], BaseChatModel] = {}

    def configured_providers(self) -> set[str]:
        providers: set[str] = set()
        gemini_key = self._settings.gemini_api_key
        if gemini_key and gemini_key.get_secret_value().strip():
            providers.add("gemini")
        groq_key = self._settings.groq_api_key
        if groq_key and groq_key.get_secret_value().strip():
            providers.add("groq")
        openai_key = self._settings.openai_api_key
        if openai_key and openai_key.get_secret_value().strip():
            providers.add("openai")
        return providers

    def create(self, spec: ModelSpec, *, max_tokens: int | None = None) -> BaseChatModel:
        resolved_max = max_tokens or spec.max_output_tokens
        cache_key = (spec.provider, spec.id, resolved_max)
        if cache_key in self._cache:
            return self._cache[cache_key]

        model = self._build_model(spec, max_tokens=resolved_max)
        self._cache[cache_key] = model
        return model

    def _build_model(self, spec: ModelSpec, *, max_tokens: int) -> BaseChatModel:
        if spec.provider == "gemini":
            if not self._settings.gemini_api_key:
                raise ProviderUnavailableError("GEMINI_API_KEY is not configured.")
            return ChatGoogleGenerativeAI(
                model=spec.id,
                google_api_key=self._settings.gemini_api_key.get_secret_value(),
                temperature=0.2,
                max_output_tokens=max_tokens,
                timeout=self._settings.gemini_timeout_seconds,
                max_retries=0,  # Retries handled centrally by ModelRetryMiddleware
            )

        if spec.provider == "groq":
            if not self._settings.groq_api_key:
                raise ProviderUnavailableError("GROQ_API_KEY is not configured.")
            return ChatGroq(
                model=spec.id,
                api_key=self._settings.groq_api_key,
                temperature=0.2,
                max_tokens=max_tokens,
                timeout=self._settings.groq_timeout_seconds,
                max_retries=0,  # Retries handled centrally by ModelRetryMiddleware
            )

        if spec.provider == "openai":
            if not self._settings.openai_api_key:
                raise ProviderUnavailableError("OPENAI_API_KEY is not configured.")
            return ChatOpenAI(
                model=spec.id,
                api_key=self._settings.openai_api_key,
                temperature=0.2,
                max_completion_tokens=max_tokens,
                timeout=self._settings.openai_timeout_seconds,
                max_retries=0,  # Retries handled centrally by ModelRetryMiddleware
            )

        raise ProviderUnavailableError(f"Unsupported LLM provider: {spec.provider}")
