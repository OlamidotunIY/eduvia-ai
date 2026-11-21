from collections.abc import AsyncIterator

from eduvia_ai.shared.domain.errors import EduviaAiError, ProviderUnavailableError
from eduvia_ai.shared.domain.models import LLMRequest, LLMResponse, StreamChunk
from eduvia_ai.shared.domain.ports import LLMProviderPort
from eduvia_ai.shared.infrastructure.llm.circuit_breaker import CircuitBreakerState
from eduvia_ai.shared.infrastructure.logging import get_logger

logger = get_logger("llm.router")


class ResilientLLMRouter(LLMProviderPort):
    """Routes LLM calls across configured primary and fallback providers with circuit breaking."""

    name = "router"

    def __init__(
        self,
        *,
        primary: LLMProviderPort | None,
        fallback: LLMProviderPort | None = None,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._breakers: dict[str, CircuitBreakerState] = {}

    def configured_provider_names(self) -> list[str]:
        names: list[str] = []
        if self._primary is not None:
            names.append(self._primary.name)
        if self._fallback is not None:
            names.append(self._fallback.name)
        return names

    def _breaker_for(self, provider_name: str) -> CircuitBreakerState:
        if provider_name not in self._breakers:
            self._breakers[provider_name] = CircuitBreakerState()
        return self._breakers[provider_name]

    def _ordered_candidates(self) -> list[LLMProviderPort]:
        candidates = [p for p in (self._primary, self._fallback) if p is not None]
        if not candidates:
            raise ProviderUnavailableError(
                "No LLM provider is configured. "
                "Set GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY."
            )
        healthy = [p for p in candidates if not self._breaker_for(p.name).is_open()]
        return healthy if healthy else candidates

    async def generate(self, request: LLMRequest) -> LLMResponse:
        candidates = self._ordered_candidates()
        last_error: Exception | None = None

        for idx, provider in enumerate(candidates):
            breaker = self._breaker_for(provider.name)
            try:
                response = await provider.generate(request)
                breaker.record_success()
                return response
            except EduviaAiError as exc:
                breaker.record_failure()
                last_error = exc
                if idx < len(candidates) - 1:
                    logger.warning(
                        "llm_provider_fallback",
                        failed_provider=provider.name,
                        next_provider=candidates[idx + 1].name,
                        error=exc.message,
                    )
                    continue
                raise

        raise last_error or ProviderUnavailableError("All configured LLM providers failed.")

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        candidates = self._ordered_candidates()
        last_error: Exception | None = None

        for idx, provider in enumerate(candidates):
            breaker = self._breaker_for(provider.name)
            emitted_payload = False
            try:
                async for chunk in provider.stream(request):
                    if chunk.delta_text or chunk.tool_calls:
                        emitted_payload = True
                    yield chunk
                breaker.record_success()
                return
            except EduviaAiError as exc:
                breaker.record_failure()
                last_error = exc
                if not emitted_payload and idx < len(candidates) - 1:
                    logger.warning(
                        "llm_stream_provider_fallback",
                        failed_provider=provider.name,
                        next_provider=candidates[idx + 1].name,
                        error=exc.message,
                    )
                    continue
                raise

        raise last_error or ProviderUnavailableError("All configured LLM providers failed.")

    async def health_check(self) -> bool:
        candidates = [p for p in (self._primary, self._fallback) if p is not None]
        if not candidates:
            return False
        for provider in candidates:
            if await provider.health_check():
                return True
        return False
