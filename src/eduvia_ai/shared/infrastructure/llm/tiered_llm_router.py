from collections.abc import AsyncIterator

from eduvia_ai.shared.domain.errors import EduviaAiError, ProviderUnavailableError
from eduvia_ai.shared.domain.models import (
    LLMRequest,
    LLMResponse,
    ModelCatalogEntry,
    StreamChunk,
)
from eduvia_ai.shared.domain.ports import LLMProviderPort
from eduvia_ai.shared.infrastructure.llm.circuit_breaker import CircuitBreakerState
from eduvia_ai.shared.infrastructure.llm.model_registry import ModelRegistry
from eduvia_ai.shared.infrastructure.logging import get_logger

logger = get_logger("llm.tiered_router")


class TieredLLMRouter(LLMProviderPort):
    """Routes LLM calls across tier-ranked, config-driven providers with cascade failover."""

    name = "tiered-router"

    def __init__(
        self,
        *,
        providers: dict[str, LLMProviderPort],
        registry: ModelRegistry,
        fallback_mock: LLMProviderPort | None = None,
        preferred_provider: str | None = None,
    ) -> None:
        self._providers = dict(providers)
        self._registry = registry
        self._fallback_mock = fallback_mock
        self._preferred_provider = preferred_provider
        self._breakers: dict[str, CircuitBreakerState] = {}

    def configured_provider_names(self) -> list[str]:
        names = list(self._providers.keys())
        if not names and self._fallback_mock is not None:
            return [self._fallback_mock.name]
        return names

    def _breaker_for(self, key: str) -> CircuitBreakerState:
        if key not in self._breakers:
            self._breakers[key] = CircuitBreakerState()
        return self._breakers[key]

    def _resolve_candidates(self, request: LLMRequest) -> list[tuple[LLMProviderPort, str | None]]:
        if not self._providers:
            if self._fallback_mock is not None:
                return [(self._fallback_mock, request.model)]
            raise ProviderUnavailableError(
                "No LLM provider is configured. "
                "Set GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY."
            )

        catalog_matches: list[ModelCatalogEntry] = self._registry.candidates_for_tier(
            requested_tier=request.tier,
            max_allowed_tier=request.max_allowed_tier,
            available_providers=set(self._providers.keys()),
            require_tools=request.require_tools or bool(request.tools),
            preferred_provider=request.preferred_provider or self._preferred_provider,
        )

        if not catalog_matches:
            # If e.g. only OpenAI key exists while allow_paid_models=False or empty tier match:
            raise ProviderUnavailableError(
                f"No active model matches tier='{request.tier}' "
                f"(max_allowed='{request.max_allowed_tier}') for configured providers."
            )

        healthy: list[tuple[LLMProviderPort, str | None]] = []
        tripped: list[tuple[LLMProviderPort, str | None]] = []

        for entry in catalog_matches:
            provider = self._providers[entry.provider]
            pair = (provider, entry.id)
            breaker_key = f"{entry.provider}:{entry.id}"
            if self._breaker_for(breaker_key).is_open():
                tripped.append(pair)
            else:
                healthy.append(pair)

        return healthy if healthy else tripped

    async def generate(self, request: LLMRequest) -> LLMResponse:
        candidates = self._resolve_candidates(request)
        last_error: Exception | None = None

        for idx, (provider, model_id) in enumerate(candidates):
            breaker_key = f"{provider.name}:{model_id or 'default'}"
            breaker = self._breaker_for(breaker_key)
            routed_req = (
                request.model_copy(update={"model": model_id})
                if model_id and not request.model
                else request
            )
            try:
                response = await provider.generate(routed_req)
                breaker.record_success()
                return response
            except EduviaAiError as exc:
                breaker.record_failure()
                last_error = exc
                if idx < len(candidates) - 1:
                    next_provider, next_model = candidates[idx + 1]
                    logger.warning(
                        "tiered_llm_fallback",
                        failed_provider=provider.name,
                        failed_model=model_id,
                        next_provider=next_provider.name,
                        next_model=next_model,
                        error=exc.message,
                    )
                    continue
                raise

        raise last_error or ProviderUnavailableError("All eligible tiered LLM candidates failed.")

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        candidates = self._resolve_candidates(request)
        last_error: Exception | None = None

        for idx, (provider, model_id) in enumerate(candidates):
            breaker_key = f"{provider.name}:{model_id or 'default'}"
            breaker = self._breaker_for(breaker_key)
            routed_req = (
                request.model_copy(update={"model": model_id})
                if model_id and not request.model
                else request
            )
            emitted_payload = False
            try:
                async for chunk in provider.stream(routed_req):
                    if chunk.delta_text or chunk.tool_calls:
                        emitted_payload = True
                    yield chunk
                breaker.record_success()
                return
            except EduviaAiError as exc:
                breaker.record_failure()
                last_error = exc
                if not emitted_payload and idx < len(candidates) - 1:
                    next_provider, next_model = candidates[idx + 1]
                    logger.warning(
                        "tiered_llm_stream_fallback",
                        failed_provider=provider.name,
                        failed_model=model_id,
                        next_provider=next_provider.name,
                        next_model=next_model,
                        error=exc.message,
                    )
                    continue
                raise

        raise last_error or ProviderUnavailableError("All eligible tiered LLM candidates failed.")

    async def health_check(self) -> bool:
        candidates = list(self._providers.values())
        if not candidates and self._fallback_mock is not None:
            return await self._fallback_mock.health_check()
        for provider in candidates:
            if await provider.health_check():
                return True
        return False
