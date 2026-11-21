from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from eduvia_ai.shared.domain.models import LLMRequest, LLMResponse, StreamChunk

_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "mixtral-8x7b-32768": (0.24, 0.24),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
}


def estimate_token_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    rates = _MODEL_PRICING_PER_1M.get(model)
    if rates is None:
        for prefix, candidate_rates in _MODEL_PRICING_PER_1M.items():
            if model.startswith(prefix):
                rates = candidate_rates
                break
    if rates is None:
        rates = (0.50, 1.50)

    in_rate, out_rate = rates
    cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
    return round(cost, 8)


class LLMProviderPort(ABC):
    """Port for unified multi-provider LLM inference and streaming."""

    name: str

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        ...

    @abstractmethod
    def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        ...
