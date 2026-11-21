from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from eduvia_ai.shared.domain.models import LLMRequest, LLMResponse, StreamChunk

_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-4-carbon": (2.00, 10.00),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "qwen/qwen3.8-27b": (0.15, 0.60),
    "gpt-6.2-astra": (8.00, 40.00),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6.1-sol": (2.00, 10.00),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-5.4": (2.50, 15.00),
    "gpt-5": (1.25, 10.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5-nano": (0.05, 0.40),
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
