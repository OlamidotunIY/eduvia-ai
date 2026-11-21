from collections.abc import AsyncIterator

from eduvia_ai.shared.domain.models import (
    LLMRequest,
    LLMResponse,
    StreamChunk,
    TokenUsage,
)
from eduvia_ai.shared.domain.ports import LLMProviderPort


class MockLLMProvider(LLMProviderPort):
    """Explicit opt-in development/test LLM double; blocked in staging/production."""

    name = "mock"

    def __init__(self, canned_reply: str = "Eduvia AI mock response.") -> None:
        self._canned_reply = canned_reply

    async def generate(self, request: LLMRequest) -> LLMResponse:
        last_user = next(
            (m.content for m in reversed(request.messages) if m.role == "user"), ""
        )
        return LLMResponse(
            provider=self.name,
            model=request.model or "eduvia-mock-v1",
            content=f"{self._canned_reply} [prompt_chars={len(last_user)}]",
            finish_reason="stop",
            usage=TokenUsage(input_tokens=12, output_tokens=8, total_tokens=20),
            latency_ms=1,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        resp = await self.generate(request)
        yield StreamChunk(delta_text=resp.content, is_final=False)
        yield StreamChunk(
            delta_text="",
            usage=resp.usage,
            provider=resp.provider,
            model=resp.model,
            finish_reason=resp.finish_reason,
            is_final=True,
        )

    async def health_check(self) -> bool:
        return True
