import json
import time
from collections.abc import AsyncIterator
from typing import Any, cast

from openai import APIError, APITimeoutError, AsyncOpenAI

from eduvia_ai.shared.domain.errors import ProviderTimeoutError, ProviderUnavailableError
from eduvia_ai.shared.domain.models import (
    LLMRequest,
    LLMResponse,
    StreamChunk,
    TokenUsage,
    ToolCall,
)
from eduvia_ai.shared.domain.ports import LLMProviderPort, estimate_token_cost_usd


class OpenAIProvider(LLMProviderPort):
    """Async OpenAI adapter using structured messages, tool calling, and token telemetry."""

    name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        default_model: str = "gpt-4.1-mini",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        client: AsyncOpenAI | None = None,
    ) -> None:
        if not api_key.strip() and client is None:
            raise ValueError("OpenAI API key must not be empty.")
        self._default_model = default_model
        self._timeout_seconds = timeout_seconds
        self._client = client or AsyncOpenAI(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )

    async def generate(self, request: LLMRequest) -> LLMResponse:
        model = request.model or self._default_model
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": self._to_openai_messages(request),
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
        }
        if request.tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters_schema,
                    },
                }
                for t in request.tools
            ]
        if request.response_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "eduvia_structured_output",
                    "strict": True,
                    "schema": request.response_schema,
                },
            }

        started = time.perf_counter()
        try:
            completion = await self._client.chat.completions.create(**kwargs)
        except APITimeoutError as exc:
            raise ProviderTimeoutError(
                f"OpenAI request timed out after {self._timeout_seconds}s.",
                details={"provider": self.name, "model": model},
            ) from exc
        except APIError as exc:
            raise ProviderUnavailableError(
                f"OpenAI request failed: {exc}",
                details={"provider": self.name, "model": model},
            ) from exc

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        choice = completion.choices[0]
        message = choice.message

        parsed_tool_calls: list[ToolCall] = []
        for raw_tc in getattr(message, "tool_calls", None) or []:
            fn = getattr(raw_tc, "function", None)
            if fn is None:
                continue
            parsed_args = self._safe_json_loads(getattr(fn, "arguments", "{}"))
            parsed_tool_calls.append(
                ToolCall(
                    id=str(getattr(raw_tc, "id", "")),
                    name=str(getattr(fn, "name", "")),
                    arguments=parsed_args,
                )
            )

        raw_usage = completion.usage
        in_tok = int(getattr(raw_usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(raw_usage, "completion_tokens", 0) or 0)
        raw_total = getattr(raw_usage, "total_tokens", None)
        total_tok = int(raw_total) if raw_total is not None else (in_tok + out_tok)

        return LLMResponse(
            provider=self.name,
            model=model,
            content=str(message.content or ""),
            tool_calls=parsed_tool_calls,
            finish_reason=str(choice.finish_reason or "stop"),
            usage=TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=total_tok,
                estimated_cost_usd=estimate_token_cost_usd(model, in_tok, out_tok),
            ),
            latency_ms=elapsed_ms,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        model = request.model or self._default_model
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": self._to_openai_messages(request),
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
            "stream": True,
        }
        try:
            stream_resp = await self._client.chat.completions.create(**kwargs)
            async for event in cast(AsyncIterator[Any], stream_resp):
                choices = getattr(event, "choices", None) or []
                if not choices:
                    continue
                delta = choices[0].delta
                text = getattr(delta, "content", None) or ""
                if text:
                    yield StreamChunk(delta_text=str(text), is_final=False)
            yield StreamChunk(delta_text="", is_final=True)
        except APITimeoutError as exc:
            raise ProviderTimeoutError(
                f"OpenAI stream timed out after {self._timeout_seconds}s.",
                details={"provider": self.name, "model": model},
            ) from exc
        except APIError as exc:
            raise ProviderUnavailableError(
                f"OpenAI stream failed: {exc}",
                details={"provider": self.name, "model": model},
            ) from exc

    async def health_check(self) -> bool:
        try:
            return self._client is not None
        except Exception:
            return False

    @staticmethod
    def _to_openai_messages(request: LLMRequest) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for msg in request.messages:
            entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.tool_call_id:
                entry["tool_call_id"] = msg.tool_call_id
            if msg.name:
                entry["name"] = msg.name
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            out.append(entry)
        return out

    @staticmethod
    def _safe_json_loads(raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        if not isinstance(raw, str) or not raw.strip():
            return {}
        try:
            loaded = json.loads(raw)
            return loaded if isinstance(loaded, dict) else {"value": loaded}
        except json.JSONDecodeError:
            return {"_raw": raw}
