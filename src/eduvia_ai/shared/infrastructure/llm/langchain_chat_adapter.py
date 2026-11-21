import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages import ToolCall as LangChainToolCall

from eduvia_ai.shared.domain.errors import ProviderTimeoutError, ProviderUnavailableError
from eduvia_ai.shared.domain.models import (
    LLMRequest,
    LLMResponse,
    StreamChunk,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from eduvia_ai.shared.domain.ports import LLMProviderPort, estimate_token_cost_usd

ChatModelFactory = Callable[[str, float, int], BaseChatModel]


class LangChainChatAdapter(LLMProviderPort):
    """Unified Clean Architecture adapter wrapping a LangChain BaseChatModel."""

    name: str = "langchain"

    def __init__(
        self,
        *,
        provider_name: str,
        default_model: str,
        timeout_seconds: float = 30.0,
        model_factory: ChatModelFactory | None = None,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        if model_factory is None and chat_model is None:
            raise ValueError("Either model_factory or chat_model must be provided.")
        self.name = provider_name
        self._default_model = default_model
        self._timeout_seconds = timeout_seconds
        self._model_factory = model_factory
        self._chat_model = chat_model

    async def generate(self, request: LLMRequest) -> LLMResponse:
        model_name = request.model or self._default_model
        runnable = self._resolve_runnable(
            model_name=model_name,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
            tools=request.tools,
        )
        lc_messages = self._to_langchain_messages(request)

        started = time.perf_counter()
        try:
            ai_message = await asyncio.wait_for(
                runnable.ainvoke(lc_messages),
                timeout=self._timeout_seconds,
            )
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise ProviderTimeoutError(
                f"{self.name} timed out after {self._timeout_seconds}s."
            ) from exc
        except Exception as exc:
            raise ProviderUnavailableError(f"{self.name} error: {exc}") from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        return self._parse_response(ai_message, model_name=model_name, latency_ms=latency_ms)

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        model_name = request.model or self._default_model
        runnable = self._resolve_runnable(
            model_name=model_name,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
            tools=request.tools,
        )
        lc_messages = self._to_langchain_messages(request)

        final_usage: TokenUsage | None = None
        try:
            async for chunk in runnable.astream(lc_messages):
                text = self._extract_text(chunk.content)
                usage_meta = getattr(chunk, "usage_metadata", None)
                if isinstance(usage_meta, dict):
                    input_tokens = int(usage_meta.get("input_tokens") or 0)
                    output_tokens = int(usage_meta.get("output_tokens") or 0)
                    total_tokens = int(
                        usage_meta.get("total_tokens") or (input_tokens + output_tokens)
                    )
                    if total_tokens > 0:
                        final_usage = TokenUsage(
                            input_tokens=input_tokens,
                            output_tokens=output_tokens,
                            total_tokens=total_tokens,
                            estimated_cost_usd=estimate_token_cost_usd(
                                model_name, input_tokens, output_tokens
                            ),
                        )
                if text:
                    yield StreamChunk(delta_text=text, is_final=False)
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise ProviderTimeoutError(f"{self.name} stream timed out.") from exc
        except Exception as exc:
            raise ProviderUnavailableError(f"{self.name} stream error: {exc}") from exc

        yield StreamChunk(delta_text="", is_final=True, usage=final_usage)

    async def health_check(self) -> bool:
        return self._chat_model is not None or self._model_factory is not None

    def _resolve_runnable(
        self,
        *,
        model_name: str,
        temperature: float,
        max_output_tokens: int,
        tools: list[ToolDefinition],
    ) -> Any:
        model: Any = (
            self._chat_model
            if self._chat_model is not None
            else self._model_factory(model_name, temperature, max_output_tokens)  # type: ignore[misc]
        )
        if tools:
            tool_schemas = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters_schema
                        or {"type": "object", "properties": {}},
                    },
                }
                for t in tools
            ]
            return model.bind_tools(tool_schemas)
        return model

    def _to_langchain_messages(self, request: LLMRequest) -> list[BaseMessage]:
        converted: list[BaseMessage] = []
        for msg in request.messages:
            if msg.role == "system":
                converted.append(SystemMessage(content=msg.content))
            elif msg.role == "tool":
                converted.append(
                    ToolMessage(
                        content=msg.content,
                        tool_call_id=msg.tool_call_id or "tool_call",
                        name=msg.name,
                    )
                )
            elif msg.role == "assistant":
                lc_calls: list[LangChainToolCall] = [
                    LangChainToolCall(
                        id=tc.id,
                        name=tc.name,
                        args=tc.arguments,
                        type="tool_call",
                    )
                    for tc in msg.tool_calls
                ]
                converted.append(AIMessage(content=msg.content, tool_calls=lc_calls))
            else:
                converted.append(HumanMessage(content=msg.content))
        return converted

    def _parse_response(
        self,
        message: BaseMessage,
        *,
        model_name: str,
        latency_ms: int,
    ) -> LLMResponse:
        content = self._extract_text(getattr(message, "content", ""))
        raw_calls = getattr(message, "tool_calls", None) or []
        tool_calls = [
            ToolCall(
                id=str(call.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                name=str(call.get("name") or ""),
                arguments=dict(call.get("args") or {}),
            )
            for call in raw_calls
            if isinstance(call, dict) and call.get("name")
        ]

        usage_meta = getattr(message, "usage_metadata", None)
        input_tokens = (
            int(usage_meta.get("input_tokens") or 0) if isinstance(usage_meta, dict) else 0
        )
        output_tokens = (
            int(usage_meta.get("output_tokens") or 0) if isinstance(usage_meta, dict) else 0
        )
        total_tokens = (
            int(usage_meta.get("total_tokens") or (input_tokens + output_tokens))
            if isinstance(usage_meta, dict)
            else 0
        )

        resp_meta = getattr(message, "response_metadata", None) or {}
        finish_reason = (
            str(resp_meta.get("finish_reason") or "").lower()
            if isinstance(resp_meta, dict)
            else ""
        )
        if not finish_reason:
            finish_reason = "tool_calls" if tool_calls else "stop"

        return LLMResponse(
            provider=self.name,
            model=model_name,
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                estimated_cost_usd=estimate_token_cost_usd(
                    model_name, input_tokens, output_tokens
                ),
            ),
            latency_ms=latency_ms,
        )

    @staticmethod
    def _extract_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
            return "".join(parts)
        return str(content or "")
