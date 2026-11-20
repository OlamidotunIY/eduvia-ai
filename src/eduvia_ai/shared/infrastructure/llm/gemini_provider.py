import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from eduvia_ai.shared.domain.errors import ProviderTimeoutError, ProviderUnavailableError
from eduvia_ai.shared.domain.models import (
    LLMRequest,
    LLMResponse,
    StreamChunk,
    TokenUsage,
    ToolCall,
)
from eduvia_ai.shared.domain.ports import LLMProviderPort, estimate_token_cost_usd


class GeminiProvider(LLMProviderPort):
    """Async Google Gemini adapter built on the official google-genai SDK."""

    name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        default_model: str = "gemini-2.5-flash",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        client: genai.Client | None = None,
    ) -> None:
        if not api_key.strip() and client is None:
            raise ValueError("Gemini API key must not be empty.")
        self._default_model = default_model
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._client = client or genai.Client(api_key=api_key)

    async def generate(self, request: LLMRequest) -> LLMResponse:
        model = request.model or self._default_model
        contents, system_instruction = self._build_contents(request)
        config = self._build_config(request, system_instruction)

        started = time.perf_counter()
        last_exc: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                response = await asyncio.wait_for(
                    self._client.aio.models.generate_content(
                        model=model,
                        contents=contents,
                        config=config,
                    ),
                    timeout=self._timeout_seconds,
                )
                return self._to_llm_response(response, model=model, started=started)
            except TimeoutError as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    raise ProviderTimeoutError(
                        f"Gemini request timed out after {self._timeout_seconds}s.",
                        details={"provider": self.name, "model": model},
                    ) from exc
            except genai_errors.APIError as exc:
                last_exc = exc
                status = getattr(exc, "code", None)
                is_transient = status in (429, 500, 502, 503, 504)
                if not is_transient or attempt >= self._max_retries:
                    raise ProviderUnavailableError(
                        f"Gemini request failed: {exc}",
                        details={"provider": self.name, "model": model, "status": status},
                    ) from exc
            await asyncio.sleep(0.25 * (attempt + 1))

        raise ProviderUnavailableError(
            f"Gemini request failed after retries: {last_exc}",
            details={"provider": self.name, "model": model},
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        model = request.model or self._default_model
        contents, system_instruction = self._build_contents(request)
        config = self._build_config(request, system_instruction)

        try:
            stream_coro = self._client.aio.models.generate_content_stream(
                model=model,
                contents=contents,
                config=config,
            )
            stream_iter = await asyncio.wait_for(stream_coro, timeout=self._timeout_seconds)
            async for chunk in stream_iter:
                text = getattr(chunk, "text", None) or ""
                if text:
                    yield StreamChunk(delta_text=str(text), is_final=False)
            yield StreamChunk(delta_text="", is_final=True)
        except TimeoutError as exc:
            raise ProviderTimeoutError(
                f"Gemini stream timed out after {self._timeout_seconds}s.",
                details={"provider": self.name, "model": model},
            ) from exc
        except genai_errors.APIError as exc:
            raise ProviderUnavailableError(
                f"Gemini stream failed: {exc}",
                details={"provider": self.name, "model": model},
            ) from exc

    async def health_check(self) -> bool:
        try:
            return self._client is not None
        except Exception:
            return False

    @staticmethod
    def _build_contents(request: LLMRequest) -> tuple[list[types.Content], str | None]:
        system_parts: list[str] = []
        contents: list[types.Content] = []

        for msg in request.messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
                continue

            role = "model" if msg.role == "assistant" else "user"
            parts: list[types.Part] = []

            if msg.role == "tool":
                parts.append(
                    types.Part.from_function_response(
                        name=msg.name or "tool_result",
                        response={"result": msg.content},
                    )
                )
            else:
                if msg.content:
                    parts.append(types.Part.from_text(text=msg.content))
                for tc in msg.tool_calls:
                    parts.append(
                        types.Part.from_function_call(
                            name=tc.name,
                            args=tc.arguments,
                        )
                    )

            if parts:
                contents.append(types.Content(role=role, parts=parts))

        system_instruction = "\n\n".join(system_parts) if system_parts else None
        return contents, system_instruction

    @staticmethod
    def _build_config(
        request: LLMRequest, system_instruction: str | None
    ) -> types.GenerateContentConfig:
        tools: list[types.Tool] | None = None
        if request.tools:
            declarations = [
                types.FunctionDeclaration(
                    name=t.name,
                    description=t.description,
                    parameters_json_schema=t.parameters_schema,
                )
                for t in request.tools
            ]
            tools = [types.Tool(function_declarations=declarations)]

        config_kwargs: dict[str, Any] = {
            "temperature": request.temperature,
            "max_output_tokens": request.max_output_tokens,
            "system_instruction": system_instruction,
            "tools": tools,
        }
        if request.response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = request.response_schema

        return types.GenerateContentConfig(**config_kwargs)

    def _to_llm_response(self, response: Any, *, model: str, started: float) -> LLMResponse:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        tool_calls: list[ToolCall] = []

        raw_function_calls = getattr(response, "function_calls", None) or []
        for fc in raw_function_calls:
            fc_name = getattr(fc, "name", None)
            if not fc_name:
                continue
            raw_args = getattr(fc, "args", None) or {}
            args = dict(raw_args) if isinstance(raw_args, dict) else {"value": raw_args}
            tool_calls.append(
                ToolCall(
                    id=str(getattr(fc, "id", None) or f"gemini-{uuid.uuid4().hex[:12]}"),
                    name=str(fc_name),
                    arguments=args,
                )
            )

        text_content = ""
        try:
            text_content = str(getattr(response, "text", None) or "")
        except Exception:
            text_content = ""

        usage_meta = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage_meta, "candidates_token_count", 0) or 0)
        raw_total = getattr(usage_meta, "total_token_count", None)
        total_tok = int(raw_total) if raw_total is not None else (in_tok + out_tok)

        finish_reason = "tool_calls" if tool_calls else "stop"

        return LLMResponse(
            provider=self.name,
            model=model,
            content=text_content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=total_tok,
                estimated_cost_usd=estimate_token_cost_usd(model, in_tok, out_tok),
            ),
            latency_ms=elapsed_ms,
        )
