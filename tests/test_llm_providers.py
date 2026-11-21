from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pydantic import SecretStr

from eduvia_ai.shared.domain.errors import ProviderTimeoutError, ProviderUnavailableError
from eduvia_ai.shared.domain.models import ChatMessage, LLMRequest, ToolDefinition
from eduvia_ai.shared.infrastructure.config import Settings
from eduvia_ai.shared.infrastructure.llm import (
    GeminiProvider,
    GroqProvider,
    OpenAIProvider,
    ResilientLLMRouter,
    build_llm_router,
)


async def test_gemini_provider_parses_tool_calls_and_usage() -> None:
    fake_ai = AIMessage(
        content="Here are your upcoming lessons.",
        tool_calls=[
            {
                "id": "gem-call-1",
                "name": "get_my_lessons",
                "args": {"limit": 5},
                "type": "tool_call",
            }
        ],
        usage_metadata={"input_tokens": 80, "output_tokens": 20, "total_tokens": 100},
    )
    fake_model = GenericFakeChatModel(messages=iter([fake_ai]))
    # bind_tools is called when tools are passed; wrap bind_tools cleanly
    fake_model_with_tools = SimpleNamespace(
        bind_tools=lambda _schemas: SimpleNamespace(ainvoke=AsyncMock(return_value=fake_ai)),
        ainvoke=AsyncMock(return_value=fake_ai),
        astream=fake_model.astream,
    )

    provider = GeminiProvider(
        api_key="gem-test-key",
        default_model="gemini-2.5-flash",
        chat_model=fake_model_with_tools,  # type: ignore[arg-type]
    )
    resp = await provider.generate(
        LLMRequest(
            messages=[
                ChatMessage(role="system", content="You help teachers."),
                ChatMessage(role="user", content="Show lessons"),
            ],
            tools=[
                ToolDefinition(
                    name="get_my_lessons",
                    description="List upcoming lessons",
                    parameters_schema={"type": "object", "properties": {}},
                )
            ],
        )
    )

    assert resp.provider == "gemini"
    assert resp.model == "gemini-2.5-flash"
    assert resp.finish_reason == "tool_calls"
    assert resp.content == "Here are your upcoming lessons."
    assert resp.tool_calls[0].name == "get_my_lessons"
    assert resp.tool_calls[0].arguments == {"limit": 5}
    assert resp.usage.total_tokens == 100
    assert resp.usage.estimated_cost_usd > 0


async def test_groq_provider_parses_response_and_streams() -> None:
    fake_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="Algebra class average is 86%.",
                    usage_metadata={
                        "input_tokens": 50,
                        "output_tokens": 15,
                        "total_tokens": 65,
                    },
                ),
                AIMessage(content="Streamed Groq summary"),
            ]
        )
    )

    provider = GroqProvider(
        api_key="gsk-test-key",
        default_model="llama-3.3-70b-versatile",
        chat_model=fake_model,
    )
    resp = await provider.generate(
        LLMRequest(messages=[ChatMessage(role="user", content="Summarize Algebra")])
    )
    assert resp.provider == "groq"
    assert resp.model == "llama-3.3-70b-versatile"
    assert resp.content == "Algebra class average is 86%."
    assert resp.usage.total_tokens == 65
    assert resp.usage.estimated_cost_usd > 0

    chunks = [
        chunk
        async for chunk in provider.stream(
            LLMRequest(messages=[ChatMessage(role="user", content="Stream reply")])
        )
    ]
    assert "".join(c.delta_text for c in chunks if not c.is_final) == "Streamed Groq summary"
    assert chunks[-1].is_final is True


async def test_openai_provider_maps_timeout_to_provider_timeout_error() -> None:
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_model = SimpleNamespace(
        ainvoke=AsyncMock(side_effect=httpx.ReadTimeout("timeout", request=req)),
    )
    provider = OpenAIProvider(
        api_key="sk-test-key",
        timeout_seconds=5.0,
        chat_model=mock_model,  # type: ignore[arg-type]
    )

    with pytest.raises(ProviderTimeoutError):
        await provider.generate(LLMRequest(messages=[ChatMessage(role="user", content="hi")]))


async def test_router_falls_back_from_gemini_to_groq_and_respects_no_mock() -> None:
    failing_primary = AsyncMock()
    failing_primary.name = "gemini"
    failing_primary.generate.side_effect = ProviderUnavailableError("Gemini 503")

    healthy_fallback = AsyncMock()
    healthy_fallback.name = "groq"
    healthy_fallback.generate.return_value = SimpleNamespace(
        provider="groq",
        model="llama-3.3-70b-versatile",
        content="Fallback answer from Groq",
        tool_calls=[],
        finish_reason="stop",
        usage=SimpleNamespace(
            input_tokens=5, output_tokens=3, total_tokens=8, estimated_cost_usd=0.0
        ),
        latency_ms=10,
    )

    router = ResilientLLMRouter(primary=failing_primary, fallback=healthy_fallback)
    resp = await router.generate(LLMRequest(messages=[ChatMessage(role="user", content="Hello")]))
    assert resp.provider == "groq"
    assert resp.content == "Fallback answer from Groq"

    no_mock_settings = Settings(
        app_env="development",
        allow_mock_llm=False,
        gemini_api_key=None,
        groq_api_key=None,
        openai_api_key=None,
    )
    empty_router = build_llm_router(no_mock_settings)
    assert empty_router.configured_provider_names() == []
    with pytest.raises(ProviderUnavailableError):
        await empty_router.generate(
            LLMRequest(messages=[ChatMessage(role="user", content="Hello")])
        )


async def test_circuit_breaker_skips_open_primary() -> None:
    failing_primary = AsyncMock()
    failing_primary.name = "gemini"
    failing_primary.generate.side_effect = ProviderUnavailableError("down")

    fallback = AsyncMock()
    fallback.name = "groq"
    fallback.generate.return_value = SimpleNamespace(provider="groq", content="ok")

    router = ResilientLLMRouter(primary=failing_primary, fallback=fallback)
    for _ in range(3):
        await router.generate(LLMRequest(messages=[ChatMessage(role="user", content="hi")]))

    assert failing_primary.generate.await_count == 3
    await router.generate(LLMRequest(messages=[ChatMessage(role="user", content="hi again")]))
    assert failing_primary.generate.await_count == 3
    assert fallback.generate.await_count == 4


def test_build_llm_router_prefers_gemini_and_groq_by_default() -> None:
    cfg = Settings(
        app_env="test",
        gemini_api_key=SecretStr("gem-test"),
        groq_api_key=SecretStr("gsk-test"),
        openai_api_key=SecretStr("sk-test"),
        allow_mock_llm=False,
    )
    router = build_llm_router(cfg)
    assert cfg.default_llm_provider == "gemini"
    assert cfg.fallback_llm_provider == "groq"
    assert router.configured_provider_names() == ["gemini", "groq", "openai"]


async def test_langchain_adapter_supports_response_schema_structured_output() -> None:
    structured_model = SimpleNamespace(
        with_structured_output=lambda _schema, include_raw=True: SimpleNamespace(
            ainvoke=AsyncMock(
                return_value={
                    "raw": AIMessage(
                        content="",
                        usage_metadata={
                            "input_tokens": 20,
                            "output_tokens": 10,
                            "total_tokens": 30,
                        },
                    ),
                    "parsed": {"summary": "Algebra quiz scores improved", "topics": ["Linear"]},
                }
            )
        )
    )

    provider = GeminiProvider(
        api_key="gem-test-key",
        default_model="gemini-2.5-flash",
        chat_model=structured_model,  # type: ignore[arg-type]
    )
    resp = await provider.generate(
        LLMRequest(
            messages=[ChatMessage(role="user", content="Return JSON summary")],
            response_schema={"type": "object", "properties": {"summary": {"type": "string"}}},
        )
    )
    assert '"Algebra quiz scores improved"' in resp.content
    assert resp.usage.total_tokens == 30


async def test_router_stream_falls_back_before_first_chunk() -> None:
    class _FailingStreamProvider:
        name = "gemini"

        async def stream(self, _request: LLMRequest):
            raise ProviderUnavailableError("stream init failed")
            yield  # pragma: no cover

    class _WorkingStreamProvider:
        name = "groq"

        async def stream(self, _request: LLMRequest):
            from eduvia_ai.shared.domain.models import StreamChunk

            yield StreamChunk(delta_text="Recovered ", provider="groq")
            yield StreamChunk(delta_text="", is_final=True, provider="groq")

    router = ResilientLLMRouter(
        primary=_FailingStreamProvider(),  # type: ignore[arg-type]
        fallback=_WorkingStreamProvider(),  # type: ignore[arg-type]
    )
    req = LLMRequest(messages=[ChatMessage(role="user", content="hi")])
    chunks = [c async for c in router.stream(req)]
    assert chunks[0].delta_text == "Recovered "
