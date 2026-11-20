from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import APITimeoutError
from pydantic import SecretStr

from eduvia_ai.shared.domain.errors import ProviderTimeoutError, ProviderUnavailableError
from eduvia_ai.shared.domain.models import ChatMessage, LLMRequest, ToolDefinition
from eduvia_ai.shared.infrastructure.config import Settings
from eduvia_ai.shared.infrastructure.llm import (
    GeminiProvider,
    OpenAIProvider,
    ResilientLLMRouter,
    build_llm_router,
)


async def test_openai_provider_parses_tool_calls_and_usage() -> None:
    fake_completion = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_abc",
                            function=SimpleNamespace(
                                name="get_my_classrooms",
                                arguments='{"status": "active"}',
                            ),
                        )
                    ],
                ),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=25, total_tokens=125),
    )

    mock_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(return_value=fake_completion))
        )
    )

    provider = OpenAIProvider(api_key="test-key", default_model="gpt-4.1-mini", client=mock_client)
    resp = await provider.generate(
        LLMRequest(
            messages=[ChatMessage(role="user", content="List my classrooms")],
            tools=[
                ToolDefinition(
                    name="get_my_classrooms",
                    description="List teacher classrooms",
                    parameters_schema={"type": "object", "properties": {}},
                )
            ],
        )
    )

    assert resp.provider == "openai"
    assert resp.finish_reason == "tool_calls"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "get_my_classrooms"
    assert resp.tool_calls[0].arguments == {"status": "active"}
    assert resp.usage.total_tokens == 125
    assert resp.usage.estimated_cost_usd > 0


async def test_openai_provider_maps_timeout_to_provider_timeout_error() -> None:
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(side_effect=APITimeoutError(request=req)))
        )
    )
    provider = OpenAIProvider(api_key="test-key", timeout_seconds=5.0, client=mock_client)

    with pytest.raises(ProviderTimeoutError):
        await provider.generate(LLMRequest(messages=[ChatMessage(role="user", content="hi")]))


async def test_gemini_provider_parses_text_function_calls_and_usage() -> None:
    fake_response = SimpleNamespace(
        text="Here are your upcoming lessons.",
        function_calls=[
            SimpleNamespace(id="gem-call-1", name="get_my_lessons", args={"limit": 5})
        ],
        usage_metadata=SimpleNamespace(
            prompt_token_count=80,
            candidates_token_count=20,
            total_token_count=100,
        ),
    )
    mock_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(generate_content=AsyncMock(return_value=fake_response))
        )
    )

    provider = GeminiProvider(
        api_key="test-key", default_model="gemini-2.5-flash", client=mock_client
    )
    resp = await provider.generate(
        LLMRequest(
            messages=[
                ChatMessage(role="system", content="You help teachers."),
                ChatMessage(role="user", content="Show lessons"),
            ]
        )
    )

    assert resp.provider == "gemini"
    assert resp.content == "Here are your upcoming lessons."
    assert resp.tool_calls[0].name == "get_my_lessons"
    assert resp.tool_calls[0].arguments == {"limit": 5}
    assert resp.usage.total_tokens == 100


async def test_router_falls_back_on_primary_failure_and_respects_no_mock() -> None:
    failing_primary = AsyncMock()
    failing_primary.name = "openai"
    failing_primary.generate.side_effect = ProviderUnavailableError("OpenAI 503")

    healthy_fallback = AsyncMock()
    healthy_fallback.name = "gemini"
    healthy_fallback.generate.return_value = SimpleNamespace(
        provider="gemini",
        model="gemini-2.5-flash",
        content="Fallback answer",
        tool_calls=[],
        finish_reason="stop",
        usage=SimpleNamespace(
            input_tokens=5, output_tokens=3, total_tokens=8, estimated_cost_usd=0.0
        ),
        latency_ms=10,
    )

    router = ResilientLLMRouter(primary=failing_primary, fallback=healthy_fallback)
    resp = await router.generate(LLMRequest(messages=[ChatMessage(role="user", content="Hello")]))
    assert resp.provider == "gemini"
    assert resp.content == "Fallback answer"

    no_mock_settings = Settings(
        app_env="development",
        allow_mock_llm=False,
        openai_api_key=None,
        gemini_api_key=None,
    )
    empty_router = build_llm_router(no_mock_settings)
    assert empty_router.configured_provider_names() == []
    with pytest.raises(ProviderUnavailableError):
        await empty_router.generate(
            LLMRequest(messages=[ChatMessage(role="user", content="Hello")])
        )


async def test_circuit_breaker_skips_open_primary() -> None:
    failing_primary = AsyncMock()
    failing_primary.name = "openai"
    failing_primary.generate.side_effect = ProviderUnavailableError("down")

    fallback = AsyncMock()
    fallback.name = "gemini"
    fallback.generate.return_value = SimpleNamespace(provider="gemini", content="ok")

    router = ResilientLLMRouter(primary=failing_primary, fallback=fallback)
    for _ in range(3):
        await router.generate(LLMRequest(messages=[ChatMessage(role="user", content="hi")]))

    assert failing_primary.generate.await_count == 3
    await router.generate(LLMRequest(messages=[ChatMessage(role="user", content="hi again")]))
    assert failing_primary.generate.await_count == 3
    assert fallback.generate.await_count == 4


def test_build_llm_router_selects_configured_keys() -> None:
    cfg = Settings(
        app_env="test",
        openai_api_key=SecretStr("sk-test"),
        gemini_api_key=SecretStr("gem-test"),
        default_llm_provider="openai",
        fallback_llm_provider="gemini",
        allow_mock_llm=False,
    )
    router = build_llm_router(cfg)
    assert router.configured_provider_names() == ["openai", "gemini"]
