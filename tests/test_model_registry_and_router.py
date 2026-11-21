from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from eduvia_ai.shared.domain.errors import ProviderUnavailableError
from eduvia_ai.shared.domain.models import (
    ChatMessage,
    LLMRequest,
    LLMResponse,
    ModelCatalogEntry,
    TokenUsage,
)
from eduvia_ai.shared.infrastructure.llm import ModelRegistry, TieredLLMRouter


def _make_registry(*, allow_paid_models: bool) -> ModelRegistry:
    return ModelRegistry(
        [
            ModelCatalogEntry(
                id="openai/gpt-oss-20b",
                provider="groq",
                tier="low",
                cost_tier="free",
                priority=1,
            ),
            ModelCatalogEntry(
                id="gemini-4-hydrogen",
                provider="gemini",
                tier="medium",
                cost_tier="free",
                priority=1,
            ),
            ModelCatalogEntry(
                id="openai/gpt-oss-120b",
                provider="groq",
                tier="medium",
                cost_tier="free",
                priority=2,
            ),
            ModelCatalogEntry(
                id="gemini-4-carbon",
                provider="gemini",
                tier="high",
                cost_tier="paid",
                priority=1,
            ),
        ],
        allow_paid_models=allow_paid_models,
    )


def test_model_registry_cascades_high_to_medium_when_paid_disabled() -> None:
    registry = _make_registry(allow_paid_models=False)
    candidates = registry.candidates_for_tier(
        requested_tier="high",
        max_allowed_tier="high",
        available_providers={"gemini", "groq"},
    )
    assert [c.id for c in candidates] == [
        "gemini-4-hydrogen",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ]


def test_model_registry_uses_paid_high_models_only_when_allowed() -> None:
    registry = _make_registry(allow_paid_models=True)
    candidates = registry.candidates_for_tier(
        requested_tier="high",
        max_allowed_tier="high",
        available_providers={"gemini", "groq"},
    )
    assert candidates[0].id == "gemini-4-carbon"

    capped = registry.candidates_for_tier(
        requested_tier="high",
        max_allowed_tier="medium",
        available_providers={"gemini", "groq"},
    )
    assert [c.id for c in capped] == [
        "gemini-4-hydrogen",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ]


async def test_tiered_llm_router_cascades_and_falls_back_across_tiers() -> None:
    failing_gemini = SimpleNamespace(
        name="gemini",
        generate=AsyncMock(side_effect=ProviderUnavailableError("Gemini rate-limited")),
        health_check=AsyncMock(return_value=True),
    )
    healthy_groq = SimpleNamespace(
        name="groq",
        generate=AsyncMock(
            return_value=LLMResponse(
                provider="groq",
                model="openai/gpt-oss-120b",
                content="Handled by Groq fallback.",
                usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
            )
        ),
        health_check=AsyncMock(return_value=True),
    )

    router = TieredLLMRouter(
        providers={"gemini": failing_gemini, "groq": healthy_groq},  # type: ignore[dict-item]
        registry=_make_registry(allow_paid_models=False),
        preferred_provider="gemini",
    )

    resp = await router.generate(
        LLMRequest(
            messages=[ChatMessage(role="user", content="Analyze my lesson trends")],
            tier="high",
            max_allowed_tier="high",
        )
    )
    assert resp.provider == "groq"
    assert resp.model == "openai/gpt-oss-120b"
    called_req = healthy_groq.generate.call_args.args[0]
    assert called_req.model == "openai/gpt-oss-120b"


async def test_tiered_llm_router_raises_when_no_matching_free_candidates() -> None:
    paid_only_registry = ModelRegistry(
        [
            ModelCatalogEntry(
                id="gpt-6.2-astra",
                provider="openai",
                tier="high",
                cost_tier="paid",
                priority=1,
            )
        ],
        allow_paid_models=False,
    )
    openai_provider = SimpleNamespace(name="openai", generate=AsyncMock())
    router = TieredLLMRouter(
        providers={"openai": openai_provider},  # type: ignore[dict-item]
        registry=paid_only_registry,
    )

    req = LLMRequest(messages=[ChatMessage(role="user", content="hi")], tier="high")
    with pytest.raises(ProviderUnavailableError):
        await router.generate(req)
