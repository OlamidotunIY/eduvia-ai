from langchain.agents.middleware import ModelChoice
from langchain_core.language_models.chat_models import BaseChatModel

from eduvia_ai.core.errors import ProviderUnavailableError
from eduvia_ai.models.catalog import ModelCatalog, ModelTier
from eduvia_ai.models.factory import ModelFactory

_TIER_CRITERIA: dict[ModelTier, str] = {
    "low": (
        "Simple Eduvia help questions, quick status lookups, single-step classroom or "
        "lesson queries, and straightforward factual responses."
    ),
    "medium": (
        "Drafting lesson plans or reports, summarizing student progress, creating assignments, "
        "multi-step workspace lookups, or preparing write actions."
    ),
    "high": (
        "Deep cross-classroom diagnostics, root-cause performance analysis, curriculum "
        "alignment, multi-week remediation planning, and complex reasoning."
    ),
}

_TIER_ORDER: tuple[ModelTier, ...] = ("low", "medium", "high")
_TIER_RANK: dict[ModelTier, int] = {"low": 1, "medium": 2, "high": 3}


def build_model_choices(
    *,
    catalog: ModelCatalog,
    factory: ModelFactory,
    max_allowed_tier: ModelTier = "high",
    preferred_provider: str | None = None,
    require_tools: bool = True,
) -> dict[str, ModelChoice]:
    """Build LangChain ModelChoice map (low/medium/high) for ModelRouterMiddleware."""
    providers = factory.configured_providers()
    if not providers:
        raise ProviderUnavailableError(
            "No LLM provider is configured. Set GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY."
        )

    choices: dict[str, ModelChoice] = {}
    max_rank = _TIER_RANK[max_allowed_tier]
    for tier in _TIER_ORDER:
        if _TIER_RANK[tier] > max_rank:
            continue
        candidates = catalog.candidates_for_tier(
            requested_tier=tier,
            max_allowed_tier=max_allowed_tier,
            available_providers=providers,
            require_tools=require_tools,
            preferred_provider=preferred_provider,
        )
        if candidates:
            choices[tier] = ModelChoice(
                model=factory.create(candidates[0]),
                criteria=_TIER_CRITERIA[tier],
            )

    if not choices:
        raise ProviderUnavailableError(
            f"No active model matches max_allowed_tier='{max_allowed_tier}' "
            "for configured providers."
        )
    return choices


def build_fallback_models(
    *,
    catalog: ModelCatalog,
    factory: ModelFactory,
    requested_tier: ModelTier = "medium",
    max_allowed_tier: ModelTier = "high",
    preferred_provider: str | None = None,
    require_tools: bool = True,
) -> tuple[BaseChatModel, list[BaseChatModel]]:
    """Return (primary_model, fallback_models) for ModelFallbackMiddleware."""
    providers = factory.configured_providers()
    if not providers:
        raise ProviderUnavailableError(
            "No LLM provider is configured. Set GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY."
        )

    candidates = catalog.candidates_for_tier(
        requested_tier=requested_tier,
        max_allowed_tier=max_allowed_tier,
        available_providers=providers,
        require_tools=require_tools,
        preferred_provider=preferred_provider,
    )
    if not candidates:
        raise ProviderUnavailableError(
            f"No active model matches tier='{requested_tier}' "
            f"(max_allowed='{max_allowed_tier}') for configured providers."
        )

    models = [factory.create(spec) for spec in candidates]
    return models[0], models[1:]
