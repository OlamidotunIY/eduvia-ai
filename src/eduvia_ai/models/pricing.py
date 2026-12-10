from typing import Any

from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

from eduvia_ai.models.catalog import ModelCatalog


EFFECTIVE_SESSION_CONTEXT_CAP = 128000


class TokenUsage(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    context_tokens: int = Field(default=0, ge=0)
    context_limit: int = Field(default=128000, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


def extract_message_usage(
    message: AIMessage,
    *,
    catalog: ModelCatalog | None = None,
) -> tuple[TokenUsage, str | None, str | None]:
    """Extract token usage, estimated cost, provider, and model name from a LangChain AIMessage."""
    usage_meta: dict[str, Any] = dict(getattr(message, "usage_metadata", None) or {})
    response_meta: dict[str, Any] = dict(getattr(message, "response_metadata", None) or {})
    output_details = dict(usage_meta.get("output_token_details") or {})
    input_details = dict(usage_meta.get("input_token_details") or {})

    input_tokens = int(usage_meta.get("input_tokens") or 0)
    output_tokens = int(usage_meta.get("output_tokens") or 0)
    cached_input_tokens = int(input_details.get("cache_read") or 0)
    reasoning_tokens = int(
        output_details.get("reasoning")
        or usage_meta.get("reasoning_tokens")
        or 0
    )
    total_tokens = int(usage_meta.get("total_tokens") or (input_tokens + output_tokens))
    context_tokens = input_tokens + output_tokens

    model_name = (
        response_meta.get("model_name")
        or response_meta.get("model")
        or response_meta.get("model_id")
    )
    model_str = str(model_name) if model_name else None
    spec = catalog.get_by_id(model_str) if catalog is not None else None
    provider = spec.provider if spec is not None else response_meta.get("provider")
    provider_str = str(provider) if provider else None
    raw_limit = spec.max_context_tokens if spec is not None else EFFECTIVE_SESSION_CONTEXT_CAP
    context_limit = min(raw_limit, EFFECTIVE_SESSION_CONTEXT_CAP)

    cost_usd = 0.0
    if spec is not None:
        uncached_input = max(input_tokens - cached_input_tokens, 0)
        effective_input = uncached_input + int(cached_input_tokens * 0.1)
        cost_usd = (effective_input / 1_000_000) * spec.input_cost_per_1m + (
            output_tokens / 1_000_000
        ) * spec.output_cost_per_1m

    return (
        TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=total_tokens,
            context_tokens=context_tokens,
            context_limit=context_limit,
            estimated_cost_usd=round(cost_usd, 8),
        ),
        provider_str,
        model_str,
    )


def accumulate_usage(current: TokenUsage, delta: TokenUsage | None) -> TokenUsage:
    if delta is None:
        return current
    # Multi-step tool loops re-send the same conversation prefix on every internal step.
    # Use peak input_tokens across the turn (rather than summing the repeated prefix N times)
    # for fair quota billing, and use the latest step's context_tokens for true context occupancy.
    peak_input = max(current.input_tokens, delta.input_tokens)
    total_output = current.output_tokens + delta.output_tokens
    total_reasoning = current.reasoning_tokens + delta.reasoning_tokens
    latest_context = delta.context_tokens if delta.context_tokens > 0 else current.context_tokens
    return TokenUsage(
        input_tokens=peak_input,
        output_tokens=total_output,
        reasoning_tokens=total_reasoning,
        total_tokens=peak_input + total_output,
        context_tokens=latest_context,
        context_limit=delta.context_limit or current.context_limit,
        estimated_cost_usd=round(current.estimated_cost_usd + delta.estimated_cost_usd, 8),
    )
