from typing import Any

from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

from eduvia_ai.models.catalog import ModelCatalog


class TokenUsage(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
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

    input_tokens = int(usage_meta.get("input_tokens") or 0)
    output_tokens = int(usage_meta.get("output_tokens") or 0)
    reasoning_tokens = int(
        output_details.get("reasoning")
        or usage_meta.get("reasoning_tokens")
        or 0
    )
    total_tokens = int(usage_meta.get("total_tokens") or (input_tokens + output_tokens))

    model_name = (
        response_meta.get("model_name")
        or response_meta.get("model")
        or response_meta.get("model_id")
    )
    model_str = str(model_name) if model_name else None
    spec = catalog.get_by_id(model_str) if catalog is not None else None
    provider = spec.provider if spec is not None else response_meta.get("provider")
    provider_str = str(provider) if provider else None
    context_limit = spec.max_context_tokens if spec is not None else 128000

    cost_usd = 0.0
    if spec is not None:
        cost_usd = (input_tokens / 1_000_000) * spec.input_cost_per_1m + (
            output_tokens / 1_000_000
        ) * spec.output_cost_per_1m

    return (
        TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=total_tokens,
            context_limit=context_limit,
            estimated_cost_usd=round(cost_usd, 8),
        ),
        provider_str,
        model_str,
    )


def accumulate_usage(current: TokenUsage, delta: TokenUsage | None) -> TokenUsage:
    if delta is None:
        return current
    return TokenUsage(
        input_tokens=current.input_tokens + delta.input_tokens,
        output_tokens=current.output_tokens + delta.output_tokens,
        reasoning_tokens=current.reasoning_tokens + delta.reasoning_tokens,
        total_tokens=current.total_tokens + delta.total_tokens,
        context_limit=delta.context_limit or current.context_limit,
        estimated_cost_usd=round(current.estimated_cost_usd + delta.estimated_cost_usd, 8),
    )
