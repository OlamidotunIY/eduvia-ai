from typing import Literal

from pydantic import BaseModel, Field

ModelTierLevel = Literal["low", "medium", "high"]
ModelCostTier = Literal["free", "paid"]
ProviderName = Literal["gemini", "groq", "openai"]


class ModelCatalogEntry(BaseModel):
    id: str = Field(min_length=1)
    provider: ProviderName
    tier: ModelTierLevel
    cost_tier: ModelCostTier
    priority: int = Field(default=10, ge=1)
    enabled: bool = True
    supports_tools: bool = True
    max_context_tokens: int = Field(default=128000, ge=1024)
    max_output_tokens: int = Field(default=1024, ge=128)
    input_cost_per_1m: float = Field(default=0.5, ge=0.0)
    output_cost_per_1m: float = Field(default=1.5, ge=0.0)
