from pydantic import BaseModel, Field

from eduvia_ai.shared.domain.models import ModelTierLevel


class PromptEvaluation(BaseModel):
    tier: ModelTierLevel
    score: int = Field(ge=0, le=100)
    trivial_greeting: bool = False
    attach_tools: bool = True
    max_output_tokens: int = Field(default=1024, ge=64, le=4096)
    reasons: list[str] = Field(default_factory=list)
