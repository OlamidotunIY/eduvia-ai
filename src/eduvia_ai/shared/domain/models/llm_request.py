from typing import Any, Literal

from pydantic import BaseModel, Field

from eduvia_ai.shared.domain.models.chat_message import ChatMessage
from eduvia_ai.shared.domain.models.model_catalog_entry import ModelTierLevel
from eduvia_ai.shared.domain.models.tool_definition import ToolDefinition


class LLMRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    tools: list[ToolDefinition] = Field(default_factory=list)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=1, le=16384)
    response_schema: dict[str, Any] | None = None
    model: str | None = None
    tier: ModelTierLevel = "medium"
    max_allowed_tier: ModelTierLevel = "high"
    require_tools: bool = False
    preferred_provider: Literal["gemini", "groq", "openai"] | None = None
