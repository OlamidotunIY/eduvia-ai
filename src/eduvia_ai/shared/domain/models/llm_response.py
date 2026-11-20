from pydantic import BaseModel, Field

from eduvia_ai.shared.domain.models.token_usage import TokenUsage
from eduvia_ai.shared.domain.models.tool_call import ToolCall


class LLMResponse(BaseModel):
    provider: str
    model: str
    content: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str = "stop"
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: int = 0
