from pydantic import BaseModel, Field

from eduvia_ai.shared.domain.models.token_usage import TokenUsage
from eduvia_ai.shared.domain.models.tool_call import ToolCall


class StreamChunk(BaseModel):
    delta_text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage | None = None
    is_final: bool = False
