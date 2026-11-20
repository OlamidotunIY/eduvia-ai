from typing import Literal

from pydantic import BaseModel, Field

from eduvia_ai.shared.domain.models.tool_call import ToolCall

ChatRole = Literal["system", "user", "assistant", "tool"]


class ChatMessage(BaseModel):
    role: ChatRole
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
