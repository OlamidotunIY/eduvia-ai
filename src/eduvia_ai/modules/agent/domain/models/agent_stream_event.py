from typing import Any, Literal

from pydantic import BaseModel, Field

StreamEventType = Literal["status", "delta", "tool", "proposal", "ui_action", "done", "error"]


class AgentStreamEvent(BaseModel):
    event: StreamEventType
    data: dict[str, Any] = Field(default_factory=dict)
