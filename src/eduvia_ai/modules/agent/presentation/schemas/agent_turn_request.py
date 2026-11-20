from typing import Any, Literal

from pydantic import BaseModel, Field


class AgentTurnRequest(BaseModel):
    conversation_id: str = Field(min_length=1)
    message: str = Field(min_length=1, max_length=8000)
    input_mode: Literal["text", "voice"] = "text"
    correlation_id: str | None = None
    model_override: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
