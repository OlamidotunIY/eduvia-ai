from typing import Any, Literal

from pydantic import BaseModel, Field

from eduvia_ai.shared.domain.models import TeacherContextClaims


class AgentTurnInput(BaseModel):
    conversation_id: str = Field(min_length=1)
    message: str = Field(min_length=1, max_length=8000)
    input_mode: Literal["text", "voice"] = "text"
    teacher_context: TeacherContextClaims
    raw_teacher_context_token: str | None = None
    correlation_id: str | None = None
    model_override: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
