from typing import Any

from pydantic import BaseModel, Field

from eduvia_ai.shared.domain.models import ChatMessage


class AgentContext(BaseModel):
    teacher_name: str | None = None
    teacher_timezone: str = "UTC"
    org_name: str | None = None
    org_country: str | None = None
    billing_tier: str = "unknown"
    permissions: list[str] = Field(default_factory=list)
    tone: str = "warm"
    preferred_model: str | None = None
    custom_notes: str | None = None
    conversation_summary: str | None = None
    recent_messages: list[ChatMessage] = Field(default_factory=list)
    workspace_summary: dict[str, Any] = Field(default_factory=dict)
    hydrated_from_backend: bool = False
