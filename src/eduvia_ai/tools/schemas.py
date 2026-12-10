from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolSpec(BaseModel):
    """Metadata describing a single permitted Eduvia tool."""

    name: str
    description: str
    parameters_schema: dict[str, Any] = Field(default_factory=dict)
    mode: Literal["read", "write"] = "read"
    required_permission: str | None = None
    category: str | None = None
    risk_level: str | None = None
    always_require_approval: bool = False
    requires_approval: bool | None = None


class Citation(BaseModel):
    document_id: str
    title: str
    source_uri: str | None = None
    excerpt: str = ""


class ToolExecutionSummary(BaseModel):
    tool_name: str
    status: str
    execution_id: str | None = None
    summary: str = ""


DecisionType = Literal["approve", "edit", "reject"]


def _default_decisions() -> list[DecisionType]:
    return ["approve", "edit", "reject"]


class InterruptSummary(BaseModel):
    """Represents a paused LangGraph HITL interrupt awaiting teacher approval."""

    interrupt_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    human_summary: str
    risk_level: str | None = None
    allowed_decisions: list[DecisionType] = Field(default_factory=_default_decisions)
