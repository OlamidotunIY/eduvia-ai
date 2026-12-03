from typing import Any, Literal

from pydantic import BaseModel, Field

from eduvia_ai.models.catalog import ModelTier


class CitationDto(BaseModel):
    document_id: str
    title: str
    source_uri: str | None = None
    excerpt: str = ""


class ToolExecutionSummaryDto(BaseModel):
    tool_name: str
    status: str
    execution_id: str | None = None
    summary: str = ""


DecisionType = Literal["approve", "edit", "reject"]


def _default_decisions() -> list[DecisionType]:
    return ["approve", "edit", "reject"]


class InterruptSummaryDto(BaseModel):
    interrupt_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    human_summary: str
    risk_level: str | None = None
    allowed_decisions: list[DecisionType] = Field(default_factory=_default_decisions)


class UsageSummaryDto(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    context_limit: int = 128000
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0


class AgentTurnRequest(BaseModel):
    conversation_id: str = Field(min_length=1)
    message: str = Field(min_length=1, max_length=8000)
    input_mode: Literal["text", "voice"] = "text"
    effort: ModelTier = "medium"
    correlation_id: str | None = None
    max_allowed_tier: ModelTier = "high"
    preloaded_context: dict[str, Any] | None = None
    permitted_tools: list[dict[str, Any]] | None = None
    contexts: list[dict[str, Any]] = Field(default_factory=list)
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentResumeRequest(BaseModel):
    conversation_id: str = Field(min_length=1)
    decision: Literal["approve", "edit", "reject"]
    edited_arguments: dict[str, Any] | None = None
    feedback: str | None = None
    correlation_id: str | None = None
    max_allowed_tier: ModelTier = "high"
    permitted_tools: list[dict[str, Any]] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentTurnResponse(BaseModel):
    conversation_id: str
    assistant_message: str
    citations: list[CitationDto] = Field(default_factory=list)
    tool_executions_summary: list[ToolExecutionSummaryDto] = Field(default_factory=list)
    interrupts: list[InterruptSummaryDto] = Field(default_factory=list)
    interrupted: bool = False
    usage: UsageSummaryDto = Field(default_factory=UsageSummaryDto)
    provider: str | None = None
    model: str | None = None
    finish_reason: str = "stop"
    out_of_scope: bool = False
    summary_update: str | None = None
    correlation_id: str | None = None
