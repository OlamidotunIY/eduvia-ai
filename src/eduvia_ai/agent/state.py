from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from eduvia_ai.integrations.teacher_context import TeacherContextClaims
from eduvia_ai.models.catalog import EffortSelection, ModelTier
from eduvia_ai.models.pricing import TokenUsage
from eduvia_ai.tools.schemas import Citation, InterruptSummary, ToolExecutionSummary


class AgentTurnInput(BaseModel):
    """Input payload for starting a new Teacher AI Agent turn."""

    conversation_id: str = Field(min_length=1)
    message: str = Field(min_length=1, max_length=8000)
    input_mode: Literal["text", "voice"] = "text"
    effort: EffortSelection = "low"
    teacher_context: TeacherContextClaims
    raw_teacher_context_token: str | None = None
    correlation_id: str | None = None
    max_allowed_tier: ModelTier = "high"
    preloaded_context: dict[str, Any] | None = None
    permitted_tools: list[dict[str, Any]] | None = None
    contexts: list[dict[str, Any]] = Field(default_factory=list)
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentResumeInput(BaseModel):
    """Input payload for resuming a paused LangGraph HITL interrupt."""

    conversation_id: str = Field(min_length=1)
    decision: Literal["approve", "edit", "reject"]
    edited_arguments: dict[str, Any] | None = None
    feedback: str | None = None
    teacher_context: TeacherContextClaims
    raw_teacher_context_token: str | None = None
    correlation_id: str | None = None
    max_allowed_tier: ModelTier = "high"
    permitted_tools: list[dict[str, Any]] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentTurnResult(BaseModel):
    """Final or interrupted result returned by a Teacher AI Agent turn."""

    conversation_id: str
    assistant_message: str = ""
    citations: list[Citation] = Field(default_factory=list)
    tool_executions_summary: list[ToolExecutionSummary] = Field(default_factory=list)
    interrupts: list[InterruptSummary] = Field(default_factory=list)
    interrupted: bool = False
    usage: TokenUsage = Field(default_factory=TokenUsage)
    provider: str | None = None
    model: str | None = None
    finish_reason: str = "stop"
    out_of_scope: bool = False
    summary_update: str | None = None
    latency_ms: int = 0
    correlation_id: str | None = None


class AgentStreamEvent(BaseModel):
    event: str
    data: dict[str, Any]


@dataclass
class AgentTurnDependencies:
    """Non-serializable per-turn dependencies passed via LangGraph RunnableConfig."""

    teacher_context: TeacherContextClaims
    raw_teacher_context_token: str | None
    correlation_id: str | None
    max_allowed_tier: ModelTier
    effort: EffortSelection = "low"
    preloaded_context: dict[str, Any] | None = None
    permitted_tools: list[dict[str, Any]] | None = None
    contexts: list[dict[str, Any]] = field(default_factory=list)
    attachments: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class EduviaAgentState(TypedDict, total=False):
    """LangGraph StateGraph state for an Eduvia Teacher AI turn."""

    messages: Annotated[list[AnyMessage], add_messages]
    conversation_id: str
    user_message: str
    input_mode: Literal["text", "voice"]
    out_of_scope: bool
    finish_reason: str
    citations: list[dict[str, Any]]
    tool_summaries: list[dict[str, Any]]
    ui_actions: list[dict[str, Any]]
    provider: str | None
    model: str | None
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    context_tokens: int
    context_limit: int
    estimated_cost_usd: float
    summary_update: str | None
    started_at: float
    latency_ms: int
