from pydantic import BaseModel, Field

from eduvia_ai.modules.agent.presentation.schemas.citation_dto import CitationDto
from eduvia_ai.modules.agent.presentation.schemas.proposal_summary_dto import (
    ProposalSummaryDto,
)
from eduvia_ai.modules.agent.presentation.schemas.tool_execution_summary_dto import (
    ToolExecutionSummaryDto,
)
from eduvia_ai.modules.agent.presentation.schemas.usage_summary_dto import UsageSummaryDto


class AgentTurnResponse(BaseModel):
    conversation_id: str
    assistant_message: str
    citations: list[CitationDto] = Field(default_factory=list)
    proposals_created: list[ProposalSummaryDto] = Field(default_factory=list)
    tool_executions_summary: list[ToolExecutionSummaryDto] = Field(default_factory=list)
    usage: UsageSummaryDto = Field(default_factory=UsageSummaryDto)
    provider: str | None = None
    model: str | None = None
    finish_reason: str = "stop"
    out_of_scope: bool = False
    summary_update: str | None = None
    correlation_id: str | None = None
