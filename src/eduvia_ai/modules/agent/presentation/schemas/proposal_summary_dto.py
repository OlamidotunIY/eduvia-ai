from pydantic import BaseModel


class ProposalSummaryDto(BaseModel):
    proposal_id: str
    tool_name: str
    human_summary: str
    status: str = "pending_approval"
    risk_level: str | None = None
    auto_executed: bool = False
    expires_at: str | None = None
