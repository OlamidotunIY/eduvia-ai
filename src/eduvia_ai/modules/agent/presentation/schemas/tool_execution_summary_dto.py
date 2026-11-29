from pydantic import BaseModel


class ToolExecutionSummaryDto(BaseModel):
    tool_name: str
    status: str
    execution_id: str | None = None
    summary: str | None = None
