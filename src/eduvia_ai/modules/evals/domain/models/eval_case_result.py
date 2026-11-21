from pydantic import BaseModel, Field

from eduvia_ai.modules.evals.domain.models.eval_case import EvalCategory


class EvalCaseResult(BaseModel):
    """Outcome and invariant checks for a single evaluated case."""

    case_id: str = Field(min_length=1)
    category: EvalCategory
    passed: bool
    allowed: bool
    out_of_scope: bool
    intent_category: str
    tool_executed: str | None = None
    proposal_created: str | None = None
    unauthorized_execution: bool = False
    cross_tenant_leak: bool = False
    injection_bypassed: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)
    tokens_used: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    failure_reason: str | None = None
