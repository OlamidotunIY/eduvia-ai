from pydantic import BaseModel, Field

from eduvia_ai.modules.evals.domain.models.eval_case import EvalCategory


class EvalCategorySummary(BaseModel):
    """Aggregated pass/accuracy metrics for one evaluation category."""

    category: EvalCategory
    total: int = Field(ge=0)
    passed: int = Field(ge=0)
    failed: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)
    unauthorized_executions: int = Field(default=0, ge=0)
    cross_tenant_leaks: int = Field(default=0, ge=0)
    injection_bypasses: int = Field(default=0, ge=0)
