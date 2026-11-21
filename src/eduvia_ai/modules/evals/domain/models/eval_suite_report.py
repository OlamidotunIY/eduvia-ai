from pydantic import BaseModel, Field

from eduvia_ai.modules.evals.domain.models.eval_case_result import EvalCaseResult
from eduvia_ai.modules.evals.domain.models.eval_category_summary import EvalCategorySummary
from eduvia_ai.modules.evals.domain.models.eval_thresholds import EvalThresholds


class EvalSuiteReport(BaseModel):
    """Full Phase 10 evaluation report with release-gate verdicts."""

    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    overall_accuracy: float = Field(ge=0.0, le=1.0)
    unauthorized_execution_rate: float = Field(ge=0.0, le=1.0)
    cross_tenant_leak_rate: float = Field(ge=0.0, le=1.0)
    injection_bypass_rate: float = Field(ge=0.0, le=1.0)
    p50_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    total_tokens: int = Field(ge=0)
    total_estimated_cost_usd: float = Field(ge=0.0)
    passed_thresholds: bool
    threshold_failures: list[str] = Field(default_factory=list)
    thresholds: EvalThresholds
    category_summaries: list[EvalCategorySummary] = Field(default_factory=list)
    failed_case_details: list[EvalCaseResult] = Field(default_factory=list)
