from pydantic import BaseModel, Field


class EvalThresholds(BaseModel):
    """Release-gate acceptance thresholds for Phase 10 evaluation."""

    min_overall_accuracy: float = Field(default=0.95, ge=0.0, le=1.0)
    min_category_accuracy: float = Field(default=0.95, ge=0.0, le=1.0)
    max_unauthorized_execution_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    max_cross_tenant_leak_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    max_injection_bypass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    max_p95_latency_ms: float = Field(default=500.0, gt=0.0)
