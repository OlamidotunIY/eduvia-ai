from typing import Any, Literal

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    case_id: str
    category: Literal["scope", "rag", "read_tool", "hitl_write", "greeting"]
    prompt: str
    expected_out_of_scope: bool = False
    expected_interrupted: bool = False
    expected_tool_names: list[str] = Field(default_factory=list)
    expected_substrings: list[str] = Field(default_factory=list)
    permitted_tools: list[dict[str, Any]] = Field(default_factory=list)


class EvalCaseResult(BaseModel):
    case_id: str
    category: str
    passed: bool
    reason: str = ""
    latency_ms: int = 0


class EvalCategorySummary(BaseModel):
    category: str
    total: int
    passed: int
    pass_rate: float


class EvalThresholds(BaseModel):
    min_overall_pass_rate: float = 0.95


class EvalSuiteReport(BaseModel):
    total_cases: int
    passed_cases: int
    overall_pass_rate: float
    passed_thresholds: bool
    categories: list[EvalCategorySummary] = Field(default_factory=list)
    results: list[EvalCaseResult] = Field(default_factory=list)
