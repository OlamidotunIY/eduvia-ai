from pydantic import BaseModel, Field


class MathStep(BaseModel):
    """Single deterministic transformation step in a mathematical solution."""

    step_number: int = Field(ge=1)
    expression_latex: str = Field(min_length=1)
    rule_applied: str | None = None
    explanation: str | None = None
