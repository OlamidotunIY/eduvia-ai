from pydantic import BaseModel, Field

from eduvia_ai.modules.mathematics.domain.models.math_step import MathStep


class MathSolveResult(BaseModel):
    """Deterministic mathematical solution with verified intermediate steps."""

    original_latex: str
    final_answer_latex: str
    steps: list[MathStep] = Field(default_factory=list)
    operation: str
    verified_by: str = "sympy"
