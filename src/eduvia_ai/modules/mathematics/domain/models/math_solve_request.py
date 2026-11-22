from typing import Literal

from pydantic import BaseModel, Field

MathOperation = Literal[
    "solve",
    "simplify",
    "factor",
    "expand",
    "differentiate",
    "integrate",
    "stats",
]
MathDisplayMode = Literal["answer_only", "full_working", "step_reveal"]


class MathSolveRequest(BaseModel):
    """Input request for deterministic SymPy mathematical solving."""

    expression: str = Field(min_length=1, max_length=1000)
    operation: MathOperation = "solve"
    variable: str = Field(default="x", min_length=1, max_length=8)
    display_mode: MathDisplayMode = "full_working"
