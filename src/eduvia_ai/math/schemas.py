from typing import Literal

from pydantic import BaseModel, Field


class MathStep(BaseModel):
    step_number: int = Field(ge=1)
    expression_latex: str
    rule_applied: str


class MathSolveRequest(BaseModel):
    expression: str = Field(min_length=1, max_length=500)
    variable: str = Field(default="x", min_length=1, max_length=8)
    operation: Literal[
        "solve",
        "simplify",
        "factor",
        "expand",
        "differentiate",
        "integrate",
        "stats",
    ] = "solve"
    display_mode: Literal["step_by_step", "answer_only"] = "step_by_step"


class MathSolveResult(BaseModel):
    original_latex: str
    final_answer_latex: str
    steps: list[MathStep] = Field(default_factory=list)
    operation: str = "solve"


class GraphPoint(BaseModel):
    x: float
    y: float


class GraphAnalysisRequest(BaseModel):
    expression: str = Field(min_length=1, max_length=500)
    variable: str = Field(default="x", min_length=1, max_length=8)
    x_min: float = -10.0
    x_max: float = 10.0
    y_min: float = -10.0
    y_max: float = 10.0
    tangent_at_x: float | None = None


class GraphAnalysisResult(BaseModel):
    equation_latex: str
    normalized_expression: str
    x_intercepts: list[GraphPoint] = Field(default_factory=list)
    y_intercept: GraphPoint | None = None
    vertices: list[GraphPoint] = Field(default_factory=list)
    axis_of_symmetry: str | None = None
    derivative_latex: str = ""
    tangent_equation: str | None = None
    viewport: dict[str, float] = Field(default_factory=dict)


class HmerRecognitionResult(BaseModel):
    recognized_latex: str
    category: Literal[
        "math", "chemistry", "physics", "english", "diagram", "unknown"
    ] = "unknown"
    can_plot_graph: bool = False
    suggested_operations: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    needs_teacher_confirmation: bool = True
