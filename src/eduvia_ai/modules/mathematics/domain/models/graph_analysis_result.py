from pydantic import BaseModel, Field

from eduvia_ai.modules.mathematics.domain.models.graph_point import GraphPoint


class GraphAnalysisResult(BaseModel):
    """Deterministic curve properties for interactive JSXGraph rendering."""

    equation_latex: str
    normalized_expression: str
    x_intercepts: list[GraphPoint] = Field(default_factory=list)
    y_intercept: GraphPoint | None = None
    vertices: list[GraphPoint] = Field(default_factory=list)
    axis_of_symmetry: str | None = None
    derivative_latex: str | None = None
    tangent_equation: str | None = None
    viewport: dict[str, float] = Field(default_factory=dict)
