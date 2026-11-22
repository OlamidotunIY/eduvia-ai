from pydantic import BaseModel, Field


class GraphAnalysisRequest(BaseModel):
    """Input request for deterministic graph analysis and JSXGraph metadata."""

    expression: str = Field(min_length=1, max_length=500)
    variable: str = Field(default="x", min_length=1, max_length=8)
    x_min: float = -10.0
    x_max: float = 10.0
    y_min: float = -10.0
    y_max: float = 10.0
    tangent_at_x: float | None = None
