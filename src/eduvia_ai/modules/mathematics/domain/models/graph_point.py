from pydantic import BaseModel


class GraphPoint(BaseModel):
    """2D Cartesian coordinate computed by the deterministic math engine."""

    x: float
    y: float
