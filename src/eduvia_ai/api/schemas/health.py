from typing import Literal

from pydantic import BaseModel, Field


class DependencyHealth(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    detail: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    env: str
    version: str = "0.2.0"
    dependencies: dict[str, DependencyHealth] = Field(default_factory=dict)
