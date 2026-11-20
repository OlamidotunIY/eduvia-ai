from typing import Literal

from pydantic import BaseModel, Field

from eduvia_ai.shared.presentation.http.schemas.dependency_health import DependencyHealth


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str = "eduvia-ai"
    environment: str
    configured_llm_providers: list[str] = Field(default_factory=list)
    dependencies: dict[str, DependencyHealth] = Field(default_factory=dict)
