from typing import Literal

from pydantic import BaseModel


class DependencyHealth(BaseModel):
    status: Literal["ok", "degraded", "unavailable", "not_configured"]
    detail: str | None = None
