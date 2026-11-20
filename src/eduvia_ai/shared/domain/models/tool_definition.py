from typing import Any

from pydantic import BaseModel, Field


class ToolDefinition(BaseModel):
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameters_schema: dict[str, Any] = Field(default_factory=dict)
