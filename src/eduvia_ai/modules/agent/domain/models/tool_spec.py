from typing import Any, Literal

from pydantic import BaseModel, Field

from eduvia_ai.shared.domain.models import ToolDefinition


class ToolSpec(BaseModel):
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameters_schema: dict[str, Any] = Field(default_factory=dict)
    mode: Literal["read", "write"] = "read"
    required_permission: str | None = None

    def to_llm_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters_schema=self.parameters_schema,
        )
