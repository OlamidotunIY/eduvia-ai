from pydantic import BaseModel, Field


class TurnBudget(BaseModel):
    max_steps: int = Field(default=6, ge=1, le=20)
    max_tool_calls: int = Field(default=10, ge=1, le=30)
    max_duration_seconds: float = Field(default=120.0, gt=1.0, le=300.0)
    max_tokens_per_turn: int = Field(default=12000, ge=256, le=200000)
