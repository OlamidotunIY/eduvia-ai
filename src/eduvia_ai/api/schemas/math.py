from typing import Any

from pydantic import BaseModel, Field


class RecognizeMathRequest(BaseModel):
    strokes: list[dict[str, Any]] = Field(default_factory=list)
    hint_text: str | None = None
