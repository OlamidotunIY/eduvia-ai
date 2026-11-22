from typing import Any

from pydantic import BaseModel, Field


class RecognizeMathRequest(BaseModel):
    """HTTP payload for stroke-to-LaTeX mathematical expression recognition."""

    strokes: list[dict[str, Any]] = Field(default_factory=list)
    hint_text: str | None = Field(default=None, max_length=500)
