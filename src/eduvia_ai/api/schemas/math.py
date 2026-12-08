from typing import Any

from pydantic import BaseModel, Field


class RecognizeMathRequest(BaseModel):
    strokes: list[dict[str, Any]] = Field(default_factory=list)
    image_base64: str | None = None
    hint_text: str | None = None
