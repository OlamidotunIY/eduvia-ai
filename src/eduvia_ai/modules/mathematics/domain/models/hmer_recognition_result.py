from pydantic import BaseModel, Field


class HmerRecognitionResult(BaseModel):
    """Result of handwritten stroke-to-LaTeX mathematical recognition."""

    recognized_latex: str
    confidence: float = Field(ge=0.0, le=1.0)
    needs_teacher_confirmation: bool = True
