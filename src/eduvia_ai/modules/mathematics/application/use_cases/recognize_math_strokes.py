from typing import Any

from eduvia_ai.modules.mathematics.domain.models import HmerRecognitionResult
from eduvia_ai.modules.mathematics.infrastructure.engines.stroke_hmer_recognizer import (
    StrokeHmerRecognizer,
)


class RecognizeMathStrokesUseCase:
    """Application use case converting selected whiteboard strokes into confirmable LaTeX."""

    def __init__(self, recognizer: StrokeHmerRecognizer | None = None) -> None:
        self._recognizer = recognizer or StrokeHmerRecognizer()

    def execute(
        self,
        *,
        strokes: list[dict[str, Any]],
        hint_text: str | None = None,
    ) -> HmerRecognitionResult:
        return self._recognizer.recognize(strokes=strokes, hint_text=hint_text)
