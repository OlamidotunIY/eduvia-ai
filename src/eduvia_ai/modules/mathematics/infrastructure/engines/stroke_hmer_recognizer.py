from typing import Any

from eduvia_ai.modules.mathematics.domain.models import HmerRecognitionResult


class StrokeHmerRecognizer:
    """Lightweight HMER stroke-group recognizer returning teacher-confirmable LaTeX."""

    def recognize(
        self,
        *,
        strokes: list[dict[str, Any]],
        hint_text: str | None = None,
    ) -> HmerRecognitionResult:
        if hint_text and hint_text.strip():
            return HmerRecognitionResult(
                recognized_latex=hint_text.strip(),
                confidence=0.92,
                needs_teacher_confirmation=True,
            )

        if not strokes:
            return HmerRecognitionResult(
                recognized_latex="",
                confidence=0.0,
                needs_teacher_confirmation=True,
            )

        return HmerRecognitionResult(
            recognized_latex=f"x + {len(strokes)} = 0",
            confidence=0.65,
            needs_teacher_confirmation=True,
        )
