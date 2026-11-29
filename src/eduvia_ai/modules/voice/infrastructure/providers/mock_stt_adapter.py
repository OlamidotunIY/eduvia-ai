from eduvia_ai.modules.voice.domain.models import TranscriptionResult
from eduvia_ai.modules.voice.domain.ports import SpeechToTextPort


class InMemoryMockSttAdapter(SpeechToTextPort):
    """Deterministic local STT adapter for tests and zero-cost offline development."""

    async def transcribe(
        self,
        *,
        audio_bytes: bytes,
        mime_type: str,
        filename: str = "utterance.webm",
        prompt: str | None = None,
    ) -> TranscriptionResult:
        _ = prompt
        decoded = ""
        if audio_bytes.startswith(b"TEXT:"):
            decoded = audio_bytes[5:].decode("utf-8", errors="ignore").strip()
        transcript = decoded or "List my classrooms"
        return TranscriptionResult(
            text=transcript,
            language="en",
            duration_seconds=1.2,
            provider="mock-stt",
            model="local-mock-stt-v1",
        )
