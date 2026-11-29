from abc import ABC, abstractmethod

from eduvia_ai.modules.voice.domain.models import TranscriptionResult


class SpeechToTextPort(ABC):
    """Port transcribing teacher voice audio into text."""

    @abstractmethod
    async def transcribe(
        self,
        *,
        audio_bytes: bytes,
        mime_type: str,
        filename: str = "utterance.webm",
        prompt: str | None = None,
    ) -> TranscriptionResult:
        raise NotImplementedError
