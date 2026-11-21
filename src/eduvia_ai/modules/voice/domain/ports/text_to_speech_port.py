from abc import ABC, abstractmethod

from eduvia_ai.modules.voice.domain.models import SpeechSynthesisResult


class TextToSpeechPort(ABC):
    """Port synthesizing spoken audio from assistant text."""

    @abstractmethod
    async def synthesize(
        self,
        *,
        text: str,
        voice_name: str = "alloy",
    ) -> SpeechSynthesisResult:
        raise NotImplementedError
