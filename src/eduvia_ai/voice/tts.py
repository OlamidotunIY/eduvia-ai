import struct
from typing import Protocol

import httpx

from eduvia_ai.core.config import Settings
from eduvia_ai.core.errors import ExternalServiceError
from eduvia_ai.voice.schemas import SpeechSynthesisResult


class TextToSpeechProtocol(Protocol):
    async def synthesize(
        self,
        *,
        text: str,
        voice_name: str = "alloy",
    ) -> SpeechSynthesisResult: ...


class OpenAiTts:
    """OpenAI Text-to-Speech provider returning MP3 audio."""

    _ENDPOINT = "https://api.openai.com/v1/audio/speech"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "tts-1",
        timeout_seconds: float = 30.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds

    async def synthesize(
        self,
        *,
        text: str,
        voice_name: str = "alloy",
    ) -> SpeechSynthesisResult:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self._model,
            "input": text[:4096],
            "voice": voice_name,
            "response_format": "mp3",
        }
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(self._ENDPOINT, headers=headers, json=body)
        except httpx.HTTPError as exc:
            raise ExternalServiceError(
                f"OpenAI TTS network error: {exc}", code="TTS_UNAVAILABLE"
            ) from exc

        if resp.status_code >= 400:
            raise ExternalServiceError(
                f"OpenAI TTS failed with HTTP {resp.status_code}: {resp.text[:240]}",
                code="TTS_FAILED",
            )

        return SpeechSynthesisResult(
            audio_bytes=resp.content,
            mime_type="audio/mpeg",
            provider="openai",
            model=self._model,
        )


class SilentWavTts:
    """Produces a valid minimal 16-bit PCM WAV payload when paid TTS is disabled."""

    @staticmethod
    def _build_wav(sample_rate: int = 16000, num_samples: int = 1600) -> bytes:
        data_size = num_samples * 2
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + data_size,
            b"WAVE",
            b"fmt ",
            16,
            1,
            1,
            sample_rate,
            sample_rate * 2,
            2,
            16,
            b"data",
            data_size,
        )
        return header + (b"\x00" * data_size)

    async def synthesize(
        self,
        *,
        text: str,
        voice_name: str = "alloy",
    ) -> SpeechSynthesisResult:
        return SpeechSynthesisResult(
            audio_bytes=self._build_wav(),
            mime_type="audio/wav",
            provider="local-wav",
            model="silent-wav-v1",
        )


def build_tts_provider(settings: Settings) -> TextToSpeechProtocol:
    if (
        settings.allow_paid_models
        and settings.openai_api_key
        and settings.openai_api_key.get_secret_value().strip()
    ):
        return OpenAiTts(
            api_key=settings.openai_api_key.get_secret_value(),
            timeout_seconds=settings.openai_timeout_seconds,
        )
    return SilentWavTts()
