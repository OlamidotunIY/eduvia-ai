import httpx

from eduvia_ai.modules.voice.domain.models import SpeechSynthesisResult
from eduvia_ai.modules.voice.domain.ports import TextToSpeechPort
from eduvia_ai.shared.domain.errors import ExternalServiceError


class OpenAiTtsAdapter(TextToSpeechPort):
    """OpenAI Text-to-Speech adapter returning MP3 audio."""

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
                f"OpenAI TTS network error: {exc}",
                code="TTS_UNAVAILABLE",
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
