import httpx

from eduvia_ai.modules.voice.domain.models import TranscriptionResult
from eduvia_ai.modules.voice.domain.ports import SpeechToTextPort
from eduvia_ai.shared.domain.errors import ExternalServiceError


class OpenAiSttAdapter(SpeechToTextPort):
    """OpenAI Whisper / gpt-4o-mini-transcribe STT adapter."""

    _ENDPOINT = "https://api.openai.com/v1/audio/transcriptions"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "whisper-1",
        timeout_seconds: float = 30.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds

    async def transcribe(
        self,
        *,
        audio_bytes: bytes,
        mime_type: str,
        filename: str = "utterance.webm",
        prompt: str | None = None,
    ) -> TranscriptionResult:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        files = {"file": (filename, audio_bytes, mime_type)}
        data: dict[str, str] = {"model": self._model, "response_format": "json"}
        if prompt and prompt.strip():
            data["prompt"] = prompt.strip()[:240]

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(self._ENDPOINT, headers=headers, files=files, data=data)
        except httpx.HTTPError as exc:
            raise ExternalServiceError(
                f"OpenAI STT network error: {exc}",
                code="STT_UNAVAILABLE",
            ) from exc

        if resp.status_code >= 400:
            raise ExternalServiceError(
                f"OpenAI STT failed with HTTP {resp.status_code}: {resp.text[:240]}",
                code="STT_FAILED",
            )

        payload = resp.json()
        return TranscriptionResult(
            text=str(payload.get("text") or "").strip(),
            language=payload.get("language"),
            provider="openai",
            model=self._model,
        )
