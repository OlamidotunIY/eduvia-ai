import httpx

from eduvia_ai.modules.voice.domain.models import TranscriptionResult
from eduvia_ai.modules.voice.domain.ports import SpeechToTextPort
from eduvia_ai.shared.domain.errors import ExternalServiceError


class GroqWhisperSttAdapter(SpeechToTextPort):
    """Groq-hosted Whisper STT adapter (fast, free-tier compatible)."""

    _ENDPOINT = "https://api.groq.com/openai/v1/audio/transcriptions"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "whisper-large-v3-turbo",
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
        data: dict[str, str] = {"model": self._model, "response_format": "verbose_json"}
        if prompt and prompt.strip():
            data["prompt"] = prompt.strip()[:240]

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(self._ENDPOINT, headers=headers, files=files, data=data)
        except httpx.HTTPError as exc:
            raise ExternalServiceError(
                f"Groq Whisper STT network error: {exc}",
                code="STT_UNAVAILABLE",
            ) from exc

        if resp.status_code >= 400:
            raise ExternalServiceError(
                f"Groq Whisper STT failed with HTTP {resp.status_code}: {resp.text[:240]}",
                code="STT_FAILED",
            )

        payload = resp.json()
        raw_text = str(payload.get("text") or "").strip()
        segments = payload.get("segments")
        if raw_text and isinstance(segments, list) and len(segments) > 0:
            speech_segments = [
                seg
                for seg in segments
                if not (
                    isinstance(seg, dict)
                    and float(seg.get("no_speech_prob", 0.0)) > 0.72
                    and float(seg.get("avg_logprob", 0.0)) < -0.95
                )
            ]
            if not speech_segments:
                raw_text = ""

        return TranscriptionResult(
            text=raw_text,
            language=payload.get("language"),
            duration_seconds=(
                float(payload["duration"]) if payload.get("duration") is not None else None
            ),
            provider="groq",
            model=self._model,
        )
