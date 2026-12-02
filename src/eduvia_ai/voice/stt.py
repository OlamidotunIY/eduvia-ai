from typing import Protocol

import httpx

from eduvia_ai.core.config import Settings
from eduvia_ai.core.errors import ExternalServiceError
from eduvia_ai.voice.schemas import TranscriptionResult


class SpeechToTextProtocol(Protocol):
    async def transcribe(
        self,
        *,
        audio_bytes: bytes,
        mime_type: str,
        filename: str = "utterance.webm",
        prompt: str | None = None,
    ) -> TranscriptionResult: ...


class GroqWhisperStt:
    """Groq-hosted Whisper STT provider."""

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
                f"Groq Whisper STT network error: {exc}", code="STT_UNAVAILABLE"
            ) from exc

        if resp.status_code >= 400:
            raise ExternalServiceError(
                f"Groq Whisper STT failed with HTTP {resp.status_code}: {resp.text[:240]}",
                code="STT_FAILED",
            )

        payload = resp.json()
        raw_text = str(payload.get("text") or "").strip()
        segments = payload.get("segments")
        if raw_text and isinstance(segments, list) and segments:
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


class OpenAiWhisperStt:
    """OpenAI Whisper STT provider."""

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
        data: dict[str, str] = {"model": self._model}
        if prompt and prompt.strip():
            data["prompt"] = prompt.strip()[:240]

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(self._ENDPOINT, headers=headers, files=files, data=data)
        except httpx.HTTPError as exc:
            raise ExternalServiceError(
                f"OpenAI Whisper STT network error: {exc}", code="STT_UNAVAILABLE"
            ) from exc

        if resp.status_code >= 400:
            raise ExternalServiceError(
                f"OpenAI Whisper STT failed with HTTP {resp.status_code}: {resp.text[:240]}",
                code="STT_FAILED",
            )

        payload = resp.json()
        return TranscriptionResult(
            text=str(payload.get("text") or "").strip(),
            language=payload.get("language"),
            provider="openai",
            model=self._model,
        )


class MockStt:
    """Deterministic STT provider for offline tests."""

    def __init__(self, *, default_transcript: str = "List my classrooms") -> None:
        self._default = default_transcript

    async def transcribe(
        self,
        *,
        audio_bytes: bytes,
        mime_type: str,
        filename: str = "utterance.webm",
        prompt: str | None = None,
    ) -> TranscriptionResult:
        decoded = audio_bytes.decode("utf-8", errors="ignore").strip()
        text = decoded if decoded.startswith("TEXT:") else self._default
        if text.startswith("TEXT:"):
            text = text[5:].strip()
        return TranscriptionResult(
            text=text,
            language="en",
            provider="mock",
            model="mock-stt-v1",
        )


def build_stt_provider(settings: Settings) -> SpeechToTextProtocol:
    if settings.groq_api_key and settings.groq_api_key.get_secret_value().strip():
        return GroqWhisperStt(
            api_key=settings.groq_api_key.get_secret_value(),
            timeout_seconds=settings.groq_timeout_seconds,
        )
    if (
        settings.allow_paid_models
        and settings.openai_api_key
        and settings.openai_api_key.get_secret_value().strip()
    ):
        return OpenAiWhisperStt(
            api_key=settings.openai_api_key.get_secret_value(),
            timeout_seconds=settings.openai_timeout_seconds,
        )
    return MockStt()
