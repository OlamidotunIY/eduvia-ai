from eduvia_ai.shared.domain.errors import EduviaAiError


class VoiceAudioValidator:
    """Validates uploaded or streamed audio payloads before STT transcription."""

    _ALLOWED_MIME_TYPES = frozenset(
        {
            "audio/webm",
            "audio/wav",
            "audio/x-wav",
            "audio/mpeg",
            "audio/mp3",
            "audio/ogg",
            "audio/mp4",
            "audio/m4a",
            "audio/flac",
        }
    )

    def __init__(self, *, max_bytes: int = 15 * 1024 * 1024) -> None:
        self._max_bytes = max_bytes

    def validate(self, *, audio_bytes: bytes, mime_type: str) -> str:
        if not audio_bytes:
            raise EduviaAiError(
                "Audio payload cannot be empty.",
                code="INVALID_VOICE_AUDIO",
                status_code=400,
            )
        if len(audio_bytes) > self._max_bytes:
            raise EduviaAiError(
                f"Audio payload exceeds maximum allowed size ({self._max_bytes} bytes).",
                code="INVALID_VOICE_AUDIO",
                status_code=400,
            )
        normalized_mime = mime_type.split(";", 1)[0].strip().lower()
        if normalized_mime not in self._ALLOWED_MIME_TYPES:
            raise EduviaAiError(
                f"Unsupported audio MIME type '{mime_type}'.",
                code="INVALID_VOICE_AUDIO",
                status_code=400,
            )
        return normalized_mime
