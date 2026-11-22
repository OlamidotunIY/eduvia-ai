from typing import Any, Literal

from pydantic import BaseModel, Field

from eduvia_ai.shared.domain.models import ModelTierLevel, TeacherContextClaims


class VoiceTurnInput(BaseModel):
    conversation_id: str = Field(min_length=1)
    audio_bytes: bytes
    audio_mime_type: str = "audio/webm"
    filename: str = "utterance.webm"
    raw_teacher_context_token: str = ""
    teacher_context: TeacherContextClaims
    correlation_id: str | None = None
    max_allowed_tier: ModelTierLevel = "high"
    preloaded_context: dict[str, Any] | None = None
    permitted_tools: list[dict[str, Any]] | None = None
    synthesize_audio: bool = True
    voice_name: str = "alloy"
    metadata: dict[str, Any] = Field(default_factory=dict)


VoiceStreamEventType = Literal[
    "transcript",
    "status",
    "delta",
    "tool",
    "proposal",
    "ui_action",
    "audio_chunk",
    "done",
    "error",
]
