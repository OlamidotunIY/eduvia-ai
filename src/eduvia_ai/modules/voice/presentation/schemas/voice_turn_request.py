from typing import Any

from pydantic import BaseModel, Field

from eduvia_ai.shared.domain.models import ModelTierLevel


class VoiceTurnRequest(BaseModel):
    conversation_id: str = Field(min_length=1)
    audio_base64: str = Field(min_length=1)
    audio_mime_type: str = "audio/webm"
    filename: str = "utterance.webm"
    teacher_context_token: str | None = None
    correlation_id: str | None = None
    max_allowed_tier: ModelTierLevel = "high"
    preloaded_context: dict[str, Any] | None = None
    permitted_tools: list[dict[str, Any]] | None = None
    synthesize_audio: bool = True
    voice_name: str = "alloy"
    metadata: dict[str, Any] = Field(default_factory=dict)
