from typing import Any

from pydantic import BaseModel, Field

from eduvia_ai.agent.state import AgentTurnResult
from eduvia_ai.integrations.teacher_context import TeacherContextClaims
from eduvia_ai.models.catalog import ModelTier


class TranscriptionResult(BaseModel):
    text: str
    language: str | None = None
    duration_seconds: float | None = None
    provider: str = "unknown"
    model: str = "unknown"


class SpeechSynthesisResult(BaseModel):
    audio_bytes: bytes
    mime_type: str = "audio/wav"
    provider: str = "unknown"
    model: str = "unknown"


class VoiceTurnInput(BaseModel):
    conversation_id: str = Field(min_length=1)
    audio_bytes: bytes
    audio_mime_type: str = "audio/webm"
    filename: str = "utterance.webm"
    raw_teacher_context_token: str = ""
    teacher_context: TeacherContextClaims
    correlation_id: str | None = None
    max_allowed_tier: ModelTier = "high"
    preloaded_context: dict[str, Any] | None = None
    permitted_tools: list[dict[str, Any]] | None = None
    synthesize_audio: bool = True
    voice_name: str = "alloy"
    metadata: dict[str, Any] = Field(default_factory=dict)


class VoiceTurnResult(BaseModel):
    transcript: TranscriptionResult
    agent_turn: AgentTurnResult
    stt_provider: str
    audio_base64: str | None = None
    audio_mime_type: str | None = None
    tts_provider: str | None = None


class VoiceStreamEvent(BaseModel):
    event: str
    data: dict[str, Any] = Field(default_factory=dict)
