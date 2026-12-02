from typing import Any, Literal

from pydantic import BaseModel, Field

from eduvia_ai.api.schemas.agent import (
    CitationDto,
    InterruptSummaryDto,
    ToolExecutionSummaryDto,
    UsageSummaryDto,
)
from eduvia_ai.models.catalog import ModelTier


class VoiceTurnRequest(BaseModel):
    conversation_id: str = Field(min_length=1)
    audio_base64: str = Field(min_length=1)
    audio_mime_type: str = "audio/webm"
    filename: str = "utterance.webm"
    teacher_context_token: str | None = None
    correlation_id: str | None = None
    max_allowed_tier: ModelTier = "high"
    preloaded_context: dict[str, Any] | None = None
    permitted_tools: list[dict[str, Any]] | None = None
    synthesize_audio: bool = True
    voice_name: str = "alloy"
    metadata: dict[str, Any] = Field(default_factory=dict)


class VoiceTurnResponse(BaseModel):
    conversation_id: str
    transcript: str
    stt_provider: str
    assistant_message: str
    citations: list[CitationDto] = Field(default_factory=list)
    tool_executions_summary: list[ToolExecutionSummaryDto] = Field(default_factory=list)
    interrupts: list[InterruptSummaryDto] = Field(default_factory=list)
    interrupted: bool = False
    audio_base64: str | None = None
    audio_mime_type: str | None = None
    tts_provider: str | None = None
    usage: UsageSummaryDto = Field(default_factory=UsageSummaryDto)
    provider: str | None = None
    model: str | None = None
    finish_reason: str = "stop"
    out_of_scope: bool = False
    summary_update: str | None = None
    correlation_id: str | None = None


class DictateRequest(BaseModel):
    session_id: str = Field(min_length=1)
    action: Literal["chunk", "final", "cancel"] = "chunk"
    audio_base64: str = ""
    audio_mime_type: str = "audio/webm"
    filename: str = "dictation.webm"
    draft_prefix: str = ""
    context_hints: list[str] = Field(default_factory=list)
    reset_segment: bool = False
    max_allowed_tier: ModelTier = "low"


class DictateResponse(BaseModel):
    session_id: str
    transcript: str
    segment_text: str
    raw_segment: str
    stt_provider: str
    is_final: bool
