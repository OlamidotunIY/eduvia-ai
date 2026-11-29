from typing import Literal

from pydantic import BaseModel, Field

from eduvia_ai.shared.domain.models import ModelTierLevel


class DictateRequest(BaseModel):
    session_id: str = Field(min_length=1)
    action: Literal["chunk", "segment_commit", "stop", "cancel"] = "chunk"
    audio_base64: str = ""
    audio_mime_type: str = "audio/webm"
    filename: str = "dictation.webm"
    draft_prefix: str | None = None
    context_hints: list[str] = Field(default_factory=list)
    reset_segment: bool = False
    max_allowed_tier: ModelTierLevel = "low"


class DictateResponse(BaseModel):
    session_id: str
    transcript: str
    segment_text: str
    raw_segment: str
    stt_provider: str
    is_final: bool
