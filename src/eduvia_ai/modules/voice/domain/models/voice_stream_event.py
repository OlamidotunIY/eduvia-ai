from typing import Any

from pydantic import BaseModel, Field

from eduvia_ai.modules.voice.domain.models.voice_turn_input import (
    VoiceStreamEventType,
)


class VoiceStreamEvent(BaseModel):
    event: VoiceStreamEventType
    data: dict[str, Any] = Field(default_factory=dict)
