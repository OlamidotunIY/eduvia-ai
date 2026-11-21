from pydantic import BaseModel

from eduvia_ai.modules.agent.domain.models import AgentTurnResult
from eduvia_ai.modules.voice.domain.models.transcription_result import (
    TranscriptionResult,
)


class VoiceTurnResult(BaseModel):
    transcript: TranscriptionResult
    agent_turn: AgentTurnResult
    audio_base64: str | None = None
    audio_mime_type: str | None = None
    stt_provider: str
    tts_provider: str | None = None
