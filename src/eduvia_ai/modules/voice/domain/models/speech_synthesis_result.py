from pydantic import BaseModel


class SpeechSynthesisResult(BaseModel):
    audio_bytes: bytes
    mime_type: str
    provider: str
    model: str
