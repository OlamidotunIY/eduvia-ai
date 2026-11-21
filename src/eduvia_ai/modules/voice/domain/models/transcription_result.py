from pydantic import BaseModel


class TranscriptionResult(BaseModel):
    text: str
    language: str | None = None
    duration_seconds: float | None = None
    provider: str
    model: str
