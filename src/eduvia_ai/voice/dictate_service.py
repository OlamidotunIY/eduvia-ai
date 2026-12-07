import re
import time
from dataclasses import dataclass, field
from typing import Literal

from eduvia_ai.models.catalog import ModelTier
from eduvia_ai.voice.refiner import TranscriptRefinerProtocol
from eduvia_ai.voice.stt import SpeechToTextProtocol
from eduvia_ai.voice.validator import VoiceAudioValidator

_HALLUCINATION_EXACT = frozenset(
    {
        "thank you",
        "thank you.",
        "thanks for watching",
        "thanks for watching.",
        "thank you for watching",
        "thank you for watching.",
        "subtitles by",
        "you",
        "you.",
        "bye",
        "bye.",
    }
)


@dataclass
class _DictateSession:
    session_id: str
    draft_prefix: str = ""
    segment_text: str = ""
    raw_segment: str = ""
    buffer: bytearray = field(default_factory=bytearray)
    stt_provider: str = "unknown"
    updated_at: float = field(default_factory=time.monotonic)


@dataclass
class DictateResult:
    session_id: str
    transcript: str
    segment_text: str
    raw_segment: str
    stt_provider: str
    is_final: bool


def _combine(prefix: str, segment: str) -> str:
    p = prefix.strip()
    s = segment.strip()
    if p and s:
        return f"{p} {s}"
    return p or s


def _strip_hallucination(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    if cleaned.lower() in _HALLUCINATION_EXACT:
        return ""
    return cleaned


class DictateService:
    """Stateful streaming voice dictation service accumulating audio chunks per session."""

    def __init__(
        self,
        *,
        stt_provider: SpeechToTextProtocol,
        transcript_refiner: TranscriptRefinerProtocol | None = None,
        validator: VoiceAudioValidator | None = None,
        session_ttl_seconds: float = 300.0,
    ) -> None:
        self._stt = stt_provider
        self._refiner = transcript_refiner
        self._validator = validator or VoiceAudioValidator()
        self._ttl = session_ttl_seconds
        self._sessions: dict[str, _DictateSession] = {}

    def _evict_stale(self) -> None:
        now = time.monotonic()
        stale = [sid for sid, s in self._sessions.items() if now - s.updated_at > self._ttl]
        for sid in stale:
            del self._sessions[sid]

    async def execute(
        self,
        *,
        session_id: str,
        action: Literal["chunk", "final", "cancel"] = "chunk",
        audio_bytes: bytes = b"",
        audio_mime_type: str = "audio/webm",
        filename: str = "dictation.webm",
        draft_prefix: str = "",
        context_hints: list[str] | None = None,
        reset_segment: bool = False,
        max_allowed_tier: ModelTier = "low",
    ) -> DictateResult:
        _ = max_allowed_tier
        self._evict_stale()

        if action == "cancel":
            self._sessions.pop(session_id, None)
            return DictateResult(
                session_id=session_id,
                transcript=draft_prefix.strip(),
                segment_text="",
                raw_segment="",
                stt_provider="cancelled",
                is_final=True,
            )

        session = self._sessions.get(session_id)
        if session is None:
            session = _DictateSession(session_id=session_id, draft_prefix=draft_prefix)
            self._sessions[session_id] = session
        elif reset_segment:
            session.draft_prefix = _combine(session.draft_prefix, session.segment_text)
            session.segment_text = ""
            session.raw_segment = ""
            session.buffer.clear()

        if draft_prefix and not session.draft_prefix:
            session.draft_prefix = draft_prefix

        session.updated_at = time.monotonic()

        if audio_bytes:
            mime = self._validator.validate(audio_bytes=audio_bytes, mime_type=audio_mime_type)
            session.buffer.extend(audio_bytes)
            prompt_hint = ", ".join((context_hints or [])[:12]) or None
            transcription = await self._stt.transcribe(
                audio_bytes=bytes(session.buffer),
                mime_type=mime,
                filename=filename,
                prompt=prompt_hint,
            )
            session.stt_provider = transcription.provider
            cleaned = _strip_hallucination(transcription.text)
            if cleaned:
                session.raw_segment = cleaned
                session.segment_text = cleaned

        is_final = action == "final"
        if is_final and self._refiner is not None and session.segment_text:
            session.segment_text = await self._refiner.refine(
                session.segment_text,
                context_hints=context_hints,
                draft_prefix=session.draft_prefix,
            )

        combined = _combine(session.draft_prefix, session.segment_text)
        if is_final:
            self._sessions.pop(session_id, None)

        return DictateResult(
            session_id=session_id,
            transcript=combined,
            segment_text=session.segment_text,
            raw_segment=session.raw_segment,
            stt_provider=session.stt_provider,
            is_final=is_final,
        )
