import asyncio
import time
from dataclasses import dataclass, field

from eduvia_ai.modules.voice.domain.policies import VoiceAudioValidator
from eduvia_ai.modules.voice.domain.ports import SpeechToTextPort
from eduvia_ai.shared.domain.models import ChatMessage, LLMRequest, ModelTierLevel
from eduvia_ai.shared.domain.ports import LLMProviderPort
from eduvia_ai.shared.infrastructure.logging import get_logger

logger = get_logger("voice.dictate_stream")

_SESSION_TTL_SECONDS = 900.0
_EDUVIA_DOMAIN_TERMS = (
    "Eduvia, classroom, lesson plan, curriculum, assessment, question bank, "
    "learning board, student progress, lesson report, rubric, grade, quadratic"
)


@dataclass
class DictationSessionState:
    session_id: str
    mime_type: str = "audio/webm"
    draft_prefix: str = ""
    context_hints: list[str] = field(default_factory=list)
    audio_buffer: bytearray = field(default_factory=bytearray)
    committed_text: str = ""
    current_segment_raw: str = ""
    current_segment_corrected: str = ""
    updated_at: float = field(default_factory=time.monotonic)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass(frozen=True)
class DictateChunkResult:
    session_id: str
    transcript: str
    segment_text: str
    raw_segment: str
    stt_provider: str
    is_final: bool


def _join_text(prefix: str, suffix: str) -> str:
    left = prefix.strip()
    right = suffix.strip()
    if not left:
        return right
    if not right:
        return left
    if right[0] in ",.!?;:)]}":
        return f"{left}{right}"
    return f"{left} {right}"


class DictateStreamUseCase:
    """Live streaming voice-to-prompt dictation with rolling-context LLM repair."""

    def __init__(
        self,
        *,
        stt_provider: SpeechToTextPort,
        llm_provider: LLMProviderPort | None = None,
        audio_validator: VoiceAudioValidator | None = None,
        repair_interim: bool = True,
    ) -> None:
        self._stt = stt_provider
        self._llm = llm_provider
        self._validator = audio_validator or VoiceAudioValidator()
        self._repair_interim = repair_interim
        self._sessions: dict[str, DictationSessionState] = {}

    def _evict_expired(self) -> None:
        now = time.monotonic()
        expired = [
            sid
            for sid, st in self._sessions.items()
            if (now - st.updated_at) > _SESSION_TTL_SECONDS
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def _is_mock_only_llm(self) -> bool:
        if self._llm is None:
            return True
        configured = getattr(self._llm, "configured_provider_names", None)
        if callable(configured):
            names = list(configured())
            return not names or names == ["mock"]
        return getattr(self._llm, "name", "") == "mock"

    def _build_stt_prompt(self, session: DictationSessionState) -> str:
        parts: list[str] = []
        if session.committed_text:
            parts.append(session.committed_text[-120:])
        if session.context_hints:
            hints = ", ".join(h for h in session.context_hints[:4] if h)
            if hints:
                parts.append(hints)
        if not parts:
            return "Eduvia"
        return " | ".join(parts)[:180]

    async def _repair_segment(
        self,
        *,
        session: DictationSessionState,
        raw_segment: str,
        max_allowed_tier: ModelTierLevel,
    ) -> str:
        cleaned_raw = raw_segment.strip()
        if not cleaned_raw or self._is_mock_only_llm():
            return cleaned_raw

        assert self._llm is not None
        prior_context = session.committed_text[-1500:].strip()
        draft_tail = session.draft_prefix[-300:].strip()
        hints = ", ".join(session.context_hints[:12]).strip()

        system_prompt = (
            "You are a real-time speech-to-text contextual repair engine for Eduvia, "
            "a teaching and classroom management workspace.\n"
            "Your job is ONLY to clean and contextually correct the CURRENT_RAW_SEGMENT using "
            "PRIOR_SPOKEN_TRANSCRIPT, EXISTING_DRAFT, and WORKSPACE_HINTS.\n"
            "Rules:\n"
            "1. Fix phonetic/homophone STT errors and domain mishearings (e.g. 'edu via' -> 'Eduvia', "
            "'lesson bored' -> 'lesson board', 'asses meant' -> 'assessment', 'quad attic' -> 'quadratic').\n"
            "2. Resolve broken phrasing, missing punctuation, capitalization, and mid-sentence "
            "self-corrections so it continues smoothly from PRIOR_SPOKEN_TRANSCRIPT.\n"
            "3. Strictly preserve the speaker's meaning and intent. NEVER answer the user's question, "
            "NEVER invent new instructions, and NEVER repeat PRIOR_SPOKEN_TRANSCRIPT or EXISTING_DRAFT.\n"
            "4. Output ONLY the repaired text for CURRENT_RAW_SEGMENT with no quotes or explanation."
        )
        user_payload = (
            f"WORKSPACE_HINTS: {hints or '(none)'}\n"
            f"EXISTING_DRAFT: {draft_tail or '(empty)'}\n"
            f"PRIOR_SPOKEN_TRANSCRIPT: {prior_context or '(none)'}\n"
            f"CURRENT_RAW_SEGMENT: {cleaned_raw}"
        )

        try:
            resp = await asyncio.wait_for(
                self._llm.generate(
                    LLMRequest(
                        messages=[
                            ChatMessage(role="system", content=system_prompt),
                            ChatMessage(role="user", content=user_payload),
                        ],
                        temperature=0.1,
                        max_output_tokens=768,
                        tier="low",
                        max_allowed_tier=max_allowed_tier,
                        require_tools=False,
                    )
                ),
                timeout=1.8,
            )
            if resp.provider == "mock":
                return cleaned_raw
            candidate = resp.content.strip().strip('"').strip()
            if not candidate:
                return cleaned_raw
            if len(candidate) > max(120, int(len(cleaned_raw) * 2.5)):
                return cleaned_raw
            return candidate
        except Exception as exc:
            logger.debug(
                "Context-aware STT repair skipped; returning raw transcript",
                error=str(exc),
            )
            return cleaned_raw

    async def execute(
        self,
        *,
        session_id: str,
        action: str = "chunk",
        audio_bytes: bytes = b"",
        audio_mime_type: str = "audio/webm",
        filename: str = "dictation.webm",
        draft_prefix: str | None = None,
        context_hints: list[str] | None = None,
        reset_segment: bool = False,
        max_allowed_tier: ModelTierLevel = "low",
    ) -> DictateChunkResult:
        self._evict_expired()

        if action == "cancel":
            self._sessions.pop(session_id, None)
            return DictateChunkResult(
                session_id=session_id,
                transcript="",
                segment_text="",
                raw_segment="",
                stt_provider="none",
                is_final=True,
            )

        session = self._sessions.get(session_id)
        if session is None:
            session = DictationSessionState(
                session_id=session_id,
                mime_type=audio_mime_type or "audio/webm",
                draft_prefix=draft_prefix or "",
                context_hints=list(context_hints or []),
            )
            self._sessions[session_id] = session

        async with session.lock:
            session.updated_at = time.monotonic()
            if draft_prefix is not None:
                session.draft_prefix = draft_prefix
            if context_hints is not None:
                session.context_hints = list(context_hints)
            if audio_mime_type:
                session.mime_type = audio_mime_type

            if reset_segment and session.current_segment_corrected:
                session.committed_text = _join_text(
                    session.committed_text,
                    session.current_segment_corrected,
                )
                session.audio_buffer.clear()
                session.current_segment_raw = ""
                session.current_segment_corrected = ""

            if audio_bytes:
                session.audio_buffer.extend(audio_bytes)

            stt_provider = "none"
            if len(session.audio_buffer) > 0:
                mime = self._validator.validate(
                    audio_bytes=bytes(session.audio_buffer),
                    mime_type=session.mime_type,
                )
                stt_result = await self._stt.transcribe(
                    audio_bytes=bytes(session.audio_buffer),
                    mime_type=mime,
                    filename=filename,
                    prompt=self._build_stt_prompt(session),
                )
                stt_provider = stt_result.provider
                session.current_segment_raw = stt_result.text.strip()
                if self._repair_interim or action in ("stop", "segment_commit"):
                    session.current_segment_corrected = await self._repair_segment(
                        session=session,
                        raw_segment=session.current_segment_raw,
                        max_allowed_tier=max_allowed_tier,
                    )
                else:
                    # Keep interim live streaming near-instant by skipping LLM repair until stop/commit
                    session.current_segment_corrected = session.current_segment_raw

            full_transcript = _join_text(
                session.committed_text,
                session.current_segment_corrected,
            )

            if action == "segment_commit":
                session.committed_text = full_transcript
                session.audio_buffer.clear()
                session.current_segment_raw = ""
                session.current_segment_corrected = ""
                return DictateChunkResult(
                    session_id=session_id,
                    transcript=full_transcript,
                    segment_text="",
                    raw_segment="",
                    stt_provider=stt_provider,
                    is_final=False,
                )

            is_final = action == "stop"
            segment_text = session.current_segment_corrected
            raw_segment = session.current_segment_raw

            if is_final:
                self._sessions.pop(session_id, None)

            return DictateChunkResult(
                session_id=session_id,
                transcript=full_transcript,
                segment_text=segment_text,
                raw_segment=raw_segment,
                stt_provider=stt_provider,
                is_final=is_final,
            )
