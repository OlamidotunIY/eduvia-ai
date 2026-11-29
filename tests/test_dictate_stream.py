from collections.abc import AsyncIterator

import pytest

from eduvia_ai.modules.voice.application.use_cases.dictate_stream import (
    DictateStreamUseCase,
)
from eduvia_ai.modules.voice.domain.models import TranscriptionResult
from eduvia_ai.modules.voice.domain.ports import SpeechToTextPort
from eduvia_ai.shared.domain.models import (
    LLMRequest,
    LLMResponse,
    StreamChunk,
    TokenUsage,
)
from eduvia_ai.shared.domain.ports import LLMProviderPort


class _RecordingSttAdapter(SpeechToTextPort):
    def __init__(self) -> None:
        self.prompts: list[str | None] = []

    async def transcribe(
        self,
        *,
        audio_bytes: bytes,
        mime_type: str,
        filename: str = "utterance.webm",
        prompt: str | None = None,
    ) -> TranscriptionResult:
        _ = (mime_type, filename)
        self.prompts.append(prompt)
        text = audio_bytes.decode("utf-8", errors="ignore").strip()
        return TranscriptionResult(
            text=text,
            language="en",
            provider="stub-stt",
            model="whisper-test",
        )


class _ContextRepairLlm(LLMProviderPort):
    name = "stub-groq"

    def __init__(self) -> None:
        self.seen_requests: list[str] = []

    def configured_provider_names(self) -> list[str]:
        return ["groq"]

    async def generate(self, request: LLMRequest) -> LLMResponse:
        user_msg = request.messages[-1].content
        self.seen_requests.append(user_msg)
        if "quad attic equations" in user_msg:
            repaired = "quadratic equations"
        elif "asses meant for grade 10" in user_msg:
            repaired = "Create an assessment for Grade 10"
        else:
            repaired = user_msg.split("CURRENT_RAW_SEGMENT:")[-1].strip()
        return LLMResponse(
            provider="groq",
            model="llama-test",
            content=repaired,
            finish_reason="stop",
            usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
            latency_ms=10,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        _ = request
        if False:
            yield StreamChunk()

    async def health_check(self) -> bool:
        return True


@pytest.mark.asyncio
async def test_dictate_stream_keeps_rolling_context_and_discards_on_stop() -> None:
    stt = _RecordingSttAdapter()
    llm = _ContextRepairLlm()
    use_case = DictateStreamUseCase(stt_provider=stt, llm_provider=llm)

    # First live chunk in segment 1
    first = await use_case.execute(
        session_id="sess-1",
        action="chunk",
        audio_bytes=b"asses meant for grade 10",
        context_hints=["Classrooms", "Mathematics"],
    )
    assert first.transcript == "Create an assessment for Grade 10"
    assert first.is_final is False

    # Segment rollover preserves previous words as rolling context for next segment
    second = await use_case.execute(
        session_id="sess-1",
        action="chunk",
        audio_bytes=b"quad attic equations",
        reset_segment=True,
    )
    assert second.transcript == "Create an assessment for Grade 10 quadratic equations"
    assert "Create an assessment for Grade 10" in (stt.prompts[-1] or "")
    assert "PRIOR_SPOKEN_TRANSCRIPT: Create an assessment for Grade 10" in llm.seen_requests[-1]

    # Stop finalizes and removes session context
    final = await use_case.execute(session_id="sess-1", action="stop")
    assert final.is_final is True
    assert final.transcript == "Create an assessment for Grade 10 quadratic equations"
    assert "sess-1" not in use_case._sessions  # noqa: SLF001
