import asyncio
import base64
import time
from collections.abc import AsyncIterator
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from eduvia_ai.main import create_app
from eduvia_ai.modules.agent.application.use_cases import (
    RunAgentTurnUseCase,
    StreamAgentTurnUseCase,
)
from eduvia_ai.modules.agent.domain.policies import ArgumentSanitizer, ScopePolicy
from eduvia_ai.modules.agent.infrastructure.prompts import EduviaTeacherPromptBuilder
from eduvia_ai.modules.agent.infrastructure.tools import BackendToolRegistry
from eduvia_ai.modules.voice.application.use_cases import (
    RunVoiceTurnUseCase,
    StreamVoiceSessionUseCase,
)
from eduvia_ai.modules.voice.domain.models import VoiceTurnInput
from eduvia_ai.modules.voice.domain.policies import VoiceAudioValidator
from eduvia_ai.modules.voice.infrastructure.providers import (
    InMemoryMockSttAdapter,
    SilentWavTtsAdapter,
)
from eduvia_ai.shared.domain.errors import EduviaAiError
from eduvia_ai.shared.domain.models import (
    LLMRequest,
    LLMResponse,
    StreamChunk,
    TeacherContextClaims,
    TokenUsage,
    ToolCall,
)
from eduvia_ai.shared.domain.ports import EduviaBackendPort, LLMProviderPort
from eduvia_ai.shared.infrastructure.config import Settings


class _VoiceWriteBackendMock(EduviaBackendPort):
    def __init__(self) -> None:
        self.proposed: list[dict[str, Any]] = []

    async def ping_health(self) -> bool:
        return True

    async def get_context(
        self,
        *,
        teacher_context_token: str,
        conversation_id: str,
        correlation_id: str,
        include_workspace_summary: bool = True,
    ) -> dict[str, Any]:
        return {}

    async def get_tools_catalog(
        self,
        *,
        teacher_context_token: str,
        correlation_id: str,
    ) -> dict[str, Any]:
        return {
            "phase": 5,
            "tools": [
                {
                    "name": "cancel_lesson",
                    "description": "Propose cancelling a lesson",
                    "mode": "write",
                    "riskLevel": "high",
                    "alwaysRequireApproval": True,
                    "parametersSchema": {
                        "type": "object",
                        "properties": {
                            "lessonId": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                        "required": ["lessonId", "reason"],
                    },
                }
            ],
        }

    async def execute_tool(
        self,
        *,
        teacher_context_token: str,
        tool_name: str,
        arguments: dict[str, Any],
        idempotency_key: str,
        correlation_id: str,
        proposal_id: str | None = None,
    ) -> dict[str, Any]:
        raise AssertionError("Write tool from voice must never execute_tool directly.")

    async def propose_action(
        self,
        *,
        teacher_context_token: str,
        tool_name: str,
        arguments: dict[str, Any],
        human_summary: str,
        idempotency_key: str,
        correlation_id: str,
    ) -> dict[str, Any]:
        self.proposed.append({"tool_name": tool_name, "arguments": arguments})
        return {
            "proposal": {
                "id": "prop-voice-1",
                "toolName": tool_name,
                "humanSummary": human_summary,
                "status": "pending_approval",
                "riskLevel": "high",
                "expiresAt": "2026-11-22T00:00:00Z",
            },
            "autoExecuted": False,
        }

    async def append_conversation_message(
        self,
        *,
        teacher_context_token: str,
        conversation_id: str,
        role: str,
        content: str,
        input_mode: str = "text",
        metadata: dict[str, Any] | None = None,
        summary_update: str | None = None,
        idempotency_key: str,
        correlation_id: str,
    ) -> dict[str, Any]:
        return {}


class _VoiceLLM(LLMProviderPort):
    name = "voice-mock"

    def __init__(self) -> None:
        self.step = 0

    async def generate(self, request: LLMRequest) -> LLMResponse:
        step = self.step
        self.step += 1
        if step == 0:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="vc-1",
                        name="cancel_lesson",
                        arguments={"lessonId": "les-1", "reason": "Teacher illness"},
                    )
                ],
                provider="voice-mock",
                model="gemini-4-hydrogen",
                usage=TokenUsage(input_tokens=12, output_tokens=10, total_tokens=22),
            )
        return LLMResponse(
            content="I created a proposal to cancel lesson les-1. Please confirm to apply it.",
            provider="voice-mock",
            model="gemini-4-hydrogen",
            usage=TokenUsage(input_tokens=15, output_tokens=14, total_tokens=29),
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        yield StreamChunk(delta_text="First chunk. ")
        await asyncio.sleep(0.02)
        yield StreamChunk(delta_text="Second chunk.")
        yield StreamChunk(
            delta_text="",
            provider="voice-mock",
            model="gemini-4-hydrogen",
            finish_reason="stop",
            usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
            is_final=True,
        )

    async def health_check(self) -> bool:
        return True


def _voice_input(audio_bytes: bytes, mime: str = "audio/webm;codecs=opus") -> VoiceTurnInput:
    now = int(time.time())
    return VoiceTurnInput(
        conversation_id="conv-voice-1",
        audio_bytes=audio_bytes,
        audio_mime_type=mime,
        raw_teacher_context_token="ctx-tok",
        correlation_id="corr-voice-1",
        teacher_context=TeacherContextClaims(
            teacher_id="teacher-1",
            org_id="org-1",
            conversation_id="conv-voice-1",
            correlation_id="corr-voice-1",
            permissions_snapshot=["ai:assistant:use", "lessons:manage"],
            billing_tier="pro",
            iat=now,
            exp=now + 120,
        ),
    )


def test_voice_audio_validator_checks_size_and_mime() -> None:
    validator = VoiceAudioValidator(max_bytes=1024)
    mime = validator.validate(audio_bytes=b"123", mime_type="audio/webm;codecs=opus")
    assert mime == "audio/webm"

    with pytest.raises(EduviaAiError):
        validator.validate(audio_bytes=b"", mime_type="audio/webm")

    with pytest.raises(EduviaAiError):
        validator.validate(audio_bytes=b"x" * 2048, mime_type="audio/webm")

    with pytest.raises(EduviaAiError):
        validator.validate(audio_bytes=b"123", mime_type="application/pdf")


async def test_voice_turn_write_action_triggers_identical_approval_proposal() -> None:
    backend = _VoiceWriteBackendMock()
    registry = BackendToolRegistry(
        backend_port=backend,
        argument_sanitizer=ArgumentSanitizer(),
        read_only=False,
    )
    agent = RunAgentTurnUseCase(
        llm_provider=_VoiceLLM(),
        prompt_builder=EduviaTeacherPromptBuilder(),
        scope_policy=ScopePolicy(),
        tool_registry=registry,
    )
    voice_uc = RunVoiceTurnUseCase(
        stt_provider=InMemoryMockSttAdapter(),
        tts_provider=SilentWavTtsAdapter(),
        run_agent_turn=agent,
    )

    result = await voice_uc.execute(
        _voice_input(b"TEXT:Cancel lesson les-1 due to teacher illness")
    )

    assert result.transcript.text == "Cancel lesson les-1 due to teacher illness"
    assert len(result.agent_turn.proposals_created) == 1
    assert result.agent_turn.proposals_created[0].tool_name == "cancel_lesson"
    assert result.agent_turn.proposals_created[0].status == "pending_approval"
    assert result.audio_mime_type == "audio/wav"
    assert result.audio_base64 is not None
    decoded_audio = base64.b64decode(result.audio_base64)
    assert decoded_audio.startswith(b"RIFF")


async def test_stream_voice_session_supports_streaming_audio_and_barge_in() -> None:
    agent = RunAgentTurnUseCase(
        llm_provider=_VoiceLLM(),
        prompt_builder=EduviaTeacherPromptBuilder(),
        scope_policy=ScopePolicy(),
    )
    stream_agent = StreamAgentTurnUseCase(run_agent_turn=agent)
    stream_voice = StreamVoiceSessionUseCase(
        stt_provider=InMemoryMockSttAdapter(),
        tts_provider=SilentWavTtsAdapter(),
        stream_agent_turn=stream_agent,
    )

    events = [
        ev
        async for ev in stream_voice.process_utterance(
            _voice_input(b"TEXT:How do lesson boards work?")
        )
    ]
    event_names = [e.event for e in events]
    assert "transcript" in event_names
    assert "audio_chunk" in event_names
    assert event_names[-1] == "done"

    barge_in = asyncio.Event()
    barge_in.set()
    interrupted = [
        ev
        async for ev in stream_voice.process_utterance(
            _voice_input(b"TEXT:How do lesson boards work?"),
            barge_in_event=barge_in,
        )
    ]
    assert any(
        e.event == "status" and e.data.get("phase") == "interrupted_by_barge_in"
        for e in interrupted
    )


async def test_voice_router_requires_service_auth() -> None:
    app = create_app(Settings(app_env="test", allow_mock_llm=True), connect_infra=False)
    async with app.router.lifespan_context(app), AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        resp = await client.post(
            "/v1/voice/turn",
            json={
                "conversation_id": "conv-1",
                "audio_base64": base64.b64encode(b"TEXT:Hello").decode("ascii"),
            },
        )
        assert resp.status_code == 401
