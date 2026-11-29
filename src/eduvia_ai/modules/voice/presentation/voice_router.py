import asyncio
import base64
import binascii

from fastapi import APIRouter, Depends, Request, WebSocket, WebSocketDisconnect

from eduvia_ai.modules.agent.presentation.schemas import (
    CitationDto,
    ProposalSummaryDto,
    ToolExecutionSummaryDto,
    UsageSummaryDto,
)
from eduvia_ai.modules.voice.application.use_cases import (
    DictateStreamUseCase,
    RunVoiceTurnUseCase,
    StreamVoiceSessionUseCase,
)
from eduvia_ai.modules.voice.domain.models import VoiceTurnInput
from eduvia_ai.modules.voice.presentation.schemas import (
    DictateRequest,
    DictateResponse,
    VoiceTurnRequest,
    VoiceTurnResponse,
)
from eduvia_ai.shared.domain.errors import EduviaAiError
from eduvia_ai.shared.domain.models import TeacherContextClaims
from eduvia_ai.shared.infrastructure.logging import get_correlation_id
from eduvia_ai.shared.presentation.http.dependencies import (
    require_teacher_context,
    verify_service_auth,
)

voice_router = APIRouter(prefix="/voice", tags=["voice"])


@voice_router.post(
    "/turn",
    response_model=VoiceTurnResponse,
    dependencies=[Depends(verify_service_auth)],
)
async def run_voice_turn(
    request: Request,
    payload: VoiceTurnRequest,
    teacher_ctx: TeacherContextClaims = Depends(require_teacher_context),
) -> VoiceTurnResponse:
    try:
        audio_bytes = base64.b64decode(payload.audio_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise EduviaAiError(
            "Invalid base64 audio payload.",
            code="INVALID_VOICE_AUDIO",
            status_code=400,
        ) from exc

    raw_teacher_token = request.headers.get("x-eduvia-teacher-context") or (
        payload.teacher_context_token or ""
    )
    use_case: RunVoiceTurnUseCase = request.app.state.container.run_voice_turn

    result = await use_case.execute(
        VoiceTurnInput(
            conversation_id=payload.conversation_id,
            audio_bytes=audio_bytes,
            audio_mime_type=payload.audio_mime_type,
            filename=payload.filename,
            raw_teacher_context_token=raw_teacher_token,
            teacher_context=teacher_ctx,
            correlation_id=payload.correlation_id or get_correlation_id(),
            max_allowed_tier=payload.max_allowed_tier,
            preloaded_context=payload.preloaded_context,
            permitted_tools=payload.permitted_tools,
            synthesize_audio=payload.synthesize_audio,
            voice_name=payload.voice_name,
            metadata=payload.metadata,
        )
    )
    turn = result.agent_turn
    request.app.state.container.metrics.record_turn(
        latency_ms=float(turn.latency_ms),
        total_tokens=turn.usage.total_tokens,
        estimated_cost_usd=turn.usage.estimated_cost_usd,
        out_of_scope=turn.out_of_scope,
        org_id=teacher_ctx.org_id,
        correlation_id=turn.correlation_id,
    )
    return VoiceTurnResponse(
        conversation_id=turn.conversation_id,
        transcript=result.transcript.text,
        stt_provider=result.stt_provider,
        assistant_message=turn.assistant_message,
        citations=[CitationDto.model_validate(c.model_dump()) for c in turn.citations],
        proposals_created=[
            ProposalSummaryDto.model_validate(p.model_dump())
            for p in turn.proposals_created
        ],
        tool_executions_summary=[
            ToolExecutionSummaryDto.model_validate(t.model_dump())
            for t in turn.tool_executions_summary
        ],
        audio_base64=result.audio_base64,
        audio_mime_type=result.audio_mime_type,
        tts_provider=result.tts_provider,
        usage=UsageSummaryDto(
            input_tokens=turn.usage.input_tokens,
            output_tokens=turn.usage.output_tokens,
            total_tokens=turn.usage.total_tokens,
            estimated_cost_usd=turn.usage.estimated_cost_usd,
            latency_ms=turn.latency_ms,
        ),
        provider=turn.provider,
        model=turn.model,
        finish_reason=turn.finish_reason,
        out_of_scope=turn.out_of_scope,
        summary_update=turn.summary_update,
        correlation_id=turn.correlation_id,
    )


@voice_router.post(
    "/dictate",
    response_model=DictateResponse,
    dependencies=[Depends(verify_service_auth)],
)
async def dictate_stream_chunk(
    request: Request,
    payload: DictateRequest,
    _teacher_ctx: TeacherContextClaims = Depends(require_teacher_context),
) -> DictateResponse:
    audio_bytes = b""
    if payload.audio_base64:
        try:
            audio_bytes = base64.b64decode(payload.audio_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise EduviaAiError(
                "Invalid base64 audio payload.",
                code="INVALID_VOICE_AUDIO",
                status_code=400,
            ) from exc

    use_case: DictateStreamUseCase = request.app.state.container.dictate_stream
    result = await use_case.execute(
        session_id=payload.session_id,
        action=payload.action,
        audio_bytes=audio_bytes,
        audio_mime_type=payload.audio_mime_type,
        filename=payload.filename,
        draft_prefix=payload.draft_prefix,
        context_hints=payload.context_hints,
        reset_segment=payload.reset_segment,
        max_allowed_tier=payload.max_allowed_tier,
    )
    return DictateResponse(
        session_id=result.session_id,
        transcript=result.transcript,
        segment_text=result.segment_text,
        raw_segment=result.raw_segment,
        stt_provider=result.stt_provider,
        is_final=result.is_final,
    )


@voice_router.websocket("/stream")
async def stream_voice_websocket(websocket: WebSocket) -> None:
    """Phase 9b real-time WebSocket voice gateway with VAD commit and barge-in."""
    container = websocket.app.state.container
    raw_token = websocket.headers.get("x-eduvia-teacher-context") or ""
    if not raw_token:
        await websocket.close(code=4401, reason="Missing X-Eduvia-Teacher-Context.")
        return
    try:
        teacher_ctx = container.teacher_context_verifier.verify(raw_token)
    except Exception:
        await websocket.close(code=4401, reason="Invalid teacher context token.")
        return

    await websocket.accept()
    session_use_case: StreamVoiceSessionUseCase = container.stream_voice_session
    audio_chunks: list[bytes] = []
    barge_in = asyncio.Event()

    try:
        while True:
            frame = await websocket.receive_json()
            frame_type = str(frame.get("type") or "")

            if frame_type == "barge_in":
                barge_in.set()
                audio_chunks.clear()
                await websocket.send_json(
                    {"event": "status", "data": {"phase": "barge_in_ack"}}
                )
                continue

            if frame_type == "audio_chunk":
                raw_b64 = str(frame.get("audio_base64") or "")
                if raw_b64:
                    audio_chunks.append(base64.b64decode(raw_b64))
                continue

            if frame_type == "commit":
                barge_in.clear()
                combined_audio = b"".join(audio_chunks)
                audio_chunks.clear()
                voice_input = VoiceTurnInput(
                    conversation_id=teacher_ctx.conversation_id,
                    audio_bytes=combined_audio,
                    audio_mime_type=str(frame.get("audio_mime_type") or "audio/webm"),
                    raw_teacher_context_token=raw_token,
                    teacher_context=teacher_ctx,
                    synthesize_audio=bool(frame.get("synthesize_audio", True)),
                    voice_name=str(frame.get("voice_name") or "alloy"),
                )
                async for ev in session_use_case.process_utterance(
                    voice_input,
                    barge_in_event=barge_in,
                ):
                    await websocket.send_json({"event": ev.event, "data": ev.data})
    except WebSocketDisconnect:
        barge_in.set()
