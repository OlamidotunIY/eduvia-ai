import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from eduvia_ai.agent.state import AgentResumeInput, AgentTurnInput, AgentTurnResult
from eduvia_ai.api.deps import require_teacher_context, verify_service_auth
from eduvia_ai.api.schemas.agent import (
    AgentResumeRequest,
    AgentTurnRequest,
    AgentTurnResponse,
    CitationDto,
    InterruptSummaryDto,
    ToolExecutionSummaryDto,
    UsageSummaryDto,
)
from eduvia_ai.core.logging import get_correlation_id
from eduvia_ai.core.runtime import AppRuntime
from eduvia_ai.integrations.service_auth import ServiceTokenClaims
from eduvia_ai.integrations.teacher_context import TeacherContextClaims

router = APIRouter(prefix="/agent", tags=["agent"])


def _to_response(result: AgentTurnResult) -> AgentTurnResponse:
    return AgentTurnResponse(
        conversation_id=result.conversation_id,
        assistant_message=result.assistant_message,
        citations=[CitationDto.model_validate(c.model_dump()) for c in result.citations],
        tool_executions_summary=[
            ToolExecutionSummaryDto.model_validate(t.model_dump())
            for t in result.tool_executions_summary
        ],
        interrupts=[InterruptSummaryDto.model_validate(i.model_dump()) for i in result.interrupts],
        interrupted=result.interrupted,
        usage=UsageSummaryDto(
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            reasoning_tokens=result.usage.reasoning_tokens,
            total_tokens=result.usage.total_tokens,
            context_limit=result.usage.context_limit,
            estimated_cost_usd=result.usage.estimated_cost_usd,
            latency_ms=result.latency_ms,
        ),
        provider=result.provider,
        model=result.model,
        finish_reason=result.finish_reason,
        out_of_scope=result.out_of_scope,
        summary_update=result.summary_update,
        correlation_id=result.correlation_id,
    )


def _sse_response(stream: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/turn", response_model=AgentTurnResponse)
async def run_agent_turn(
    request: Request,
    payload: AgentTurnRequest,
    _service_claims: ServiceTokenClaims = Depends(verify_service_auth),
    teacher_ctx: TeacherContextClaims = Depends(require_teacher_context),
) -> AgentTurnResponse:
    runtime: AppRuntime = request.app.state.runtime
    result = await runtime.agent_runner.run_turn(
        AgentTurnInput(
            conversation_id=payload.conversation_id,
            message=payload.message,
            input_mode=payload.input_mode,
            effort=payload.effort,
            teacher_context=teacher_ctx,
            raw_teacher_context_token=request.headers.get("X-Eduvia-Teacher-Context"),
            correlation_id=payload.correlation_id or get_correlation_id(),
            max_allowed_tier=payload.max_allowed_tier,
            preloaded_context=payload.preloaded_context,
            permitted_tools=payload.permitted_tools,
            contexts=payload.contexts,
            attachments=payload.attachments,
            metadata=payload.metadata,
        )
    )
    runtime.metrics.record_turn(
        latency_ms=float(result.latency_ms),
        total_tokens=result.usage.total_tokens,
        estimated_cost_usd=result.usage.estimated_cost_usd,
        out_of_scope=result.out_of_scope,
        org_id=teacher_ctx.org_id,
        correlation_id=result.correlation_id,
    )
    return _to_response(result)


@router.post("/turn/stream")
async def stream_agent_turn(
    request: Request,
    payload: AgentTurnRequest,
    _service_claims: ServiceTokenClaims = Depends(verify_service_auth),
    teacher_ctx: TeacherContextClaims = Depends(require_teacher_context),
) -> StreamingResponse:
    runtime: AppRuntime = request.app.state.runtime
    turn_input = AgentTurnInput(
        conversation_id=payload.conversation_id,
        message=payload.message,
        input_mode=payload.input_mode,
        effort=payload.effort,
        teacher_context=teacher_ctx,
        raw_teacher_context_token=request.headers.get("X-Eduvia-Teacher-Context"),
        correlation_id=payload.correlation_id or get_correlation_id(),
        max_allowed_tier=payload.max_allowed_tier,
        preloaded_context=payload.preloaded_context,
        permitted_tools=payload.permitted_tools,
        contexts=payload.contexts,
        attachments=payload.attachments,
        metadata=payload.metadata,
    )

    async def event_stream() -> AsyncIterator[str]:
        async for evt in runtime.agent_runner.stream_turn(turn_input):
            if evt.event == "done" and isinstance(evt.data, dict):
                usage = evt.data.get("usage") or {}
                runtime.metrics.record_turn(
                    latency_ms=float(usage.get("latency_ms", 0.0)),
                    total_tokens=int(usage.get("total_tokens", 0)),
                    estimated_cost_usd=float(usage.get("estimated_cost_usd", 0.0)),
                    out_of_scope=bool(evt.data.get("out_of_scope", False)),
                    org_id=teacher_ctx.org_id,
                    correlation_id=turn_input.correlation_id,
                )
            yield f"event: {evt.event}\ndata: {json.dumps(evt.data)}\n\n"

    return _sse_response(event_stream())


@router.post("/turn/resume", response_model=AgentTurnResponse)
async def resume_agent_turn(
    request: Request,
    payload: AgentResumeRequest,
    _service_claims: ServiceTokenClaims = Depends(verify_service_auth),
    teacher_ctx: TeacherContextClaims = Depends(require_teacher_context),
) -> AgentTurnResponse:
    runtime: AppRuntime = request.app.state.runtime
    result = await runtime.agent_runner.resume_turn(
        AgentResumeInput(
            conversation_id=payload.conversation_id,
            decision=payload.decision,
            edited_arguments=payload.edited_arguments,
            feedback=payload.feedback,
            teacher_context=teacher_ctx,
            raw_teacher_context_token=request.headers.get("X-Eduvia-Teacher-Context"),
            correlation_id=payload.correlation_id or get_correlation_id(),
            max_allowed_tier=payload.max_allowed_tier,
            permitted_tools=payload.permitted_tools,
            metadata=payload.metadata,
        )
    )
    return _to_response(result)


@router.post("/turn/resume/stream")
async def stream_resume_agent_turn(
    request: Request,
    payload: AgentResumeRequest,
    _service_claims: ServiceTokenClaims = Depends(verify_service_auth),
    teacher_ctx: TeacherContextClaims = Depends(require_teacher_context),
) -> StreamingResponse:
    runtime: AppRuntime = request.app.state.runtime
    resume_input = AgentResumeInput(
        conversation_id=payload.conversation_id,
        decision=payload.decision,
        edited_arguments=payload.edited_arguments,
        feedback=payload.feedback,
        teacher_context=teacher_ctx,
        raw_teacher_context_token=request.headers.get("X-Eduvia-Teacher-Context"),
        correlation_id=payload.correlation_id or get_correlation_id(),
        max_allowed_tier=payload.max_allowed_tier,
        permitted_tools=payload.permitted_tools,
        metadata=payload.metadata,
    )

    async def event_stream() -> AsyncIterator[str]:
        async for evt in runtime.agent_runner.stream_resume(resume_input):
            yield f"event: {evt.event}\ndata: {json.dumps(evt.data)}\n\n"

    return _sse_response(event_stream())
