from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from eduvia_ai.modules.agent.domain.models import AgentTurnInput
from eduvia_ai.modules.agent.presentation.schemas import (
    AgentTurnRequest,
    AgentTurnResponse,
    CitationDto,
    ProposalSummaryDto,
    ToolExecutionSummaryDto,
    UsageSummaryDto,
)
from eduvia_ai.shared.domain.models import ServiceTokenClaims, TeacherContextClaims
from eduvia_ai.shared.infrastructure.logging import get_correlation_id
from eduvia_ai.shared.presentation.http.dependencies import (
    require_teacher_context,
    verify_service_auth,
)

if TYPE_CHECKING:
    from eduvia_ai.container import AppContainer

router = APIRouter(prefix="/agent", tags=["agent"])


@router.post("/turn", response_model=AgentTurnResponse)
async def run_agent_turn(
    request: Request,
    payload: AgentTurnRequest,
    _service_claims: ServiceTokenClaims = Depends(verify_service_auth),
    teacher_ctx: TeacherContextClaims = Depends(require_teacher_context),
) -> AgentTurnResponse:
    container: AppContainer = request.app.state.container
    raw_teacher_token = request.headers.get("X-Eduvia-Teacher-Context")
    result = await container.run_agent_turn.execute(
        AgentTurnInput(
            conversation_id=payload.conversation_id,
            message=payload.message,
            input_mode=payload.input_mode,
            teacher_context=teacher_ctx,
            raw_teacher_context_token=raw_teacher_token,
            correlation_id=payload.correlation_id or get_correlation_id(),
            max_allowed_tier=payload.max_allowed_tier,
            preloaded_context=payload.preloaded_context,
            permitted_tools=payload.permitted_tools,
            metadata=payload.metadata,
        )
    )
    container.metrics.record_turn(
        latency_ms=float(result.latency_ms),
        total_tokens=result.usage.total_tokens,
        estimated_cost_usd=result.usage.estimated_cost_usd,
        out_of_scope=result.out_of_scope,
        org_id=teacher_ctx.org_id,
        correlation_id=result.correlation_id,
    )

    return AgentTurnResponse(
        conversation_id=result.conversation_id,
        assistant_message=result.assistant_message,
        citations=[CitationDto.model_validate(c.model_dump()) for c in result.citations],
        proposals_created=[
            ProposalSummaryDto.model_validate(p.model_dump())
            for p in result.proposals_created
        ],
        tool_executions_summary=[
            ToolExecutionSummaryDto.model_validate(t.model_dump())
            for t in result.tool_executions_summary
        ],
        usage=UsageSummaryDto(
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            total_tokens=result.usage.total_tokens,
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


@router.post("/turn/stream")
async def stream_agent_turn(
    request: Request,
    payload: AgentTurnRequest,
    _service_claims: ServiceTokenClaims = Depends(verify_service_auth),
    teacher_ctx: TeacherContextClaims = Depends(require_teacher_context),
) -> StreamingResponse:
    container: AppContainer = request.app.state.container
    raw_teacher_token = request.headers.get("X-Eduvia-Teacher-Context")
    turn_input = AgentTurnInput(
        conversation_id=payload.conversation_id,
        message=payload.message,
        input_mode=payload.input_mode,
        teacher_context=teacher_ctx,
        raw_teacher_context_token=raw_teacher_token,
        correlation_id=payload.correlation_id or get_correlation_id(),
        max_allowed_tier=payload.max_allowed_tier,
        preloaded_context=payload.preloaded_context,
        permitted_tools=payload.permitted_tools,
        metadata=payload.metadata,
    )

    async def event_stream() -> AsyncIterator[str]:
        async for evt in container.stream_agent_turn.execute(turn_input):
            if evt.event == "done" and isinstance(evt.data, dict):
                usage = evt.data.get("usage") or {}
                container.metrics.record_turn(
                    latency_ms=float(usage.get("latency_ms", 0.0)),
                    total_tokens=int(usage.get("total_tokens", 0)),
                    estimated_cost_usd=float(usage.get("estimated_cost_usd", 0.0)),
                    out_of_scope=bool(evt.data.get("out_of_scope", False)),
                    org_id=teacher_ctx.org_id,
                    correlation_id=turn_input.correlation_id,
                )
            yield f"event: {evt.event}\ndata: {json.dumps(evt.data)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
