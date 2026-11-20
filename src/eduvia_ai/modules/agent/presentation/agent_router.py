from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends, Request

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
    result = await container.run_agent_turn.execute(
        AgentTurnInput(
            conversation_id=payload.conversation_id,
            message=payload.message,
            input_mode=payload.input_mode,
            teacher_context=teacher_ctx,
            correlation_id=payload.correlation_id or get_correlation_id(),
            model_override=payload.model_override,
            metadata=payload.metadata,
        )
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
        correlation_id=result.correlation_id,
    )
