from typing import Any

from eduvia_ai.modules.agent.domain.models import AgentContext, AgentTurnInput
from eduvia_ai.modules.agent.domain.ports import ContextBuilderPort
from eduvia_ai.shared.domain.errors import ExternalServiceError
from eduvia_ai.shared.domain.models import ChatMessage
from eduvia_ai.shared.domain.ports import EduviaBackendPort
from eduvia_ai.shared.infrastructure.logging import get_logger

logger = get_logger("agent.context_builder")


class BackendContextBuilder(ContextBuilderPort):
    """Hydrates teacher, organization, preferences, and conversation history from NestJS."""

    def __init__(
        self,
        *,
        backend_port: EduviaBackendPort | None = None,
        strict_backend_context: bool = False,
        max_recent_messages: int = 12,
    ) -> None:
        self._backend = backend_port
        self._strict = strict_backend_context
        self._max_recent = max_recent_messages

    async def build_context(self, turn_input: AgentTurnInput) -> AgentContext:
        ctx = turn_input.teacher_context
        fallback = AgentContext(
            billing_tier=ctx.billing_tier,
            permissions=list(ctx.permissions_snapshot),
            hydrated_from_backend=False,
        )

        if turn_input.preloaded_context is not None:
            return self.map_payload(turn_input.preloaded_context, fallback)

        if self._backend is None or not turn_input.raw_teacher_context_token:
            return fallback

        try:
            payload = await self._backend.get_context(
                teacher_context_token=turn_input.raw_teacher_context_token,
                conversation_id=turn_input.conversation_id,
                correlation_id=turn_input.correlation_id or ctx.correlation_id or "",
                include_workspace_summary=True,
            )
        except ExternalServiceError as exc:
            if self._strict:
                raise
            logger.warning(
                "backend_context_unavailable_using_token_claims",
                conversation_id=turn_input.conversation_id,
                error=str(exc),
            )
            return fallback

        return self.map_payload(payload, fallback)

    def map_payload(
        self,
        payload: dict[str, Any],
        fallback: AgentContext | None = None,
    ) -> AgentContext:
        base_permissions = fallback.permissions if fallback is not None else []
        base_tier = fallback.billing_tier if fallback is not None else "unknown"
        teacher = payload.get("teacher") or {}
        org = payload.get("organization") or {}
        prefs = payload.get("preferences") or {}
        convo = payload.get("conversation") or {}
        raw_messages = payload.get("recentMessages") or []

        first_name = str(teacher.get("firstName") or "").strip()
        last_name = str(teacher.get("lastName") or "").strip()
        teacher_name = f"{first_name} {last_name}".strip() or None

        history: list[ChatMessage] = []
        for msg in raw_messages[-self._max_recent :]:
            role_raw = str(msg.get("role") or "")
            content = str(msg.get("content") or "")
            if not content:
                continue
            if role_raw == "teacher":
                history.append(ChatMessage(role="user", content=content))
            elif role_raw == "system":
                history.append(ChatMessage(role="system", content=content))
            else:
                history.append(ChatMessage(role="assistant", content=content))

        return AgentContext(
            teacher_name=teacher_name,
            teacher_timezone=str(teacher.get("timezone") or "UTC"),
            org_name=org.get("name"),
            org_country=org.get("country"),
            billing_tier=str(org.get("billingTier") or base_tier),
            permissions=[str(p) for p in (payload.get("permissions") or base_permissions)],
            tone=str(prefs.get("tone") or "warm"),
            custom_notes=prefs.get("customNotes"),
            conversation_summary=convo.get("summary"),
            recent_messages=history,
            workspace_summary=payload.get("workspaceSummary") or {},
            hydrated_from_backend=True,
        )
