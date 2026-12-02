import json
from collections.abc import Awaitable, Callable
from typing import Any, cast

from langchain.agents.middleware import (
    AgentMiddleware,
    ToolCallRequest,
    ToolErrorMiddleware,
    ToolRetryMiddleware,
)
from langchain_core.messages import ToolCall, ToolMessage
from langgraph.types import Command

from eduvia_ai.core.errors import AuthorizationError, ExternalServiceError
from eduvia_ai.tools.sanitizer import ArgumentSanitizer
from eduvia_ai.tools.schemas import ToolSpec
from eduvia_ai.tools.validator import ToolArgumentValidator


class ToolGuardMiddleware(AgentMiddleware):
    """Sanitizes forbidden tenant keys, validates JSON schema, and suppresses duplicate reads."""

    def __init__(
        self,
        *,
        specs_by_name: dict[str, ToolSpec],
        sanitizer: ArgumentSanitizer | None = None,
        validator: ToolArgumentValidator | None = None,
    ) -> None:
        super().__init__()
        self._specs = specs_by_name
        self._sanitizer = sanitizer or ArgumentSanitizer()
        self._validator = validator or ToolArgumentValidator()
        self._seen_read_signatures: set[str] = set()

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        tool_call = request.tool_call
        tool_name = str(tool_call.get("name") or "")
        tool_call_id = str(tool_call.get("id") or "")
        raw_args = dict(tool_call.get("args") or {})

        sanitized = self._sanitizer.sanitize(raw_args)
        spec = self._specs.get(tool_name)

        if spec is not None:
            errors = self._validator.validate(spec, sanitized)
            if errors:
                payload = {
                    "status": "invalid_arguments",
                    "tool": tool_name,
                    "errors": errors,
                }
                return ToolMessage(
                    content=json.dumps(payload),
                    name=tool_name,
                    tool_call_id=tool_call_id,
                    status="error",
                )

            if spec.mode == "read":
                sig = f"{tool_name}:{json.dumps(sanitized, sort_keys=True)}"
                if sig in self._seen_read_signatures:
                    payload = {
                        "status": "duplicate_skipped",
                        "reason": "Duplicate lookup suppressed by loop breaker.",
                    }
                    return ToolMessage(
                        content=json.dumps(payload),
                        name=tool_name,
                        tool_call_id=tool_call_id,
                    )
                self._seen_read_signatures.add(sig)

        updated_call = cast(ToolCall, {**tool_call, "args": sanitized})
        return await handler(request.override(tool_call=updated_call))


def _format_tool_error(exc: Exception, _request: ToolCallRequest) -> str:
    if isinstance(exc, AuthorizationError):
        return json.dumps({"status": "denied", "error": exc.message})
    if isinstance(exc, ExternalServiceError):
        return json.dumps({"status": "error", "code": exc.code, "error": exc.message})
    return json.dumps({"status": "error", "error": str(exc)})


def build_tool_guard_middleware(
    *,
    specs_by_name: dict[str, ToolSpec],
) -> list[AgentMiddleware[Any, Any]]:
    """Compose Eduvia's ToolGuardMiddleware with LangChain ToolRetry & ToolError middleware."""
    return [
        ToolGuardMiddleware(specs_by_name=specs_by_name),
        ToolRetryMiddleware(
            max_retries=2,
            initial_delay=0.5,
            backoff_factor=2.0,
            jitter=True,
        ),
        ToolErrorMiddleware(on_error=_format_tool_error),
    ]
