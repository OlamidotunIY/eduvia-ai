from typing import Any, Literal

from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    InterruptOnConfig,
)

from eduvia_ai.tools.formatter import build_approval_summary
from eduvia_ai.tools.schemas import InterruptSummary, ToolSpec


def effective_requires_approval(spec: ToolSpec) -> bool:
    """Resolve whether a tool requires human-in-the-loop approval.

    Defaults to True for write (mutation) tools and False for read (query) tools,
    while honoring explicit org/teacher catalog overrides via `spec.requires_approval`.
    """
    if spec.always_require_approval:
        return True
    if spec.requires_approval is not None:
        return bool(spec.requires_approval)
    return spec.mode == "write"


def build_hitl_middleware(tool_specs: list[ToolSpec]) -> AgentMiddleware | None:
    """Build LangChain HumanInTheLoopMiddleware for tools requiring approval."""
    approval_specs = [spec for spec in tool_specs if effective_requires_approval(spec)]
    if not approval_specs:
        return None

    interrupt_on: dict[str, bool | InterruptOnConfig] = {}
    for spec in approval_specs:
        interrupt_on[spec.name] = InterruptOnConfig(
            allowed_decisions=["approve", "edit", "reject"],
            description=f"Approve Eduvia action: {spec.name}",
        )

    return HumanInTheLoopMiddleware(
        interrupt_on=interrupt_on,
        description_prefix="Teacher approval required before executing Eduvia action",
        interrupt_mode="batched",
    )


def build_hitl_resume_payload(
    *,
    decision: Literal["approve", "edit", "reject"],
    tool_name: str | None = None,
    edited_arguments: dict[str, Any] | None = None,
    feedback: str | None = None,
) -> dict[str, Any]:
    """Build the HITLResponse payload expected by LangChain HumanInTheLoopMiddleware."""
    if decision == "approve":
        return {"decisions": [{"type": "approve"}]}

    if decision == "edit":
        return {
            "decisions": [
                {
                    "type": "edit",
                    "edited_action": {
                        "name": tool_name or "",
                        "args": edited_arguments or {},
                    },
                }
            ]
        }

    reject_entry: dict[str, Any] = {"type": "reject"}
    if feedback:
        reject_entry["message"] = feedback
    return {"decisions": [reject_entry]}


def extract_interrupt_summaries(
    raw_interrupts: Any,
    *,
    specs_by_name: dict[str, ToolSpec] | None = None,
) -> list[InterruptSummary]:
    """Convert LangGraph __interrupt__ entries into Eduvia InterruptSummary models."""
    if not raw_interrupts:
        return []

    summaries: list[InterruptSummary] = []
    specs = specs_by_name or {}

    for idx, item in enumerate(raw_interrupts):
        interrupt_id = str(getattr(item, "id", None) or f"interrupt-{idx}")
        value = getattr(item, "value", item)
        if not isinstance(value, dict):
            continue

        action_requests = value.get("action_requests") or []
        for req_idx, action in enumerate(action_requests):
            if not isinstance(action, dict):
                continue
            tool_name = str(action.get("name") or "")
            args = dict(action.get("args") or {})
            spec = specs.get(tool_name)
            summaries.append(
                InterruptSummary(
                    interrupt_id=f"{interrupt_id}:{req_idx}"
                    if len(action_requests) > 1
                    else interrupt_id,
                    tool_name=tool_name,
                    arguments=args,
                    human_summary=build_approval_summary(tool_name, args),
                    risk_level=spec.risk_level if spec is not None else None,
                    allowed_decisions=["approve", "edit", "reject"],
                )
            )
    return summaries
