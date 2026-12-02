from typing import Any

from langchain_core.messages import SystemMessage

from eduvia_ai.agent.prompts.system_prompt import TEACHER_SYSTEM_PROMPT
from eduvia_ai.integrations.teacher_context import TeacherContextClaims


def build_context_messages(
    *,
    teacher_context: TeacherContextClaims,
    input_mode: str,
    workspace_context: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    rag_context_text: str | None = None,
) -> list[SystemMessage]:
    """Construct bounded LangChain SystemMessage blocks for an Eduvia teacher turn."""
    ctx_data = workspace_context or {}
    teacher_info = ctx_data.get("teacher") if isinstance(ctx_data.get("teacher"), dict) else {}
    org_info = ctx_data.get("organization") if isinstance(ctx_data.get("organization"), dict) else {}
    prefs = ctx_data.get("preferences") if isinstance(ctx_data.get("preferences"), dict) else {}
    workspace = (
        ctx_data.get("workspaceSummary")
        if isinstance(ctx_data.get("workspaceSummary"), dict)
        else {}
    )

    context_parts = [
        f"org_id={teacher_context.org_id}",
        f"teacher_id={teacher_context.teacher_id}",
        f"input_mode={input_mode}",
        f"billing_tier={ctx_data.get('billingTier') or teacher_context.billing_tier}",
        f"tone={prefs.get('tone') or 'professional'}",
    ]
    if teacher_info.get("name"):
        context_parts.append(f"teacher_name={teacher_info['name']}")
    if org_info.get("name"):
        context_parts.append(f"organization={org_info['name']}")
    if org_info.get("country"):
        context_parts.append(f"country={org_info['country']}")

    messages: list[SystemMessage] = [
        SystemMessage(content=TEACHER_SYSTEM_PROMPT),
        SystemMessage(content="Active context: " + ", ".join(context_parts) + "."),
    ]

    custom_notes = prefs.get("customNotes")
    if isinstance(custom_notes, str) and custom_notes.strip():
        messages.append(SystemMessage(content=f"Teacher preference notes: {custom_notes.strip()}"))

    subjects = workspace.get("subjects") or []
    if isinstance(subjects, list) and subjects:
        names = ", ".join(str(item.get("name")) for item in subjects[:15] if isinstance(item, dict) and item.get("name"))
        if names:
            messages.append(SystemMessage(content=f"Organization active subjects: {names}."))

    ui_context = (metadata or {}).get("uiContext")
    if isinstance(ui_context, dict):
        ui_parts: list[str] = []
        if ui_context.get("currentViewId"):
            ui_parts.append(f"view={ui_context['currentViewId']}")
        active_entities = ui_context.get("activeEntityIds")
        if isinstance(active_entities, dict) and active_entities:
            pairs = ", ".join(f"{k}={v}" for k, v in list(active_entities.items())[:6] if v)
            if pairs:
                ui_parts.append(f"active_entities=({pairs})")
        selected_ids = ui_context.get("selectedBoardObjectIds")
        if isinstance(selected_ids, list) and selected_ids:
            ui_parts.append(
                "selected_board_objects=" + ",".join(str(item) for item in selected_ids[:10])
            )
        if ui_parts:
            messages.append(
                SystemMessage(content="Active frontend UI context: " + "; ".join(ui_parts) + ".")
            )

    if rag_context_text and rag_context_text.strip():
        messages.append(SystemMessage(content=rag_context_text.strip()))

    return messages
