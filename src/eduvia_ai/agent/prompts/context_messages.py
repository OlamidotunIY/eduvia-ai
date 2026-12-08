from typing import Any

from langchain_core.messages import SystemMessage

from eduvia_ai.agent.prompts.system_prompt import TEACHER_SYSTEM_PROMPT
from eduvia_ai.integrations.teacher_context import TeacherContextClaims


def build_turn_attachment_messages(
    *,
    metadata: dict[str, Any] | None = None,
    contexts: list[dict[str, Any]] | None = None,
    attachments: list[dict[str, Any]] | None = None,
) -> list[SystemMessage]:
    """Build per-turn SystemMessage blocks for explicitly attached UI contexts and files."""
    messages: list[SystemMessage] = []

    attached_contexts = contexts if contexts else (metadata or {}).get("contexts")
    if isinstance(attached_contexts, list) and attached_contexts:
        ctx_lines: list[str] = []
        for item in attached_contexts[:20]:
            if isinstance(item, dict):
                cat = str(item.get("category") or "entity")
                label = str(item.get("label") or item.get("id") or "")
                entity_id = str(item.get("id") or "")
                if label:
                    ctx_lines.append(
                        f"- {cat}: {label}" + (f" (id={entity_id})" if entity_id else "")
                    )
            elif isinstance(item, str) and item.strip():
                ctx_lines.append(f"- {item.strip()}")
        if ctx_lines:
            messages.append(
                SystemMessage(
                    content=(
                        "Explicitly attached Eduvia workspace contexts for this turn "
                        "(prioritize these entities):\n" + "\n".join(ctx_lines)
                    )
                )
            )

    attached_files = attachments if attachments else (metadata or {}).get("attachments")
    if isinstance(attached_files, list) and attached_files:
        file_blocks: list[str] = []
        for file_item in attached_files[:8]:
            if not isinstance(file_item, dict):
                continue
            name = str(file_item.get("name") or "attachment")
            mime = str(file_item.get("mimeType") or file_item.get("mime_type") or "")
            text_content = file_item.get("textContent") or file_item.get("text_content")
            header = f"File: {name}" + (f" ({mime})" if mime else "")
            if isinstance(text_content, str) and text_content.strip():
                file_blocks.append(f"{header}\n```\n{text_content[:12000]}\n```")
            else:
                file_blocks.append(header)
        if file_blocks:
            messages.append(
                SystemMessage(
                    content="User-attached files for this turn:\n" + "\n\n".join(file_blocks)
                )
            )

    return messages


def build_context_messages(
    *,
    teacher_context: TeacherContextClaims,
    input_mode: str,
    workspace_context: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    contexts: list[dict[str, Any]] | None = None,
    attachments: list[dict[str, Any]] | None = None,
    rag_context_text: str | None = None,
) -> list[SystemMessage]:
    """Construct bounded LangChain SystemMessage blocks for an Eduvia teacher turn."""
    ctx_data: dict[str, Any] = workspace_context or {}
    raw_teacher = ctx_data.get("teacher")
    teacher_info: dict[str, Any] = raw_teacher if isinstance(raw_teacher, dict) else {}
    raw_org = ctx_data.get("organization")
    org_info: dict[str, Any] = raw_org if isinstance(raw_org, dict) else {}
    raw_prefs = ctx_data.get("preferences")
    prefs: dict[str, Any] = raw_prefs if isinstance(raw_prefs, dict) else {}
    raw_workspace = ctx_data.get("workspaceSummary")
    workspace: dict[str, Any] = raw_workspace if isinstance(raw_workspace, dict) else {}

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
        names = ", ".join(
            str(item.get("name"))
            for item in subjects[:15]
            if isinstance(item, dict) and item.get("name")
        )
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

    messages.extend(
        build_turn_attachment_messages(
            metadata=metadata,
            contexts=contexts,
            attachments=attachments,
        )
    )

    return messages
