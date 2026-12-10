from typing import Any

from eduvia_ai.tools.schemas import ToolExecutionSummary

_TOOL_STATUS_LABELS: dict[str, str] = {
    "search_knowledge_base": "Searching Eduvia knowledge base…",
    "get_my_classrooms": "Checking your classrooms…",
    "list_classrooms": "Checking your classrooms…",
    "get_classroom": "Inspecting classroom details…",
    "get_my_lessons": "Checking your lesson schedule…",
    "bulk_update_lessons": "Updating scheduled lessons in bulk…",
    "list_lessons": "Checking lesson schedule…",
    "get_lesson": "Inspecting lesson details…",
    "get_board": "Inspecting the learning board…",
    "solve_board_math": "Solving math on the learning board…",
    "plot_board_graph": "Plotting graph on the learning board…",
    "search_questions": "Searching question bank…",
    "get_student_progress": "Reviewing student progress…",
    "list_lesson_reports": "Reviewing lesson reports…",
}


def describe_tool_batch(tool_names: list[str]) -> str:
    if not tool_names:
        return "Running workspace tools…"
    first = tool_names[0]
    if first in _TOOL_STATUS_LABELS:
        return _TOOL_STATUS_LABELS[first]
    readable = first.replace("_", " ").strip()
    return f"Running {readable}…"


def build_approval_summary(tool_name: str, arguments: dict[str, Any]) -> str:
    label = tool_name.replace("_", " ").capitalize()
    preview_parts = [
        f"{key}={value}"
        for key, value in arguments.items()
        if value is not None and len(str(value)) <= 80
    ][:4]
    if preview_parts:
        return f"{label} ({', '.join(preview_parts)})"
    return label


def summarize_tool_outcome(
    tool_name: str,
    status: str,
    payload: dict[str, Any],
    human_summary: str | None = None,
) -> str:
    readable = tool_name.replace("_", " ").strip()
    if status == "rejected":
        base = human_summary or readable.capitalize()
        return f"Rejected by teacher: {base}"[:180]
    if status == "duplicate_skipped":
        return f"Skipped duplicate {readable} call (already retrieved)."[:180]
    if status in ("denied", "error", "invalid_arguments", "unavailable"):
        detail = str(
            payload.get("error")
            or payload.get("message")
            or payload.get("reason")
            or status.replace("_", " ")
        ).strip()
        return f"Failed ({readable}): {detail}"[:180]

    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    if isinstance(data, dict):
        if isinstance(data.get("updatedCount"), int):
            count = int(data["updatedCount"])
            noun = "lesson" if count == 1 else "lessons"
            return f"Updated {count} {noun} via {readable}."[:180]
        if isinstance(data.get("summary"), str) and str(data["summary"]).strip():
            return str(data["summary"]).strip()[:180]
        for list_key in (
            "items",
            "classrooms",
            "lessons",
            "boards",
            "students",
            "questions",
            "sections",
            "reports",
            "assignments",
            "submissions",
            "messages",
            "results",
        ):
            val = data.get(list_key)
            if isinstance(val, list):
                count = len(val)
                noun = list_key[:-1] if count == 1 and list_key.endswith("s") else list_key
                return f"Retrieved {count} {noun} from {readable}."[:180]
        for label_key in ("title", "name", "classroomName", "subject"):
            val = data.get(label_key)
            if isinstance(val, str) and val.strip():
                return f'Loaded {readable} for "{val.strip()}".'[:180]
        if isinstance(data.get("total"), (int, float)):
            return f"Retrieved {int(data['total'])} matching records from {readable}."[:180]
    return f"Completed {readable} successfully."[:180]


def build_ui_action(
    *,
    summary: ToolExecutionSummary,
    metadata: dict[str, Any],
) -> dict[str, Any] | None:
    if summary.status not in ("succeeded", "completed"):
        return None
    ui_context = metadata.get("uiContext")
    if not isinstance(ui_context, dict):
        return None
    active = ui_context.get("activeEntityIds") or {}
    if not isinstance(active, dict):
        return None
    board_id = active.get("boardId")
    if summary.tool_name in ("solve_board_math", "plot_board_graph") and board_id:
        return {
            "actionType": "board_object_upsert",
            "boardId": board_id,
            "toolName": summary.tool_name,
        }
    return None
