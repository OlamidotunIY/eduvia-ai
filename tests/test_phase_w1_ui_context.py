import time

from eduvia_ai.modules.agent.domain.models import AgentStreamEvent, AgentTurnInput
from eduvia_ai.modules.agent.infrastructure.prompts import EduviaTeacherPromptBuilder
from eduvia_ai.shared.domain.models import TeacherContextClaims


def test_prompt_builder_injects_frontend_ui_context() -> None:
    now = int(time.time())
    ctx = TeacherContextClaims(
        teacher_id="teacher-1",
        org_id="org-1",
        conversation_id="conv-1",
        correlation_id="corr-1",
        permissions_snapshot=["boards:read"],
        billing_tier="pro",
        iat=now,
        exp=now + 120,
    )
    turn_input = AgentTurnInput(
        conversation_id="conv-1",
        message="Solve the circled equation on this board",
        teacher_context=ctx,
        metadata={
            "uiContext": {
                "currentViewId": "board.workspace",
                "activeEntityIds": {
                    "classroomId": "cls-1",
                    "lessonId": "les-42",
                    "boardId": "brd-42",
                },
                "selectedBoardObjectIds": ["obj-eq-1"],
            }
        },
    )

    messages = EduviaTeacherPromptBuilder().build_messages(turn_input)
    system_contents = "\n".join(m.content for m in messages if m.role == "system")
    assert "view=board.workspace" in system_contents
    assert "boardId=brd-42" in system_contents
    assert "selected_board_objects=obj-eq-1" in system_contents


def test_agent_stream_event_supports_ui_action() -> None:
    evt = AgentStreamEvent(
        event="ui_action",
        data={
            "actionType": "deep_link_card",
            "viewId": "board.workspace",
            "route": "/organizations/org-1/lessons/les-42/board",
        },
    )
    assert evt.event == "ui_action"
    assert evt.data["actionType"] == "deep_link_card"
