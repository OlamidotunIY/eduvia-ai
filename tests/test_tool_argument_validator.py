from eduvia_ai.modules.agent.domain.models import ToolSpec
from eduvia_ai.modules.agent.domain.policies import ToolArgumentValidator


def test_tool_argument_validator_checks_required_types_enums_and_extra_keys() -> None:
    validator = ToolArgumentValidator()
    spec = ToolSpec(
        name="get_my_classrooms",
        description="List teacher classrooms",
        parameters_schema={
            "type": "object",
            "properties": {
                "classroomId": {"type": "string", "minLength": 2},
                "status": {"type": "string", "enum": ["active", "paused"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
            },
            "required": ["classroomId"],
            "additionalProperties": False,
        },
    )

    assert validator.validate(
        spec, {"classroomId": "cls-1", "status": "active", "limit": 10}
    ) == []

    missing_errors = validator.validate(spec, {"status": "active"})
    assert any("classroomId" in err for err in missing_errors)

    bad_errors = validator.validate(
        spec,
        {
            "classroomId": "cls-1",
            "status": "archived",
            "limit": 999,
            "unexpected": True,
        },
    )
    assert len(bad_errors) == 3
