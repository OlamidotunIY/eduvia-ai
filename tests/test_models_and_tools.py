from eduvia_ai.core.config import Settings
from eduvia_ai.models import ModelCatalog, ModelFactory, build_fallback_models, build_model_choices
from eduvia_ai.tools import ArgumentSanitizer, ToolArgumentValidator, ToolSpec, parse_raw_tool_specs


def test_model_catalog_choices_and_fallbacks(test_settings: Settings) -> None:
    catalog = ModelCatalog.from_file(test_settings.model_registry_path, allow_paid_models=True)
    factory = ModelFactory(test_settings)

    choices = build_model_choices(
        catalog=catalog,
        factory=factory,
        max_allowed_tier="medium",
        preferred_provider="gemini",
    )
    assert "low" in choices
    assert "medium" in choices
    assert "high" not in choices

    primary, fallbacks = build_fallback_models(
        catalog=catalog,
        factory=factory,
        requested_tier="medium",
        max_allowed_tier="high",
        preferred_provider="gemini",
    )
    assert primary is not None
    assert len(fallbacks) >= 1


def test_argument_sanitizer_strips_identity_keys() -> None:
    sanitizer = ArgumentSanitizer()
    cleaned = sanitizer.sanitize(
        {
            "classroomId": "cls-1",
            "org_id": "evil-org",
            "teacherId": "evil-teacher",
            "nested": {"role": "admin", "title": "Algebra"},
        }
    )
    assert cleaned == {"classroomId": "cls-1", "nested": {"title": "Algebra"}}


def test_tool_argument_validator_checks_required_and_types() -> None:
    spec = ToolSpec(
        name="schedule_lesson",
        description="Schedule a lesson",
        mode="write",
        parameters_schema={
            "type": "object",
            "properties": {
                "classroomId": {"type": "string", "minLength": 1},
                "durationMinutes": {"type": "integer", "minimum": 15, "maximum": 180},
            },
            "required": ["classroomId"],
            "additionalProperties": False,
        },
    )
    validator = ToolArgumentValidator()
    assert validator.validate(spec, {"classroomId": "cls-1", "durationMinutes": 45}) == []
    errors = validator.validate(spec, {"durationMinutes": 5, "extraKey": True})
    assert len(errors) >= 3


def test_parse_raw_tool_specs() -> None:
    specs = parse_raw_tool_specs(
        [
            {"name": "get_my_classrooms", "description": "List classrooms", "mode": "read"},
            {
                "name": "schedule_lesson",
                "description": "Schedule",
                "mode": "write",
                "alwaysRequireApproval": True,
            },
        ]
    )
    assert len(specs) == 2
    assert specs[1].mode == "write"
    assert specs[1].always_require_approval is True
