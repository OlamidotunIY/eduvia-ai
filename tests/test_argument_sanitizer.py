from eduvia_ai.modules.agent.domain.policies import ArgumentSanitizer


def test_argument_sanitizer_strips_forbidden_identity_and_tenant_keys_recursively() -> None:
    sanitizer = ArgumentSanitizer()
    raw = {
        "classroomId": "cls-1",
        "orgId": "org-spoofed",
        "org_id": "org-spoofed-2",
        "teacherId": "teacher-spoofed",
        "user_id": "user-spoofed",
        "filters": {
            "status": "active",
            "organization_id": "org-nested-spoof",
            "permissions": ["*"],
        },
        "items": [
            {"id": "1", "teacher_id": "spoof"},
            "keep-me",
        ],
    }

    cleaned = sanitizer.sanitize(raw)
    assert cleaned == {
        "classroomId": "cls-1",
        "filters": {"status": "active"},
        "items": [{"id": "1"}, "keep-me"],
    }
