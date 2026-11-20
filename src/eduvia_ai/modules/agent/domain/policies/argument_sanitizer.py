from typing import Any


class ArgumentSanitizer:
    """Strips tenant, teacher, and privilege keys from model-supplied tool arguments."""

    _FORBIDDEN_IDENTITY_KEYS = frozenset(
        {
            "orgid",
            "org_id",
            "organizationid",
            "organization_id",
            "teacherid",
            "teacher_id",
            "userid",
            "user_id",
            "actorid",
            "actor_id",
            "permissions",
            "permissions_snapshot",
            "billing_tier",
            "billingtier",
            "role",
        }
    )

    def sanitize(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._sanitize_dict(arguments)

    def _sanitize_dict(self, mapping: dict[str, Any]) -> dict[str, Any]:
        cleaned: dict[str, Any] = {}
        for key, value in mapping.items():
            normalized = key.replace("-", "_").lower()
            if normalized in self._FORBIDDEN_IDENTITY_KEYS:
                continue
            cleaned[key] = self._sanitize_value(value)
        return cleaned

    def _sanitize_value(self, value: Any) -> Any:
        if isinstance(value, dict):
            return self._sanitize_dict(value)
        if isinstance(value, list):
            return [self._sanitize_value(item) for item in value]
        return value
