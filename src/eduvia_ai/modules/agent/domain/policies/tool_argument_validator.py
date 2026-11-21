from typing import Any

from eduvia_ai.modules.agent.domain.models import ToolSpec


class ToolArgumentValidator:
    """Validates model-supplied tool arguments against declared JSON Schema constraints."""

    def validate(self, spec: ToolSpec, arguments: dict[str, Any]) -> list[str]:
        schema = spec.parameters_schema or {}
        if not schema or schema.get("type") != "object":
            return []

        errors: list[str] = []
        properties = schema.get("properties") or {}
        required = schema.get("required") or []

        for req_key in required:
            val = arguments.get(req_key)
            if val is None or (isinstance(val, str) and not val.strip()):
                errors.append(f"Missing or empty required argument '{req_key}'.")

        if schema.get("additionalProperties") is False and isinstance(properties, dict):
            unknown_keys = [k for k in arguments if k not in properties]
            if unknown_keys:
                errors.append(f"Unsupported argument(s): {', '.join(sorted(unknown_keys))}.")

        if isinstance(properties, dict):
            for key, value in arguments.items():
                prop_schema = properties.get(key)
                if not isinstance(prop_schema, dict) or value is None:
                    continue
                errors.extend(self._validate_value(key, value, prop_schema))

        return errors

    def _validate_value(
        self,
        name: str,
        value: Any,
        prop_schema: dict[str, Any],
    ) -> list[str]:
        errors: list[str] = []
        expected_type = prop_schema.get("type")

        if expected_type == "string":
            if not isinstance(value, str):
                return [f"Argument '{name}' must be a string."]
            min_len = prop_schema.get("minLength")
            max_len = prop_schema.get("maxLength")
            if isinstance(min_len, int) and len(value.strip()) < min_len:
                errors.append(f"Argument '{name}' must have length >= {min_len}.")
            if isinstance(max_len, int) and len(value) > max_len:
                errors.append(f"Argument '{name}' must have length <= {max_len}.")
        elif expected_type == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                return [f"Argument '{name}' must be an integer."]
            errors.extend(self._check_numeric_bounds(name, value, prop_schema))
        elif expected_type == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return [f"Argument '{name}' must be a number."]
            errors.extend(self._check_numeric_bounds(name, value, prop_schema))
        elif expected_type == "boolean":
            if not isinstance(value, bool):
                return [f"Argument '{name}' must be a boolean."]
        elif expected_type == "array":
            if not isinstance(value, list):
                return [f"Argument '{name}' must be an array."]
        elif expected_type == "object" and not isinstance(value, dict):
            return [f"Argument '{name}' must be an object."]

        enum_vals = prop_schema.get("enum")
        if isinstance(enum_vals, list) and value not in enum_vals:
            errors.append(f"Argument '{name}' must be one of {enum_vals}.")

        return errors

    @staticmethod
    def _check_numeric_bounds(
        name: str,
        value: int | float,
        prop_schema: dict[str, Any],
    ) -> list[str]:
        errors: list[str] = []
        minimum = prop_schema.get("minimum")
        maximum = prop_schema.get("maximum")
        if isinstance(minimum, (int, float)) and value < minimum:
            errors.append(f"Argument '{name}' must be >= {minimum}.")
        if isinstance(maximum, (int, float)) and value > maximum:
            errors.append(f"Argument '{name}' must be <= {maximum}.")
        return errors
