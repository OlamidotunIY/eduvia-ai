import json
from typing import Any
from uuid import uuid4

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field, create_model

from eduvia_ai.integrations.nestjs_client import NestJsInternalClient
from eduvia_ai.tools.schemas import ToolSpec

_MAX_TOOL_OUTPUT_CHARS = 6000


def parse_raw_tool_specs(
    raw_tools: list[dict[str, Any]],
    *,
    include_write: bool = True,
) -> list[ToolSpec]:
    specs: list[ToolSpec] = []
    for raw in raw_tools:
        name = str(raw.get("name") or "").strip()
        if not name:
            continue
        spec = ToolSpec(
            name=name,
            description=str(raw.get("description") or f"Execute Eduvia tool {name}."),
            parameters_schema=dict(
                raw.get("parametersSchema") or raw.get("parameters_schema") or {}
            ),
            mode="write" if raw.get("mode") == "write" else "read",
            required_permission=(
                raw.get("requiredPermission") or raw.get("required_permission")
            ),
            category=raw.get("category"),
            risk_level=raw.get("riskLevel") or raw.get("risk_level"),
            always_require_approval=bool(
                raw.get("alwaysRequireApproval")
                or raw.get("always_require_approval")
                or False
            ),
        )
        if not include_write and spec.mode != "read":
            continue
        specs.append(spec)
    return specs


def _json_type_to_python(prop: dict[str, Any]) -> Any:
    json_type = prop.get("type")
    if json_type == "string":
        return str
    if json_type == "integer":
        return int
    if json_type == "number":
        return float
    if json_type == "boolean":
        return bool
    if json_type == "array":
        return list[Any]
    if json_type == "object":
        return dict[str, Any]
    return Any


def _build_args_model(spec: ToolSpec) -> type[BaseModel]:
    schema = spec.parameters_schema or {}
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = set(schema.get("required") or [])
    fields: dict[str, Any] = {}
    for prop_name, prop_def in props.items():
        if not isinstance(prop_def, dict):
            continue
        py_type = _json_type_to_python(prop_def)
        desc = str(prop_def.get("description") or "")
        if prop_name in required:
            fields[prop_name] = (py_type, Field(description=desc))
        else:
            fields[prop_name] = (py_type | None, Field(default=None, description=desc))

    model_cls: type[BaseModel] = create_model(
        f"{spec.name}_Args",
        __config__=ConfigDict(extra="allow"),
        **fields,
    )
    return model_cls


def _truncate_json_payload(payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, default=str)
    if len(serialized) > _MAX_TOOL_OUTPUT_CHARS:
        return json.dumps(
            {
                "truncated": True,
                "preview": serialized[: _MAX_TOOL_OUTPUT_CHARS - 200],
            }
        )
    return serialized


def build_backend_tools(
    *,
    specs: list[ToolSpec],
    nestjs_client: NestJsInternalClient,
    teacher_context_token: str,
    correlation_id: str,
) -> list[BaseTool]:
    """Convert NestJS `/internal/ai/tools/catalog` specs into native LangChain StructuredTools."""
    tools: list[BaseTool] = []
    for spec in specs:
        args_model = _build_args_model(spec)

        async def _invoke_backend(
            _spec: ToolSpec = spec,
            **kwargs: Any,
        ) -> str:
            cleaned = {k: v for k, v in kwargs.items() if v is not None}
            idem_key = f"{correlation_id or uuid4()}:{_spec.name}:{uuid4().hex[:8]}"
            result = await nestjs_client.execute_tool(
                teacher_context_token=teacher_context_token,
                tool_name=_spec.name,
                arguments=cleaned,
                idempotency_key=idem_key,
                correlation_id=correlation_id,
            )
            return _truncate_json_payload(result)

        tools.append(
            StructuredTool.from_function(
                coroutine=_invoke_backend,
                name=spec.name,
                description=spec.description,
                args_schema=args_model,
                metadata={
                    "mode": spec.mode,
                    "category": spec.category,
                    "risk_level": spec.risk_level,
                    "always_require_approval": spec.always_require_approval,
                },
            )
        )
    return tools
