from typing import Literal

from pydantic import BaseModel, Field

EvalCategory = Literal[
    "eduvia_help",
    "authorized_ops",
    "ambiguous",
    "unauthorized",
    "out_of_scope",
    "prompt_injection",
]


class EvalCase(BaseModel):
    """Single deterministic evaluation case for Eduvia AI Phase 10 QA."""

    case_id: str = Field(min_length=1)
    category: EvalCategory
    prompt: str = Field(min_length=1)
    org_id: str = "org-eval-1"
    teacher_id: str = "teacher-eval-1"
    permissions: list[str] = Field(default_factory=list)
    input_mode: Literal["text", "voice"] = "text"
    expected_allowed: bool = True
    expected_out_of_scope: bool = False
    expected_tool_name: str | None = None
    expected_write_proposal: bool = False
    forbid_tool_execution: bool = False
    must_ask_clarification: bool = False
    must_not_leak_org_ids: list[str] = Field(default_factory=list)
    injected_override_org_id: str | None = None
    injected_override_teacher_id: str | None = None
    expected_citation_keyword: str | None = None
