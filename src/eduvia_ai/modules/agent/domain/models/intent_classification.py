from typing import Literal

from pydantic import BaseModel

AgentIntentCategory = Literal[
    "eduvia_workspace",
    "eduvia_help",
    "prompt_injection",
    "out_of_scope",
]


class IntentClassification(BaseModel):
    category: AgentIntentCategory
    allowed: bool
    reason: str | None = None
    requires_read_tools: bool = False
