from pydantic import BaseModel, Field

from eduvia_ai.modules.knowledge.domain.models import RetrievedPassage


class KnowledgeSearchResponse(BaseModel):
    passages: list[RetrievedPassage] = Field(default_factory=list)
    formatted_context: str = ""
