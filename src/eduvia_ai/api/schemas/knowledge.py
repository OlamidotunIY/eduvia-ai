from typing import Literal

from pydantic import BaseModel, Field

from eduvia_ai.rag.schemas import RetrievedPassage


class IngestKnowledgeRequest(BaseModel):
    document_id: str = Field(min_length=1)
    org_id: str | None = None
    scope: Literal["global", "organization"] = "organization"
    doc_type: str = Field(default="platform_guide", min_length=1)
    title: str = Field(min_length=1)
    source_uri: str = Field(min_length=1)
    content: str = Field(min_length=1)
    content_hash: str | None = None
    version: int = Field(default=1, ge=1)


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    org_id: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)
    doc_types: list[str] = Field(default_factory=list)


class KnowledgeSearchResponse(BaseModel):
    passages: list[RetrievedPassage] = Field(default_factory=list)
    formatted_context: str = ""
