from typing import Literal

from pydantic import BaseModel, Field


class KnowledgeDocument(BaseModel):
    document_id: str = Field(min_length=1)
    org_id: str | None = None
    scope: Literal["global", "organization"] = "organization"
    doc_type: str = Field(default="platform_guide", min_length=1)
    title: str = Field(min_length=1)
    source_uri: str = Field(min_length=1)
    content: str = Field(min_length=1)
    content_hash: str | None = None
    version: int = Field(default=1, ge=1)


class KnowledgeChunk(BaseModel):
    chunk_id: str
    document_id: str
    org_id: str | None = None
    scope: Literal["global", "organization"]
    doc_type: str
    title: str
    source_uri: str
    chunk_index: int
    content: str
    content_hash: str
    version: int = 1
    status: str = "indexed"
    embedding: list[float] = Field(default_factory=list)


class KnowledgeSearchQuery(BaseModel):
    query: str = Field(min_length=1)
    org_id: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)
    doc_types: list[str] = Field(default_factory=list)


class RetrievedPassage(BaseModel):
    chunk_id: str
    document_id: str
    org_id: str | None = None
    scope: str
    doc_type: str
    title: str
    source_uri: str
    content: str
    score: float = 0.0


class IngestionResult(BaseModel):
    document_id: str
    chunks_indexed: int
    content_hash: str


class KnowledgeRetrievalResult(BaseModel):
    passages: list[RetrievedPassage] = Field(default_factory=list)
    formatted_context: str = ""
