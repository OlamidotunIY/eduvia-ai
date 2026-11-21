from typing import Literal

from pydantic import BaseModel, Field


class KnowledgeChunk(BaseModel):
    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    org_id: str | None = None
    scope: Literal["global", "organization"] = "organization"
    doc_type: str = "org_policy"
    title: str = Field(min_length=1)
    source_uri: str = Field(min_length=1)
    chunk_index: int = 0
    content: str = Field(min_length=1)
    content_hash: str = ""
    version: int = 1
    status: Literal["indexed", "deleted"] = "indexed"
    embedding: list[float] = Field(default_factory=list)
