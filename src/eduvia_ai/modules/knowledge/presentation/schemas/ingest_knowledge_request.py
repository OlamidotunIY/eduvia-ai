from typing import Literal

from pydantic import BaseModel, Field


class IngestKnowledgeRequest(BaseModel):
    document_id: str = Field(min_length=1)
    org_id: str | None = None
    scope: Literal["global", "organization"] = "organization"
    doc_type: str = Field(min_length=1)
    title: str = Field(min_length=1, max_length=255)
    source_uri: str = Field(min_length=1, max_length=512)
    content: str = Field(min_length=1, max_length=100000)
    content_hash: str = ""
    version: int = 1
