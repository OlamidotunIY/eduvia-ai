from pydantic import BaseModel, Field


class KnowledgeSearchQuery(BaseModel):
    query: str = Field(min_length=1)
    org_id: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_types: list[str] | None = None
