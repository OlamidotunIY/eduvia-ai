from pydantic import BaseModel


class RetrievedPassage(BaseModel):
    chunk_id: str
    document_id: str
    org_id: str | None = None
    scope: str
    doc_type: str
    title: str
    source_uri: str
    content: str
    score: float
