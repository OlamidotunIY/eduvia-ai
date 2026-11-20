from pydantic import BaseModel


class Citation(BaseModel):
    document_id: str
    title: str
    source_uri: str | None = None
    excerpt: str | None = None
