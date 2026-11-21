from pydantic import BaseModel


class IngestionResult(BaseModel):
    document_id: str
    chunk_count: int
    status: str = "indexed"
    index_name: str = "eduvia_ai_knowledge_v1"
