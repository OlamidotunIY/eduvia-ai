from abc import ABC, abstractmethod

from eduvia_ai.modules.knowledge.domain.models import (
    KnowledgeChunk,
    KnowledgeSearchQuery,
    RetrievedPassage,
)


class KnowledgeStorePort(ABC):
    """Port for tenant-isolated hybrid retrieval (BM25 + dense vector) over static docs."""

    @property
    @abstractmethod
    def index_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    async def ensure_index(self, *, vector_dimensions: int) -> None:
        raise NotImplementedError

    @abstractmethod
    async def upsert_chunks(self, chunks: list[KnowledgeChunk]) -> int:
        raise NotImplementedError

    @abstractmethod
    async def delete_document(self, *, document_id: str, org_id: str | None) -> int:
        raise NotImplementedError

    @abstractmethod
    async def hybrid_search(
        self,
        *,
        query: KnowledgeSearchQuery,
        query_vector: list[float],
    ) -> list[RetrievedPassage]:
        raise NotImplementedError
