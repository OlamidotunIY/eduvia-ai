from eduvia_ai.modules.knowledge.domain.models import (
    IngestionResult,
    KnowledgeDocumentInput,
)
from eduvia_ai.modules.knowledge.domain.policies import MarkdownKnowledgeChunker
from eduvia_ai.modules.knowledge.domain.ports import EmbeddingPort, KnowledgeStorePort
from eduvia_ai.shared.domain.errors import AuthorizationError


class IngestKnowledgeDocumentUseCase:
    """Chunks, embeds, and indexes static global or tenant-scoped documents."""

    def __init__(
        self,
        *,
        store: KnowledgeStorePort,
        embedder: EmbeddingPort,
        chunker: MarkdownKnowledgeChunker | None = None,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._chunker = chunker or MarkdownKnowledgeChunker()

    async def execute(self, doc: KnowledgeDocumentInput) -> IngestionResult:
        if doc.scope == "organization" and not (doc.org_id and doc.org_id.strip()):
            raise AuthorizationError(
                "Organization knowledge documents require a non-empty org_id."
            )
        if doc.scope == "global" and doc.org_id:
            raise AuthorizationError(
                "Global knowledge documents must not specify an org_id."
            )

        await self._store.delete_document(document_id=doc.document_id, org_id=doc.org_id)
        chunks = self._chunker.chunk_document(doc)
        if not chunks:
            return IngestionResult(
                document_id=doc.document_id,
                chunk_count=0,
                status="indexed",
                index_name=self._store.index_name,
            )

        vectors = await self._embedder.embed_documents([chunk.content for chunk in chunks])
        for chunk, vec in zip(chunks, vectors, strict=True):
            chunk.embedding = vec

        indexed_count = await self._store.upsert_chunks(chunks)
        return IngestionResult(
            document_id=doc.document_id,
            chunk_count=indexed_count,
            status="indexed",
            index_name=self._store.index_name,
        )
