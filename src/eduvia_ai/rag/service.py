from hashlib import sha256

from langchain_core.embeddings import Embeddings

from eduvia_ai.core.errors import AuthorizationError
from eduvia_ai.rag.chunker import MarkdownKnowledgeChunker
from eduvia_ai.rag.injection_filter import KnowledgeInjectionGuard
from eduvia_ai.rag.schemas import (
    IngestionResult,
    KnowledgeDocument,
    KnowledgeRetrievalResult,
    KnowledgeSearchQuery,
)
from eduvia_ai.rag.store import KnowledgeStoreProtocol


class KnowledgeService:
    """Unified RAG ingestion, deletion, and hybrid retrieval service."""

    def __init__(
        self,
        *,
        store: KnowledgeStoreProtocol,
        embeddings: Embeddings,
        chunker: MarkdownKnowledgeChunker | None = None,
        injection_guard: KnowledgeInjectionGuard | None = None,
    ) -> None:
        self._store = store
        self._embeddings = embeddings
        self._chunker = chunker or MarkdownKnowledgeChunker()
        self._guard = injection_guard or KnowledgeInjectionGuard()

    def set_store(self, store: KnowledgeStoreProtocol) -> None:
        self._store = store

    async def ingest(self, doc: KnowledgeDocument) -> IngestionResult:
        if doc.scope == "organization" and not (doc.org_id and doc.org_id.strip()):
            raise AuthorizationError("Organization-scoped knowledge documents require org_id.")

        chunks = self._chunker.chunk_document(doc)
        if not chunks:
            return IngestionResult(
                document_id=doc.document_id,
                chunks_indexed=0,
                content_hash=doc.content_hash or sha256(b"").hexdigest(),
            )

        vectors = await self._embeddings.aembed_documents([c.content for c in chunks])
        for chunk, vec in zip(chunks, vectors, strict=True):
            chunk.embedding = vec

        await self._store.delete_document(
            document_id=doc.document_id,
            org_id=None if doc.scope == "global" else doc.org_id,
        )
        indexed = await self._store.upsert_chunks(chunks)
        return IngestionResult(
            document_id=doc.document_id,
            chunks_indexed=indexed,
            content_hash=chunks[0].content_hash,
        )

    async def delete(self, *, document_id: str, org_id: str | None) -> int:
        return await self._store.delete_document(document_id=document_id, org_id=org_id)

    async def retrieve(
        self,
        *,
        query: str,
        org_id: str,
        top_k: int = 4,
        doc_types: list[str] | None = None,
    ) -> KnowledgeRetrievalResult:
        cleaned_query = query.strip()
        if not cleaned_query:
            return KnowledgeRetrievalResult()
        search_query = KnowledgeSearchQuery(
            query=cleaned_query,
            org_id=org_id,
            top_k=top_k,
            doc_types=doc_types or [],
        )
        query_vector = await self._embeddings.aembed_query(cleaned_query)
        passages = await self._store.hybrid_search(
            query=search_query,
            query_vector=query_vector,
        )
        formatted = self._guard.format_untrusted_context(passages)
        return KnowledgeRetrievalResult(passages=passages, formatted_context=formatted)
