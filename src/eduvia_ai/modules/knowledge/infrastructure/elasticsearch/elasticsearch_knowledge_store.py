from typing import Any

from elasticsearch import AsyncElasticsearch

from eduvia_ai.modules.knowledge.domain.models import (
    KnowledgeChunk,
    KnowledgeSearchQuery,
    RetrievedPassage,
)
from eduvia_ai.modules.knowledge.domain.policies import ElasticsearchTenantFilterBuilder
from eduvia_ai.modules.knowledge.domain.ports import KnowledgeStorePort


class ElasticsearchKnowledgeStore(KnowledgeStorePort):
    """Hybrid BM25 + dense_vector Elasticsearch knowledge store with strict pre-LLM filtering."""

    def __init__(
        self,
        *,
        client: AsyncElasticsearch,
        index_name: str = "eduvia_ai_knowledge_v1",
        filter_builder: ElasticsearchTenantFilterBuilder | None = None,
    ) -> None:
        self._client = client
        self._index_name = index_name
        self._filter_builder = filter_builder or ElasticsearchTenantFilterBuilder()

    @property
    def index_name(self) -> str:
        return self._index_name

    async def ensure_index(self, *, vector_dimensions: int) -> None:
        exists = await self._client.indices.exists(index=self._index_name)
        if exists:
            return
        await self._client.indices.create(
            index=self._index_name,
            mappings={
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "document_id": {"type": "keyword"},
                    "org_id": {"type": "keyword"},
                    "scope": {"type": "keyword"},
                    "doc_type": {"type": "keyword"},
                    "status": {"type": "keyword"},
                    "title": {"type": "text"},
                    "source_uri": {"type": "keyword"},
                    "chunk_index": {"type": "integer"},
                    "content": {"type": "text"},
                    "content_hash": {"type": "keyword"},
                    "version": {"type": "integer"},
                    "embedding": {
                        "type": "dense_vector",
                        "dims": vector_dimensions,
                        "index": True,
                        "similarity": "cosine",
                    },
                }
            },
        )

    async def upsert_chunks(self, chunks: list[KnowledgeChunk]) -> int:
        if not chunks:
            return 0
        await self.ensure_index(vector_dimensions=len(chunks[0].embedding) or 256)
        operations: list[dict[str, Any]] = []
        for chunk in chunks:
            operations.append({"index": {"_index": self._index_name, "_id": chunk.chunk_id}})
            operations.append(chunk.model_dump())

        await self._client.bulk(operations=operations, refresh="wait_for")
        return len(chunks)

    async def delete_document(self, *, document_id: str, org_id: str | None) -> int:
        exists = await self._client.indices.exists(index=self._index_name)
        if not exists:
            return 0
        delete_query = self._filter_builder.build_delete_filter(
            document_id=document_id,
            org_id=org_id,
        )
        res = await self._client.delete_by_query(
            index=self._index_name,
            query=delete_query,
            refresh=True,
        )
        return int(res.get("deleted", 0))

    async def hybrid_search(
        self,
        *,
        query: KnowledgeSearchQuery,
        query_vector: list[float],
    ) -> list[RetrievedPassage]:
        exists = await self._client.indices.exists(index=self._index_name)
        if not exists:
            return []

        tenant_filter = self._filter_builder.build_search_filter(
            org_id=query.org_id,
            doc_types=query.doc_types,
        )

        body: dict[str, Any] = {
            "size": query.top_k,
            "query": {
                "bool": {
                    "must": [
                        {
                            "multi_match": {
                                "query": query.query,
                                "fields": ["title^2", "content"],
                                "type": "best_fields",
                            }
                        }
                    ],
                    "filter": [tenant_filter],
                }
            },
        }
        if query_vector:
            body["knn"] = {
                "field": "embedding",
                "query_vector": query_vector,
                "k": max(query.top_k * 2, 10),
                "num_candidates": 50,
                "boost": 0.6,
                "filter": [tenant_filter],
            }

        res = await self._client.search(index=self._index_name, **body)
        hits = res.get("hits", {}).get("hits", [])
        passages: list[RetrievedPassage] = []
        for hit in hits:
            src = hit.get("_source") or {}
            scope = str(src.get("scope") or "organization")
            hit_org = src.get("org_id")
            if scope != "global" and hit_org != query.org_id:
                continue
            passages.append(
                RetrievedPassage(
                    chunk_id=str(src.get("chunk_id") or hit.get("_id") or ""),
                    document_id=str(src.get("document_id") or ""),
                    org_id=hit_org,
                    scope=scope,
                    doc_type=str(src.get("doc_type") or ""),
                    title=str(src.get("title") or ""),
                    source_uri=str(src.get("source_uri") or ""),
                    content=str(src.get("content") or ""),
                    score=float(hit.get("_score") or 0.0),
                )
            )
        return passages
