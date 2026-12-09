import math
import re
from typing import Any, Protocol

from elasticsearch import AsyncElasticsearch, BadRequestError

from eduvia_ai.core.errors import AuthorizationError
from eduvia_ai.rag.schemas import KnowledgeChunk, KnowledgeSearchQuery, RetrievedPassage


class KnowledgeStoreProtocol(Protocol):
    @property
    def index_name(self) -> str: ...
    async def ensure_index(self, *, vector_dimensions: int) -> None: ...
    async def upsert_chunks(self, chunks: list[KnowledgeChunk]) -> int: ...
    async def delete_document(self, *, document_id: str, org_id: str | None) -> int: ...
    async def hybrid_search(
        self, *, query: KnowledgeSearchQuery, query_vector: list[float]
    ) -> list[RetrievedPassage]: ...


def _build_search_filter(org_id: str, doc_types: list[str]) -> dict[str, Any]:
    cleaned_org = org_id.strip()
    if not cleaned_org:
        raise AuthorizationError("Knowledge search requires a verified active organization ID.")
    must_clauses: list[dict[str, Any]] = [
        {
            "bool": {
                "should": [
                    {"term": {"scope": "global"}},
                    {
                        "bool": {
                            "must": [
                                {"term": {"scope": "organization"}},
                                {"term": {"org_id": cleaned_org}},
                            ]
                        }
                    },
                ],
                "minimum_should_match": 1,
            }
        }
    ]
    if doc_types:
        must_clauses.append({"terms": {"doc_type": doc_types}})
    return {
        "bool": {
            "must": must_clauses,
            "must_not": [{"term": {"status": "deleted"}}],
        }
    }


def _build_delete_filter(document_id: str, org_id: str | None) -> dict[str, Any]:
    clauses: list[dict[str, Any]] = [{"term": {"document_id": document_id}}]
    if org_id is not None:
        clauses.append({"term": {"org_id": org_id}})
    else:
        clauses.append({"term": {"scope": "global"}})
    return {"bool": {"must": clauses}}


class ElasticsearchKnowledgeStore:
    """Hybrid BM25 + dense_vector Elasticsearch knowledge store with strict tenant filtering."""

    def __init__(
        self,
        *,
        client: AsyncElasticsearch,
        index_name: str = "eduvia_ai_knowledge_v1",
    ) -> None:
        self._client = client
        self._index_name = index_name

    @property
    def index_name(self) -> str:
        return self._index_name

    async def ensure_index(self, *, vector_dimensions: int) -> None:
        if await self._client.indices.exists(index=self._index_name):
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
        await self.ensure_index(vector_dimensions=len(chunks[0].embedding) or 128)
        operations: list[dict[str, Any]] = []
        for chunk in chunks:
            operations.append({"index": {"_index": self._index_name, "_id": chunk.chunk_id}})
            operations.append(chunk.model_dump())
        await self._client.bulk(operations=operations, refresh="wait_for")
        return len(chunks)

    async def delete_document(self, *, document_id: str, org_id: str | None) -> int:
        if not await self._client.indices.exists(index=self._index_name):
            return 0
        res = await self._client.delete_by_query(
            index=self._index_name,
            query=_build_delete_filter(document_id, org_id),
            refresh=True,
        )
        return int(res.get("deleted", 0))

    async def hybrid_search(
        self,
        *,
        query: KnowledgeSearchQuery,
        query_vector: list[float],
    ) -> list[RetrievedPassage]:
        if not await self._client.indices.exists(index=self._index_name):
            return []
        tenant_filter = _build_search_filter(query.org_id, query.doc_types)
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

        try:
            res = await self._client.search(index=self._index_name, **body)
        except BadRequestError:
            if "knn" not in body:
                raise
            body.pop("knn", None)
            res = await self._client.search(index=self._index_name, **body)
        passages: list[RetrievedPassage] = []
        for hit in res.get("hits", {}).get("hits", []):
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


class InMemoryKnowledgeStore:
    """In-memory hybrid lexical + cosine store for unit tests when ES is offline."""

    _WORD_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)

    def __init__(self, *, index_name: str = "eduvia_ai_knowledge_v1") -> None:
        self._index_name = index_name
        self._chunks: dict[str, KnowledgeChunk] = {}

    @property
    def index_name(self) -> str:
        return self._index_name

    async def ensure_index(self, *, vector_dimensions: int) -> None:
        return None

    async def upsert_chunks(self, chunks: list[KnowledgeChunk]) -> int:
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
        return len(chunks)

    async def delete_document(self, *, document_id: str, org_id: str | None) -> int:
        to_delete = [
            key
            for key, chunk in self._chunks.items()
            if chunk.document_id == document_id
            and (
                (org_id is not None and chunk.org_id == org_id)
                or (org_id is None and chunk.scope == "global")
            )
        ]
        for key in to_delete:
            del self._chunks[key]
        return len(to_delete)

    async def hybrid_search(
        self,
        *,
        query: KnowledgeSearchQuery,
        query_vector: list[float],
    ) -> list[RetrievedPassage]:
        cleaned_org = query.org_id.strip()
        if not cleaned_org:
            raise AuthorizationError("Knowledge search requires a verified active organization ID.")
        query_terms = {t.lower() for t in self._WORD_RE.findall(query.query)}
        scored: list[RetrievedPassage] = []
        for chunk in self._chunks.values():
            if chunk.status == "deleted":
                continue
            if chunk.scope != "global" and chunk.org_id != cleaned_org:
                continue
            if query.doc_types and chunk.doc_type not in query.doc_types:
                continue
            title_hits = len(query_terms & {t.lower() for t in self._WORD_RE.findall(chunk.title)})
            body_hits = len(query_terms & {t.lower() for t in self._WORD_RE.findall(chunk.content)})
            lexical = (title_hits * 0.45 + body_hits * 0.25) / max(1, len(query_terms))
            cosine = _cosine_similarity(query_vector, chunk.embedding)
            hybrid = lexical * 0.6 + max(0.0, cosine) * 0.4
            if title_hits == 0 and body_hits == 0 and cosine < 0.2:
                continue
            scored.append(
                RetrievedPassage(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    org_id=chunk.org_id,
                    scope=chunk.scope,
                    doc_type=chunk.doc_type,
                    title=chunk.title,
                    source_uri=chunk.source_uri,
                    content=chunk.content,
                    score=round(hybrid, 4),
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[: query.top_k]


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm_l = math.sqrt(sum(a * a for a in left))
    norm_r = math.sqrt(sum(b * b for b in right))
    if norm_l == 0.0 or norm_r == 0.0:
        return 0.0
    return dot / (norm_l * norm_r)
