import math
import re

from eduvia_ai.modules.knowledge.domain.models import (
    KnowledgeChunk,
    KnowledgeSearchQuery,
    RetrievedPassage,
)
from eduvia_ai.modules.knowledge.domain.ports import KnowledgeStorePort
from eduvia_ai.shared.domain.errors import AuthorizationError


class InMemoryKnowledgeStore(KnowledgeStorePort):
    """In-memory hybrid BM25-style lexical + cosine store enforcing strict tenant isolation."""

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
            raise AuthorizationError(
                "Knowledge search requires a verified active organization ID."
            )

        query_terms = {t.lower() for t in self._WORD_RE.findall(query.query)}
        scored: list[RetrievedPassage] = []

        for chunk in self._chunks.values():
            if chunk.status == "deleted":
                continue
            if chunk.scope != "global" and chunk.org_id != cleaned_org:
                continue
            if query.doc_types and chunk.doc_type not in query.doc_types:
                continue

            title_terms = {t.lower() for t in self._WORD_RE.findall(chunk.title)}
            body_terms = {t.lower() for t in self._WORD_RE.findall(chunk.content)}

            title_hits = len(query_terms & title_terms)
            body_hits = len(query_terms & body_terms)
            lexical_score = (title_hits * 0.45 + body_hits * 0.25) / max(1, len(query_terms))
            cosine = _cosine_similarity(query_vector, chunk.embedding)
            hybrid_score = lexical_score * 0.6 + max(0.0, cosine) * 0.4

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
                    score=round(hybrid_score, 4),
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
