from hashlib import sha256

from eduvia_ai.modules.knowledge.domain.models import KnowledgeChunk, KnowledgeDocumentInput


class MarkdownKnowledgeChunker:
    """Splits static markdown/policy documents into overlapping contextual chunks."""

    def __init__(self, *, chunk_size: int = 750, overlap: int = 120) -> None:
        if chunk_size <= overlap:
            raise ValueError("chunk_size must exceed overlap.")
        self._chunk_size = chunk_size
        self._overlap = overlap

    def chunk_document(self, doc: KnowledgeDocumentInput) -> list[KnowledgeChunk]:
        text = doc.content.strip()
        if not text:
            return []

        raw_segments = self._split_paragraphs(text)
        merged: list[str] = []
        current = ""

        for seg in raw_segments:
            if not current:
                current = seg
            elif len(current) + 2 + len(seg) <= self._chunk_size:
                current = f"{current}\n\n{seg}"
            else:
                merged.extend(self._slice_if_oversized(current))
                tail = current[-self._overlap :] if self._overlap > 0 else ""
                current = f"{tail}\n{seg}".strip() if tail else seg

        if current:
            merged.extend(self._slice_if_oversized(current))

        content_hash = doc.content_hash or sha256(text.encode("utf-8")).hexdigest()
        return [
            KnowledgeChunk(
                chunk_id=f"{doc.document_id}:{idx}",
                document_id=doc.document_id,
                org_id=None if doc.scope == "global" else doc.org_id,
                scope=doc.scope,
                doc_type=doc.doc_type,
                title=doc.title,
                source_uri=doc.source_uri,
                chunk_index=idx,
                content=chunk_text,
                content_hash=content_hash,
                version=doc.version,
                status="indexed",
            )
            for idx, chunk_text in enumerate(merged)
        ]

    def _split_paragraphs(self, text: str) -> list[str]:
        return [part.strip() for part in text.split("\n\n") if part.strip()]

    def _slice_if_oversized(self, segment: str) -> list[str]:
        if len(segment) <= self._chunk_size:
            return [segment]
        pieces: list[str] = []
        step = max(1, self._chunk_size - self._overlap)
        start = 0
        while start < len(segment):
            pieces.append(segment[start : start + self._chunk_size].strip())
            if start + self._chunk_size >= len(segment):
                break
            start += step
        return [p for p in pieces if p]
