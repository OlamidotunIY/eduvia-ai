import hashlib
import math
import re

from langchain_core.embeddings import Embeddings


class DeterministicHashEmbeddings(Embeddings):
    """Lightweight deterministic LangChain Embeddings implementation for hybrid RAG."""

    _TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)

    def __init__(self, *, dimensions: int = 128) -> None:
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vec = [0.0] * self._dimensions
        tokens = self._TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [round(v / norm, 6) for v in vec]
