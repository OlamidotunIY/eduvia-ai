import math
import re
from hashlib import blake2b

from eduvia_ai.modules.knowledge.domain.ports import EmbeddingPort


class DeterministicHashEmbeddingAdapter(EmbeddingPort):
    """Lightweight L2-normalized local feature-hash embedder requiring zero API quota."""

    _TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)

    def __init__(self, *, dims: int = 256) -> None:
        self._dims = dims

    @property
    def dimensions(self) -> int:
        return self._dims

    def _embed_sync(self, text: str) -> list[float]:
        vec = [0.0] * self._dims
        tokens = [t.lower() for t in self._TOKEN_RE.findall(text)]
        if not tokens:
            return vec

        grams = list(tokens)
        for idx in range(len(tokens) - 1):
            grams.append(f"{tokens[idx]}_{tokens[idx + 1]}")

        for term in grams:
            digest = blake2b(term.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self._dims
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_sync(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed_sync(text)
