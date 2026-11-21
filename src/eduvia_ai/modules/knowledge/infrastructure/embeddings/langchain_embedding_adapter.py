from typing import Protocol

from eduvia_ai.modules.knowledge.domain.ports import EmbeddingPort


class _LangChainEmbeddingsProtocol(Protocol):
    async def aembed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def aembed_query(self, text: str) -> list[float]: ...


class LangChainEmbeddingAdapter(EmbeddingPort):
    """Wraps a LangChain Embeddings model behind Eduvia's EmbeddingPort."""

    def __init__(self, *, client: _LangChainEmbeddingsProtocol, dims: int) -> None:
        self._client = client
        self._dims = dims

    @property
    def dimensions(self) -> int:
        return self._dims

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await self._client.aembed_documents(texts)

    async def embed_query(self, text: str) -> list[float]:
        return await self._client.aembed_query(text)
