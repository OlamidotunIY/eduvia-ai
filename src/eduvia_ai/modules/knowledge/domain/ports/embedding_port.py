from abc import ABC, abstractmethod


class EmbeddingPort(ABC):
    """Port computing fixed-dimension dense vector embeddings for text chunks."""

    @property
    @abstractmethod
    def dimensions(self) -> int:
        raise NotImplementedError

    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError
