
from abc import ABC, abstractmethod
from typing import Sequence

from src.common.models import (
    VectorRecord,
    SearchResult
)


class VectorStore(ABC):
    """Common interface for vector database backends."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Return the backend identifier."""
        raise NotImplementedError

    @abstractmethod
    def upsert(
        self,
        records: Sequence[VectorRecord]
    ) -> None:
        """Insert or update vector records."""
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 10
    ) -> list[SearchResult]:
        """
        Return the top-k most similar records.

        Scores must represent cosine similarity.
        Higher scores indicate greater similarity.
        """
        raise NotImplementedError

    @abstractmethod
    def delete(
        self,
        chunk_ids: Sequence[str]
    ) -> None:
        """Delete records by chunk ID."""
        raise NotImplementedError

    @abstractmethod
    def count(self) -> int:
        """Return the number of stored vectors."""
        raise NotImplementedError

    def close(self) -> None:
        """Release backend resources when applicable."""
        pass
