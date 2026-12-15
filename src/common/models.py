
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.common.config import EMBEDDING_DIMENSIONS


def validate_embedding(
    embedding: list[float]
) -> list[float]:
    """Validate and convert an embedding to float32."""

    vector = np.asarray(
        embedding,
        dtype=np.float32
    )

    if vector.shape != (EMBEDDING_DIMENSIONS,):
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSIONS} dimensions, "
            f"received shape {vector.shape}"
        )

    if not np.all(np.isfinite(vector)):
        raise ValueError(
            "Embedding contains invalid numeric values"
        )

    norm = np.linalg.norm(
        vector.astype(np.float64)
    )

    if norm == 0:
        raise ValueError(
            "Embedding cannot be a zero vector"
        )

    return vector.tolist()


@dataclass
class VectorRecord:
    """Standard vector record shared by all backends."""

    chunk_id: str
    document_id: str
    text: str
    embedding: list[float]

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self):
        if not self.chunk_id:
            raise ValueError("Chunk ID is required")

        if not self.document_id:
            raise ValueError("Document ID is required")

        if not self.text.strip():
            raise ValueError("Chunk text is required")

        self.embedding = validate_embedding(
            self.embedding
        )


@dataclass
class SearchResult:
    """Standard retrieval result."""

    chunk_id: str
    document_id: str
    text: str
    score: float

    metadata: dict[str, Any] = field(
        default_factory=dict
    )
