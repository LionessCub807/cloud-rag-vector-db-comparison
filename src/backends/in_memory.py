
from copy import deepcopy
from typing import Sequence

import numpy as np

from src.backends.base import VectorStore

from src.common.models import (
    VectorRecord,
    SearchResult,
    validate_embedding
)


class InMemoryVectorStore(VectorStore):
    """Exact cosine-search reference implementation."""

    def __init__(self):
        self._records: dict[str, VectorRecord] = {}

    @property
    def backend_name(self) -> str:
        return "in_memory"

    def upsert(
        self,
        records: Sequence[VectorRecord]
    ) -> None:

        for record in records:
            self._records[record.chunk_id] = deepcopy(
                record
            )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 10
    ) -> list[SearchResult]:

        if top_k < 1:
            raise ValueError(
                "top_k must be positive"
            )

        query = np.asarray(
            validate_embedding(query_embedding),
            dtype=np.float64
        )

        if not self._records:
            return []

        records = list(
            self._records.values()
        )

        matrix = np.asarray(
            [record.embedding for record in records],
            dtype=np.float64
        )

        query_norm = np.linalg.norm(query)

        vector_norms = np.linalg.norm(
            matrix,
            axis=1
        )

        scores = (
            matrix @ query
        ) / (
            vector_norms * query_norm
        )

        scores = np.clip(
            scores,
            -1.0,
            1.0
        )

        ranked_indices = sorted(
            range(len(records)),
            key=lambda i: (
                -float(scores[i]),
                records[i].chunk_id
            )
        )[:top_k]

        results = []

        for index in ranked_indices:

            record = records[index]

            results.append(
                SearchResult(
                    chunk_id=record.chunk_id,
                    document_id=record.document_id,
                    text=record.text,
                    score=float(scores[index]),
                    metadata=deepcopy(record.metadata)
                )
            )

        return results

    def delete(
        self,
        chunk_ids: Sequence[str]
    ) -> None:

        for chunk_id in chunk_ids:
            self._records.pop(
                chunk_id,
                None
            )

    def count(self) -> int:

        return len(self._records)

    def close(self) -> None:

        self._records.clear()
