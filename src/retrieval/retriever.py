
import time

from src.backends.base import VectorStore

from src.common.config import DEFAULT_TOP_K

from src.retrieval.query_embedder import (
    QueryEmbedder
)


class Retriever:
    """Retrieve relevant chunks from any vector store."""

    def __init__(
        self,
        store: VectorStore,
        embedder: QueryEmbedder
    ):
        self.store = store
        self.embedder = embedder

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K
    ) -> dict:

        if top_k < 1:
            raise ValueError(
                "top_k must be positive"
            )

        started = time.perf_counter()

        embedding_result = self.embedder.embed(
            query
        )

        search_started = time.perf_counter()

        results = self.store.search(
            query_embedding=embedding_result[
                "embedding"
            ],
            top_k=top_k
        )

        search_latency_ms = (
            time.perf_counter() - search_started
        ) * 1000

        retrieval_latency_ms = (
            time.perf_counter() - started
        ) * 1000

        return {
            "query": query,
            "backend": self.store.backend_name,
            "top_k": top_k,
            "results": results,
            "metrics": {
                "query_embedding_latency_ms":
                    embedding_result["latency_ms"],

                "query_embedding_input_tokens":
                    embedding_result["input_tokens"],

                "vector_search_latency_ms":
                    search_latency_ms,

                "retrieval_latency_ms":
                    retrieval_latency_ms
            }
        }
