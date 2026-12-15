
import time
from datetime import datetime, timezone

from src.common.config import DEFAULT_TOP_K

from src.retrieval.retriever import Retriever

from src.retrieval.generator import (
    ResponseGenerator
)

from src.retrieval.prompts import (
    build_context,
    build_prompt
)


class RAGPipeline:
    """Backend-independent RAG application."""

    def __init__(
        self,
        retriever: Retriever,
        generator: ResponseGenerator
    ):
        self.retriever = retriever
        self.generator = generator

    def run(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K
    ) -> dict:

        started = time.perf_counter()

        retrieval = self.retriever.retrieve(
            query=query,
            top_k=top_k
        )

        results = retrieval["results"]

        context_started = time.perf_counter()

        context, included_results = build_context(
            results
        )

        prompt = build_prompt(
            query,
            context
        )

        context_latency_ms = (
            time.perf_counter() - context_started
        ) * 1000

        if included_results:

            generation = self.generator.generate(
                prompt
            )

        else:

            generation = {
                "answer": "Insufficient information.",
                "model_id": None,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "latency_ms": 0.0,
                "stop_reason": "no_context"
            }

        end_to_end_latency_ms = (
            time.perf_counter() - started
        ) * 1000

        metrics = {
            **retrieval["metrics"],

            "context_construction_latency_ms":
                context_latency_ms,

            "generation_latency_ms":
                generation["latency_ms"],

            "generation_input_tokens":
                generation["input_tokens"],

            "generation_output_tokens":
                generation["output_tokens"],

            "generation_total_tokens":
                generation["total_tokens"],

            "end_to_end_latency_ms":
                end_to_end_latency_ms
        }

        included_ids = {
            result.chunk_id
            for result in included_results
        }

        return {
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "query": query,
            "answer": generation["answer"],
            "backend": retrieval["backend"],
            "generation_model":
                generation["model_id"],

            "stop_reason":
                generation["stop_reason"],

            "top_k": top_k,

            "retrieved_chunks": len(results),

            "context_chunks":
                len(included_results),

            "context_characters": len(context),

            "sources": [
                {
                    "chunk_id": result.chunk_id,
                    "document_id":
                        result.document_id,

                    "score": result.score,

                    "included_in_context":
                        result.chunk_id in included_ids
                }
                for result in results
            ],

            "metrics": {
                key: round(value, 3)
                if isinstance(value, float)
                else value

                for key, value in metrics.items()
            }
        }
