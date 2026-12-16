
import argparse
import json
import time

from pathlib import Path

from src.backends.factory import create_vector_store

from src.common.config import (
    DATASET_NAME,
    DATASET_VECTOR_COUNT,
    DEFAULT_TOP_K,
    PGVECTOR_REGION,
    PGVECTOR_CLUSTER_NAME,
    PGVECTOR_ENGINE_VERSION,
    PGVECTOR_EXTENSION_VERSION,
    PGVECTOR_INSTANCE_CLASS,
    PGVECTOR_MIN_ACU,
    PGVECTOR_MAX_ACU,
    PGVECTOR_AUTO_PAUSE_SECONDS,
    PGVECTOR_TABLE_NAME,
    PGVECTOR_INDEX_NAME,
    PGVECTOR_INDEX_ALGORITHM,
    PGVECTOR_DISTANCE_METRIC,
    PGVECTOR_HNSW_M,
    PGVECTOR_HNSW_EF_CONSTRUCTION,
    PGVECTOR_HNSW_EF_SEARCH
)

from src.retrieval.query_embedder import QueryEmbedder
from src.retrieval.retriever import Retriever
from src.retrieval.generator import ResponseGenerator
from src.retrieval.rag_pipeline import RAGPipeline

from src.monitoring.metrics import MetricsPublisher

from integration_rag_pipeline import load_benchmark


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Aurora pgvector end-to-end "
            "RAG integration test"
        )
    )

    parser.add_argument(
        "--question-index",
        type=int,
        default=0
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K
    )

    args = parser.parse_args()

    if args.top_k < 1:

        raise ValueError(
            "top_k must be positive"
        )

    print(
        "Starting Aurora pgvector "
        "RAG integration test\n"
    )

    print("Loading MultiHop-RAG benchmark...")

    benchmark = load_benchmark()

    print(
        "Benchmark questions:",
        len(benchmark)
    )

    if not 0 <= args.question_index < len(benchmark):

        raise ValueError(
            "Question index is out of range"
        )

    question = benchmark[
        args.question_index
    ]

    query = (
        question.get("query")
        or question.get("question")
    )

    expected_answer = question.get(
        "answer"
    )

    question_type = question.get(
        "question_type"
    )

    expected_evidence = question.get(
        "evidence_list",
        []
    )

    if not query:

        raise ValueError(
            "Benchmark question is empty"
        )

    print("\nConnecting to Aurora pgvector...")

    connection_start = time.perf_counter()

    store = create_vector_store(
        "pgvector"
    )

    connection_duration = (
        time.perf_counter() - connection_start
    )

    try:

        connected = (
            store.connection.execute(
                "SELECT 1"
            ).fetchone()[0] == 1
        )

        assert connected

        print("Connection: True")

        print(
            f"Connection initialization: "
            f"{connection_duration:.3f} seconds"
        )

        ef_search = store.connection.execute(
            "SHOW hnsw.ef_search"
        ).fetchone()[0]

        print(
            "HNSW EF Search:",
            ef_search
        )

        assert int(ef_search) == (
            PGVECTOR_HNSW_EF_SEARCH
        )

        count_start = time.perf_counter()

        vector_count = store.count()

        count_duration = (
            time.perf_counter() - count_start
        )

        print(
            "Indexed vectors:",
            vector_count
        )

        assert vector_count == (
            DATASET_VECTOR_COUNT
        )

        embedder = QueryEmbedder()

        retriever = Retriever(
            store=store,
            embedder=embedder
        )

        generator = ResponseGenerator()

        pipeline = RAGPipeline(
            retriever=retriever,
            generator=generator
        )

        print("\nExecuting RAG pipeline...")

        result = pipeline.run(
            query=query,
            top_k=args.top_k
        )

        assert result["backend"] == "pgvector"

        assert result["answer"].strip()

        assert result["retrieved_chunks"] == min(
            args.top_k,
            vector_count
        )

        assert result["context_chunks"] > 0

        assert (
            result["metrics"][
                "generation_total_tokens"
            ] > 0
        )

        assert (
            result["metrics"][
                "end_to_end_latency_ms"
            ] > 0
        )

        result["benchmark"] = {
            "dataset": DATASET_NAME,
            "question_index": args.question_index,
            "question_type": question_type,
            "expected_answer": expected_answer,
            "expected_evidence": expected_evidence
        }

        result["initialization"] = {
            "vectors_indexed": vector_count,
            "connection_duration_seconds": round(
                connection_duration,
                3
            ),
            "index_count_duration_seconds": round(
                count_duration,
                3
            ),
            "corpus_reloaded": False
        }

        result["backend_configuration"] = {
            "region": PGVECTOR_REGION,
            "cluster": PGVECTOR_CLUSTER_NAME,
            "engine_version": PGVECTOR_ENGINE_VERSION,
            "extension_version": PGVECTOR_EXTENSION_VERSION,
            "instance_class": PGVECTOR_INSTANCE_CLASS,
            "min_acu": PGVECTOR_MIN_ACU,
            "max_acu": PGVECTOR_MAX_ACU,
            "auto_pause_seconds": PGVECTOR_AUTO_PAUSE_SECONDS,
            "table": PGVECTOR_TABLE_NAME,
            "index": PGVECTOR_INDEX_NAME,
            "index_algorithm": PGVECTOR_INDEX_ALGORITHM,
            "distance_metric": PGVECTOR_DISTANCE_METRIC,
            "hnsw_m": PGVECTOR_HNSW_M,
            "ef_construction": PGVECTOR_HNSW_EF_CONSTRUCTION,
            "ef_search": PGVECTOR_HNSW_EF_SEARCH
        }

        result["integration_status"] = "PASSED"

        print("\nQuestion:")

        print(query)

        print("\nQuestion type:")

        print(question_type)

        print("\nExpected answer:")

        print(expected_answer)

        print("\nGenerated answer:")

        print(result["answer"])

        print("\nRetrieved sources:")

        for rank, source in enumerate(
            result["sources"],
            start=1
        ):

            print(
                f"  {rank}. "
                f"{source['chunk_id']} | "
                f"document={source['document_id']} | "
                f"score={source['score']:.6f} | "
                f"in_context="
                f"{source['included_in_context']}"
            )

        print("\nPerformance metrics:")

        for name, value in result["metrics"].items():

            print(f"  {name}: {value}")

        publisher = MetricsPublisher(
            enabled=False
        )

        publisher.publish(result)

        output_directory = Path(
            "results"
        )

        output_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path = (
            output_directory
            / "pgvector_rag_integration.json"
        )

        with output_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                result,
                file,
                indent=2,
                ensure_ascii=False
            )

        print(
            "\nReport saved:",
            output_path
        )

        print(
            "\npgvector RAG integration test PASSED"
        )

    finally:

        store.close()

        print("Connection closed")


if __name__ == "__main__":
    main()
