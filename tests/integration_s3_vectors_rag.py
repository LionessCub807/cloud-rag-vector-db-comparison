
import argparse
import json
import time

from pathlib import Path

from src.backends.factory import create_vector_store

from src.common.config import (
    DATASET_VECTOR_COUNT,
    DATASET_NAME,
    DEFAULT_TOP_K,
    S3_VECTOR_REGION,
    S3_VECTOR_BUCKET,
    S3_VECTOR_INDEX,
    S3_VECTOR_INDEX_MODE
)

from src.retrieval.query_embedder import QueryEmbedder
from src.retrieval.retriever import Retriever
from src.retrieval.generator import ResponseGenerator
from src.retrieval.rag_pipeline import RAGPipeline

from src.monitoring.metrics import MetricsPublisher

from integration_rag_pipeline import load_benchmark


def main():

    parser = argparse.ArgumentParser(
        description="S3 Vectors RAG integration test"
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

    print("Starting S3 Vectors RAG integration test\n")

    print(f"AWS Region: {S3_VECTOR_REGION}")
    print(f"Vector bucket: {S3_VECTOR_BUCKET}")
    print(f"Vector index: {S3_VECTOR_INDEX}")
    print(f"Index mode: {S3_VECTOR_INDEX_MODE}")

    questions = load_benchmark()

    print(f"\nBenchmark questions: {len(questions)}")

    if not 0 <= args.question_index < len(questions):
        raise ValueError("Invalid question index")

    benchmark_item = questions[args.question_index]

    query = (
        benchmark_item.get("query")
        or benchmark_item.get("question")
    )

    expected_answer = benchmark_item.get("answer")

    question_type = benchmark_item.get("question_type")

    expected_evidence = benchmark_item.get(
        "evidence_list",
        []
    )

    if not query:
        raise ValueError("Benchmark question is empty")

    store = create_vector_store("s3_vectors")

    try:

        assert store.client.meta.region_name == S3_VECTOR_REGION

        print("\nValidating existing vector index...")

        count_start = time.perf_counter()

        indexed_vectors = store.count()

        count_duration = time.perf_counter() - count_start

        print(f"Indexed vectors: {indexed_vectors}")

        assert indexed_vectors == DATASET_VECTOR_COUNT, (
            f"Expected {DATASET_VECTOR_COUNT} vectors, "
            f"found {indexed_vectors}"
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

        assert result["backend"] == "s3_vectors"

        assert result["answer"].strip()

        assert result["retrieved_chunks"] == min(
            args.top_k,
            indexed_vectors
        )

        assert result["context_chunks"] > 0

        assert result["metrics"][
            "generation_total_tokens"
        ] > 0

        assert result["metrics"][
            "end_to_end_latency_ms"
        ] > 0

        result["benchmark"] = {
            "dataset": DATASET_NAME,
            "question_index": args.question_index,
            "question_type": question_type,
            "expected_answer": expected_answer,
            "expected_evidence": expected_evidence
        }

        result["initialization"] = {
            "vectors_indexed": indexed_vectors,
            "index_count_duration_seconds": round(
                count_duration,
                3
            ),
            "corpus_reloaded": False
        }

        result["backend_configuration"] = {
            "region": S3_VECTOR_REGION,
            "vector_bucket": S3_VECTOR_BUCKET,
            "vector_index": S3_VECTOR_INDEX,
            "index_mode": S3_VECTOR_INDEX_MODE,
            "distance_metric": "cosine"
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

        for position, source in enumerate(
            result["sources"],
            start=1
        ):

            print(
                f"{position}. "
                f"{source['chunk_id']} | "
                f"Score: {source['score']:.6f} | "
                f"In context: "
                f"{source['included_in_context']}"
            )

        print("\nPerformance metrics:")

        for name, value in result["metrics"].items():
            print(f"{name}: {value}")

        publisher = MetricsPublisher(enabled=False)

        publisher.publish(result)

        output_directory = Path("results")

        output_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path = (
            output_directory
            / "s3_vectors_rag_integration.json"
        )

        with output_path.open(
            "w",
            encoding="utf-8"
        ) as output_file:

            json.dump(
                result,
                output_file,
                indent=2,
                ensure_ascii=False
            )

        print("\nS3 Vectors RAG integration test PASSED")

        print(f"Results saved to: {output_path}")

    finally:

        store.close()


if __name__ == "__main__":
    main()
