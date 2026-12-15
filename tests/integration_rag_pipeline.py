
import argparse
import json
import time
from pathlib import Path

import boto3

from src.common.config import (
    AWS_REGION,
    DOCUMENT_BUCKET,
    DATASET_VECTOR_COUNT
)

from src.ingestion.embedding_loader import (
    EmbeddingLoader
)

from src.backends.factory import (
    create_vector_store
)

from src.retrieval.query_embedder import (
    QueryEmbedder
)

from src.retrieval.retriever import Retriever

from src.retrieval.generator import (
    ResponseGenerator
)

from src.retrieval.rag_pipeline import (
    RAGPipeline
)


BENCHMARK_KEY = "benchmark/MultiHopRAG.json"


def load_benchmark():

    s3 = boto3.client(
        "s3",
        region_name=AWS_REGION
    )

    response = s3.get_object(
        Bucket=DOCUMENT_BUCKET,
        Key=BENCHMARK_KEY
    )

    body = response["Body"]

    try:
        dataset = json.loads(body.read())
    finally:
        body.close()

    if isinstance(dataset, list):
        return dataset

    if isinstance(dataset, dict):
        for key in ("questions", "data", "queries"):
            if isinstance(dataset.get(key), list):
                return dataset[key]

    raise ValueError(
        "Unsupported benchmark dataset structure"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--question-index",
        type=int,
        default=0
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be positive")

    print("Starting RAG pipeline integration test")

    # Load benchmark questions
    questions = load_benchmark()

    print(f"Benchmark questions: {len(questions)}")

    if not 0 <= args.question_index < len(questions):
        raise ValueError("Invalid question index")

    question = questions[args.question_index]

    query = (
        question.get("query")
        or question.get("question")
    )

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Benchmark question is missing")

    expected_answer = question.get("answer")

    question_type = question.get("question_type")

    evidence = question.get("evidence_list", [])

    print(f"\nQuestion: {query}")
    print(f"Expected answer: {expected_answer}")
    print(f"Question type: {question_type}")

    # Load and index existing corpus embeddings
    store = create_vector_store("in_memory")

    try:

        print("\nLoading corpus embeddings...")

        started = time.perf_counter()

        loader = EmbeddingLoader()

        records = loader.load_all()

        load_duration = (
            time.perf_counter() - started
        )

        started = time.perf_counter()

        store.upsert(records)

        upsert_duration = (
            time.perf_counter() - started
        )

        assert store.count() == DATASET_VECTOR_COUNT

        print(f"Vectors indexed: {store.count()}")
        print(f"Loading duration: {load_duration:.3f}s")
        print(f"Upsert duration: {upsert_duration:.3f}s")

        # Initialize RAG components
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

        # Execute the RAG pipeline
        print("\nExecuting RAG pipeline...")

        result = pipeline.run(
            query=query,
            top_k=args.top_k
        )

        # Validate functional output
        assert result["answer"].strip()

        assert result["retrieved_chunks"] == min(
            args.top_k, store.count()
        )

        assert result["context_chunks"] > 0

        assert result["metrics"][
            "generation_total_tokens"
        ] > 0

        assert result["metrics"][
            "end_to_end_latency_ms"
        ] > 0

        # Preserve benchmark ground truth
        result["benchmark"] = {
            "dataset": "MultiHop-RAG",
            "question_index": args.question_index,
            "question_type": question_type,
            "expected_answer": expected_answer,
            "expected_evidence": evidence
        }

        result["initialization"] = {
            "vectors_indexed": store.count(),
            "load_duration_seconds": round(
                load_duration, 3
            ),
            "upsert_duration_seconds": round(
                upsert_duration, 3
            )
        }

        result["integration_status"] = "PASSED"

        print("\nGenerated answer:")
        print(result["answer"])

        print("\nExpected answer:")
        print(expected_answer)

        print("\nRetrieved sources:")

        for rank, source in enumerate(
            result["sources"],
            start=1
        ):

            print(
                f"{rank}. {source['chunk_id']} | "
                f"Score: {source['score']:.6f}"
            )

        print("\nPerformance metrics:")

        for key, value in result["metrics"].items():
            print(f"{key}: {value}")

        # Save integration results
        results_dir = Path("results")

        results_dir.mkdir(exist_ok=True)

        output_path = (
            results_dir /
            "rag_pipeline_integration.json"
        )

        output_path.write_text(
            json.dumps(result, indent=2),
            encoding="utf-8"
        )

        print("\nRAG integration test PASSED")
        print(f"Results saved to: {output_path}")

    finally:
        store.close()


if __name__ == "__main__":
    main()
