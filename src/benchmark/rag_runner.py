import random
import time
from collections import Counter

from src.backends.factory import create_vector_store
from src.common.config import (
    VECTOR_DATABASE_BACKENDS,
    DATASET_VECTOR_COUNT,
    BENCHMARK_TOP_K_VALUES,
    BENCHMARK_REPETITIONS,
    BENCHMARK_RANDOM_SEED,
    BENCHMARK_RAG_QUESTIONS_PER_TYPE,
)
from src.retrieval.query_embedder import QueryEmbedder
from src.retrieval.retriever import Retriever
from src.retrieval.generator import ResponseGenerator
from src.retrieval.rag_pipeline import RAGPipeline
from src.benchmark.evaluation import latency_statistics
from src.benchmark.utils import (
    load_benchmark_inputs,
    save_results,
)
from src.benchmark.resource_monitor import ResourceMonitor


LATENCY_METRICS = [
    "query_embedding_latency_ms",
    "vector_search_latency_ms",
    "retrieval_latency_ms",
    "context_construction_latency_ms",
    "generation_latency_ms",
    "end_to_end_latency_ms",
]

TOKEN_METRICS = [
    "query_embedding_input_tokens",
    "generation_input_tokens",
    "generation_output_tokens",
    "generation_total_tokens",
]


def summarize(rows):
    summary = {}

    for backend in VECTOR_DATABASE_BACKENDS:
        summary[backend] = {}

        for top_k in BENCHMARK_TOP_K_VALUES:
            group = [
                row for row in rows
                if row["backend"] == backend
                and row["top_k"] == top_k
            ]

            successful = [
                row for row in group if row["success"]
            ]

            summary[backend][str(top_k)] = {
                "total_queries": len(group),
                "successful_queries": len(successful),
                "failed_queries": len(group) - len(successful),
                "latency": {
                    metric: latency_statistics([
                        row[metric] for row in successful
                    ])
                    for metric in LATENCY_METRICS
                },
                "tokens": {
                    metric: sum(
                        row[metric] for row in successful
                    )
                    for metric in TOKEN_METRICS
                },
            }

    return summary


def main():
    questions, embeddings, fingerprint = load_benchmark_inputs()

    selected = []
    counts = Counter()

    for question in questions:
        category = question["question_type"]

        if counts[category] < BENCHMARK_RAG_QUESTIONS_PER_TYPE:
            selected.append(question)
            counts[category] += 1

    assert len(selected) == 40
    assert len(counts) == 4

    rng = random.Random(BENCHMARK_RANDOM_SEED)

    stores = {}
    pipelines = {}
    rows = []
    warmups = []
    connections = {}

    monitor = ResourceMonitor(interval_seconds=1.0)

    expected = (
        len(selected)
        * len(VECTOR_DATABASE_BACKENDS)
        * len(BENCHMARK_TOP_K_VALUES)
        * BENCHMARK_REPETITIONS
    )

    print("Starting end-to-end RAG benchmark")
    print(f"Questions: {len(selected)}")
    print(f"Planned executions: {expected}")

    started = time.perf_counter()

    embedder = QueryEmbedder()
    generator = ResponseGenerator()

    try:
        for backend in VECTOR_DATABASE_BACKENDS:
            print(f"Connecting to {backend}...")

            connection_start = time.perf_counter()
            store = create_vector_store(backend)
            stores[backend] = store

            connections[backend] = (
                time.perf_counter() - connection_start
            )

            assert store.count() == DATASET_VECTOR_COUNT

            pipelines[backend] = RAGPipeline(
                Retriever(store, embedder),
                generator,
            )

        for backend, store in stores.items():
            print(f"Warming up {backend}...")

            for question in selected[:5]:
                embedding = embeddings[
                    str(question["question_index"])
                ]["embedding"]

                warmup_start = time.perf_counter()
                store.search(embedding, top_k=10)

                warmups.append({
                    "backend": backend,
                    "latency_ms": round(
                        (time.perf_counter() - warmup_start)
                        * 1000, 3
                    ),
                })

        monitor.start()

        for repetition in range(1, BENCHMARK_REPETITIONS + 1):
            tasks = [
                (backend, top_k, question)
                for backend in VECTOR_DATABASE_BACKENDS
                for top_k in BENCHMARK_TOP_K_VALUES
                for question in selected
            ]

            rng.shuffle(tasks)

            print(
                f"\nRepetition {repetition}/"
                f"{BENCHMARK_REPETITIONS}"
            )

            for backend, top_k, question in tasks:
                row = {
                    "backend": backend,
                    "repetition": repetition,
                    "top_k": top_k,
                    "question_index": question["question_index"],
                    "question_type": question["question_type"],
                    "expected_answer": question["expected_answer"],
                }

                query_start = time.perf_counter()

                try:
                    result = pipelines[backend].run(
                        question["query"],
                        top_k=top_k,
                    )

                    row.update({
                        "success": True,
                        "answer": result["answer"],
                        "sources": result["sources"],
                        "retrieved_chunks": result["retrieved_chunks"],
                        "context_chunks": result["context_chunks"],
                        **result["metrics"],
                        "error": None,
                    })

                except Exception as exc:
                    row.update({
                        "success": False,
                        "end_to_end_latency_ms": round(
                            (time.perf_counter() - query_start)
                            * 1000, 3
                        ),
                        "error": type(exc).__name__,
                    })

                rows.append(row)

                if len(rows) % 20 == 0:
                    print(f"Completed {len(rows)}/{expected}")

    finally:
        monitor.stop()

        for store in stores.values():
            store.close()

    summary = summarize(rows)

    report = {
        "experiment": "end_to_end_rag",
        "workload_sha256": fingerprint,
        "question_count": len(selected),
        "question_indices": [
            q["question_index"] for q in selected
        ],
        "question_type_distribution": dict(counts),
        "repetitions": BENCHMARK_REPETITIONS,
        "random_seed": BENCHMARK_RANDOM_SEED,
        "top_k_values": BENCHMARK_TOP_K_VALUES,
        "expected_executions": expected,
        "completed_executions": len(rows),
        "connection_duration_seconds": connections,
        "warmup_observations": warmups,
        "resource_utilization": monitor.summary(),
        "duration_seconds": round(
            time.perf_counter() - started, 3
        ),
        "summary": summary,
    }

    save_results("end_to_end_rag", report, rows)

    print("\nBenchmark summary:")

    for backend, groups in summary.items():
        for top_k, metrics in groups.items():
            latency = metrics["latency"][
                "end_to_end_latency_ms"
            ]

            print(
                f"{backend} | top-{top_k} | "
                f"success={metrics['successful_queries']} | "
                f"failures={metrics['failed_queries']} | "
                f"mean={latency.get('mean_ms')} ms | "
                f"p95={latency.get('p95_ms')} ms"
            )

    if any(not row["success"] for row in rows):
        raise RuntimeError("RAG benchmark recorded failures")

    print("\nEnd-to-end RAG benchmark PASSED")


if __name__ == "__main__":
    main()