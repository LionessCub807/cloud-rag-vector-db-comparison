
import argparse
import random
import time

from src.backends.factory import create_vector_store

from src.common.config import (
    VECTOR_DATABASE_BACKENDS,
    DATASET_VECTOR_COUNT,
    BENCHMARK_TOP_K_VALUES,
    BENCHMARK_REPETITIONS,
    BENCHMARK_RANDOM_SEED,
    BENCHMARK_WARMUP_QUERIES
)

from src.benchmark.evaluation import (
    latency_statistics,
    evaluate_retrieval
)

from src.benchmark.utils import (
    load_benchmark_inputs,
    save_results
)

from src.benchmark.resource_monitor import ResourceMonitor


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
                row for row in group
                if row["success"]
            ]

            eligible = [
                row for row in successful
                if row["recall"] is not None
            ]

            summary[backend][str(top_k)] = {
                "total_queries": len(group),
                "successful_queries": len(successful),
                "failed_queries": (
                    len(group) - len(successful)
                ),
                "latency": latency_statistics([
                    row["latency_ms"]
                    for row in successful
                ]),
                "recall_observations": len(eligible),
                "mean_recall": round(
                    sum(row["recall"] for row in eligible)
                    / len(eligible), 6
                ) if eligible else None,
                "complete_evidence_rate": round(
                    sum(
                        row["complete_evidence"]
                        for row in eligible
                    ) / len(eligible), 6
                ) if eligible else None
            }

    return summary


def run_retrieval(questions, embeddings, fingerprint,
                  repetitions, limit):

    rng = random.Random(BENCHMARK_RANDOM_SEED)

    selected = questions[:limit] if limit else questions

    stores = {}
    rows = []
    warmups = []
    connections = {}

    monitor = ResourceMonitor(interval_seconds=1.0)

    print("Starting retrieval benchmark")
    print("Questions:", len(selected))
    print("Repetitions:", repetitions)

    expected_searches = (
        len(selected)
        * len(VECTOR_DATABASE_BACKENDS)
        * len(BENCHMARK_TOP_K_VALUES)
        * repetitions
    )

    print("Planned searches:", expected_searches)

    started = time.perf_counter()

    try:

        for backend in VECTOR_DATABASE_BACKENDS:

            print(f"\nConnecting to {backend}...")

            connection_start = time.perf_counter()

            store = create_vector_store(backend)
            stores[backend] = store

            connections[backend] = round(
                time.perf_counter() - connection_start,
                3
            )

            count = store.count()

            if count != DATASET_VECTOR_COUNT:
                raise ValueError(
                    f"{backend}: unexpected vector count {count}"
                )

        monitor.start()

        for backend, store in stores.items():

            print(f"Warming up {backend}...")

            for question in questions[:BENCHMARK_WARMUP_QUERIES]:

                key = str(question["question_index"])

                start = time.perf_counter()

                store.search(
                    embeddings[key]["embedding"],
                    top_k=max(BENCHMARK_TOP_K_VALUES)
                )

                warmups.append({
                    "backend": backend,
                    "question_index": question["question_index"],
                    "latency_ms": round(
                        (time.perf_counter() - start) * 1000,
                        3
                    )
                })

        for repetition in range(1, repetitions + 1):

            tasks = [
                (backend, top_k, question)
                for backend in VECTOR_DATABASE_BACKENDS
                for top_k in BENCHMARK_TOP_K_VALUES
                for question in selected
            ]

            rng.shuffle(tasks)

            print(
                f"\nRepetition {repetition}/{repetitions}"
            )

            for position, (backend, top_k, question) in enumerate(
                tasks, 1
            ):

                key = str(question["question_index"])

                row = {
                    "backend": backend,
                    "repetition": repetition,
                    "question_index": question["question_index"],
                    "question_type": question["question_type"],
                    "top_k": top_k,
                    "recall_eligible": question["recall_eligible"]
                }

                start = time.perf_counter()

                try:

                    results = stores[backend].search(
                        embeddings[key]["embedding"],
                        top_k=top_k
                    )

                    latency_ms = (
                        time.perf_counter() - start
                    ) * 1000

                    row.update({
                        "success": True,
                        "latency_ms": round(latency_ms, 3),
                        "retrieved_chunks": len(results),
                        "retrieved_chunk_ids": [
                            result.chunk_id
                            for result in results
                        ],
                        "retrieved_document_ids": [
                            result.document_id
                            for result in results
                        ],
                        **evaluate_retrieval(
                            question,
                            results
                        ),
                        "error": None
                    })

                except Exception as error:

                    row.update({
                        "success": False,
                        "latency_ms": round(
                            (time.perf_counter() - start) * 1000,
                            3
                        ),
                        "recall": None,
                        "complete_evidence": None,
                        "error": type(error).__name__
                    })

                rows.append(row)

                if position % 100 == 0 or position == len(tasks):

                    print(
                        f"  Completed {position}/{len(tasks)}"
                    )

    finally:

        monitor.stop()

        for store in stores.values():
            store.close()

    summary = summarize(rows)

    report = {
        "experiment": "retrieval",
        "workload_sha256": fingerprint,
        "question_count": len(selected),
        "repetitions": repetitions,
        "random_seed": BENCHMARK_RANDOM_SEED,
        "top_k_values": BENCHMARK_TOP_K_VALUES,
        "expected_searches": expected_searches,
        "completed_searches": len(rows),
        "connection_duration_seconds": connections,
        "warmup_observations": warmups,
        "resource_utilization": monitor.summary(),
        "duration_seconds": round(
            time.perf_counter() - started,
            3
        ),
        "summary": summary
    }

    save_results(
        "retrieval_smoke" if limit else "retrieval",
        report,
        rows
    )

    print("\nBenchmark summary:")

    for backend, groups in summary.items():

        for top_k, metrics in groups.items():

            print(
                f"{backend} | top-{top_k} | "
                f"success={metrics['successful_queries']} | "
                f"failures={metrics['failed_queries']} | "
                f"mean={metrics['latency'].get('mean_ms')} ms | "
                f"recall={metrics['mean_recall']}"
            )

    if any(not row["success"] for row in rows):
        raise RuntimeError("Benchmark completed with query failures")

    print("\nRetrieval benchmark PASSED")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["retrieval"],
        default="retrieval"
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=BENCHMARK_REPETITIONS
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.repetitions < 1:
        parser.error("Repetitions must be positive")

    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")

    questions, embeddings, fingerprint = (
        load_benchmark_inputs()
    )

    run_retrieval(
        questions,
        embeddings,
        fingerprint,
        args.repetitions,
        args.limit
    )


if __name__ == "__main__":
    main()
