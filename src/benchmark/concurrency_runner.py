import random
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from src.backends.factory import create_vector_store
from src.common.config import (
    VECTOR_DATABASE_BACKENDS,
    BENCHMARK_CONCURRENCY_LEVELS,
    BENCHMARK_REPETITIONS,
    BENCHMARK_RANDOM_SEED,
    DATASET_VECTOR_COUNT,
)
from src.benchmark.evaluation import latency_statistics
from src.benchmark.utils import (
    load_benchmark_inputs,
    save_results,
)
from src.benchmark.resource_monitor import ResourceMonitor


TOP_K = 10


def run_experiment(backend, concurrency, questions, embeddings):
    stores = []
    monitor = ResourceMonitor(interval_seconds=1.0)
    observations = []

    try:
        connection_start = time.perf_counter()

        for _ in range(concurrency):
            stores.append(create_vector_store(backend))

        connection_seconds = (
            time.perf_counter() - connection_start
        )

        warmup_embedding = embeddings[
            str(questions[0]["question_index"])
        ]["embedding"]

        for store in stores:
            store.search(warmup_embedding, top_k=TOP_K)

        barrier = Barrier(concurrency + 1)

        def worker(worker_id):
            store = stores[worker_id]
            rows = []

            assigned = questions[worker_id::concurrency]

            barrier.wait()

            for question in assigned:
                embedding = embeddings[
                    str(question["question_index"])
                ]["embedding"]

                started = time.perf_counter()

                try:
                    results = store.search(
                        embedding,
                        top_k=TOP_K,
                    )

                    row = {
                        "question_index": question["question_index"],
                        "question_type": question["question_type"],
                        "worker_id": worker_id,
                        "success": True,
                        "retrieved_chunks": len(results),
                        "error": None,
                    }

                except Exception as exc:
                    row = {
                        "question_index": question["question_index"],
                        "question_type": question["question_type"],
                        "worker_id": worker_id,
                        "success": False,
                        "retrieved_chunks": 0,
                        "error": type(exc).__name__,
                    }

                row["latency_ms"] = round(
                    (time.perf_counter() - started) * 1000,
                    3,
                )

                rows.append(row)

            return rows

        with ThreadPoolExecutor(
            max_workers=concurrency
        ) as executor:

            futures = [
                executor.submit(worker, worker_id)
                for worker_id in range(concurrency)
            ]

            monitor.start()
            started = time.perf_counter()

            barrier.wait()

            for future in futures:
                observations.extend(future.result())

            elapsed = time.perf_counter() - started
            monitor.stop()

        successful = [
            row for row in observations if row["success"]
        ]

        summary = {
            "backend": backend,
            "concurrency": concurrency,
            "top_k": TOP_K,
            "total_queries": len(observations),
            "successful_queries": len(successful),
            "failed_queries": (
                len(observations) - len(successful)
            ),
            "duration_seconds": round(elapsed, 6),
            "connection_seconds": round(
                connection_seconds, 3
            ),
            "throughput_qps": round(
                len(successful) / elapsed, 3
            ),
            "latency": latency_statistics([
                row["latency_ms"] for row in successful
            ]),
            "resource_utilization": monitor.summary(),
        }

        return summary, observations

    finally:
        for store in stores:
            store.close()


def main():
    questions, embeddings, fingerprint = (
        load_benchmark_inputs()
    )

    rng = random.Random(BENCHMARK_RANDOM_SEED)

    summaries = []
    observations = []

    print("Starting concurrent retrieval benchmark")
    print(f"Questions per experiment: {len(questions)}")

    expected = (
        len(VECTOR_DATABASE_BACKENDS)
        * len(BENCHMARK_CONCURRENCY_LEVELS)
        * BENCHMARK_REPETITIONS
    )

    print(f"Planned experiments: {expected}")

    for backend in VECTOR_DATABASE_BACKENDS:
        store = create_vector_store(backend)

        try:
            assert store.count() == DATASET_VECTOR_COUNT
        finally:
            store.close()

    started = time.perf_counter()

    for repetition in range(1, BENCHMARK_REPETITIONS + 1):
        tasks = [
            (backend, concurrency)
            for backend in VECTOR_DATABASE_BACKENDS
            for concurrency in BENCHMARK_CONCURRENCY_LEVELS
        ]

        rng.shuffle(tasks)

        ordered_questions = list(questions)
        rng.shuffle(ordered_questions)

        for backend, concurrency in tasks:
            print(
                f"\nRepetition {repetition} | "
                f"{backend} | concurrency={concurrency}"
            )

            try:
                summary, rows = run_experiment(
                    backend,
                    concurrency,
                    ordered_questions,
                    embeddings,
                )

                summary["repetition"] = repetition
                summary["status"] = "COMPLETED"

                for row in rows:
                    row.update({
                        "backend": backend,
                        "concurrency": concurrency,
                        "repetition": repetition,
                        "top_k": TOP_K,
                    })

                observations.extend(rows)

                print(
                    f"QPS={summary['throughput_qps']} | "
                    f"p95={summary['latency'].get('p95_ms')} ms | "
                    f"failures={summary['failed_queries']}"
                )

            except Exception as exc:
                summary = {
                    "backend": backend,
                    "concurrency": concurrency,
                    "repetition": repetition,
                    "status": "FAILED",
                    "error": type(exc).__name__,
                }

                print(f"Experiment failed: {type(exc).__name__}")

            summaries.append(summary)

            print(
                f"Completed experiments: "
                f"{len(summaries)}/{expected}"
            )

    report = {
        "experiment": "concurrent_retrieval",
        "workload_sha256": fingerprint,
        "question_count": len(questions),
        "top_k": TOP_K,
        "concurrency_levels": BENCHMARK_CONCURRENCY_LEVELS,
        "repetitions": BENCHMARK_REPETITIONS,
        "random_seed": BENCHMARK_RANDOM_SEED,
        "expected_experiments": expected,
        "completed_experiments": len(summaries),
        "expected_searches": expected * len(questions),
        "recorded_searches": len(observations),
        "duration_seconds": round(
            time.perf_counter() - started, 3
        ),
        "experiment_summaries": summaries,
    }

    save_results(
        "concurrent_retrieval",
        report,
        observations,
    )

    print("\nConcurrent retrieval benchmark finished")
    print(f"Recorded searches: {len(observations)}")

    failed_experiments = sum(
        summary["status"] == "FAILED"
        for summary in summaries
    )

    failed_queries = sum(
        not row["success"] for row in observations
    )

    print(f"Failed experiments: {failed_experiments}")
    print(f"Failed queries: {failed_queries}")


if __name__ == "__main__":
    main()