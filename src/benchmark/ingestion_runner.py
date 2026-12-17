import random
import time
from concurrent.futures import ThreadPoolExecutor

from src.backends.factory import create_vector_store
from src.common.config import (
    VECTOR_DATABASE_BACKENDS,
    DATASET_VECTOR_COUNT,
    DOCUMENT_BUCKET,
    BENCHMARK_REPETITIONS,
    BENCHMARK_RANDOM_SEED,
    VECTOR_UPSERT_BATCH_SIZE,
)
from src.ingestion.embedding_loader import EmbeddingLoader
from src.benchmark.utils import save_results
from src.benchmark.resource_monitor import ResourceMonitor


DATASET_SIZES = [500, 1000, DATASET_VECTOR_COUNT]
CONCURRENCY_LEVELS = [1, 5, 10]


def run_experiment(backend, records, concurrency):
    stores = []
    monitor = ResourceMonitor(interval_seconds=1.0)

    batches = [
        records[i:i + VECTOR_UPSERT_BATCH_SIZE]
        for i in range(
            0, len(records), VECTOR_UPSERT_BATCH_SIZE
        )
    ]

    try:
        connection_start = time.perf_counter()

        for _ in range(concurrency):
            stores.append(create_vector_store(backend))

        connection_seconds = (
            time.perf_counter() - connection_start
        )

        def worker(worker_id):
            store = stores[worker_id]
            written = 0
            failures = 0
            errors = []

            for batch in batches[worker_id::concurrency]:
                try:
                    store.upsert(batch)
                    written += len(batch)

                except Exception as exc:
                    failures += len(batch)
                    errors.append(type(exc).__name__)

            return written, failures, errors

        monitor.start()
        started = time.perf_counter()

        try:
            with ThreadPoolExecutor(
                max_workers=concurrency
            ) as executor:

                results = list(
                    executor.map(
                        worker, range(concurrency)
                    )
                )

            elapsed = time.perf_counter() - started

        finally:
            monitor.stop()

        written = sum(result[0] for result in results)
        failures = sum(result[1] for result in results)

        errors = [
            error
            for result in results
            for error in result[2]
        ]

        return {
            "backend": backend,
            "dataset_size": len(records),
            "concurrency": concurrency,
            "effective_workers": min(
                concurrency, len(batches)
            ),
            "batch_size": VECTOR_UPSERT_BATCH_SIZE,
            "batch_count": len(batches),
            "successful_vectors": written,
            "failed_vectors": failures,
            "duration_seconds": round(elapsed, 6),
            "connection_seconds": round(
                connection_seconds, 3
            ),
            "throughput_vectors_per_second": round(
                written / elapsed, 3
            ),
            "resource_utilization": monitor.summary(),
            "errors": errors,
            "status": (
                "COMPLETED" if failures == 0
                else "PARTIAL_FAILURE"
            ),
        }

    finally:
        for store in stores:
            store.close()


def main():
    print("Starting ingestion scalability benchmark")

    loader = EmbeddingLoader(
        bucket=DOCUMENT_BUCKET,
        region="us-east-2",
    )

    load_start = time.perf_counter()
    records = loader.load_all()
    load_seconds = time.perf_counter() - load_start

    assert len(records) == DATASET_VECTOR_COUNT

    records.sort(key=lambda record: record.chunk_id)

    rng = random.Random(BENCHMARK_RANDOM_SEED)
    rng.shuffle(records)

    observations = []

    expected = (
        len(VECTOR_DATABASE_BACKENDS)
        * len(DATASET_SIZES)
        * len(CONCURRENCY_LEVELS)
        * BENCHMARK_REPETITIONS
    )

    print(f"Loaded vectors: {len(records)}")
    print(f"Planned experiments: {expected}")

    started = time.perf_counter()

    for repetition in range(1, BENCHMARK_REPETITIONS + 1):
        tasks = [
            (backend, size, concurrency)
            for backend in VECTOR_DATABASE_BACKENDS
            for size in DATASET_SIZES
            for concurrency in CONCURRENCY_LEVELS
        ]

        rng.shuffle(tasks)

        for backend, size, concurrency in tasks:
            print(
                f"\nRepetition {repetition} | "
                f"{backend} | vectors={size} | "
                f"concurrency={concurrency}"
            )

            try:
                row = run_experiment(
                    backend,
                    records[:size],
                    concurrency,
                )

                print(
                    f"Time={row['duration_seconds']} s | "
                    f"Vectors/sec="
                    f"{row['throughput_vectors_per_second']} | "
                    f"Failures={row['failed_vectors']}"
                )

            except Exception as exc:
                row = {
                    "backend": backend,
                    "dataset_size": size,
                    "concurrency": concurrency,
                    "status": "FAILED",
                    "error": type(exc).__name__,
                }

                print(
                    f"Experiment failed: "
                    f"{type(exc).__name__}"
                )

            row["repetition"] = repetition
            observations.append(row)

            print(
                f"Completed experiments: "
                f"{len(observations)}/{expected}"
            )

    final_counts = {}

    for backend in VECTOR_DATABASE_BACKENDS:
        store = create_vector_store(backend)

        try:
            final_counts[backend] = store.count()
        finally:
            store.close()

    failed_experiments = sum(
        row["status"] != "COMPLETED"
        for row in observations
    )

    report = {
        "experiment": "ingestion_scalability",
        "ingestion_mode": "existing_index_upsert",
        "dataset_vector_count": len(records),
        "dataset_sizes": DATASET_SIZES,
        "concurrency_levels": CONCURRENCY_LEVELS,
        "batch_size": VECTOR_UPSERT_BATCH_SIZE,
        "repetitions": BENCHMARK_REPETITIONS,
        "random_seed": BENCHMARK_RANDOM_SEED,
        "embedding_load_seconds": round(
            load_seconds, 3
        ),
        "expected_experiments": expected,
        "completed_experiments": len(observations),
        "failed_experiments": failed_experiments,
        "final_backend_counts": final_counts,
        "duration_seconds": round(
            time.perf_counter() - started, 3
        ),
    }

    save_results(
        "ingestion_scalability",
        report,
        observations,
    )

    print("\nIngestion scalability benchmark finished")
    print(f"Failed experiments: {failed_experiments}")
    print(f"Final backend counts: {final_counts}")

    if failed_experiments:
        raise RuntimeError(
            "Ingestion benchmark recorded failures"
        )

    assert all(
        count == DATASET_VECTOR_COUNT
        for count in final_counts.values()
    )

    print("Ingestion scalability benchmark PASSED")


if __name__ == "__main__":
    main()