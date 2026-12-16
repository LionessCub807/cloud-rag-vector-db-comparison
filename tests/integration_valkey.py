
import json
import time

from datetime import datetime, timezone
from pathlib import Path

from src.backends.factory import create_vector_store
from src.ingestion.embedding_loader import EmbeddingLoader

from src.common.config import (
    DATASET_NAME,
    DATASET_DOCUMENT_COUNT,
    DATASET_VECTOR_COUNT,
    EMBEDDING_DIMENSIONS,
    VALKEY_INDEX_NAME,
    VALKEY_BATCH_SIZE,
    VALKEY_NODE_TYPE,
    VALKEY_ENGINE_VERSION,
    VALKEY_HNSW_M,
    VALKEY_HNSW_EF_CONSTRUCTION,
    VALKEY_HNSW_EF_RUNTIME,
)


RESULT_PATH = Path(
    "results/valkey_integration.json"
)

INDEXING_TIMEOUT_SECONDS = 120
INDEXING_POLL_INTERVAL_SECONDS = 1


def decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")

    return value


def get_index_info(store):
    response = store.client.execute_command(
        "FT.INFO",
        VALKEY_INDEX_NAME,
    )

    return {
        decode(response[i]): response[i + 1]
        for i in range(0, len(response), 2)
    }


def wait_for_indexing(store, expected_count):
    start = time.perf_counter()

    while True:
        info = get_index_info(store)

        count = int(info["num_docs"])

        failures = int(
            info.get("hash_indexing_failures", 0)
        )

        pending = int(
            info.get("mutation_queue_size", 0)
        )

        backfill = int(
            info.get("backfill_in_progress", 0)
        )

        if failures > 0:
            raise RuntimeError(
                f"Indexing failures: {failures}"
            )

        if count > expected_count:
            raise RuntimeError(
                f"Unexpected vector count: {count}"
            )

        if (
            count == expected_count
            and pending == 0
            and backfill == 0
        ):
            return time.perf_counter() - start

        elapsed = time.perf_counter() - start

        if elapsed >= INDEXING_TIMEOUT_SECONDS:
            raise TimeoutError(
                f"Indexing timeout: "
                f"{count}/{expected_count} vectors"
            )

        print(
            f"Waiting for indexing: "
            f"{count}/{expected_count}"
        )

        time.sleep(
            INDEXING_POLL_INTERVAL_SECONDS
        )


def main():
    print("Starting Valkey integration test\n")

    store = create_vector_store("valkey")
    reference = create_vector_store("in_memory")

    try:
        print("Backend:", store.backend_name)
        print("Connection:", store.client.ping())

        initial_count = store.count()

        print("Initial vector count:", initial_count)

        if initial_count > DATASET_VECTOR_COUNT:
            raise RuntimeError(
                "Index contains unexpected records"
            )

        memory_before = store.client.info("memory")

        # Load existing embeddings from S3.
        print("\nLoading corpus embeddings from S3...")

        load_start = time.perf_counter()

        loader = EmbeddingLoader()
        records = loader.load_all()

        load_duration = (
            time.perf_counter() - load_start
        )

        document_count = len({
            record.document_id
            for record in records
        })

        vector_count = len(records)

        print("Documents:", document_count)
        print("Vectors:", vector_count)
        print(
            f"Loading duration: "
            f"{load_duration:.3f} seconds"
        )

        assert document_count == DATASET_DOCUMENT_COUNT
        assert vector_count == DATASET_VECTOR_COUNT

        # Build exact reference index.
        print("\nBuilding in-memory reference index...")

        reference.upsert(records)

        assert reference.count() == vector_count

        # Insert corpus into Valkey.
        print("\nInserting vectors into Valkey...")

        upsert_start = time.perf_counter()

        total_batches = (
            vector_count + VALKEY_BATCH_SIZE - 1
        ) // VALKEY_BATCH_SIZE

        for batch_number, start in enumerate(
            range(
                0,
                vector_count,
                VALKEY_BATCH_SIZE,
            ),
            start=1,
        ):
            batch = records[
                start:start + VALKEY_BATCH_SIZE
            ]

            store.upsert(batch)

            print(
                f"Batch {batch_number}/{total_batches}: "
                f"{len(batch)} vectors"
            )

        upsert_duration = (
            time.perf_counter() - upsert_start
        )

        # Wait for asynchronous indexing.
        print("\nWaiting for indexing completion...")

        indexing_wait = wait_for_indexing(
            store,
            vector_count,
        )

        total_ingestion_duration = (
            time.perf_counter() - upsert_start
        )

        final_count = store.count()

        write_throughput = (
            vector_count / upsert_duration
        )

        indexed_throughput = (
            vector_count / total_ingestion_duration
        )

        print("\nIngestion results:")
        print("Final vector count:", final_count)

        print(
            f"Upsert duration: "
            f"{upsert_duration:.3f} seconds"
        )

        print(
            f"Indexing wait: "
            f"{indexing_wait:.3f} seconds"
        )

        print(
            f"Total ingestion duration: "
            f"{total_ingestion_duration:.3f} seconds"
        )

        print(
            f"Write throughput: "
            f"{write_throughput:.2f} vectors/sec"
        )

        print(
            f"Indexed throughput: "
            f"{indexed_throughput:.2f} vectors/sec"
        )

        assert final_count == vector_count

        # Use the same self-query as S3 Vectors.
        query_record = next(
            record
            for record in records
            if record.chunk_id
            == "doc_0001_chunk_0000"
        )

        print(
            "\nQuery chunk:",
            query_record.chunk_id,
        )

        retrieval_results = []

        for top_k in [5, 10]:
            print(f"\nTesting top-{top_k} retrieval")

            reference_start = time.perf_counter()

            expected = reference.search(
                query_record.embedding,
                top_k=top_k,
            )

            reference_latency = (
                time.perf_counter()
                - reference_start
            ) * 1000

            search_start = time.perf_counter()

            actual = store.search(
                query_record.embedding,
                top_k=top_k,
            )

            search_latency = (
                time.perf_counter()
                - search_start
            ) * 1000

            expected_ids = [
                result.chunk_id
                for result in expected
            ]

            actual_ids = [
                result.chunk_id
                for result in actual
            ]

            overlap = len(
                set(expected_ids)
                & set(actual_ids)
            )

            agreement = overlap / top_k

            self_match = (
                bool(actual)
                and actual[0].chunk_id
                == query_record.chunk_id
            )

            print(
                f"Valkey latency: "
                f"{search_latency:.3f} ms"
            )

            print(
                f"Reference latency: "
                f"{reference_latency:.3f} ms"
            )

            print(
                f"Reference agreement: "
                f"{agreement:.2%}"
            )

            print("Self-match:", self_match)

            for rank, result in enumerate(
                actual,
                start=1,
            ):
                print(
                    f"{rank}. {result.chunk_id} "
                    f"score={result.score:.6f}"
                )

            assert len(actual) == top_k
            assert self_match
            assert abs(actual[0].score - 1.0) < 0.001

            retrieval_results.append({
                "top_k": top_k,
                "valkey_latency_ms": round(
                    search_latency, 3
                ),
                "reference_latency_ms": round(
                    reference_latency, 3
                ),
                "reference_agreement": agreement,
                "self_match": self_match,
                "reference_chunk_ids": expected_ids,
                "retrieved_chunk_ids": actual_ids,
                "retrieved_scores": [
                    result.score
                    for result in actual
                ],
            })

        # Capture memory and index statistics.
        memory_after = store.client.info("memory")
        index_info = get_index_info(store)

        memory_before_bytes = int(
            memory_before["used_memory"]
        )

        memory_after_bytes = int(
            memory_after["used_memory"]
        )

        memory_increase = (
            memory_after_bytes
            - memory_before_bytes
        )

        max_memory = int(
            memory_after.get("maxmemory", 0)
        )

        print("\nMemory statistics:")

        print(
            "Before:",
            memory_before.get("used_memory_human"),
        )

        print(
            "After:",
            memory_after.get("used_memory_human"),
        )

        print(
            "Maximum:",
            memory_after.get("maxmemory_human"),
        )

        print(
            f"Memory increase: "
            f"{memory_increase / 1024**2:.3f} MiB"
        )

        indexing_failures = int(
            index_info.get(
                "hash_indexing_failures", 0
            )
        )

        assert indexing_failures == 0

        report = {
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "backend": "valkey",
            "dataset": DATASET_NAME,

            "configuration": {
                "engine_version": VALKEY_ENGINE_VERSION,
                "node_type": VALKEY_NODE_TYPE,
                "index_name": VALKEY_INDEX_NAME,
                "dimensions": EMBEDDING_DIMENSIONS,
                "distance_metric": "cosine",
                "algorithm": "HNSW",
                "data_type": "float32",
                "hnsw_m": VALKEY_HNSW_M,
                "ef_construction":
                    VALKEY_HNSW_EF_CONSTRUCTION,
                "ef_runtime": VALKEY_HNSW_EF_RUNTIME,
                "batch_size": VALKEY_BATCH_SIZE,
            },

            "dataset_statistics": {
                "documents": document_count,
                "vectors": vector_count,
            },

            "ingestion": {
                "initial_vector_count": initial_count,
                "final_vector_count": final_count,
                "fresh_ingestion": initial_count == 0,
                "batches": total_batches,
                "loading_duration_seconds": round(
                    load_duration, 3
                ),
                "upsert_duration_seconds": round(
                    upsert_duration, 3
                ),
                "indexing_wait_seconds": round(
                    indexing_wait, 3
                ),
                "total_ingestion_duration_seconds": round(
                    total_ingestion_duration, 3
                ),
                "write_throughput_vectors_per_second": round(
                    write_throughput, 2
                ),
                "indexed_throughput_vectors_per_second": round(
                    indexed_throughput, 2
                ),
                "indexing_failures": indexing_failures,
            },

            "memory": {
                "used_memory_before_bytes":
                    memory_before_bytes,
                "used_memory_after_bytes":
                    memory_after_bytes,
                "memory_increase_bytes":
                    memory_increase,
                "maxmemory_bytes": max_memory,
                "memory_utilization_percent": (
                    round(
                        memory_after_bytes
                        / max_memory * 100,
                        3,
                    )
                    if max_memory > 0
                    else None
                ),
                "eviction_policy": memory_after.get(
                    "maxmemory_policy"
                ),
            },

            "query_chunk_id": query_record.chunk_id,
            "retrieval": retrieval_results,
            "integration_status": "PASSED",
        }

        RESULT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with RESULT_PATH.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(report, file, indent=2)

        print(
            "\nReport saved to:",
            RESULT_PATH,
        )

        print(
            "\nValkey integration test PASSED"
        )

    finally:
        store.close()
        reference.close()


if __name__ == "__main__":
    main()
