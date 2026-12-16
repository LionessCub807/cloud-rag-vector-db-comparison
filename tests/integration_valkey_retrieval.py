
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
    VALKEY_INDEX_NAME,
)


RESULT_PATH = Path(
    "results/valkey_retrieval_integration.json"
)

QUERY_CHUNK_ID = "doc_0001_chunk_0000"


def decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")

    return value


def main():
    print("Starting Valkey retrieval integration test\n")

    store = create_vector_store("valkey")
    reference = create_vector_store("in_memory")

    try:
        print("Backend:", store.backend_name)
        print("Connection:", store.client.ping())

        vector_count = store.count()

        print("Indexed vectors:", vector_count)

        assert vector_count == DATASET_VECTOR_COUNT

        # Load the original embeddings.
        print("\nLoading corpus embeddings from S3...")

        start = time.perf_counter()

        records = EmbeddingLoader().load_all()

        load_duration = time.perf_counter() - start

        document_count = len({
            record.document_id
            for record in records
        })

        assert len(records) == DATASET_VECTOR_COUNT
        assert document_count == DATASET_DOCUMENT_COUNT

        print("Documents:", document_count)
        print("Vectors:", len(records))
        print(f"Loading duration: {load_duration:.3f} s")

        # Build the exact reference index.
        print("\nBuilding in-memory reference index...")

        reference.upsert(records)

        assert reference.count() == DATASET_VECTOR_COUNT

        query_record = next(
            record
            for record in records
            if record.chunk_id == QUERY_CHUNK_ID
        )

        records_by_id = {
            record.chunk_id: record
            for record in records
        }

        print("Query chunk:", query_record.chunk_id)

        retrieval_results = []

        for top_k in [5, 10]:
            print(f"\nTesting top-{top_k} retrieval")

            start = time.perf_counter()

            expected = reference.search(
                query_record.embedding,
                top_k=top_k,
            )

            reference_latency = (
                time.perf_counter() - start
            ) * 1000

            start = time.perf_counter()

            actual = store.search(
                query_record.embedding,
                top_k=top_k,
            )

            valkey_latency = (
                time.perf_counter() - start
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
                set(expected_ids) & set(actual_ids)
            )

            agreement = overlap / top_k

            self_match = (
                bool(actual)
                and actual[0].chunk_id == QUERY_CHUNK_ID
            )

            assert len(actual) == top_k
            assert len(set(actual_ids)) == top_k
            assert self_match
            assert abs(actual[0].score - 1.0) < 0.001

            # Verify returned text and metadata.
            for result in actual:
                original = records_by_id[result.chunk_id]

                assert (
                    result.document_id
                    == original.document_id
                )

                assert result.text == original.text

                assert (
                    result.metadata
                    == original.metadata
                )

            print(
                f"Valkey latency: "
                f"{valkey_latency:.3f} ms"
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
            print("Metadata validation: PASSED")

            for rank, result in enumerate(
                actual,
                start=1,
            ):
                print(
                    f"{rank}. {result.chunk_id} "
                    f"score={result.score:.6f}"
                )

            retrieval_results.append({
                "top_k": top_k,
                "valkey_latency_ms": round(
                    valkey_latency, 3
                ),
                "reference_latency_ms": round(
                    reference_latency, 3
                ),
                "reference_agreement": agreement,
                "self_match": self_match,
                "metadata_validation": "PASSED",
                "reference_chunk_ids": expected_ids,
                "retrieved_chunk_ids": actual_ids,
                "retrieved_scores": [
                    result.score
                    for result in actual
                ],
            })

        # Collect current memory statistics.
        memory = store.client.info("memory")

        used_memory = int(memory["used_memory"])
        max_memory = int(memory.get("maxmemory", 0))

        utilization = (
            used_memory / max_memory * 100
            if max_memory > 0
            else None
        )

        print("\nMemory statistics:")
        print("Used memory:", memory["used_memory_human"])
        print("Maximum memory:", memory["maxmemory_human"])
        print("Eviction policy:", memory["maxmemory_policy"])

        if utilization is not None:
            print(
                f"Memory utilization: "
                f"{utilization:.3f}%"
            )

        # Verify index health.
        raw_info = store.client.execute_command(
            "FT.INFO",
            VALKEY_INDEX_NAME,
        )

        index_info = {
            decode(raw_info[i]): raw_info[i + 1]
            for i in range(0, len(raw_info), 2)
        }

        indexing_failures = int(
            index_info["hash_indexing_failures"]
        )

        pending_mutations = int(
            index_info["mutation_queue_size"]
        )

        index_state = decode(
            index_info["state"]
        )

        print("\nIndex health:")
        print("Indexing failures:", indexing_failures)
        print("Pending mutations:", pending_mutations)
        print("Index state:", index_state)

        assert indexing_failures == 0
        assert pending_mutations == 0
        assert index_state == "ready"
        assert store.count() == DATASET_VECTOR_COUNT

        report = {
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "backend": "valkey",
            "dataset": DATASET_NAME,
            "index_name": VALKEY_INDEX_NAME,
            "documents": document_count,
            "indexed_vectors": vector_count,
            "loading_duration_seconds": round(
                load_duration, 3
            ),
            "query_chunk_id": QUERY_CHUNK_ID,
            "retrieval": retrieval_results,

            "memory": {
                "used_memory_bytes": used_memory,
                "maxmemory_bytes": max_memory,
                "memory_utilization_percent": utilization,
                "eviction_policy": memory["maxmemory_policy"],
            },

            "index_health": {
                "indexing_failures": indexing_failures,
                "pending_mutations": pending_mutations,
                "state": index_state,
            },

            "corpus_reinserted": False,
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

        print("\nReport saved to:", RESULT_PATH)
        print("\nValkey retrieval integration PASSED")

    finally:
        store.close()
        reference.close()


if __name__ == "__main__":
    main()
