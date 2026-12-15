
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
    S3_VECTOR_BUCKET,
    S3_VECTOR_INDEX,
    S3_VECTOR_BATCH_SIZE,
    S3_VECTOR_REGION,
    S3_VECTOR_INDEX_MODE
)


def main():

    print("Starting S3 Vectors integration test")

    report = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "backend": "s3_vectors",
        "dataset": DATASET_NAME,
        "vector_bucket": S3_VECTOR_BUCKET,
        "vector_index": S3_VECTOR_INDEX,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "distance_metric": "cosine",
        "batch_size": S3_VECTOR_BATCH_SIZE,
        "region": S3_VECTOR_REGION,
        "index_mode": S3_VECTOR_INDEX_MODE
    }

    # Load existing corpus embeddings.

    print("\nLoading corpus embeddings...")

    loader = EmbeddingLoader()

    start = time.perf_counter()

    records = loader.load_all()

    load_duration = time.perf_counter() - start

    document_count = len({
        record.document_id
        for record in records
    })

    assert len(records) == DATASET_VECTOR_COUNT

    assert document_count == DATASET_DOCUMENT_COUNT

    print(f"Documents loaded: {document_count}")
    print(f"Vectors loaded: {len(records)}")
    print(f"Loading duration: {load_duration:.3f}s")

    report["corpus"] = {
        "documents": document_count,
        "vectors": len(records),
        "load_duration_seconds": round(
            load_duration, 3
        )
    }

    store = create_vector_store("s3_vectors")

    reference = create_vector_store("in_memory")

    try:

        # Populate S3 Vectors.

        initial_count = store.count()

        print(f"\nInitial index count: {initial_count}")

        print("Inserting vectors into S3 Vectors...")

        batch_latencies = []

        insertion_start = time.perf_counter()

        for offset in range(
            0,
            len(records),
            S3_VECTOR_BATCH_SIZE
        ):

            batch = records[
                offset:offset + S3_VECTOR_BATCH_SIZE
            ]

            batch_start = time.perf_counter()

            store.upsert(batch)

            batch_duration = (
                time.perf_counter() - batch_start
            )

            batch_latencies.append(
                batch_duration * 1000
            )

            completed = offset + len(batch)

            print(
                f"Inserted {completed}/{len(records)} "
                f"vectors | "
                f"Batch duration: "
                f"{batch_duration:.3f}s"
            )

        insertion_duration = (
            time.perf_counter() - insertion_start
        )

        throughput = (
            len(records) / insertion_duration
        )

        print(
            f"\nInsertion duration: "
            f"{insertion_duration:.3f}s"
        )

        print(
            f"Insertion throughput: "
            f"{throughput:.2f} vectors/s"
        )

        report["ingestion"] = {
            "initial_index_count": initial_count,
            "vectors_upserted": len(records),
            "batches": len(batch_latencies),

            "insertion_duration_seconds": round(
                insertion_duration, 3
            ),

            "vectors_per_second": round(
                throughput, 3
            ),

            "batch_latencies_ms": batch_latencies
        }

        # Validate the indexed vector count.

        print("\nValidating indexed vector count...")

        deadline = time.monotonic() + 60

        while True:

            indexed_count = store.count()

            if indexed_count == len(records):
                break

            if time.monotonic() >= deadline:
                break

            time.sleep(5)

        print(f"Indexed vectors: {indexed_count}")

        assert indexed_count == DATASET_VECTOR_COUNT, (
            f"Expected {DATASET_VECTOR_COUNT} vectors, "
            f"found {indexed_count}"
        )

        report["indexed_vector_count"] = indexed_count

        # Build the exact reference index.

        print("\nBuilding in-memory reference index...")

        start = time.perf_counter()

        reference.upsert(records)

        reference_duration = (
            time.perf_counter() - start
        )

        assert reference.count() == len(records)

        report["reference_index"] = {
            "vectors": reference.count(),

            "upsert_duration_seconds": round(
                reference_duration, 3
            )
        }

        # Use an existing embedding as a query.

        query_record = records[0]

        query_embedding = query_record.embedding

        print(
            f"\nQuery vector: "
            f"{query_record.chunk_id}"
        )

        report["query_chunk_id"] = (
            query_record.chunk_id
        )

        report["retrieval_validation"] = []

        for top_k in (5, 10):

            print(f"\nTesting top-k = {top_k}")

            start = time.perf_counter()

            actual = store.search(
                query_embedding=query_embedding,
                top_k=top_k
            )

            actual_latency = (
                time.perf_counter() - start
            ) * 1000

            start = time.perf_counter()

            expected = reference.search(
                query_embedding=query_embedding,
                top_k=top_k
            )

            reference_latency = (
                time.perf_counter() - start
            ) * 1000

            assert len(actual) == top_k

            assert actual[0].score >= 0.99

            assert all(
                result.text
                for result in actual
            )

            actual_ids = {
                result.chunk_id
                for result in actual
            }

            expected_ids = {
                result.chunk_id
                for result in expected
            }

            overlap = len(
                actual_ids & expected_ids
            )

            agreement = overlap / len(expected_ids)

            self_match = (
                query_record.chunk_id in actual_ids
            )

            print(
                f"S3 Vectors latency: "
                f"{actual_latency:.3f}ms"
            )

            print(
                f"In-memory latency: "
                f"{reference_latency:.3f}ms"
            )

            print(
                f"Reference agreement@{top_k}: "
                f"{agreement:.2%}"
            )

            print(f"Self-match: {self_match}")

            print("\nRetrieved vectors:")

            for rank, result in enumerate(
                actual, start=1
            ):

                print(
                    f"{rank}. {result.chunk_id} | "
                    f"Score: {result.score:.6f}"
                )

            report["retrieval_validation"].append({
                "top_k": top_k,

                "s3_vectors_latency_ms": round(
                    actual_latency, 3
                ),

                "reference_latency_ms": round(
                    reference_latency, 3
                ),

                "matching_chunks": overlap,

                "reference_agreement": agreement,

                "self_match": self_match,

                "s3_vectors_results": [
                    {
                        "chunk_id": result.chunk_id,
                        "document_id": result.document_id,
                        "score": result.score
                    }
                    for result in actual
                ],

                "reference_results": [
                    {
                        "chunk_id": result.chunk_id,
                        "document_id": result.document_id,
                        "score": result.score
                    }
                    for result in expected
                ]
            })

        report["integration_status"] = "PASSED"

        output = Path(
            "results/s3_vectors_integration.json"
        )

        output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        output.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )

        print("\nS3 Vectors integration test PASSED")

        print(f"Results saved to: {output}")

    finally:

        store.close()

        reference.close()


if __name__ == "__main__":

    main()
