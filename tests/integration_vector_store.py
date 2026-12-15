
import json
import time
from pathlib import Path
from datetime import datetime, timezone

from src.ingestion.embedding_loader import EmbeddingLoader
from src.backends.factory import create_vector_store


EXPECTED_VECTOR_COUNT = 2586
EXPECTED_DOCUMENT_COUNT = 609


def main():

    print("Starting vector store integration test")

    loader = EmbeddingLoader()
    store = create_vector_store("in_memory")

    try:
        # Load existing embeddings from S3
        started = time.perf_counter()

        records = loader.load_all()

        load_duration = time.perf_counter() - started

        document_count = len({
            record.document_id
            for record in records
        })

        print(f"Documents loaded: {document_count}")
        print(f"Vectors loaded: {len(records)}")
        print(f"Loading duration: {load_duration:.3f}s")

        assert len(records) == EXPECTED_VECTOR_COUNT
        assert document_count == EXPECTED_DOCUMENT_COUNT

        # Insert vectors into the reference backend
        started = time.perf_counter()

        store.upsert(records)

        upsert_duration = time.perf_counter() - started

        assert store.count() == EXPECTED_VECTOR_COUNT

        print(f"Vectors indexed: {store.count()}")
        print(f"Upsert duration: {upsert_duration:.3f}s")

        # Use an existing vector as a test query
        query_record = records[0]

        started = time.perf_counter()

        results = store.search(
            query_record.embedding,
            top_k=10
        )

        search_duration_ms = (
            time.perf_counter() - started
        ) * 1000

        assert len(results) == 10

        assert abs(results[0].score - 1.0) < 0.00001

        assert all(
            results[i].score >= results[i + 1].score
            for i in range(len(results) - 1)
        )

        print("\nTop 10 similarity search results:")

        for rank, result in enumerate(results, start=1):

            print(
                f"{rank}. {result.chunk_id} | "
                f"Document: {result.document_id} | "
                f"Score: {result.score:.6f}"
            )

        print(
            f"\nSearch latency: "
            f"{search_duration_ms:.3f} ms"
        )

        # Save integration test results
        report = {
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "backend": store.backend_name,
            "status": "PASSED",
            "documents": document_count,
            "vectors": store.count(),
            "embedding_dimensions": len(
                query_record.embedding
            ),
            "load_duration_seconds": round(
                load_duration, 3
            ),
            "upsert_duration_seconds": round(
                upsert_duration, 3
            ),
            "search_latency_ms": round(
                search_duration_ms, 3
            ),
            "top_k": 10,
            "query_chunk_id": query_record.chunk_id,
            "results": [
                {
                    "chunk_id": result.chunk_id,
                    "document_id": result.document_id,
                    "score": result.score
                }
                for result in results
            ]
        }

        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)

        output_path = (
            results_dir /
            "vector_store_integration.json"
        )

        output_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )

        print("\nIntegration test PASSED")
        print(f"Results saved to: {output_path}")

    finally:
        store.close()


if __name__ == "__main__":
    main()
