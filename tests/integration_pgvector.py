
import json
import time

from datetime import datetime, timezone
from pathlib import Path

from psycopg import sql

from src.backends.factory import create_vector_store

from src.ingestion.embedding_loader import (
    EmbeddingLoader
)

from src.common.config import (
    DATASET_NAME,
    DATASET_DOCUMENT_COUNT,
    DATASET_VECTOR_COUNT,
    EMBEDDING_DIMENSIONS,
    PGVECTOR_REGION,
    PGVECTOR_CLUSTER_NAME,
    PGVECTOR_ENGINE_VERSION,
    PGVECTOR_EXTENSION_VERSION,
    PGVECTOR_INSTANCE_CLASS,
    PGVECTOR_MIN_ACU,
    PGVECTOR_MAX_ACU,
    PGVECTOR_TABLE_NAME,
    PGVECTOR_INDEX_NAME,
    PGVECTOR_BATCH_SIZE,
    PGVECTOR_HNSW_M,
    PGVECTOR_HNSW_EF_CONSTRUCTION,
    PGVECTOR_HNSW_EF_SEARCH
)


RESULT_PATH = Path(
    "results/pgvector_integration.json"
)


def get_storage_statistics(store):

    row = store.connection.execute(
        """
        SELECT
            pg_table_size(%s::regclass),
            pg_relation_size(%s::regclass),
            pg_total_relation_size(%s::regclass)
        """,
        (
            PGVECTOR_TABLE_NAME,
            PGVECTOR_INDEX_NAME,
            PGVECTOR_TABLE_NAME
        )
    ).fetchone()

    return {
        "table_size_bytes": int(row[0]),
        "hnsw_index_size_bytes": int(row[1]),
        "total_relation_size_bytes": int(row[2])
    }


def get_query_plan(store, embedding, top_k):

    statement = sql.SQL(
        """
        EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)
        SELECT
            chunk_id,
            document_id,
            text,
            metadata,
            embedding <=> %s AS distance
        FROM {table}
        ORDER BY distance ASC
        LIMIT %s
        """
    ).format(
        table=sql.Identifier(
            PGVECTOR_TABLE_NAME
        )
    )

    result = store.connection.execute(
        statement,
        (
            store._prepare_embedding(embedding),
            top_k
        )
    ).fetchone()[0]

    return result


def uses_hnsw_index(plan):

    if isinstance(plan, dict):

        if plan.get("Index Name") == PGVECTOR_INDEX_NAME:

            return True

        return any(
            uses_hnsw_index(value)
            for value in plan.values()
        )

    if isinstance(plan, list):

        return any(
            uses_hnsw_index(item)
            for item in plan
        )

    return False


def save_report(report):

    RESULT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with RESULT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False
        )


def main():

    print(
        "Starting Aurora pgvector integration test\n"
    )

    store = create_vector_store("pgvector")

    reference = create_vector_store("in_memory")

    try:

        print("Backend:", store.backend_name)

        initial_count = store.count()

        print("Initial vector count:", initial_count)

        if initial_count != 0:

            raise RuntimeError(
                "Expected an empty pgvector table. "
                "Stopping to preserve initial "
                "ingestion measurements."
            )

        report = {
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "dataset": DATASET_NAME,

            "backend": "pgvector",

            "backend_configuration": {
                "region": PGVECTOR_REGION,
                "cluster": PGVECTOR_CLUSTER_NAME,
                "engine_version": PGVECTOR_ENGINE_VERSION,
                "extension_version": PGVECTOR_EXTENSION_VERSION,
                "instance_class": PGVECTOR_INSTANCE_CLASS,
                "min_acu": PGVECTOR_MIN_ACU,
                "max_acu": PGVECTOR_MAX_ACU,
                "table": PGVECTOR_TABLE_NAME,
                "index": PGVECTOR_INDEX_NAME,
                "index_algorithm": "HNSW",
                "distance_metric": "cosine",
                "dimensions": EMBEDDING_DIMENSIONS,
                "data_type": "float32",
                "hnsw_m": PGVECTOR_HNSW_M,
                "ef_construction": PGVECTOR_HNSW_EF_CONSTRUCTION,
                "ef_search": PGVECTOR_HNSW_EF_SEARCH,
                "batch_size": PGVECTOR_BATCH_SIZE
            },

            "initial_vector_count": initial_count,

            "storage_before": get_storage_statistics(
                store
            )
        }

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

        print("Documents loaded:", document_count)
        print("Vectors loaded:", vector_count)

        print(
            f"Loading duration: "
            f"{load_duration:.3f} seconds"
        )

        assert document_count == DATASET_DOCUMENT_COUNT

        assert vector_count == DATASET_VECTOR_COUNT

        report["corpus"] = {
            "documents": document_count,
            "vectors": vector_count,
            "loading_duration_seconds": round(
                load_duration, 3
            )
        }

        print("\nBuilding exact-search reference...")

        reference.upsert(records)

        assert reference.count() == vector_count

        total_batches = (
            vector_count + PGVECTOR_BATCH_SIZE - 1
        ) // PGVECTOR_BATCH_SIZE

        print("\nInserting vectors into pgvector...")

        batch_measurements = []

        ingestion_start = time.perf_counter()

        for batch_number, start in enumerate(
            range(
                0,
                vector_count,
                PGVECTOR_BATCH_SIZE
            ),
            start=1
        ):

            batch = records[
                start:start + PGVECTOR_BATCH_SIZE
            ]

            batch_start = time.perf_counter()

            store.upsert(batch)

            batch_duration = (
                time.perf_counter() - batch_start
            )

            batch_measurements.append({
                "batch_number": batch_number,
                "vectors": len(batch),
                "duration_seconds": round(
                    batch_duration, 6
                )
            })

            print(
                f"Batch {batch_number}/{total_batches}: "
                f"{len(batch)} vectors inserted "
                f"in {batch_duration:.3f} seconds"
            )

        ingestion_duration = (
            time.perf_counter() - ingestion_start
        )

        final_count = store.count()

        throughput = (
            vector_count / ingestion_duration
        )

        print("\nIngestion results:")

        print("Final vector count:", final_count)

        print(
            f"Ingestion duration: "
            f"{ingestion_duration:.3f} seconds"
        )

        print(
            f"Ingestion throughput: "
            f"{throughput:.2f} vectors/second"
        )

        assert final_count == DATASET_VECTOR_COUNT

        report["ingestion"] = {
            "status": "PASSED",
            "vectors_inserted": vector_count,
            "final_vector_count": final_count,
            "total_batches": total_batches,
            "duration_seconds": round(
                ingestion_duration, 3
            ),
            "throughput_vectors_per_second": round(
                throughput, 2
            ),
            "batches": batch_measurements
        }

        report["integration_status"] = (
            "INGESTION_PASSED_RETRIEVAL_PENDING"
        )

        # Preserve ingestion measurements before
        # attempting retrieval validation.

        save_report(report)

        print("\nUpdating PostgreSQL table statistics...")

        analyze_statement = sql.SQL(
            "ANALYZE {table}"
        ).format(
            table=sql.Identifier(
                PGVECTOR_TABLE_NAME
            )
        )

        analyze_start = time.perf_counter()

        store.connection.execute(
            analyze_statement
        )

        report["analyze_duration_seconds"] = round(
            time.perf_counter() - analyze_start,
            3
        )

        print("\nValidating vector retrieval...")

        query_record = next(
            record
            for record in records
            if record.chunk_id == "doc_0001_chunk_0000"
        )

        print("Query vector:", query_record.chunk_id)

        record_lookup = {
            record.chunk_id: record
            for record in records
        }

        report["query_chunk_id"] = (
            query_record.chunk_id
        )

        report["retrieval"] = []

        for top_k in [5, 10]:

            print(f"\nTop-{top_k} retrieval:")

            reference_start = time.perf_counter()

            reference_results = reference.search(
                query_record.embedding,
                top_k=top_k
            )

            reference_latency = (
                time.perf_counter() - reference_start
            ) * 1000

            search_start = time.perf_counter()

            results = store.search(
                query_record.embedding,
                top_k=top_k
            )

            search_latency = (
                time.perf_counter() - search_start
            ) * 1000

            reference_ids = [
                result.chunk_id
                for result in reference_results
            ]

            result_ids = [
                result.chunk_id
                for result in results
            ]

            agreement = len(
                set(reference_ids)
                & set(result_ids)
            ) / len(reference_ids)

            self_match = (
                bool(results)
                and results[0].chunk_id
                == query_record.chunk_id
            )

            assert len(results) == top_k

            assert self_match

            assert abs(
                results[0].score - 1.0
            ) < 0.001

            for result in results:

                original = record_lookup[
                    result.chunk_id
                ]

                assert (
                    result.document_id
                    == original.document_id
                )

                assert result.text == original.text

                assert (
                    result.metadata
                    == original.metadata
                )

            plan = get_query_plan(
                store,
                query_record.embedding,
                top_k
            )

            hnsw_used = uses_hnsw_index(plan)

            print(
                f"pgvector latency: "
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

            print("HNSW index used:", hnsw_used)

            print("Metadata validation: PASSED")

            for rank, result in enumerate(
                results,
                start=1
            ):

                print(
                    f"  {rank}. {result.chunk_id} "
                    f"score={result.score:.6f}"
                )

            report["retrieval"].append({
                "top_k": top_k,
                "pgvector_latency_ms": round(
                    search_latency, 3
                ),
                "reference_latency_ms": round(
                    reference_latency, 3
                ),
                "reference_agreement": agreement,
                "self_match": self_match,
                "metadata_validation": "PASSED",
                "hnsw_index_used": hnsw_used,
                "reference_chunk_ids": reference_ids,
                "retrieved_chunk_ids": result_ids,
                "results": [
                    {
                        "chunk_id": result.chunk_id,
                        "document_id": result.document_id,
                        "score": result.score
                    }
                    for result in results
                ],
                "query_plan": plan
            })

            save_report(report)

        print("\nDatabase storage statistics:")

        storage = get_storage_statistics(store)

        for name, value in storage.items():

            print(
                f"{name}: {value:,} bytes "
                f"({value / 1024**2:.3f} MiB)"
            )

        report["storage_after"] = storage

        report["integration_status"] = "PASSED"

        save_report(report)

        print("\nReport saved:", RESULT_PATH)

        print("\npgvector integration test PASSED")

    finally:

        store.close()

        reference.close()

        print("Connections closed")


if __name__ == "__main__":
    main()
