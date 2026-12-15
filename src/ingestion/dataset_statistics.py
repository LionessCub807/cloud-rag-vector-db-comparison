
import json
import time
from datetime import datetime, timezone

import boto3


REGION = "us-east-1"
BUCKET = "cloud-rag-documents"
EMBEDDING_PREFIX = "embeddings/"
EMBEDDING_DIMENSIONS = 1024

s3 = boto3.client("s3", region_name=REGION)


def calculate_statistics():
    started = time.monotonic()

    total_documents = 0
    total_chunks = 0
    total_input_tokens = 0
    total_json_bytes = 0

    chunks_per_document = []
    document_ids = set()

    paginator = s3.get_paginator("list_objects_v2")

    for page in paginator.paginate(
        Bucket=BUCKET,
        Prefix=EMBEDDING_PREFIX
    ):
        for obj in page.get("Contents", []):
            key = obj["Key"]

            if not key.endswith(".json"):
                continue

            response = s3.get_object(
                Bucket=BUCKET,
                Key=key
            )

            body = response["Body"]

            try:
                content = body.read()
            finally:
                body.close()

            artifact = json.loads(content)

            document_id = artifact["document_id"]
            vectors = artifact["embeddings"]
            chunk_count = artifact["chunk_count"]

            # Validate artifact integrity
            if document_id in document_ids:
                raise ValueError(
                    f"Duplicate document: {document_id}"
                )

            if chunk_count != len(vectors):
                raise ValueError(
                    f"Chunk count mismatch: {key}"
                )

            if artifact["embedding_dimensions"] != EMBEDDING_DIMENSIONS:
                raise ValueError(
                    f"Embedding dimension mismatch: {key}"
                )

            for vector in vectors:
                if len(vector["embedding"]) != EMBEDDING_DIMENSIONS:
                    raise ValueError(
                        f"Invalid vector dimensions: {key}"
                    )

            document_ids.add(document_id)

            total_documents += 1
            total_chunks += chunk_count
            total_input_tokens += artifact["total_input_tokens"]
            total_json_bytes += len(content)

            chunks_per_document.append(chunk_count)

            if total_documents % 100 == 0:
                print(
                    f"Processed {total_documents} documents"
                )

    if total_documents != 609:
        raise ValueError(
            f"Expected 609 documents, found {total_documents}"
        )

    expected_ids = {
        f"doc_{i:04d}" for i in range(1, 610)
    }

    if document_ids != expected_ids:
        raise ValueError("Unexpected or missing document IDs")

    raw_vector_bytes = (
        total_chunks * EMBEDDING_DIMENSIONS * 4
    )

    statistics = {
        "dataset": "MultiHop-RAG",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "region": REGION,
        "bucket": BUCKET,
        "documents": total_documents,
        "total_vectors": total_chunks,
        "embedding_model": "amazon.titan-embed-text-v2:0",
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "similarity_metric": "cosine",
        "chunk_size": 512,
        "chunk_overlap": 64,
        "chunk_unit": "words",
        "total_input_tokens": total_input_tokens,
        "average_chunks_per_document": round(
            total_chunks / total_documents, 3
        ),
        "minimum_chunks_per_document": min(
            chunks_per_document
        ),
        "maximum_chunks_per_document": max(
            chunks_per_document
        ),
        "raw_float32_vector_size_bytes": raw_vector_bytes,
        "raw_float32_vector_size_mib": round(
            raw_vector_bytes / (1024 ** 2), 3
        ),
        "embedding_json_size_bytes": total_json_bytes,
        "embedding_json_size_mib": round(
            total_json_bytes / (1024 ** 2), 3
        ),
        "statistics_duration_seconds": round(
            time.monotonic() - started, 2
        )
    }

    return statistics


def main():
    statistics = calculate_statistics()

    output = json.dumps(statistics, indent=2)

    print("\nDataset Statistics")
    print(output)

    output_key = "results/dataset_statistics.json"

    s3.put_object(
        Bucket=BUCKET,
        Key=output_key,
        Body=output.encode("utf-8"),
        ContentType="application/json"
    )

    print(
        f"\nStatistics saved to s3://{BUCKET}/{output_key}"
    )


if __name__ == "__main__":
    main()
