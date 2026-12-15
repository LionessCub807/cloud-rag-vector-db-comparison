
import json

from typing import Sequence

import boto3

from src.backends.base import VectorStore

from src.common.models import (
    VectorRecord,
    SearchResult,
    validate_embedding
)

from src.common.config import (
    S3_VECTOR_REGION,
    S3_VECTOR_BUCKET,
    S3_VECTOR_INDEX,
    S3_VECTOR_BATCH_SIZE,
    S3_VECTOR_MAX_TOP_K
)


class S3VectorsStore(VectorStore):
    """Amazon S3 Vectors implementation."""

    def __init__(
        self,
        bucket_name=S3_VECTOR_BUCKET,
        index_name=S3_VECTOR_INDEX,
        region=S3_VECTOR_REGION,
        client=None
    ):

        self.bucket_name = bucket_name
        self.index_name = index_name

        if client is not None:
            self.client = client
        else:
            self.client = boto3.client(
                "s3vectors",
                region_name=region
            )

    @property
    def backend_name(self) -> str:

        return "s3_vectors"

    def upsert(
        self,
        records: Sequence[VectorRecord]
    ) -> None:

        for start in range(
            0,
            len(records),
            S3_VECTOR_BATCH_SIZE
        ):

            batch = records[
                start:start + S3_VECTOR_BATCH_SIZE
            ]

            vectors = []

            for record in batch:

                embedding = validate_embedding(
                    record.embedding
                )

                metadata = {
                    "document_id": record.document_id,
                    "text": record.text,
                    "metadata_json": json.dumps(
                        record.metadata,
                        ensure_ascii=False,
                        allow_nan=False
                    )
                }

                vectors.append({
                    "key": record.chunk_id,
                    "data": {
                        "float32": embedding
                    },
                    "metadata": metadata
                })

            self.client.put_vectors(
                vectorBucketName=self.bucket_name,
                indexName=self.index_name,
                vectors=vectors
            )

    def search(
        self,
        query_embedding,
        top_k: int = 10
    ) -> list[SearchResult]:

        if not 1 <= top_k <= S3_VECTOR_MAX_TOP_K:

            raise ValueError(
                f"top_k must be between 1 and "
                f"{S3_VECTOR_MAX_TOP_K}"
            )

        embedding = validate_embedding(
            query_embedding
        )

        response = self.client.query_vectors(
            vectorBucketName=self.bucket_name,
            indexName=self.index_name,

            queryVector={
                "float32": embedding
            },

            topK=top_k,

            returnDistance=True,

            returnMetadata=True
        )

        results = []

        for vector in response.get("vectors", []):

            metadata = vector["metadata"]

            score = 1.0 - float(
                vector["distance"]
            )

            results.append(
                SearchResult(
                    chunk_id=vector["key"],

                    document_id=metadata[
                        "document_id"
                    ],

                    text=metadata["text"],

                    score=score,

                    metadata=json.loads(
                        metadata.get(
                            "metadata_json",
                            "{}"
                        )
                    )
                )
            )

        results.sort(
            key=lambda item: (
                -item.score,
                item.chunk_id
            )
        )

        return results

    def delete(
        self,
        chunk_ids: Sequence[str]
    ) -> None:

        for start in range(
            0,
            len(chunk_ids),
            S3_VECTOR_BATCH_SIZE
        ):

            batch = chunk_ids[
                start:start + S3_VECTOR_BATCH_SIZE
            ]

            self.client.delete_vectors(
                vectorBucketName=self.bucket_name,
                indexName=self.index_name,
                keys=list(batch)
            )

    def count(self) -> int:

        total = 0
        next_token = None

        while True:

            request = {
                "vectorBucketName": self.bucket_name,
                "indexName": self.index_name,
                "returnData": False,
                "returnMetadata": False
            }

            if next_token:

                request["nextToken"] = next_token

            response = self.client.list_vectors(
                **request
            )

            total += len(
                response.get("vectors", [])
            )

            next_token = response.get("nextToken")

            if not next_token:
                break

        return total

    def close(self) -> None:

        self.client.close()
