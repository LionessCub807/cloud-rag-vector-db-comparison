
import json
from typing import Iterator

import boto3

from src.common.config import (
    AWS_REGION,
    DOCUMENT_BUCKET,
    EMBEDDING_MODEL_ID,
    EMBEDDING_DIMENSIONS
)

from src.common.models import VectorRecord


class EmbeddingLoader:
    """Load precomputed embedding artifacts from S3."""

    def __init__(
        self,
        bucket: str = DOCUMENT_BUCKET,
        region: str = AWS_REGION
    ):
        self.bucket = bucket

        self.s3 = boto3.client(
            "s3",
            region_name=region
        )

    def iter_records(
        self
    ) -> Iterator[VectorRecord]:

        paginator = self.s3.get_paginator(
            "list_objects_v2"
        )

        seen_chunk_ids = set()

        for page in paginator.paginate(
            Bucket=self.bucket,
            Prefix="embeddings/"
        ):
            for obj in page.get("Contents", []):

                key = obj["Key"]

                if not key.endswith(".json"):
                    continue

                response = self.s3.get_object(
                    Bucket=self.bucket,
                    Key=key
                )

                body = response["Body"]

                try:
                    artifact = json.loads(
                        body.read()
                    )
                finally:
                    body.close()

                if (
                    artifact["embedding_model"]
                    != EMBEDDING_MODEL_ID
                ):
                    raise ValueError(
                        f"Unexpected embedding model: {key}"
                    )

                if (
                    artifact["embedding_dimensions"]
                    != EMBEDDING_DIMENSIONS
                ):
                    raise ValueError(
                        f"Invalid embedding dimensions: {key}"
                    )

                if (
                    artifact["chunk_count"]
                    != len(artifact["embeddings"])
                ):
                    raise ValueError(
                        f"Chunk count mismatch: {key}"
                    )

                for chunk in artifact["embeddings"]:

                    chunk_id = chunk["chunk_id"]

                    if chunk_id in seen_chunk_ids:
                        raise ValueError(
                            f"Duplicate chunk ID: {chunk_id}"
                        )

                    if (
                        chunk["document_id"]
                        != artifact["document_id"]
                    ):
                        raise ValueError(
                            f"Document ID mismatch: {key}"
                        )

                    seen_chunk_ids.add(chunk_id)

                    yield VectorRecord(
                        chunk_id=chunk_id,
                        document_id=chunk["document_id"],
                        text=chunk["text"],
                        embedding=chunk["embedding"],
                        metadata=chunk.get(
                            "metadata", {}
                        )
                    )

    def load_all(self) -> list[VectorRecord]:
        """Load all vector records into memory."""

        return list(self.iter_records())

    def iter_batches(
        self,
        batch_size: int = 100
    ) -> Iterator[list[VectorRecord]]:
        """Load vector records in controlled batches."""

        if batch_size < 1:
            raise ValueError(
                "Batch size must be positive"
            )

        batch = []

        for record in self.iter_records():

            batch.append(record)

            if len(batch) >= batch_size:
                yield batch
                batch = []

        if batch:
            yield batch
