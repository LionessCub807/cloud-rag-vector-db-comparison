
import json
import os
from typing import Sequence

import numpy as np
import valkey

from src.backends.base import VectorStore
from src.common.models import (
    VectorRecord,
    SearchResult,
    validate_embedding,
)
from src.common.config import (
    VALKEY_PORT,
    VALKEY_SSL,
    VALKEY_CONNECT_TIMEOUT,
    VALKEY_SOCKET_TIMEOUT,
    VALKEY_INDEX_NAME,
    VALKEY_KEY_PREFIX,
    VALKEY_VECTOR_FIELD,
    VALKEY_BATCH_SIZE,
    VALKEY_MAX_TOP_K,
)


class ValkeyVectorStore(VectorStore):
    """Amazon ElastiCache Valkey vector database adapter."""

    def __init__(
        self,
        host=None,
        port=None,
        password=None,
        index_name=VALKEY_INDEX_NAME,
        client=None,
    ):
        self.index_name = index_name

        if client is not None:
            self.client = client
        else:
            self.client = valkey.Valkey(
                host=host or os.environ["VALKEY_HOST"],
                port=int(
                    port or os.getenv(
                        "VALKEY_PORT", VALKEY_PORT
                    )
                ),
                password=(
                    password
                    if password is not None
                    else os.environ["VALKEY_PASSWORD"]
                ),
                ssl=VALKEY_SSL,
                ssl_cert_reqs="required",
                ssl_check_hostname=True,
                socket_connect_timeout=VALKEY_CONNECT_TIMEOUT,
                socket_timeout=VALKEY_SOCKET_TIMEOUT,
                decode_responses=False,
            )

    @property
    def backend_name(self):
        return "valkey"

    @staticmethod
    def _decode(value):
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return value

    @staticmethod
    def _embedding_to_bytes(embedding):
        validated = validate_embedding(embedding)

        return np.asarray(
            validated,
            dtype="<f4",
        ).tobytes()

    @staticmethod
    def _key(chunk_id):
        return f"{VALKEY_KEY_PREFIX}{chunk_id}"

    def upsert(self, records: Sequence[VectorRecord]):
        if not records:
            return

        for start in range(
            0, len(records), VALKEY_BATCH_SIZE
        ):
            batch = records[
                start:start + VALKEY_BATCH_SIZE
            ]

            with self.client.pipeline(
                transaction=False
            ) as pipeline:

                for record in batch:
                    pipeline.hset(
                        self._key(record.chunk_id),
                        mapping={
                            "chunk_id": record.chunk_id,
                            "document_id": record.document_id,
                            "text": record.text,
                            "metadata_json": json.dumps(
                                record.metadata,
                                ensure_ascii=False,
                                allow_nan=False,
                            ),
                            VALKEY_VECTOR_FIELD:
                                self._embedding_to_bytes(
                                    record.embedding
                                ),
                        },
                    )

                pipeline.execute()

    def search(self, query_embedding, top_k=10):
        if not 1 <= top_k <= VALKEY_MAX_TOP_K:
            raise ValueError(
                f"top_k must be between 1 and "
                f"{VALKEY_MAX_TOP_K}"
            )

        query_bytes = self._embedding_to_bytes(
            query_embedding
        )

        query = (
            f"*=>[KNN {top_k} "
            f"@{VALKEY_VECTOR_FIELD} "
            "$query_vector AS distance]"
        )

        response = self.client.execute_command(
            "FT.SEARCH",
            self.index_name,
            query,
            "PARAMS",
            2,
            "query_vector",
            query_bytes,
            "SORTBY",
            "distance",
            "ASC",
            "RETURN",
            5,
            "chunk_id",
            "document_id",
            "text",
            "metadata_json",
            "distance",
            "LIMIT",
            0,
            top_k,
            "DIALECT",
            2,
        )

        results = []

        for position in range(1, len(response), 2):
            key = self._decode(response[position])
            raw_fields = response[position + 1]

            fields = {
                self._decode(raw_fields[i]):
                    self._decode(raw_fields[i + 1])
                for i in range(0, len(raw_fields), 2)
            }

            distance = float(fields["distance"])

            chunk_id = fields.get(
                "chunk_id",
                key[len(VALKEY_KEY_PREFIX):],
            )

            results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    document_id=fields["document_id"],
                    text=fields["text"],
                    score=1.0 - distance,
                    metadata=json.loads(
                        fields.get("metadata_json", "{}")
                    ),
                )
            )

        results.sort(
            key=lambda result: (
                -result.score,
                result.chunk_id,
            )
        )

        return results

    def delete(self, chunk_ids: Sequence[str]):
        if not chunk_ids:
            return

        for start in range(
            0, len(chunk_ids), VALKEY_BATCH_SIZE
        ):
            batch = chunk_ids[
                start:start + VALKEY_BATCH_SIZE
            ]

            with self.client.pipeline(
                transaction=False
            ) as pipeline:

                for chunk_id in batch:
                    pipeline.delete(
                        self._key(chunk_id)
                    )

                pipeline.execute()

    def count(self):
        response = self.client.execute_command(
            "FT.INFO",
            self.index_name,
        )

        info = {
            self._decode(response[i]): response[i + 1]
            for i in range(0, len(response), 2)
        }

        return int(info["num_docs"])

    def close(self):
        self.client.close()
