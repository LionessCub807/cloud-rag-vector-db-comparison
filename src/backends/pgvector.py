
import numpy as np
import psycopg

from psycopg import sql
from psycopg.types.json import Jsonb
from pgvector.psycopg import register_vector

from src.backends.base import VectorStore

from src.common.models import (
    VectorRecord,
    SearchResult,
    validate_embedding
)

from src.common.config import (
    PGVECTOR_TABLE_NAME,
    PGVECTOR_BATCH_SIZE,
    PGVECTOR_HNSW_EF_SEARCH,
    PGVECTOR_SSL_MODE,
    PGVECTOR_CONNECT_TIMEOUT
)


class PgVectorStore(VectorStore):

    def __init__(self, connection=None):

        self.connection = (
            connection
            if connection is not None
            else psycopg.connect(
                "",
                autocommit=True,
                sslmode=PGVECTOR_SSL_MODE,
                connect_timeout=PGVECTOR_CONNECT_TIMEOUT
            )
        )

        try:

            register_vector(self.connection)

            self.connection.execute(
                "SELECT set_config(%s, %s, false)",
                (
                    "hnsw.ef_search",
                    str(PGVECTOR_HNSW_EF_SEARCH)
                )
            )

        except Exception:

            self.connection.close()

            raise

    @property
    def backend_name(self):

        return "pgvector"

    @staticmethod
    def _prepare_embedding(embedding):

        return np.asarray(
            validate_embedding(embedding),
            dtype=np.float32
        )

    def upsert(self, records):

        statement = sql.SQL(
            """
            INSERT INTO {table} (
                chunk_id,
                document_id,
                text,
                embedding,
                metadata
            )
            VALUES (%s, %s, %s, %s, %s)

            ON CONFLICT (chunk_id)
            DO UPDATE SET
                document_id = EXCLUDED.document_id,
                text = EXCLUDED.text,
                embedding = EXCLUDED.embedding,
                metadata = EXCLUDED.metadata
            """
        ).format(
            table=sql.Identifier(
                PGVECTOR_TABLE_NAME
            )
        )

        batch = []

        for record in records:

            batch.append(
                (
                    record.chunk_id,
                    record.document_id,
                    record.text,
                    self._prepare_embedding(
                        record.embedding
                    ),
                    Jsonb(record.metadata)
                )
            )

            if len(batch) >= PGVECTOR_BATCH_SIZE:

                self._execute_batch(
                    statement,
                    batch
                )

                batch = []

        if batch:

            self._execute_batch(
                statement,
                batch
            )

    def _execute_batch(self, statement, batch):

        with self.connection.transaction():

            with self.connection.cursor() as cursor:

                cursor.executemany(
                    statement,
                    batch
                )

    def search(self, query_embedding, top_k=10):

        if not isinstance(top_k, int) or top_k < 1:

            raise ValueError(
                "top_k must be a positive integer"
            )

        embedding = self._prepare_embedding(
            query_embedding
        )

        statement = sql.SQL(
            """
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

        rows = self.connection.execute(
            statement,
            (
                embedding,
                top_k
            )
        ).fetchall()

        results = []

        for row in rows:

            (
                chunk_id,
                document_id,
                text,
                metadata,
                distance
            ) = row

            results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    text=text,
                    score=1.0 - float(distance),
                    metadata=metadata
                )
            )

        results.sort(
            key=lambda result: (
                -result.score,
                result.chunk_id
            )
        )

        return results

    def delete(self, chunk_ids):

        chunk_ids = list(chunk_ids)

        if not chunk_ids:

            return

        statement = sql.SQL(
            """
            DELETE FROM {table}
            WHERE chunk_id = ANY(%s)
            """
        ).format(
            table=sql.Identifier(
                PGVECTOR_TABLE_NAME
            )
        )

        for start in range(
            0,
            len(chunk_ids),
            PGVECTOR_BATCH_SIZE
        ):

            batch = chunk_ids[
                start:start + PGVECTOR_BATCH_SIZE
            ]

            self.connection.execute(
                statement,
                (batch,)
            )

    def count(self):

        statement = sql.SQL(
            "SELECT COUNT(*) FROM {table}"
        ).format(
            table=sql.Identifier(
                PGVECTOR_TABLE_NAME
            )
        )

        return int(
            self.connection.execute(
                statement
            ).fetchone()[0]
        )

    def close(self):

        self.connection.close()
