
import psycopg

from psycopg import sql

from src.common.config import (
    EMBEDDING_DIMENSIONS,
    PGVECTOR_TABLE_NAME,
    PGVECTOR_INDEX_NAME,
    PGVECTOR_HNSW_M,
    PGVECTOR_HNSW_EF_CONSTRUCTION,
    PGVECTOR_HNSW_EF_SEARCH
)


def main():

    print("Starting pgvector database initialization\n")

    with psycopg.connect(
        "",
        autocommit=True
    ) as conn:

        print("Connection: True")

        conn.execute(
            "CREATE EXTENSION IF NOT EXISTS vector"
        )

        extension_version = conn.execute(
            """
            SELECT extversion
            FROM pg_extension
            WHERE extname = 'vector'
            """
        ).fetchone()[0]

        print(
            f"pgvector version: {extension_version}"
        )

        print("\nCreating vector table...")

        create_table = sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {table} (
                chunk_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                text TEXT NOT NULL,
                embedding VECTOR({dimensions}) NOT NULL,
                metadata JSONB NOT NULL
                    DEFAULT '{{}}'::jsonb
            )
            """
        ).format(
            table=sql.Identifier(
                PGVECTOR_TABLE_NAME
            ),
            dimensions=sql.Literal(
                EMBEDDING_DIMENSIONS
            )
        )

        conn.execute(create_table)

        print(
            f"Table ready: {PGVECTOR_TABLE_NAME}"
        )

        print("\nCreating HNSW vector index...")

        create_index = sql.SQL(
            """
            CREATE INDEX IF NOT EXISTS {index}
            ON {table}
            USING hnsw (
                embedding vector_cosine_ops
            )
            WITH (
                m = {m},
                ef_construction = {ef_construction}
            )
            """
        ).format(
            index=sql.Identifier(
                PGVECTOR_INDEX_NAME
            ),
            table=sql.Identifier(
                PGVECTOR_TABLE_NAME
            ),
            m=sql.Literal(
                PGVECTOR_HNSW_M
            ),
            ef_construction=sql.Literal(
                PGVECTOR_HNSW_EF_CONSTRUCTION
            )
        )

        conn.execute(create_index)

        print(
            f"Index ready: {PGVECTOR_INDEX_NAME}"
        )

        conn.execute(
            "SELECT set_config(%s, %s, false)",
            (
                "hnsw.ef_search",
                str(PGVECTOR_HNSW_EF_SEARCH)
            )
        )

        ef_search = conn.execute(
            "SHOW hnsw.ef_search"
        ).fetchone()[0]

        print(
            f"Session HNSW EF Search: {ef_search}"
        )

        print("\nTable schema:")

        columns = conn.execute(
            """
            SELECT
                a.attname,
                format_type(
                    a.atttypid,
                    a.atttypmod
                ),
                a.attnotnull
            FROM pg_attribute a
            WHERE a.attrelid = %s::regclass
              AND a.attnum > 0
              AND NOT a.attisdropped
            ORDER BY a.attnum
            """,
            (PGVECTOR_TABLE_NAME,)
        ).fetchall()

        for name, data_type, not_null in columns:

            print(
                f"  {name}: {data_type} | "
                f"NOT NULL: {not_null}"
            )

        column_types = {
            name: data_type
            for name, data_type, _ in columns
        }

        assert column_types.get(
            "embedding"
        ) == f"vector({EMBEDDING_DIMENSIONS})"

        print("\nIndex definitions:")

        indexes = conn.execute(
            """
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE schemaname = 'public'
              AND tablename = %s
            ORDER BY indexname
            """,
            (PGVECTOR_TABLE_NAME,)
        ).fetchall()

        for name, definition in indexes:

            print(f"\n{name}:")
            print(definition)

        index_health = conn.execute(
            """
            SELECT
                am.amname,
                i.indisvalid,
                i.indisready,
                c.reloptions
            FROM pg_index i
            JOIN pg_class c
                ON c.oid = i.indexrelid
            JOIN pg_am am
                ON am.oid = c.relam
            WHERE c.oid = %s::regclass
            """,
            (PGVECTOR_INDEX_NAME,)
        ).fetchone()

        assert index_health is not None

        algorithm, valid, ready, options = (
            index_health
        )

        print("\nIndex health:")
        print(f"Algorithm: {algorithm}")
        print(f"Valid: {valid}")
        print(f"Ready: {ready}")
        print(f"Options: {options}")

        assert algorithm == "hnsw"
        assert valid
        assert ready

        assert f"m={PGVECTOR_HNSW_M}" in (
            options or []
        )

        assert (
            f"ef_construction="
            f"{PGVECTOR_HNSW_EF_CONSTRUCTION}"
        ) in (options or [])

        count_query = sql.SQL(
            "SELECT COUNT(*) FROM {table}"
        ).format(
            table=sql.Identifier(
                PGVECTOR_TABLE_NAME
            )
        )

        indexed_vectors = conn.execute(
            count_query
        ).fetchone()[0]

        print(
            f"\nExisting vectors: {indexed_vectors}"
        )

        print(
            "\npgvector database initialization PASSED"
        )

    print("Connection closed")


if __name__ == "__main__":
    main()
