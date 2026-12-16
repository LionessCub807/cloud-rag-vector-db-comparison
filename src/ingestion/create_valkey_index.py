
import os

import valkey

from src.common.config import (
    EMBEDDING_DIMENSIONS,
    VALKEY_PORT,
    VALKEY_SSL,
    VALKEY_CONNECT_TIMEOUT,
    VALKEY_SOCKET_TIMEOUT,
    VALKEY_INDEX_NAME,
    VALKEY_KEY_PREFIX,
    VALKEY_VECTOR_FIELD,
    VALKEY_INDEX_ALGORITHM,
    VALKEY_DISTANCE_METRIC,
    VALKEY_VECTOR_DATA_TYPE,
    VALKEY_HNSW_M,
    VALKEY_HNSW_EF_CONSTRUCTION,
    VALKEY_HNSW_EF_RUNTIME,
)


def main():
    client = valkey.Valkey(
        host=os.environ["VALKEY_HOST"],
        port=int(os.getenv("VALKEY_PORT", VALKEY_PORT)),
        password=os.environ["VALKEY_PASSWORD"],
        ssl=VALKEY_SSL,
        ssl_cert_reqs="required",
        ssl_check_hostname=True,
        socket_connect_timeout=VALKEY_CONNECT_TIMEOUT,
        socket_timeout=VALKEY_SOCKET_TIMEOUT,
        decode_responses=False,
    )

    try:
        print("Starting Valkey vector index initialization\n")

        print("Connection:", client.ping())

        existing_indexes = client.execute_command("FT._LIST")

        index_names = [
            name.decode("utf-8")
            if isinstance(name, bytes)
            else name
            for name in existing_indexes
        ]

        print("Existing indexes:", index_names)

        if VALKEY_INDEX_NAME in index_names:
            print("\nVector index already exists.")
            print("Skipping index creation.")

        else:
            print("\nCreating HNSW vector index...")

            response = client.execute_command(
                "FT.CREATE",
                VALKEY_INDEX_NAME,
                "ON",
                "HASH",
                "PREFIX",
                1,
                VALKEY_KEY_PREFIX,
                "SCHEMA",
                VALKEY_VECTOR_FIELD,
                "VECTOR",
                VALKEY_INDEX_ALGORITHM,
                12,
                "TYPE",
                VALKEY_VECTOR_DATA_TYPE,
                "DIM",
                EMBEDDING_DIMENSIONS,
                "DISTANCE_METRIC",
                VALKEY_DISTANCE_METRIC,
                "M",
                VALKEY_HNSW_M,
                "EF_CONSTRUCTION",
                VALKEY_HNSW_EF_CONSTRUCTION,
                "EF_RUNTIME",
                VALKEY_HNSW_EF_RUNTIME,
            )

            print("Creation response:", response)

        print("\nVector index configuration:")
        print("Index name:", VALKEY_INDEX_NAME)
        print("Key prefix:", VALKEY_KEY_PREFIX)
        print("Algorithm:", VALKEY_INDEX_ALGORITHM)
        print("Dimensions:", EMBEDDING_DIMENSIONS)
        print("Data type:", VALKEY_VECTOR_DATA_TYPE)
        print("Distance metric:", VALKEY_DISTANCE_METRIC)
        print("HNSW M:", VALKEY_HNSW_M)
        print("HNSW EF_CONSTRUCTION:", VALKEY_HNSW_EF_CONSTRUCTION)
        print("HNSW EF_RUNTIME:", VALKEY_HNSW_EF_RUNTIME)

        indexes = client.execute_command("FT._LIST")

        assert (
            VALKEY_INDEX_NAME.encode("utf-8") in indexes
            or VALKEY_INDEX_NAME in indexes
        ), "Vector index was not found"

        print("\nIndex information:")
        print(client.execute_command("FT.INFO", VALKEY_INDEX_NAME))

        print("\nValkey vector index initialization PASSED")

    finally:
        client.close()


if __name__ == "__main__":
    main()
