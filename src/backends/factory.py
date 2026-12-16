
from src.backends.base import VectorStore

from src.backends.in_memory import (
    InMemoryVectorStore
)


SUPPORTED_BACKENDS = (
    "in_memory",
    "valkey",
    "pgvector",
    "s3_vectors"
)


def create_vector_store(
    backend_name: str,
    **kwargs
) -> VectorStore:

    backend_name = backend_name.strip().lower()

    if backend_name == "in_memory":

        return InMemoryVectorStore(**kwargs)

    if backend_name == "s3_vectors":

        from src.backends.s3_vectors import (
            S3VectorsStore
        )

        return S3VectorsStore(**kwargs)

    if backend_name == "valkey":

        from src.backends.valkey import (
            ValkeyVectorStore
        )

        return ValkeyVectorStore(**kwargs)

    if backend_name == "pgvector":

        raise NotImplementedError(
            f"Backend '{backend_name}' "
            "is not implemented yet"
        )
    
    if backend_name == "pgvector":

        from src.backends.pgvector import PgVectorStore

        return PgVectorStore(**kwargs)

    raise ValueError(
        f"Unknown vector backend: {backend_name}"
    )
