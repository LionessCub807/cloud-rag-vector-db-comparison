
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
    backend_name: str
) -> VectorStore:

    backend_name = backend_name.lower().strip()

    if backend_name == "in_memory":
        return InMemoryVectorStore()

    if backend_name in (
        "valkey",
        "pgvector",
        "s3_vectors"
    ):
        raise NotImplementedError(
            f"Backend '{backend_name}' will be "
            "implemented during Backend Configuration"
        )

    raise ValueError(
        f"Unsupported backend: {backend_name}"
    )
