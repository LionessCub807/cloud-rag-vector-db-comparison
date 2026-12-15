
import pytest

from src.common.config import EMBEDDING_DIMENSIONS

from src.common.models import VectorRecord

from src.backends.factory import create_vector_store


def make_embedding(index):

    embedding = [0.0] * EMBEDDING_DIMENSIONS

    embedding[index] = 1.0

    return embedding


def make_record(index):

    return VectorRecord(
        chunk_id=f"chunk_{index}",
        document_id=f"doc_{index}",
        text=f"Test document {index}",
        embedding=make_embedding(index)
    )


@pytest.fixture
def store():

    backend = create_vector_store(
        "in_memory"
    )

    yield backend

    backend.close()


def test_upsert_and_count(store):

    store.upsert([
        make_record(0),
        make_record(1)
    ])

    assert store.count() == 2


def test_upsert_existing_record(store):

    store.upsert([make_record(0)])
    store.upsert([make_record(0)])

    assert store.count() == 1


def test_search(store):

    store.upsert([
        make_record(0),
        make_record(1),
        make_record(2)
    ])

    results = store.search(
        make_embedding(0),
        top_k=2
    )

    assert len(results) == 2

    assert results[0].chunk_id == "chunk_0"

    assert results[0].score == pytest.approx(
        1.0
    )

    assert results[1].score == pytest.approx(
        0.0
    )


def test_delete(store):

    store.upsert([
        make_record(0),
        make_record(1)
    ])

    store.delete(["chunk_0"])

    assert store.count() == 1


def test_empty_store(store):

    results = store.search(
        make_embedding(0)
    )

    assert results == []


def test_invalid_top_k(store):

    with pytest.raises(ValueError):

        store.search(
            make_embedding(0),
            top_k=0
        )


def test_top_k_larger_than_count(store):

    store.upsert([make_record(0)])

    results = store.search(
        make_embedding(0),
        top_k=10
    )

    assert len(results) == 1


def test_unknown_backend():

    with pytest.raises(ValueError):

        create_vector_store(
            "unknown"
        )


def test_unimplemented_backend():

    for backend in ("valkey", "pgvector"):

        with pytest.raises(NotImplementedError):

            create_vector_store(backend)
