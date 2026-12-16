
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.backends.valkey import ValkeyVectorStore
from src.backends.factory import create_vector_store
from src.common.models import VectorRecord
from src.common.config import (
    EMBEDDING_DIMENSIONS,
    VALKEY_INDEX_NAME,
    VALKEY_MAX_TOP_K,
)


@pytest.fixture
def client():
    return MagicMock()


@pytest.fixture
def store(client):
    return ValkeyVectorStore(client=client)


@pytest.fixture
def embedding():
    vector = [0.0] * EMBEDDING_DIMENSIONS
    vector[0] = 1.0
    return vector


@pytest.fixture
def record(embedding):
    return VectorRecord(
        chunk_id="doc_0001_chunk_0000",
        document_id="doc_0001",
        text="Example document chunk",
        embedding=embedding,
        metadata={"source": "test"},
    )


def test_backend_name(store):
    assert store.backend_name == "valkey"


def test_embedding_serialization(store, embedding):
    result = store._embedding_to_bytes(embedding)

    assert isinstance(result, bytes)
    assert len(result) == EMBEDDING_DIMENSIONS * 4

    restored = np.frombuffer(
        result,
        dtype="<f4",
    )

    assert restored[0] == 1.0
    assert len(restored) == EMBEDDING_DIMENSIONS


def test_upsert(store, client, record):
    pipeline = (
        client.pipeline.return_value
        .__enter__.return_value
    )

    store.upsert([record])

    pipeline.hset.assert_called_once()

    args, kwargs = pipeline.hset.call_args

    assert args[0] == (
        "chunk:doc_0001_chunk_0000"
    )

    mapping = kwargs["mapping"]

    assert mapping["chunk_id"] == record.chunk_id
    assert mapping["document_id"] == record.document_id
    assert mapping["text"] == record.text

    assert len(mapping["embedding"]) == (
        EMBEDDING_DIMENSIONS * 4
    )

    pipeline.execute.assert_called_once()


def test_empty_upsert(store, client):
    store.upsert([])

    client.pipeline.assert_not_called()


def test_search(store, client, embedding):
    client.execute_command.return_value = [
        1,
        b"chunk:doc_0001_chunk_0000",
        [
            b"chunk_id",
            b"doc_0001_chunk_0000",
            b"document_id",
            b"doc_0001",
            b"text",
            b"Example document chunk",
            b"metadata_json",
            b'{"source": "test"}',
            b"distance",
            b"0.25",
        ],
    ]

    results = store.search(
        embedding,
        top_k=5,
    )

    assert len(results) == 1

    result = results[0]

    assert result.chunk_id == (
        "doc_0001_chunk_0000"
    )
    assert result.document_id == "doc_0001"
    assert result.score == pytest.approx(0.75)
    assert result.metadata == {"source": "test"}

    args = client.execute_command.call_args.args

    assert args[0] == "FT.SEARCH"
    assert args[1] == VALKEY_INDEX_NAME
    assert "KNN 5" in args[2]
    assert "SORTBY" not in args


def test_empty_search(store, client, embedding):
    client.execute_command.return_value = [0]

    assert store.search(embedding, top_k=5) == []


@pytest.mark.parametrize(
    "top_k",
    [0, -1, VALKEY_MAX_TOP_K + 1],
)
def test_invalid_top_k(store, embedding, top_k):
    with pytest.raises(ValueError):
        store.search(embedding, top_k=top_k)


def test_delete(store, client):
    pipeline = (
        client.pipeline.return_value
        .__enter__.return_value
    )

    store.delete(["doc_0001_chunk_0000"])

    pipeline.delete.assert_called_once_with(
        "chunk:doc_0001_chunk_0000"
    )

    pipeline.execute.assert_called_once()


def test_empty_delete(store, client):
    store.delete([])

    client.pipeline.assert_not_called()


def test_count(store, client):
    client.execute_command.return_value = [
        b"index_name",
        VALKEY_INDEX_NAME.encode("utf-8"),
        b"num_docs",
        2586,
    ]

    assert store.count() == 2586

    client.execute_command.assert_called_once_with(
        "FT.INFO",
        VALKEY_INDEX_NAME,
    )


def test_factory(client):
    store = create_vector_store(
        "valkey",
        client=client,
    )

    assert isinstance(
        store,
        ValkeyVectorStore,
    )


def test_close(store, client):
    store.close()

    client.close.assert_called_once()
