
from unittest.mock import Mock

import pytest

from src.backends.s3_vectors import S3VectorsStore

from src.backends.factory import create_vector_store

from src.common.models import VectorRecord

from src.common.config import EMBEDDING_DIMENSIONS


@pytest.fixture
def embedding():

    vector = [0.0] * EMBEDDING_DIMENSIONS

    vector[0] = 1.0

    return vector


@pytest.fixture
def client():

    return Mock()


@pytest.fixture
def store(client):

    backend = S3VectorsStore(
        bucket_name="test-bucket",
        index_name="test-index",
        client=client
    )

    yield backend

    backend.close()


@pytest.fixture
def record(embedding):

    return VectorRecord(
        chunk_id="chunk_001",
        document_id="doc_001",
        text="Example document text.",
        embedding=embedding,
        metadata={"category": "test"}
    )


def test_backend_name(store):

    assert store.backend_name == "s3_vectors"


def test_upsert(store, client, record):

    store.upsert([record])

    client.put_vectors.assert_called_once()

    request = client.put_vectors.call_args.kwargs

    assert request["vectorBucketName"] == (
        "test-bucket"
    )

    assert request["indexName"] == "test-index"

    vector = request["vectors"][0]

    assert vector["key"] == "chunk_001"

    assert len(
        vector["data"]["float32"]
    ) == EMBEDDING_DIMENSIONS

    assert vector["metadata"]["document_id"] == (
        "doc_001"
    )

    assert vector["metadata"]["text"] == (
        "Example document text."
    )


def test_empty_upsert(store, client):

    store.upsert([])

    client.put_vectors.assert_not_called()


def test_search(store, client, embedding):

    client.query_vectors.return_value = {
        "vectors": [
            {
                "key": "chunk_001",
                "distance": 0.2,
                "metadata": {
                    "document_id": "doc_001",
                    "text": "Example text.",
                    "metadata_json":
                        '{"category": "test"}'
                }
            }
        ]
    }

    results = store.search(
        embedding,
        top_k=5
    )

    assert len(results) == 1

    assert results[0].chunk_id == "chunk_001"

    assert results[0].score == pytest.approx(0.8)

    assert results[0].metadata == {
        "category": "test"
    }

    request = (
        client.query_vectors.call_args.kwargs
    )

    assert request["returnMetadata"] is True

    assert request["returnDistance"] is True

    assert request["topK"] == 5


def test_empty_search(store, client, embedding):

    client.query_vectors.return_value = {
        "vectors": []
    }

    assert store.search(embedding) == []


def test_invalid_top_k(store, embedding):

    with pytest.raises(ValueError):

        store.search(
            embedding,
            top_k=0
        )


def test_delete(store, client):

    store.delete(["chunk_001"])

    client.delete_vectors.assert_called_once_with(
        vectorBucketName="test-bucket",
        indexName="test-index",
        keys=["chunk_001"]
    )


def test_count(store, client):

    client.list_vectors.return_value = {
        "vectors": [
            {"key": "chunk_001"},
            {"key": "chunk_002"}
        ]
    }

    assert store.count() == 2


def test_paginated_count(store, client):

    client.list_vectors.side_effect = [
        {
            "vectors": [
                {"key": "chunk_001"}
            ],
            "nextToken": "page-2"
        },
        {
            "vectors": [
                {"key": "chunk_002"},
                {"key": "chunk_003"}
            ]
        }
    ]

    assert store.count() == 3

    assert client.list_vectors.call_count == 2

    request = client.list_vectors.call_args.kwargs

    assert request["nextToken"] == "page-2"


def test_factory(client):

    backend = create_vector_store(
        "s3_vectors",
        client=client
    )

    assert isinstance(
        backend,
        S3VectorsStore
    )

    backend.close()


def test_close(store, client):

    store.close()

    client.close.assert_called_once()
