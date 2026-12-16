
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.backends.pgvector import PgVectorStore

from src.common.models import VectorRecord

from src.common.config import (
    EMBEDDING_DIMENSIONS,
    PGVECTOR_HNSW_EF_SEARCH
)


@pytest.fixture
def embedding():

    vector = [0.0] * EMBEDDING_DIMENSIONS

    vector[0] = 1.0

    return vector


@pytest.fixture
def connection():

    return MagicMock()


@pytest.fixture
def store(connection, monkeypatch):

    monkeypatch.setattr(
        "src.backends.pgvector.register_vector",
        MagicMock()
    )

    return PgVectorStore(
        connection=connection
    )


@pytest.fixture
def record(embedding):

    return VectorRecord(
        chunk_id="doc_0001_chunk_0000",
        document_id="doc_0001",
        text="Example document chunk",
        embedding=embedding,
        metadata={"source": "test"}
    )


def test_backend_name(store):

    assert store.backend_name == "pgvector"


def test_hnsw_configuration(store, connection):

    connection.execute.assert_called_with(
        "SELECT set_config(%s, %s, false)",
        (
            "hnsw.ef_search",
            str(PGVECTOR_HNSW_EF_SEARCH)
        )
    )


def test_embedding_conversion(store, embedding):

    result = store._prepare_embedding(
        embedding
    )

    assert isinstance(result, np.ndarray)

    assert result.dtype == np.float32

    assert result.shape == (
        EMBEDDING_DIMENSIONS,
    )


def test_upsert(store, connection, record):

    store.upsert([record])

    cursor = (
        connection.cursor.return_value
        .__enter__.return_value
    )

    cursor.executemany.assert_called_once()

    statement, rows = (
        cursor.executemany.call_args.args
    )

    assert len(rows) == 1

    assert rows[0][0] == record.chunk_id

    assert rows[0][1] == record.document_id

    assert rows[0][2] == record.text

    assert rows[0][3].dtype == np.float32

    assert rows[0][4].obj == record.metadata

    assert "ON CONFLICT" in str(statement)


def test_empty_upsert(store, connection):

    store.upsert([])

    connection.cursor.assert_not_called()


def test_search(store, connection, embedding):

    connection.execute.return_value.fetchall.return_value = [
        (
            "chunk_1",
            "doc_1",
            "First result",
            {"source": "test"},
            0.1
        ),
        (
            "chunk_2",
            "doc_2",
            "Second result",
            {},
            0.4
        )
    ]

    results = store.search(
        embedding,
        top_k=2
    )

    assert len(results) == 2

    assert results[0].chunk_id == "chunk_1"

    assert results[0].score == pytest.approx(0.9)

    assert results[1].score == pytest.approx(0.6)

    assert results[0].metadata == {
        "source": "test"
    }


def test_search_empty_results(
    store,
    connection,
    embedding
):

    connection.execute.return_value.fetchall.return_value = []

    assert store.search(embedding) == []


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k(
    store,
    embedding,
    top_k
):

    with pytest.raises(ValueError):

        store.search(
            embedding,
            top_k=top_k
        )


def test_invalid_embedding(store):

    with pytest.raises(ValueError):

        store.search([1.0, 2.0])


def test_delete(store, connection):

    store.delete(
        ["chunk_1", "chunk_2"]
    )

    statement, parameters = (
        connection.execute.call_args.args
    )

    assert "DELETE FROM" in str(statement)

    assert parameters == (
        ["chunk_1", "chunk_2"],
    )


def test_empty_delete(store, connection):

    connection.execute.reset_mock()

    store.delete([])

    connection.execute.assert_not_called()


def test_count(store, connection):

    connection.execute.return_value.fetchone.return_value = (
        2586,
    )

    assert store.count() == 2586


def test_close(store, connection):

    store.close()

    connection.close.assert_called_once()
