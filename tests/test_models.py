
import numpy as np
import pytest

from src.common.config import EMBEDDING_DIMENSIONS

from src.common.models import VectorRecord


def make_record(embedding):

    return VectorRecord(
        chunk_id="doc_0001_chunk_0000",
        document_id="doc_0001",
        text="Test document chunk",
        embedding=embedding
    )


def test_valid_embedding():

    record = make_record(
        [1.0] * EMBEDDING_DIMENSIONS
    )

    assert len(
        record.embedding
    ) == EMBEDDING_DIMENSIONS


def test_invalid_dimensions():

    with pytest.raises(ValueError):
        make_record([1.0, 2.0])


def test_zero_vector():

    with pytest.raises(ValueError):
        make_record(
            [0.0] * EMBEDDING_DIMENSIONS
        )


def test_non_finite_embedding():

    embedding = [1.0] * EMBEDDING_DIMENSIONS

    embedding[0] = np.nan

    with pytest.raises(ValueError):
        make_record(embedding)


def test_float32_conversion():

    embedding = [0.123456789] * EMBEDDING_DIMENSIONS

    record = make_record(embedding)

    assert record.embedding[0] == float(
        np.float32(0.123456789)
    )
