
import json
import io
from unittest.mock import Mock

import pytest

from src.common.config import (
    EMBEDDING_DIMENSIONS
)

from src.common.models import VectorRecord

from src.backends.factory import (
    create_vector_store
)

from src.retrieval.query_embedder import (
    QueryEmbedder
)

from src.retrieval.retriever import Retriever

from src.retrieval.generator import (
    ResponseGenerator
)

from src.retrieval.prompts import (
    build_context,
    build_prompt
)

from src.retrieval.rag_pipeline import (
    RAGPipeline
)


@pytest.fixture
def embedding():

    vector = [0.0] * EMBEDDING_DIMENSIONS
    vector[0] = 1.0

    return vector


@pytest.fixture
def store(embedding):

    backend = create_vector_store("in_memory")

    backend.upsert([
        VectorRecord(
            chunk_id="chunk_001",
            document_id="doc_001",
            text="Seattle is in Washington.",
            embedding=embedding
        )
    ])

    yield backend

    backend.close()


@pytest.fixture
def embedder(embedding):

    client = Mock()

    client.invoke_model.return_value = {
        "body": io.BytesIO(
            json.dumps({
                "embedding": embedding,
                "inputTextTokenCount": 8
            }).encode("utf-8")
        )
    }

    return QueryEmbedder(client=client)


@pytest.fixture
def generator():

    client = Mock()

    client.converse.return_value = {
        "output": {
            "message": {
                "content": [
                    {
                        "text":
                            "Washington. [Source: chunk_001]"
                    }
                ]
            }
        },

        "usage": {
            "inputTokens": 100,
            "outputTokens": 10,
            "totalTokens": 110
        },

        "stopReason": "end_turn"
    }

    return ResponseGenerator(client=client)


def test_query_embedding(embedder):

    result = embedder.embed(
        "Which state contains Seattle?"
    )

    assert len(
        result["embedding"]
    ) == EMBEDDING_DIMENSIONS

    assert result["input_tokens"] == 8


def test_empty_query(embedder):

    with pytest.raises(ValueError):
        embedder.embed("")


def test_retrieval(store, embedder):

    retriever = Retriever(
        store,
        embedder
    )

    result = retriever.retrieve(
        "Where is Seattle?",
        top_k=1
    )

    assert len(result["results"]) == 1

    assert (
        result["results"][0].document_id
        == "doc_001"
    )


def test_context_construction(store, embedding):

    results = store.search(
        embedding,
        top_k=1
    )

    context, included = build_context(
        results
    )

    assert "chunk_001" in context
    assert "Seattle" in context
    assert len(included) == 1


def test_context_limit(store, embedding):

    results = store.search(
        embedding,
        top_k=1
    )

    context, included = build_context(
        results,
        max_characters=10
    )

    assert context == ""
    assert included == []


def test_prompt_construction():

    prompt = build_prompt(
        "Where is Seattle?",
        "Seattle is in Washington."
    )

    assert "Where is Seattle?" in prompt
    assert "Seattle is in Washington." in prompt


def test_response_generation(generator):

    result = generator.generate(
        "Test prompt"
    )

    assert "Washington" in result["answer"]

    assert result["total_tokens"] == 110


def test_complete_pipeline(
    store,
    embedder,
    generator
):

    pipeline = RAGPipeline(
        Retriever(store, embedder),
        generator
    )

    result = pipeline.run(
        "Where is Seattle?",
        top_k=1
    )

    assert "Washington" in result["answer"]

    assert result["backend"] == "in_memory"

    assert result["retrieved_chunks"] == 1

    assert result["context_chunks"] == 1

    assert result["metrics"][
        "end_to_end_latency_ms"
    ] >= 0

    assert result["metrics"][
        "generation_total_tokens"
    ] == 110


def test_pipeline_without_context(
    embedder,
    generator
):

    store = create_vector_store("in_memory")

    pipeline = RAGPipeline(
        Retriever(store, embedder),
        generator
    )

    result = pipeline.run(
        "Where is Seattle?"
    )

    assert (
        result["answer"]
        == "Insufficient information."
    )

    assert result["retrieved_chunks"] == 0

    assert result["metrics"][
        "generation_total_tokens"
    ] == 0

    generator.client.converse.assert_not_called()

    store.close()
