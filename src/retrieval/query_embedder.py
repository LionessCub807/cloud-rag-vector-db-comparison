
import json
import time

import boto3

from src.common.config import (
    AWS_REGION,
    EMBEDDING_MODEL_ID,
    EMBEDDING_DIMENSIONS
)

from src.common.models import validate_embedding


class QueryEmbedder:
    """Generate embeddings for retrieval queries."""

    def __init__(self, client=None):

        self.client = client or boto3.client(
            "bedrock-runtime",
            region_name=AWS_REGION
        )

    def embed(self, query: str) -> dict:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        request = {
            "inputText": query,
            "dimensions": EMBEDDING_DIMENSIONS,
            "normalize": True
        }

        started = time.perf_counter()

        response = self.client.invoke_model(
            modelId=EMBEDDING_MODEL_ID,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(request)
        )

        body = response["body"]

        try:
            result = json.loads(body.read())
        finally:
            body.close()

        embedding = validate_embedding(
            result["embedding"]
        )

        latency_ms = (
            time.perf_counter() - started
        ) * 1000

        return {
            "embedding": embedding,
            "input_tokens": result[
                "inputTextTokenCount"
            ],
            "latency_ms": latency_ms
        }
