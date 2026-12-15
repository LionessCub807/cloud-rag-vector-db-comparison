
import json
import logging
import os
import time

import boto3
from botocore.config import Config


logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client("s3")

bedrock = boto3.client(
    "bedrock-runtime",
    region_name="us-east-1",
    config=Config(
        retries={
            "max_attempts": 3,
            "mode": "standard"
        },
        connect_timeout=5,
        read_timeout=30
    )
)

DOCUMENT_BUCKET = os.getenv(
    "DOCUMENT_BUCKET",
    "cloud-rag-documents"
)

EMBEDDING_MODEL_ID = os.getenv(
    "EMBEDDING_MODEL_ID",
    "amazon.titan-embed-text-v2:0"
)

EMBEDDING_DIMENSIONS = int(
    os.getenv("EMBEDDING_DIMENSIONS", "1024")
)

NORMALIZE_EMBEDDINGS = (
    os.getenv("NORMALIZE_EMBEDDINGS", "true").lower()
    == "true"
)


def generate_embedding(text):
    start_time = time.perf_counter()

    request_body = {
        "inputText": text,
        "dimensions": EMBEDDING_DIMENSIONS,
        "normalize": NORMALIZE_EMBEDDINGS
    }

    response = bedrock.invoke_model(
        modelId=EMBEDDING_MODEL_ID,
        contentType="application/json",
        accept="application/json",
        body=json.dumps(request_body)
    )

    result = json.loads(
        response["body"].read()
    )

    embedding = result["embedding"]

    if len(embedding) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            "Unexpected embedding dimensions"
        )

    duration_ms = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "embedding": embedding,
        "input_token_count": result.get(
            "inputTextTokenCount", 0
        ),
        "duration_ms": round(duration_ms, 3)
    }


def lambda_handler(event, context):
    start_time = time.perf_counter()

    bucket = event.get(
        "bucket",
        DOCUMENT_BUCKET
    )

    chunks_key = event["chunks_key"]

    if not chunks_key.startswith("chunks/"):
        raise ValueError("Invalid chunks prefix")

    # Read document chunks from S3
    response = s3.get_object(
        Bucket=bucket,
        Key=chunks_key
    )

    document = json.loads(
        response["Body"].read().decode("utf-8")
    )

    document_id = document["document_id"]
    chunks = document["chunks"]

    embeddings = []
    total_input_tokens = 0
    total_embedding_duration_ms = 0

    # Generate one embedding per chunk
    for chunk in chunks:
        result = generate_embedding(
            chunk["text"]
        )

        total_input_tokens += (
            result["input_token_count"]
        )

        total_embedding_duration_ms += (
            result["duration_ms"]
        )

        embeddings.append({
            **chunk,
            "embedding": result["embedding"],
            "embedding_dimensions": (
                EMBEDDING_DIMENSIONS
            ),
            "embedding_model": EMBEDDING_MODEL_ID,
            "input_token_count": (
                result["input_token_count"]
            )
        })

        logger.info(json.dumps({
            "operation": "generate_embedding",
            "document_id": document_id,
            "chunk_id": chunk["chunk_id"],
            "dimensions": EMBEDDING_DIMENSIONS,
            "input_token_count": (
                result["input_token_count"]
            ),
            "duration_ms": result["duration_ms"],
            "status": "success"
        }))

    # Prepare document embedding artifact
    output = {
        "document_id": document_id,
        "source_key": document["source_key"],
        "chunks_key": chunks_key,
        "embedding_model": EMBEDDING_MODEL_ID,
        "embedding_dimensions": (
            EMBEDDING_DIMENSIONS
        ),
        "normalized": NORMALIZE_EMBEDDINGS,
        "chunk_count": len(embeddings),
        "total_input_tokens": total_input_tokens,
        "embeddings": embeddings
    }

    output_key = (
        f"embeddings/{document_id}.json"
    )

    # Store generated embeddings in S3
    s3.put_object(
        Bucket=bucket,
        Key=output_key,
        Body=json.dumps(
            output,
            ensure_ascii=False
        ).encode("utf-8"),
        ContentType="application/json"
    )

    duration_ms = (
        time.perf_counter() - start_time
    ) * 1000

    # Structured document-level metrics
    logger.info(json.dumps({
        "operation": "document_embedding",
        "document_id": document_id,
        "chunk_count": len(embeddings),
        "total_input_tokens": total_input_tokens,
        "bedrock_duration_ms": round(
            total_embedding_duration_ms, 3
        ),
        "duration_ms": round(duration_ms, 3),
        "status": "success"
    }))

    # Return output for Step Functions
    return {
        "bucket": bucket,
        "document_id": document_id,
        "source_key": document["source_key"],
        "chunks_key": chunks_key,
        "embeddings_key": output_key,
        "chunk_count": len(embeddings),
        "embedding_dimensions": (
            EMBEDDING_DIMENSIONS
        ),
        "total_input_tokens": total_input_tokens,
        "embedding_duration_ms": round(
            duration_ms, 3
        ),
        "bedrock_duration_ms": round(
            total_embedding_duration_ms, 3
        ),
        "chunking_duration_ms": event.get(
            "chunking_duration_ms"
        )
    }
