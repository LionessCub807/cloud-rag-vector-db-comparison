
import json
import logging
import os
import time

import boto3


logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client("s3")

DOCUMENT_BUCKET = os.getenv(
    "DOCUMENT_BUCKET",
    "cloud-rag-documents"
)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "64"))


def chunk_text(text, chunk_size, overlap):
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunking configuration")

    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))

        chunks.append({
            "text": " ".join(words[start:end]),
            "word_count": end - start,
            "start_word": start,
            "end_word": end
        })

        if end == len(words):
            break

        start = end - overlap

    return chunks


def lambda_handler(event, context):
    start_time = time.perf_counter()

    bucket = event.get("bucket", DOCUMENT_BUCKET)
    key = event["key"]

    if not key.startswith("documents/"):
        raise ValueError("Invalid document prefix")

    # Read source document from S3
    response = s3.get_object(
        Bucket=bucket,
        Key=key
    )

    document = json.loads(
        response["Body"].read().decode("utf-8")
    )

    document_id = document["document_id"]

    # Extract article content
    text = (
        document.get("body")
        or document.get("text")
        or document.get("content")
        or ""
    )

    if not isinstance(text, str) or not text.strip():
        raise ValueError(
            f"Missing article content: {document_id}"
        )

    # Generate overlapping chunks
    text_chunks = chunk_text(
        text,
        CHUNK_SIZE,
        CHUNK_OVERLAP
    )

    # Preserve original document metadata
    metadata = {
        field: value
        for field, value in document.items()
        if field not in ("body", "text", "content")
    }

    chunks = []

    for index, chunk in enumerate(text_chunks):
        chunks.append({
            "chunk_id": f"{document_id}_chunk_{index:04d}",
            "document_id": document_id,
            "chunk_index": index,
            "text": chunk["text"],
            "word_count": chunk["word_count"],
            "start_word": chunk["start_word"],
            "end_word": chunk["end_word"],
            "metadata": metadata
        })

    output = {
        "document_id": document_id,
        "source_key": key,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "chunk_unit": "words",
        "chunk_count": len(chunks),
        "chunks": chunks
    }

    output_key = f"chunks/{document_id}.json"

    # Store processed chunks in S3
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

    # Structured performance logging
    logger.info(json.dumps({
        "operation": "document_chunking",
        "document_id": document_id,
        "chunk_count": len(chunks),
        "duration_ms": round(duration_ms, 3),
        "status": "success"
    }))

    # Return input for the next Step Functions state
    return {
        "bucket": bucket,
        "document_id": document_id,
        "source_key": key,
        "chunks_key": output_key,
        "chunk_count": len(chunks),
        "chunking_duration_ms": round(duration_ms, 3)
    }
