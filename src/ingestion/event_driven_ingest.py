
import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.config import Config


# AWS configuration
REGION = "us-east-1"
BUCKET = "cloud-rag-documents"

DOCUMENT_PREFIX = "documents/"
EMBEDDING_PREFIX = "embeddings/"

# Ingestion configuration
DEFAULT_BATCH_SIZE = 5
DEFAULT_POLL_INTERVAL = 5
DEFAULT_BATCH_TIMEOUT = 600

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"

s3 = boto3.client(
    "s3",
    region_name=REGION,
    config=Config(
        retries={
            "max_attempts": 3,
            "mode": "standard"
        }
    )
)


def list_json_objects(prefix):
    """List JSON objects under an S3 prefix."""

    objects = {}

    paginator = s3.get_paginator("list_objects_v2")

    for page in paginator.paginate(
        Bucket=BUCKET,
        Prefix=prefix
    ):
        for obj in page.get("Contents", []):
            key = obj["Key"]

            if key.endswith(".json"):
                document_id = Path(key).stem
                objects[document_id] = key

    return objects


def get_pending_documents():
    """Identify documents without embedding artifacts."""

    documents = list_json_objects(DOCUMENT_PREFIX)
    embeddings = list_json_objects(EMBEDDING_PREFIX)

    completed = set(documents) & set(embeddings)

    pending = {
        document_id: key
        for document_id, key in sorted(documents.items())
        if document_id not in completed
    }

    print(f"Total documents: {len(documents)}")
    print(f"Already processed: {len(completed)}")
    print(f"Pending documents: {len(pending)}")

    return pending


def submit_document(document_id, source_key):
    """Submit a document through the existing S3 pipeline."""

    started = time.monotonic()

    result = {
        "document_id": document_id,
        "source_key": source_key,
        "status": "PENDING",
        "submitted_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    try:
        response = s3.get_object(
            Bucket=BUCKET,
            Key=source_key
        )

        body = response["Body"]

        try:
            content = body.read()
        finally:
            body.close()

        s3.put_object(
            Bucket=BUCKET,
            Key=source_key,
            Body=content,
            ContentType="application/json"
        )

        result["status"] = "SUBMITTED"

        print(f"Submitted: {document_id}")

    except Exception as exc:
        result["status"] = "ERROR"
        result["error"] = str(exc)

    return result, started


def wait_for_batch(batch, poll_interval, timeout):
    """Monitor embedding artifacts for submitted documents."""

    deadline = time.monotonic() + timeout

    while True:
        outstanding = [
            item for item in batch
            if item[0]["status"] == "SUBMITTED"
        ]

        if not outstanding:
            break

        embeddings = list_json_objects(EMBEDDING_PREFIX)

        for result, started in outstanding:
            document_id = result["document_id"]

            if document_id not in embeddings:
                continue

            try:
                response = s3.get_object(
                    Bucket=BUCKET,
                    Key=embeddings[document_id]
                )

                body = response["Body"]

                try:
                    artifact = json.loads(body.read())
                finally:
                    body.close()

                if artifact["document_id"] != document_id:
                    raise ValueError("Document ID mismatch")

                vectors = artifact["embeddings"]

                if artifact["chunk_count"] != len(vectors):
                    raise ValueError("Chunk count mismatch")

                if artifact["embedding_dimensions"] != 1024:
                    raise ValueError("Embedding dimension mismatch")

                if any(
                    len(item["embedding"]) != 1024
                    for item in vectors
                ):
                    raise ValueError("Invalid vector dimensions")

                result.update({
                    "status": "SUCCEEDED",
                    "embeddings_key": embeddings[document_id],
                    "chunk_count": artifact["chunk_count"],
                    "total_input_tokens": artifact.get(
                        "total_input_tokens", 0
                    ),
                    "observed_duration_ms": round(
                        (time.monotonic() - started) * 1000,
                        2
                    )
                })

                print(
                    f"Completed: {document_id} | "
                    f"Chunks: {result['chunk_count']}"
                )

            except Exception as exc:
                result["status"] = "ERROR"
                result["error"] = str(exc)

        if not any(
            result["status"] == "SUBMITTED"
            for result, _ in batch
        ):
            break

        if time.monotonic() >= deadline:
            for result, started in batch:
                if result["status"] == "SUBMITTED":
                    result["status"] = "TIMED_OUT"
                    result["observed_duration_ms"] = round(
                        (time.monotonic() - started) * 1000,
                        2
                    )

                    print(
                        f"Timed out: {result['document_id']}"
                    )

            break

        time.sleep(poll_interval)

    return [result for result, _ in batch]


def save_results(results, started, batch_size, output_path):
    """Save ingestion metrics and execution details."""

    successful = [
        item for item in results
        if item["status"] == "SUCCEEDED"
    ]

    failed = [
        item for item in results
        if item["status"] != "SUCCEEDED"
    ]

    duration = time.monotonic() - started

    report = {
        "ingestion_method": "s3_eventbridge",
        "region": REGION,
        "bucket": BUCKET,
        "batch_size": batch_size,
        "total_attempted": len(results),
        "successful": len(successful),
        "failed": len(failed),
        "total_chunks": sum(
            item.get("chunk_count", 0)
            for item in successful
        ),
        "total_input_tokens": sum(
            item.get("total_input_tokens", 0)
            for item in successful
        ),
        "duration_seconds": round(duration, 2),
        "documents_per_second": round(
            len(successful) / duration, 4
        ) if duration > 0 else 0,
        "executions": results
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with output_path.open("w") as file:
        json.dump(report, file, indent=2)

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Event-driven document ingestion"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=5
    )

    parser.add_argument(
        "--poll-interval",
        type=int,
        default=DEFAULT_POLL_INTERVAL
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_BATCH_TIMEOUT
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Submit documents instead of performing a dry run"
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    if args.limit < 1:
        parser.error("Limit must be positive")

    if args.poll_interval < 1 or args.timeout < 1:
        parser.error("Polling interval and timeout must be positive")

    pending = get_pending_documents()
    documents = list(pending.items())[:args.limit]

    if not documents:
        print("All documents have already been processed.")
        return

    print(f"\nSelected documents: {len(documents)}")
    print(f"Batch size: {args.batch_size}")

    if not args.execute:
        print("\nDRY RUN — no documents submitted")

        for document_id, key in documents:
            print(f"{document_id}: {key}")

        return

    started = time.monotonic()
    results = []

    output_path = RESULTS_DIR / (
        f"event_driven_ingestion_{uuid.uuid4().hex[:8]}.json"
    )

    for offset in range(
        0,
        len(documents),
        args.batch_size
    ):
        selected = documents[
            offset:offset + args.batch_size
        ]

        batch_number = offset // args.batch_size + 1

        print(f"\nStarting batch {batch_number}")

        batch = []

        for document_id, source_key in selected:
            item = submit_document(
                document_id,
                source_key
            )

            batch.append(item)

            if item[0]["status"] == "ERROR":
                break

        batch_results = wait_for_batch(
            batch,
            args.poll_interval,
            args.timeout
        )

        results.extend(batch_results)

        report = save_results(
            results,
            started,
            args.batch_size,
            output_path
        )

        if any(
            item["status"] != "SUCCEEDED"
            for item in batch_results
        ):
            print(
                "\nStopping ingestion because a batch "
                "contains errors or timeouts."
            )
            break

    print("\nEvent-driven ingestion finished")
    print(f"Successful: {report['successful']}")
    print(f"Failed: {report['failed']}")
    print(f"Chunks generated: {report['total_chunks']}")
    print(f"Input tokens: {report['total_input_tokens']}")
    print(f"Duration: {report['duration_seconds']}s")
    print(f"Results: {output_path}")

    if report["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
