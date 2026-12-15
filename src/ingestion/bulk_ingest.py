
import argparse
import json
import time
import uuid
from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed
)
from pathlib import Path

import boto3
from botocore.config import Config


REGION = "us-east-1"
BUCKET = "cloud-rag-documents"

STATE_MACHINE_NAME = (
    "cloud-rag-ingestion-workflow"
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

AWS_CONFIG = Config(
    retries={
        "mode": "standard",
        "max_attempts": 5
    }
)

s3 = boto3.client(
    "s3",
    region_name=REGION,
    config=AWS_CONFIG
)

sfn = boto3.client(
    "stepfunctions",
    region_name=REGION,
    config=AWS_CONFIG
)

sts = boto3.client(
    "sts",
    region_name=REGION
)


def get_state_machine_arn():
    account_id = sts.get_caller_identity()["Account"]

    return (
        f"arn:aws:states:{REGION}:{account_id}:"
        f"stateMachine:{STATE_MACHINE_NAME}"
    )


def list_json_objects(prefix):
    paginator = s3.get_paginator(
        "list_objects_v2"
    )

    keys = []

    for page in paginator.paginate(
        Bucket=BUCKET,
        Prefix=prefix
    ):
        for obj in page.get("Contents", []):
            key = obj["Key"]

            if key.endswith(".json"):
                keys.append(key)

    return sorted(keys)


def get_pending_documents():
    documents = list_json_objects("documents/")
    embeddings = list_json_objects("embeddings/")

    processed_ids = {
        Path(key).stem
        for key in embeddings
    }

    pending = [
        key
        for key in documents
        if Path(key).stem not in processed_ids
    ]

    print(f"Total documents: {len(documents)}")
    print(f"Already processed: "
          f"{len(documents) - len(pending)}")
    print(f"Pending documents: {len(pending)}")

    return pending


def ingest_document(state_machine_arn, key):
    document_id = Path(key).stem

    execution_name = (
        f"bulk-{document_id}-"
        f"{uuid.uuid4().hex[:12]}"
    )

    start_time = time.perf_counter()

    result = {
        "document_id": document_id,
        "source_key": key
    }

    try:
        response = sfn.start_execution(
            stateMachineArn=state_machine_arn,
            name=execution_name,
            input=json.dumps({
                "bucket": BUCKET,
                "key": key
            })
        )

        execution_arn = response["executionArn"]

        result["execution_arn"] = execution_arn

        while True:
            execution = sfn.describe_execution(
                executionArn=execution_arn
            )

            status = execution["status"]

            if status != "RUNNING":
                break

            time.sleep(3)

        result["status"] = status

        if status == "SUCCEEDED":
            result["output"] = json.loads(
                execution.get("output", "{}")
            )

        else:
            result["error"] = execution.get(
                "error"
            )
            result["cause"] = execution.get(
                "cause"
            )

    except Exception as exc:
        result["status"] = "ERROR"
        result["error"] = str(exc)

    result["observed_duration_ms"] = round(
        (time.perf_counter() - start_time) * 1000,
        3
    )

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--concurrency",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if args.concurrency < 1:
        parser.error("Concurrency must be positive")

    state_machine_arn = get_state_machine_arn()

    pending = get_pending_documents()

    if not pending:
        print("All documents are already processed.")
        return

    print(f"Concurrency: {args.concurrency}")
    print("Starting bulk ingestion...")

    start_time = time.perf_counter()
    results = []

    with ThreadPoolExecutor(
        max_workers=args.concurrency
    ) as executor:

        futures = [
            executor.submit(
                ingest_document,
                state_machine_arn,
                key
            )
            for key in pending
        ]

        for index, future in enumerate(
            as_completed(futures),
            start=1
        ):
            result = future.result()
            results.append(result)

            print(
                f"[{index}/{len(pending)}] "
                f"{result['document_id']} "
                f"{result['status']}",
                flush=True
            )

    successful = [
        result for result in results
        if result["status"] == "SUCCEEDED"
    ]

    failed = [
        result for result in results
        if result["status"] != "SUCCEEDED"
    ]

    total_chunks = sum(
        result.get("output", {}).get(
            "chunk_count", 0
        )
        for result in successful
    )

    total_tokens = sum(
        result.get("output", {}).get(
            "total_input_tokens", 0
        )
        for result in successful
    )

    duration_seconds = (
        time.perf_counter() - start_time
    )

    summary = {
        "documents_attempted": len(pending),
        "documents_succeeded": len(successful),
        "documents_failed": len(failed),
        "chunks_generated": total_chunks,
        "input_tokens": total_tokens,
        "concurrency": args.concurrency,
        "duration_seconds": round(
            duration_seconds, 3
        ),
        "documents_per_second": round(
            len(successful) / duration_seconds,
            3
        ),
        "executions": results
    }

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        results_dir /
        f"bulk_ingestion_{uuid.uuid4().hex[:8]}.json"
    )

    output_file.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\nBulk ingestion completed")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")
    print(f"Chunks generated: {total_chunks}")
    print(f"Input tokens: {total_tokens}")
    print(f"Duration: {duration_seconds:.2f}s")
    print(f"Results: {output_file}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
