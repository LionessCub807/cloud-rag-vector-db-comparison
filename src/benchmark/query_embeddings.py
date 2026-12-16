
import json
import time

from datetime import datetime, timezone
from pathlib import Path

from src.common.config import (
    AWS_REGION,
    EMBEDDING_MODEL_ID,
    EMBEDDING_DIMENSIONS,
    BENCHMARK_EXPECTED_WORKLOAD_SIZE
)

from src.common.models import validate_embedding
from src.retrieval.query_embedder import QueryEmbedder
from src.benchmark.workload import workload_fingerprint


WORKLOAD_PATH = Path(
    "results/benchmark_workload.json"
)

RESULT_PATH = Path(
    "results/benchmark_query_embeddings.json"
)


def main():

    start_time = time.perf_counter()

    workload = json.loads(
        WORKLOAD_PATH.read_text(encoding="utf-8")
    )

    questions = workload["questions"]
    fingerprint = workload_fingerprint(questions)

    assert workload["validation_status"] == "PASSED"
    assert fingerprint == workload["workload_sha256"]
    assert len(questions) == BENCHMARK_EXPECTED_WORKLOAD_SIZE

    report = {
        "workload_sha256": fingerprint,
        "embedding_model": EMBEDDING_MODEL_ID,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "embedding_region": AWS_REGION,
        "validation_status": "IN_PROGRESS",
        "embeddings": {}
    }

    # Resume an existing compatible cache.
    if RESULT_PATH.exists():

        existing = json.loads(
            RESULT_PATH.read_text(encoding="utf-8")
        )

        for field in (
            "workload_sha256",
            "embedding_model",
            "embedding_dimensions",
            "embedding_region"
        ):
            if existing[field] != report[field]:
                raise ValueError(
                    f"Incompatible existing cache: {field}"
                )

        report["embeddings"] = existing["embeddings"]

    cached = report["embeddings"]

    def save_report():

        RESULT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_path = RESULT_PATH.with_suffix(".tmp")

        temporary_path.write_text(
            json.dumps(
                report,
                ensure_ascii=False,
                allow_nan=False
            ),
            encoding="utf-8"
        )

        temporary_path.replace(RESULT_PATH)

    embedder = QueryEmbedder()

    new_requests = 0

    print("Preparing benchmark query embeddings...")
    print("Questions:", len(questions))
    print("Model:", EMBEDDING_MODEL_ID)
    print("Dimensions:", EMBEDDING_DIMENSIONS)
    print("Previously cached:", len(cached))

    for position, question in enumerate(questions, 1):

        key = str(question["question_index"])

        if key in cached:

            if cached[key]["query"] != question["query"]:
                raise ValueError(
                    f"Cached query mismatch: {key}"
                )

            validate_embedding(cached[key]["embedding"])

        else:

            result = embedder.embed(question["query"])

            cached[key] = {
                "question_index": question["question_index"],
                "query": question["query"],
                "embedding": validate_embedding(
                    result["embedding"]
                ),
                "input_tokens": result["input_tokens"],
                "latency_ms": result["latency_ms"]
            }

            new_requests += 1

            # Preserve completed requests in case
            # execution is interrupted.
            save_report()

        if position % 20 == 0:
            print(f"  Prepared {position}/{len(questions)}")

    expected_keys = {
        str(q["question_index"])
        for q in questions
    }

    assert set(cached) == expected_keys

    total_tokens = sum(
        item["input_tokens"]
        for item in cached.values()
    )

    mean_latency = sum(
        item["latency_ms"]
        for item in cached.values()
    ) / len(cached)

    report.update({
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_embeddings": len(cached),
        "total_input_tokens": total_tokens,
        "mean_embedding_latency_ms": round(
            mean_latency, 3
        ),
        "new_embedding_requests": new_requests,
        "execution_duration_seconds": round(
            time.perf_counter() - start_time, 3
        ),
        "validation_status": "PASSED"
    })

    save_report()

    print("\nEmbedding cache summary:")
    print("Total embeddings:", len(cached))
    print("New Bedrock requests:", new_requests)
    print("Total input tokens:", total_tokens)
    print(
        "Mean embedding latency:",
        report["mean_embedding_latency_ms"],
        "ms"
    )
    print(
        "Execution duration:",
        report["execution_duration_seconds"],
        "seconds"
    )
    print("Report saved:", RESULT_PATH)
    print("Query embedding cache validation PASSED")


if __name__ == "__main__":
    main()
