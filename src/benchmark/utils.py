
import csv
import json

from datetime import datetime, timezone
from pathlib import Path

from src.common.config import (
    AWS_REGION,
    EMBEDDING_MODEL_ID,
    EMBEDDING_DIMENSIONS,
    BENCHMARK_EXPECTED_WORKLOAD_SIZE
)

from src.common.models import validate_embedding
from src.benchmark.workload import workload_fingerprint


WORKLOAD_PATH = Path(
    "results/benchmark_workload.json"
)

EMBEDDINGS_PATH = Path(
    "results/benchmark_query_embeddings.json"
)

RESULTS_DIRECTORY = Path(
    "results/benchmarks"
)


def load_benchmark_inputs():

    workload = json.loads(
        WORKLOAD_PATH.read_text(encoding="utf-8")
    )

    cache = json.loads(
        EMBEDDINGS_PATH.read_text(encoding="utf-8")
    )

    questions = workload["questions"]

    fingerprint = workload_fingerprint(questions)

    if (
        workload["validation_status"] != "PASSED"
        or cache["validation_status"] != "PASSED"
    ):
        raise ValueError("Benchmark inputs are not validated")

    if len(questions) != BENCHMARK_EXPECTED_WORKLOAD_SIZE:
        raise ValueError("Unexpected workload size")

    if (
        fingerprint != workload["workload_sha256"]
        or fingerprint != cache["workload_sha256"]
    ):
        raise ValueError("Workload fingerprint mismatch")

    if (
        cache["embedding_model"] != EMBEDDING_MODEL_ID
        or cache["embedding_dimensions"] != EMBEDDING_DIMENSIONS
        or cache["embedding_region"] != AWS_REGION
    ):
        raise ValueError("Embedding configuration mismatch")

    embeddings = cache["embeddings"]

    expected_keys = {
        str(q["question_index"])
        for q in questions
    }

    if set(embeddings) != expected_keys:
        raise ValueError("Embedding cache is incomplete")

    for question in questions:

        key = str(question["question_index"])
        record = embeddings[key]

        if record["query"] != question["query"]:
            raise ValueError(f"Query mismatch: {key}")

        record["embedding"] = validate_embedding(
            record["embedding"]
        )

    return questions, embeddings, fingerprint


def save_results(name, report, rows):

    RESULTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    json_path = RESULTS_DIRECTORY / (
        f"{name}_{timestamp}.json"
    )

    csv_path = RESULTS_DIRECTORY / (
        f"{name}_{timestamp}.csv"
    )

    report["generated_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    report["observations"] = rows

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    if rows:

        fields = list(dict.fromkeys(
            key
            for row in rows
            for key in row
        ))

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fields
            )

            writer.writeheader()

            for row in rows:

                writer.writerow({
                    key: json.dumps(value)
                    if isinstance(value, (list, dict))
                    else value
                    for key, value in row.items()
                })

    print("JSON report:", json_path)
    print("CSV report:", csv_path)

    return json_path, csv_path
