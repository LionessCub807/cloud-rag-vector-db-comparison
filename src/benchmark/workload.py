
import hashlib
import json
import random

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.common.config import (
    DATASET_NAME,
    BENCHMARK_RANDOM_SEED,
    BENCHMARK_QUESTIONS_PER_TYPE,
    BENCHMARK_QUESTION_TYPES,
    BENCHMARK_EXPECTED_QUESTION_COUNT,
    BENCHMARK_EXPECTED_WORKLOAD_SIZE,
    BENCHMARK_SAMPLING_METHOD
)


MAPPING_PATH = Path(
    "results/benchmark_evidence_mapping.json"
)

RESULT_PATH = Path(
    "results/benchmark_workload.json"
)


def workload_fingerprint(workload):
    payload = json.dumps(
        workload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":")
    ).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


def main():

    mapping_bytes = MAPPING_PATH.read_bytes()
    mapping = json.loads(mapping_bytes)

    assert mapping["validation_status"] == "PASSED"

    questions = mapping["questions"]

    assert len(questions) == (
        BENCHMARK_EXPECTED_QUESTION_COUNT
    )

    rng = random.Random(BENCHMARK_RANDOM_SEED)

    selected = []

    print("Selecting benchmark workload...")
    print("Available questions:", len(questions))
    print("Random seed:", BENCHMARK_RANDOM_SEED)

    for question_type in BENCHMARK_QUESTION_TYPES:

        candidates = [
            q for q in questions
            if q["question_type"] == question_type
            and (
                (
                    question_type == "null_query"
                    and q["mapping_status"] == "NOT_APPLICABLE"
                    and not q["recall_eligible"]
                    and not q["ground_truth_document_ids"]
                )
                or (
                    question_type != "null_query"
                    and q["mapping_status"] == "COMPLETE"
                    and q["recall_eligible"]
                    and bool(q["ground_truth_document_ids"])
                )
            )
        ]

        candidates.sort(
            key=lambda q: q["question_index"]
        )

        selected.extend(
            rng.sample(
                candidates,
                BENCHMARK_QUESTIONS_PER_TYPE
            )
        )

    rng.shuffle(selected)

    workload = [
        {
            "workload_position": position,
            "question_index": q["question_index"],
            "query": q["query"],
            "expected_answer": q["expected_answer"],
            "question_type": q["question_type"],
            "ground_truth_document_ids": (
                q["ground_truth_document_ids"]
            ),
            "ground_truth_document_count": (
                q["ground_truth_document_count"]
            ),
            "evidence_count": q["evidence_count"],
            "recall_eligible": q["recall_eligible"]
        }

        for position, q in enumerate(selected)
    ]

    distribution = Counter(
        q["question_type"] for q in workload
    )

    indices = {
        q["question_index"] for q in workload
    }

    recall_eligible = [
        q for q in workload if q["recall_eligible"]
    ]

    assert len(workload) == BENCHMARK_EXPECTED_WORKLOAD_SIZE
    assert len(indices) == len(workload)

    assert distribution == {
        question_type: BENCHMARK_QUESTIONS_PER_TYPE
        for question_type in BENCHMARK_QUESTION_TYPES
    }

    assert len(recall_eligible) == (
        len(workload) - distribution["null_query"]
    )

    evidence_distribution = Counter(
        q["ground_truth_document_count"]
        for q in recall_eligible
    )

    unique_evidence_documents = {
        document_id
        for q in recall_eligible
        for document_id in q["ground_truth_document_ids"]
    }

    summary = {
        "total_questions": len(workload),
        "question_type_distribution": dict(distribution),
        "recall_eligible_questions": len(recall_eligible),
        "null_questions": distribution["null_query"],
        "unique_evidence_documents": len(
            unique_evidence_documents
        ),
        "evidence_document_count_distribution": {
            str(k): v
            for k, v in sorted(evidence_distribution.items())
        },
        "mean_evidence_documents": round(
            sum(
                q["ground_truth_document_count"]
                for q in recall_eligible
            ) / len(recall_eligible),
            6
        )
    }

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "dataset": DATASET_NAME,
        "source_mapping": str(MAPPING_PATH),
        "source_mapping_sha256": hashlib.sha256(
            mapping_bytes
        ).hexdigest(),
        "sampling_method": BENCHMARK_SAMPLING_METHOD,
        "random_seed": BENCHMARK_RANDOM_SEED,
        "questions_per_type": BENCHMARK_QUESTIONS_PER_TYPE,
        "workload_sha256": workload_fingerprint(workload),
        "summary": summary,
        "validation_status": "PASSED",
        "questions": workload
    }

    RESULT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_PATH.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nWorkload summary:")
    print(json.dumps(summary, indent=2))

    print("\nWorkload SHA-256:")
    print(report["workload_sha256"])

    print("\nReport saved:", RESULT_PATH)
    print("Benchmark workload selection PASSED")


if __name__ == "__main__":
    main()
