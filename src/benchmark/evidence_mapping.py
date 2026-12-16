
import json
import time

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import boto3

from src.common.config import (
    DOCUMENT_BUCKET,
    DATASET_NAME,
    DATASET_DOCUMENT_COUNT,
    BENCHMARK_DATASET_KEY,
    BENCHMARK_DATASET_REGION,
    BENCHMARK_EVIDENCE_MAPPING_METHOD
)


RESULT_PATH = Path(
    "results/benchmark_evidence_mapping.json"
)


def normalize_url(url):

    if not isinstance(url, str):
        return ""

    return url.strip()


def read_json(s3, key):

    response = s3.get_object(
        Bucket=DOCUMENT_BUCKET,
        Key=key
    )

    body = response["Body"]

    try:
        return json.loads(body.read())

    finally:
        body.close()


def load_benchmark(s3):

    questions = read_json(
        s3,
        BENCHMARK_DATASET_KEY
    )

    if not isinstance(questions, list):
        raise ValueError(
            "Expected benchmark dataset to be a list"
        )

    return questions


def build_document_lookup(documents):

    lookup = defaultdict(set)

    document_ids = set()

    missing_url_documents = []

    for document in documents:

        document_id = document["document_id"]

        if document_id in document_ids:

            raise ValueError(
                f"Duplicate document ID: {document_id}"
            )

        document_ids.add(document_id)

        url = normalize_url(
            document.get("url")
        )

        if not url:

            missing_url_documents.append(
                document_id
            )

            continue

        lookup[url].add(document_id)

    return {
        "lookup": dict(lookup),

        "document_count": len(document_ids),

        "missing_url_documents": (
            missing_url_documents
        ),

        "duplicate_urls": {
            url: sorted(ids)
            for url, ids in lookup.items()
            if len(ids) > 1
        }
    }


def load_document_lookup(s3):

    paginator = s3.get_paginator(
        "list_objects_v2"
    )

    documents = []

    for page in paginator.paginate(
        Bucket=DOCUMENT_BUCKET,
        Prefix="documents/"
    ):

        for item in page.get("Contents", []):

            key = item["Key"]

            if not key.endswith(".json"):
                continue

            document = read_json(
                s3,
                key
            )

            documents.append({
                "document_id": (
                    document["document_id"]
                ),
                "url": document.get("url")
            })

            if len(documents) % 100 == 0:

                print(
                    f"  Loaded {len(documents)} documents"
                )

    return build_document_lookup(
        documents
    )


def map_question(
    question,
    question_index,
    document_lookup
):

    query = question.get("query")

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            f"Invalid query at index {question_index}"
        )

    question_type = question.get(
        "question_type",
        "unknown"
    )

    evidence_list = question.get(
        "evidence_list"
    )

    if evidence_list is None:
        evidence_list = []

    if not isinstance(evidence_list, list):

        raise ValueError(
            f"Invalid evidence list at index "
            f"{question_index}"
        )

    evidence_mappings = []

    ground_truth_document_ids = set()

    for evidence_index, evidence in enumerate(
        evidence_list
    ):

        url = normalize_url(
            evidence.get("url")
        )

        matching_ids = sorted(
            document_lookup.get(url, set())
        )

        if not matching_ids:

            status = "UNMATCHED"

        elif len(matching_ids) > 1:

            status = "AMBIGUOUS"

        else:

            status = "MATCHED"

            ground_truth_document_ids.add(
                matching_ids[0]
            )

        evidence_mappings.append({
            "evidence_index": evidence_index,

            "title": evidence.get("title"),

            "url": url,

            "status": status,

            "matching_document_ids": (
                matching_ids
            )
        })

    matched_count = sum(
        item["status"] == "MATCHED"
        for item in evidence_mappings
    )

    unmatched_count = sum(
        item["status"] == "UNMATCHED"
        for item in evidence_mappings
    )

    ambiguous_count = sum(
        item["status"] == "AMBIGUOUS"
        for item in evidence_mappings
    )

    if question_type == "null_query":

        if evidence_list:
            mapping_status = "NULL_WITH_EVIDENCE"
        else:
            mapping_status = "NOT_APPLICABLE"

    elif not evidence_list:

        mapping_status = "NO_EVIDENCE"

    elif unmatched_count or ambiguous_count:

        mapping_status = "INCOMPLETE"

    else:

        mapping_status = "COMPLETE"

    recall_eligible = (
        mapping_status == "COMPLETE"
        and bool(ground_truth_document_ids)
    )

    return {
        "question_index": question_index,

        "query": query,

        "expected_answer": question.get(
            "answer"
        ),

        "question_type": question_type,

        "evidence_count": len(
            evidence_list
        ),

        "matched_evidence_count": (
            matched_count
        ),

        "unmatched_evidence_count": (
            unmatched_count
        ),

        "ambiguous_evidence_count": (
            ambiguous_count
        ),

        "ground_truth_document_ids": sorted(
            ground_truth_document_ids
        ),

        "ground_truth_document_count": len(
            ground_truth_document_ids
        ),

        "mapping_status": mapping_status,

        "recall_eligible": recall_eligible,

        "evidence_mappings": evidence_mappings
    }


def summarize_mappings(mapped_questions):

    question_types = Counter()

    mapping_statuses = Counter()

    evidence_statuses = Counter()

    per_type = defaultdict(Counter)

    for question in mapped_questions:

        question_type = question[
            "question_type"
        ]

        mapping_status = question[
            "mapping_status"
        ]

        question_types[question_type] += 1

        mapping_statuses[mapping_status] += 1

        per_type[question_type][
            mapping_status
        ] += 1

        if question["recall_eligible"]:

            per_type[question_type][
                "recall_eligible"
            ] += 1

        for evidence in question[
            "evidence_mappings"
        ]:

            evidence_statuses[
                evidence["status"]
            ] += 1

    total_evidence = sum(
        evidence_statuses.values()
    )

    matched_evidence = evidence_statuses[
        "MATCHED"
    ]

    return {
        "total_questions": len(
            mapped_questions
        ),

        "question_type_distribution": dict(
            question_types
        ),

        "mapping_status_distribution": dict(
            mapping_statuses
        ),

        "evidence_status_distribution": dict(
            evidence_statuses
        ),

        "total_evidence_annotations": (
            total_evidence
        ),

        "evidence_mapping_rate": (
            matched_evidence / total_evidence
            if total_evidence else None
        ),

        "recall_eligible_questions": sum(
            question["recall_eligible"]
            for question in mapped_questions
        ),

        "per_question_type": {
            key: dict(value)
            for key, value in sorted(
                per_type.items()
            )
        }
    }


def main():

    start_time = time.perf_counter()

    s3 = boto3.client(
        "s3",
        region_name=BENCHMARK_DATASET_REGION
    )

    try:

        print("Loading benchmark questions...")

        questions = load_benchmark(s3)

        print(
            "Total questions:",
            len(questions)
        )

        print(
            "\nBuilding document URL lookup..."
        )

        document_info = load_document_lookup(
            s3
        )

        assert (
            document_info["document_count"]
            == DATASET_DOCUMENT_COUNT
        ), "Unexpected document count"

        lookup = document_info["lookup"]

        print(
            "Documents:",
            document_info["document_count"]
        )

        print(
            "Unique URLs:",
            len(lookup)
        )

        print(
            "Duplicate URLs:",
            len(document_info["duplicate_urls"])
        )

        print(
            "Documents without URLs:",
            len(
                document_info[
                    "missing_url_documents"
                ]
            )
        )

        print(
            "\nMapping benchmark evidence..."
        )

        mapped_questions = [
            map_question(
                question,
                question_index,
                lookup
            )

            for question_index, question
            in enumerate(questions)
        ]

        summary = summarize_mappings(
            mapped_questions
        )

        review_required = any(
            question["mapping_status"]
            not in {
                "COMPLETE",
                "NOT_APPLICABLE"
            }
            for question in mapped_questions
        )

        review_required = (
            review_required
            or bool(document_info["duplicate_urls"])
            or bool(
                document_info[
                    "missing_url_documents"
                ]
            )
        )

        validation_status = (
            "REVIEW_REQUIRED"
            if review_required
            else "PASSED"
        )

        report = {
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "dataset": DATASET_NAME,

            "mapping_method": (
                BENCHMARK_EVIDENCE_MAPPING_METHOD
            ),

            "document_count": document_info[
                "document_count"
            ],

            "unique_url_count": len(lookup),

            "duplicate_urls": document_info[
                "duplicate_urls"
            ],

            "missing_url_documents": (
                document_info[
                    "missing_url_documents"
                ]
            ),

            "summary": summary,

            "validation_status": (
                validation_status
            ),

            "duration_seconds": round(
                time.perf_counter() - start_time,
                3
            ),

            "questions": mapped_questions
        }

        RESULT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with RESULT_PATH.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False
            )

        print("\nMapping summary:")

        print(
            json.dumps(
                summary,
                indent=2
            )
        )

        print(
            "\nFirst question mapping:"
        )

        print(
            json.dumps(
                mapped_questions[0],
                indent=2,
                ensure_ascii=False
            )
        )

        print(
            "\nDuration:",
            report["duration_seconds"],
            "seconds"
        )

        print(
            "Report saved:",
            RESULT_PATH
        )

        print(
            "\nEvidence mapping validation:",
            validation_status
        )

    finally:

        s3.close()


if __name__ == "__main__":
    main()
