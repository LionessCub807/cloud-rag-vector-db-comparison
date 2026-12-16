
import pytest

from src.benchmark.evidence_mapping import (
    normalize_url,
    build_document_lookup,
    map_question,
    summarize_mappings
)


def make_question(
    urls,
    question_type="inference_query"
):

    return {
        "query": "Example benchmark question",
        "answer": "Example answer",
        "question_type": question_type,

        "evidence_list": [
            {"url": url}
            for url in urls
        ]
    }


def test_normalize_url():

    assert normalize_url(
        " https://example.com/article "
    ) == "https://example.com/article"

    assert normalize_url(None) == ""


def test_document_lookup():

    result = build_document_lookup([
        {
            "document_id": "doc_0001",
            "url": "https://example.com/a"
        },
        {
            "document_id": "doc_0002",
            "url": "https://example.com/b"
        }
    ])

    assert result["document_count"] == 2

    assert result["lookup"][
        "https://example.com/a"
    ] == {"doc_0001"}

    assert result["duplicate_urls"] == {}


def test_duplicate_document_id():

    with pytest.raises(ValueError):

        build_document_lookup([
            {
                "document_id": "doc_0001",
                "url": "https://example.com/a"
            },
            {
                "document_id": "doc_0001",
                "url": "https://example.com/b"
            }
        ])


def test_duplicate_url():

    result = build_document_lookup([
        {
            "document_id": "doc_0001",
            "url": "https://example.com/a"
        },
        {
            "document_id": "doc_0002",
            "url": "https://example.com/a"
        }
    ])

    assert result["duplicate_urls"] == {
        "https://example.com/a": [
            "doc_0001",
            "doc_0002"
        ]
    }


def test_missing_document_url():

    result = build_document_lookup([
        {
            "document_id": "doc_0001",
            "url": None
        }
    ])

    assert result[
        "missing_url_documents"
    ] == ["doc_0001"]


def test_complete_evidence_mapping():

    question = make_question([
        "https://example.com/a",
        "https://example.com/b"
    ])

    lookup = {
        "https://example.com/a": {"doc_0001"},
        "https://example.com/b": {"doc_0002"}
    }

    result = map_question(
        question,
        0,
        lookup
    )

    assert result["mapping_status"] == "COMPLETE"

    assert result["recall_eligible"] is True

    assert result[
        "ground_truth_document_ids"
    ] == [
        "doc_0001",
        "doc_0002"
    ]


def test_unmatched_evidence():

    question = make_question([
        "https://example.com/a",
        "https://example.com/missing"
    ])

    result = map_question(
        question,
        0,
        {
            "https://example.com/a": {
                "doc_0001"
            }
        }
    )

    assert result[
        "mapping_status"
    ] == "INCOMPLETE"

    assert result[
        "unmatched_evidence_count"
    ] == 1

    assert result["recall_eligible"] is False


def test_ambiguous_evidence():

    question = make_question([
        "https://example.com/a"
    ])

    result = map_question(
        question,
        0,
        {
            "https://example.com/a": {
                "doc_0001",
                "doc_0002"
            }
        }
    )

    assert result[
        "ambiguous_evidence_count"
    ] == 1

    assert result[
        "ground_truth_document_ids"
    ] == []

    assert result["recall_eligible"] is False


def test_duplicate_evidence_documents():

    question = make_question([
        "https://example.com/a",
        "https://example.com/a"
    ])

    result = map_question(
        question,
        0,
        {
            "https://example.com/a": {
                "doc_0001"
            }
        }
    )

    assert result["evidence_count"] == 2

    assert result[
        "matched_evidence_count"
    ] == 2

    assert result[
        "ground_truth_document_count"
    ] == 1


def test_null_question():

    question = make_question(
        [],
        question_type="null_query"
    )

    result = map_question(
        question,
        0,
        {}
    )

    assert result[
        "mapping_status"
    ] == "NOT_APPLICABLE"

    assert result["recall_eligible"] is False


def test_null_question_with_evidence():

    question = make_question(
        ["https://example.com/a"],
        question_type="null_query"
    )

    result = map_question(
        question,
        0,
        {
            "https://example.com/a": {
                "doc_0001"
            }
        }
    )

    assert result[
        "mapping_status"
    ] == "NULL_WITH_EVIDENCE"

    assert result["recall_eligible"] is False


def test_answerable_question_without_evidence():

    result = map_question(
        make_question([]),
        0,
        {}
    )

    assert result[
        "mapping_status"
    ] == "NO_EVIDENCE"

    assert result["recall_eligible"] is False


def test_mapping_summary():

    lookup = {
        "https://example.com/a": {
            "doc_0001"
        }
    }

    questions = [
        map_question(
            make_question([
                "https://example.com/a"
            ]),
            0,
            lookup
        ),

        map_question(
            make_question([
                "https://example.com/missing"
            ]),
            1,
            lookup
        ),

        map_question(
            make_question(
                [],
                question_type="null_query"
            ),
            2,
            lookup
        )
    ]

    summary = summarize_mappings(
        questions
    )

    assert summary["total_questions"] == 3

    assert summary[
        "recall_eligible_questions"
    ] == 1

    assert summary[
        "evidence_mapping_rate"
    ] == 0.5

    assert summary[
        "mapping_status_distribution"
    ] == {
        "COMPLETE": 1,
        "INCOMPLETE": 1,
        "NOT_APPLICABLE": 1
    }
