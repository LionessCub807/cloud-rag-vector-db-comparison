
import json
import random
import statistics
import time

from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

from src.backends.factory import create_vector_store

from src.common.config import (
    DATASET_NAME,
    DATASET_DOCUMENT_COUNT,
    DATASET_VECTOR_COUNT,
    VECTOR_DATABASE_BACKENDS,
    BENCHMARK_TOP_K_VALUES
)

from src.ingestion.embedding_loader import (
    EmbeddingLoader
)

from src.retrieval.query_embedder import (
    QueryEmbedder
)

from integration_rag_pipeline import (
    load_benchmark
)


RANDOM_SEED = 42

QUESTIONS_PER_TYPE = 5

RESULT_PATH = Path(
    "results/backend_consistency_validation.json"
)


def select_questions(benchmark):

    groups = defaultdict(list)

    for index, question in enumerate(benchmark):

        query = (
            question.get("query")
            or question.get("question")
        )

        if not query:

            continue

        question_type = question.get(
            "question_type",
            "unknown"
        )

        groups[question_type].append(
            (index, question)
        )

    rng = random.Random(RANDOM_SEED)

    selected = []

    for question_type in sorted(groups):

        candidates = groups[question_type]

        sample_size = min(
            QUESTIONS_PER_TYPE,
            len(candidates)
        )

        selected.extend(
            rng.sample(
                candidates,
                sample_size
            )
        )

    rng.shuffle(selected)

    return selected


def timed_search(store, embedding, top_k):

    start = time.perf_counter()

    results = store.search(
        embedding,
        top_k=top_k
    )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    return results, latency_ms


def validate_results(
    results,
    top_k,
    record_lookup
):

    assert len(results) == top_k

    chunk_ids = [
        result.chunk_id
        for result in results
    ]

    assert len(set(chunk_ids)) == top_k

    for result in results:

        assert result.chunk_id in record_lookup

        original = record_lookup[
            result.chunk_id
        ]

        assert (
            result.document_id
            == original.document_id
        )

        assert result.text == original.text

        assert (
            result.metadata
            == original.metadata
        )

        assert (
            -1.0001 <= result.score <= 1.0001
        )

    scores = [
        result.score
        for result in results
    ]

    assert all(
        scores[index] >= scores[index + 1]
        for index in range(len(scores) - 1)
    )


def compare_results(
    reference_results,
    backend_results,
    top_k
):

    reference_ids = [
        result.chunk_id
        for result in reference_results
    ]

    backend_ids = [
        result.chunk_id
        for result in backend_results
    ]

    reference_scores = {
        result.chunk_id: result.score
        for result in reference_results
    }

    backend_scores = {
        result.chunk_id: result.score
        for result in backend_results
    }

    shared_ids = (
        set(reference_ids)
        & set(backend_ids)
    )

    score_errors = [
        abs(
            reference_scores[chunk_id]
            - backend_scores[chunk_id]
        )
        for chunk_id in shared_ids
    ]

    return {
        "reference_agreement": (
            len(shared_ids) / top_k
        ),

        "identical_ranking": (
            reference_ids == backend_ids
        ),

        "matching_chunks": len(shared_ids),

        "mean_absolute_score_error": (
            statistics.mean(score_errors)
            if score_errors
            else None
        ),

        "max_absolute_score_error": (
            max(score_errors)
            if score_errors
            else None
        ),

        "reference_chunk_ids": reference_ids,

        "retrieved_chunk_ids": backend_ids
    }


def save_report(report):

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


def summarize_measurements(measurements):

    if not measurements:

        return {}

    agreements = [
        item["reference_agreement"]
        for item in measurements
    ]

    latencies = [
        item["search_latency_ms"]
        for item in measurements
    ]

    score_errors = [
        item["max_absolute_score_error"]
        for item in measurements
        if item["max_absolute_score_error"]
        is not None
    ]

    identical_rankings = sum(
        item["identical_ranking"]
        for item in measurements
    )

    return {
        "queries": len(measurements),

        "mean_reference_agreement": (
            statistics.mean(agreements)
        ),

        "minimum_reference_agreement": (
            min(agreements)
        ),

        "identical_ranking_rate": (
            identical_rankings
            / len(measurements)
        ),

        "mean_search_latency_ms": round(
            statistics.mean(latencies),
            3
        ),

        "median_search_latency_ms": round(
            statistics.median(latencies),
            3
        ),

        "maximum_search_latency_ms": round(
            max(latencies),
            3
        ),

        "maximum_absolute_score_error": (
            max(score_errors)
            if score_errors
            else None
        )
    }


def main():

    print(
        "Starting cross-backend "
        "retrieval consistency validation\n"
    )

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset": DATASET_NAME,

        "random_seed": RANDOM_SEED,

        "questions_per_type": QUESTIONS_PER_TYPE,

        "top_k_values": BENCHMARK_TOP_K_VALUES,

        "experimental_backends": list(
            VECTOR_DATABASE_BACKENDS
        ),

        "reference_backend": "in_memory",

        "validation_status": "IN_PROGRESS",

        "queries": [],

        "summary": {}
    }

    stores = {}

    reference = None

    try:

        print("Loading benchmark questions...")

        benchmark = load_benchmark()

        selected = select_questions(
            benchmark
        )

        assert selected

        print(
            "Available questions:",
            len(benchmark)
        )

        print(
            "Selected questions:",
            len(selected)
        )

        type_counts = defaultdict(int)

        for index, question in selected:

            type_counts[
                question.get(
                    "question_type",
                    "unknown"
                )
            ] += 1

        print("\nQuestion distribution:")

        for name, count in sorted(
            type_counts.items()
        ):

            print(f"  {name}: {count}")

        report["question_distribution"] = dict(
            type_counts
        )

        report["selected_question_indices"] = [
            index
            for index, question in selected
        ]

        print("\nLoading corpus embeddings...")

        load_start = time.perf_counter()

        records = EmbeddingLoader().load_all()

        load_duration = (
            time.perf_counter() - load_start
        )

        document_count = len({
            record.document_id
            for record in records
        })

        assert document_count == (
            DATASET_DOCUMENT_COUNT
        )

        assert len(records) == (
            DATASET_VECTOR_COUNT
        )

        print("Documents:", document_count)

        print("Vectors:", len(records))

        print(
            f"Corpus loading: "
            f"{load_duration:.3f} seconds"
        )

        report["corpus"] = {
            "documents": document_count,
            "vectors": len(records),
            "loading_duration_seconds": round(
                load_duration, 3
            )
        }

        record_lookup = {
            record.chunk_id: record
            for record in records
        }

        print("\nBuilding exact-search reference...")

        reference = create_vector_store(
            "in_memory"
        )

        reference.upsert(records)

        assert reference.count() == (
            DATASET_VECTOR_COUNT
        )

        print("\nGenerating shared query embeddings...")

        embedder = QueryEmbedder()

        embedded_queries = []

        total_embedding_tokens = 0

        for number, (index, question) in enumerate(
            selected,
            start=1
        ):

            query = (
                question.get("query")
                or question.get("question")
            )

            embedding_result = embedder.embed(
                query
            )

            total_embedding_tokens += (
                embedding_result["input_tokens"]
            )

            embedded_queries.append({
                "question_index": index,

                "question_type": question.get(
                    "question_type",
                    "unknown"
                ),

                "query": query,

                "embedding": (
                    embedding_result["embedding"]
                ),

                "embedding_latency_ms": (
                    embedding_result["latency_ms"]
                ),

                "embedding_input_tokens": (
                    embedding_result["input_tokens"]
                )
            })

            print(
                f"  Embedded {number}/"
                f"{len(selected)}"
            )

        report["embedding_requests"] = len(
            embedded_queries
        )

        report["total_embedding_input_tokens"] = (
            total_embedding_tokens
        )

        print("\nConnecting to experimental backends...")

        report["connections"] = {}

        for backend_name in VECTOR_DATABASE_BACKENDS:

            start = time.perf_counter()

            store = create_vector_store(
                backend_name
            )

            stores[backend_name] = store

            connection_duration = (
                time.perf_counter() - start
            )

            count = store.count()

            assert count == DATASET_VECTOR_COUNT

            report["connections"][backend_name] = {
                "connection_duration_seconds": round(
                    connection_duration, 3
                ),
                "vectors": count
            }

            print(
                f"  {backend_name}: "
                f"{count} vectors | "
                f"{connection_duration:.3f} seconds"
            )

        print("\nWarming up experimental backends...")

        warmup_embedding = (
            embedded_queries[0]["embedding"]
        )

        report["warmup"] = {}

        for backend_name, store in stores.items():

            warmup_latencies = []

            for iteration in range(3):

                _, latency = timed_search(
                    store,
                    warmup_embedding,
                    top_k=10
                )

                warmup_latencies.append(
                    round(latency, 3)
                )

            report["warmup"][backend_name] = (
                warmup_latencies
            )

            print(
                f"  {backend_name}: "
                f"{warmup_latencies} ms"
            )

        print("\nExecuting retrieval consistency tests...")

        for number, item in enumerate(
            embedded_queries,
            start=1
        ):

            print(
                f"\nQuestion {number}/"
                f"{len(embedded_queries)} | "
                f"index={item['question_index']} | "
                f"type={item['question_type']}"
            )

            query_report = {
                "question_index": (
                    item["question_index"]
                ),

                "question_type": (
                    item["question_type"]
                ),

                "query": item["query"],

                "embedding_latency_ms": (
                    item["embedding_latency_ms"]
                ),

                "embedding_input_tokens": (
                    item["embedding_input_tokens"]
                ),

                "retrieval": {}
            }

            for top_k in BENCHMARK_TOP_K_VALUES:

                print(f"  Top-{top_k}:")

                reference_results, reference_latency = (
                    timed_search(
                        reference,
                        item["embedding"],
                        top_k
                    )
                )

                validate_results(
                    reference_results,
                    top_k,
                    record_lookup
                )

                retrieval_report = {
                    "reference_latency_ms": round(
                        reference_latency, 3
                    ),

                    "backends": {},

                    "pairwise_agreement": {}
                }

                backend_results = {}

                for backend_name, store in stores.items():

                    results, latency = timed_search(
                        store,
                        item["embedding"],
                        top_k
                    )

                    validate_results(
                        results,
                        top_k,
                        record_lookup
                    )

                    comparison = compare_results(
                        reference_results,
                        results,
                        top_k
                    )

                    comparison["search_latency_ms"] = (
                        round(latency, 3)
                    )

                    comparison["metadata_validation"] = (
                        "PASSED"
                    )

                    retrieval_report["backends"][
                        backend_name
                    ] = comparison

                    backend_results[
                        backend_name
                    ] = results

                    print(
                        f"    {backend_name}: "
                        f"agreement="
                        f"{comparison['reference_agreement']:.2%} | "
                        f"identical ranking="
                        f"{comparison['identical_ranking']} | "
                        f"latency={latency:.3f} ms"
                    )

                for first, second in combinations(
                    VECTOR_DATABASE_BACKENDS,
                    2
                ):

                    comparison = compare_results(
                        backend_results[first],
                        backend_results[second],
                        top_k
                    )

                    retrieval_report[
                        "pairwise_agreement"
                    ][f"{first}_vs_{second}"] = {
                        "agreement": (
                            comparison[
                                "reference_agreement"
                            ]
                        ),

                        "identical_ranking": (
                            comparison[
                                "identical_ranking"
                            ]
                        )
                    }

                query_report["retrieval"][
                    str(top_k)
                ] = retrieval_report

            report["queries"].append(
                query_report
            )

            save_report(report)

        print("\nCross-backend consistency summary:")

        for backend_name in VECTOR_DATABASE_BACKENDS:

            report["summary"][backend_name] = {}

            print(f"\n{backend_name}:")

            for top_k in BENCHMARK_TOP_K_VALUES:

                measurements = [
                    query["retrieval"][str(top_k)]
                    ["backends"][backend_name]

                    for query in report["queries"]
                ]

                summary = summarize_measurements(
                    measurements
                )

                report["summary"][backend_name][
                    str(top_k)
                ] = summary

                print(f"  Top-{top_k}:")

                print(
                    "    Queries:",
                    summary["queries"]
                )

                print(
                    "    Mean reference agreement: "
                    f"{summary['mean_reference_agreement']:.2%}"
                )

                print(
                    "    Minimum reference agreement: "
                    f"{summary['minimum_reference_agreement']:.2%}"
                )

                print(
                    "    Identical ranking rate: "
                    f"{summary['identical_ranking_rate']:.2%}"
                )

                print(
                    "    Mean search latency: "
                    f"{summary['mean_search_latency_ms']:.3f} ms"
                )

                print(
                    "    Median search latency: "
                    f"{summary['median_search_latency_ms']:.3f} ms"
                )

                print(
                    "    Maximum score error:",
                    summary["maximum_absolute_score_error"]
                )

        report["validation_status"] = "PASSED"

        save_report(report)

        print(
            "\nTotal validated questions:",
            len(report["queries"])
        )

        print(
            "Total query embedding tokens:",
            total_embedding_tokens
        )

        print(
            "\nReport saved:",
            RESULT_PATH
        )

        print(
            "\nCross-backend consistency "
            "validation PASSED"
        )

    except Exception as error:

        report["validation_status"] = "FAILED"

        report["error_type"] = type(
            error
        ).__name__

        save_report(report)

        raise

    finally:

        for backend_name, store in stores.items():

            store.close()

            print(
                f"{backend_name} connection closed"
            )

        if reference is not None:

            reference.close()

            print("Reference store closed")


if __name__ == "__main__":
    main()
