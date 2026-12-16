
import json
import time

from datetime import datetime, timezone
from pathlib import Path

from src.backends.factory import create_vector_store

from src.common.config import (
    DATASET_NAME,
    DATASET_DOCUMENT_COUNT,
    DATASET_VECTOR_COUNT,
    EMBEDDING_DIMENSIONS,
    VECTOR_DATABASE_BACKENDS
)


RESULT_PATH = Path(
    "results/backend_population_validation.json"
)


def main():

    print(
        "Starting consolidated backend "
        "population validation\n"
    )

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset": DATASET_NAME,

        "expected_documents": DATASET_DOCUMENT_COUNT,

        "expected_vectors_per_backend": (
            DATASET_VECTOR_COUNT
        ),

        "embedding_dimensions": EMBEDDING_DIMENSIONS,

        "backends": {}
    }

    for backend_name in VECTOR_DATABASE_BACKENDS:

        print(f"\nValidating {backend_name}...")

        store = None

        backend_result = {
            "expected_vectors": DATASET_VECTOR_COUNT
        }

        try:

            connection_start = time.perf_counter()

            store = create_vector_store(
                backend_name
            )

            connection_duration = (
                time.perf_counter()
                - connection_start
            )

            count_start = time.perf_counter()

            actual_count = store.count()

            count_duration = (
                time.perf_counter()
                - count_start
            )

            passed = (
                actual_count == DATASET_VECTOR_COUNT
            )

            backend_result.update({
                "connection_status": "PASSED",

                "connection_duration_seconds": round(
                    connection_duration, 3
                ),

                "actual_vectors": actual_count,

                "count_duration_seconds": round(
                    count_duration, 3
                ),

                "population_percentage": round(
                    actual_count
                    / DATASET_VECTOR_COUNT
                    * 100,
                    2
                ),

                "status": (
                    "PASSED"
                    if passed
                    else "FAILED"
                )
            })

            print("Connection: True")

            print(
                "Expected vectors:",
                DATASET_VECTOR_COUNT
            )

            print(
                "Actual vectors:",
                actual_count
            )

            print(
                f"Connection duration: "
                f"{connection_duration:.3f} seconds"
            )

            print(
                f"Count duration: "
                f"{count_duration:.3f} seconds"
            )

            print(
                "Validation:",
                backend_result["status"]
            )

        except Exception as error:

            backend_result.update({
                "status": "FAILED",

                "error_type": type(error).__name__
            })

            print(
                "Validation: FAILED"
            )

            print(
                "Error type:",
                type(error).__name__
            )

        finally:

            if store is not None:

                store.close()

                print("Connection closed")

        report["backends"][
            backend_name
        ] = backend_result

    all_passed = all(
        result["status"] == "PASSED"
        for result in report["backends"].values()
    )

    report["total_expected_vectors"] = (
        DATASET_VECTOR_COUNT
        * len(VECTOR_DATABASE_BACKENDS)
    )

    report["total_verified_vectors"] = sum(
        result.get("actual_vectors", 0)
        for result in report["backends"].values()
    )

    report["validation_status"] = (
        "PASSED"
        if all_passed
        else "FAILED"
    )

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

    print("\nPopulation validation summary:")

    for backend_name, result in (
        report["backends"].items()
    ):

        print(
            f"  {backend_name}: "
            f"{result.get('actual_vectors', 'N/A')}"
            f"/{DATASET_VECTOR_COUNT} vectors | "
            f"{result['status']}"
        )

    print(
        "\nTotal expected vectors:",
        report["total_expected_vectors"]
    )

    print(
        "Total verified vectors:",
        report["total_verified_vectors"]
    )

    print(
        "\nReport saved:",
        RESULT_PATH
    )

    print(
        "\nBackend population validation",
        report["validation_status"]
    )

    if not all_passed:

        raise SystemExit(1)


if __name__ == "__main__":
    main()
