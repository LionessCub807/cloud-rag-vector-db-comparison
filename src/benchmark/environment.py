
import json
import os
import platform
import shutil
import subprocess
import sys

from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from src.common.config import (
    AWS_REGION,
    DATASET_NAME,
    DATASET_DOCUMENT_COUNT,
    DATASET_VECTOR_COUNT,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL_ID,
    GENERATION_MODEL_ID,
    VECTOR_DATABASE_BACKENDS,
    BENCHMARK_TOP_K_VALUES,
    BENCHMARK_CONCURRENCY_LEVELS,
    BENCHMARK_REPETITIONS,
    S3_VECTOR_REGION,
    VALKEY_REGION,
    PGVECTOR_REGION
)


RESULT_PATH = Path(
    "results/benchmark_environment.json"
)


def read_total_memory():

    with open("/proc/meminfo", "r") as file:

        for line in file:

            if line.startswith("MemTotal:"):

                memory_kib = int(
                    line.split()[1]
                )

                return round(
                    memory_kib / 1024,
                    2
                )

    return None


def get_os_release():

    return platform.freedesktop_os_release().get(
        "PRETTY_NAME",
        platform.system()
    )


def get_git_information():

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True
    ).strip()

    changes = subprocess.check_output(
        ["git", "status", "--porcelain"],
        text=True
    ).strip()

    return {
        "commit": commit,
        "working_tree_clean": not bool(changes)
    }


def main():

    print(
        "Capturing benchmark environment..."
    )

    disk = shutil.disk_usage("/")

    dependencies = [
        "boto3",
        "botocore",
        "numpy",
        "valkey",
        "psycopg",
        "psycopg-binary",
        "pgvector",
        "pytest"
    ]

    dependency_versions = {
        package: version(package)
        for package in dependencies
    }

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "git": get_git_information(),

        "client": {
            "provider": "AWS EC2",
            "configured_instance_type": "t3.micro",
            "configured_region": "us-east-2",
            "configured_availability_zone": "us-east-2c",
            "configured_cpu_credit_mode": "standard",

            "operating_system": get_os_release(),

            "kernel_version": platform.release(),

            "architecture": platform.machine(),

            "logical_cpu_count": os.cpu_count(),

            "total_memory_mib": read_total_memory(),

            "disk_total_gib": round(
                disk.total / (1024 ** 3),
                3
            ),

            "disk_available_gib": round(
                disk.free / (1024 ** 3),
                3
            )
        },

        "runtime": {
            "python_version": platform.python_version(),

            "python_implementation": (
                platform.python_implementation()
            ),

            "python_compiler": (
                platform.python_compiler()
            ),

            "virtual_environment": Path(
                sys.prefix
            ).name,

            "dependencies": dependency_versions
        },

        "dataset": {
            "name": DATASET_NAME,
            "documents": DATASET_DOCUMENT_COUNT,
            "vectors": DATASET_VECTOR_COUNT,
            "embedding_dimensions": EMBEDDING_DIMENSIONS
        },

        "models": {
            "embedding_model": EMBEDDING_MODEL_ID,
            "generation_model": GENERATION_MODEL_ID,
            "bedrock_region": AWS_REGION
        },

        "backend_regions": {
            "s3_vectors": S3_VECTOR_REGION,
            "valkey": VALKEY_REGION,
            "pgvector": PGVECTOR_REGION
        },

        "benchmark_configuration": {
            "backends": VECTOR_DATABASE_BACKENDS,

            "top_k_values": BENCHMARK_TOP_K_VALUES,

            "concurrency_levels": (
                BENCHMARK_CONCURRENCY_LEVELS
            ),

            "repetitions": BENCHMARK_REPETITIONS
        }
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

    print(
        json.dumps(
            report,
            indent=2
        )
    )

    print(
        "\nEnvironment report saved:",
        RESULT_PATH
    )

    print(
        "\nBenchmark environment capture PASSED"
    )


if __name__ == "__main__":
    main()
