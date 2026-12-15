
import json
import logging
import math

from datetime import datetime, timezone

import boto3

from src.common.config import (
    AWS_REGION,
    CLOUDWATCH_NAMESPACE,
    ENABLE_CLOUDWATCH_METRICS,
    MONITORING_LOG_LEVEL
)


METRIC_DEFINITIONS = {
    "query_embedding_latency_ms": (
        "QueryEmbeddingLatency",
        "Milliseconds"
    ),

    "vector_search_latency_ms": (
        "VectorSearchLatency",
        "Milliseconds"
    ),

    "retrieval_latency_ms": (
        "RetrievalLatency",
        "Milliseconds"
    ),

    "context_construction_latency_ms": (
        "ContextConstructionLatency",
        "Milliseconds"
    ),

    "generation_latency_ms": (
        "GenerationLatency",
        "Milliseconds"
    ),

    "end_to_end_latency_ms": (
        "EndToEndLatency",
        "Milliseconds"
    ),

    "query_embedding_input_tokens": (
        "QueryEmbeddingInputTokens",
        "Count"
    ),

    "generation_input_tokens": (
        "GenerationInputTokens",
        "Count"
    ),

    "generation_output_tokens": (
        "GenerationOutputTokens",
        "Count"
    )
}


class MetricsPublisher:
    """Structured logging and optional CloudWatch metrics."""

    def __init__(
        self,
        enabled=ENABLE_CLOUDWATCH_METRICS,
        client=None
    ):

        self.enabled = enabled

        self.logger = logging.getLogger(
            "cloud_rag.monitoring"
        )

        self.logger.setLevel(
            MONITORING_LOG_LEVEL
        )

        if not self.logger.handlers:

            handler = logging.StreamHandler()

            handler.setFormatter(
                logging.Formatter("%(message)s")
            )

            self.logger.addHandler(handler)

        self.logger.propagate = False

        self.client = client

        if self.enabled and self.client is None:

            self.client = boto3.client(
                "cloudwatch",
                region_name=AWS_REGION
            )

    def publish(self, result: dict) -> bool:

        backend = result["backend"]

        metrics = result["metrics"]

        timestamp = datetime.now(timezone.utc)

        event = {
            "timestamp": timestamp.isoformat(),
            "event": "rag_query_completed",
            "backend": backend,
            "top_k": result["top_k"],
            "retrieved_chunks": result[
                "retrieved_chunks"
            ],
            "metrics": metrics
        }

        self.logger.info(
            json.dumps(event)
        )

        if not self.enabled:
            return True

        dimensions = [
            {
                "Name": "Backend",
                "Value": backend
            }
        ]

        metric_data = []

        for key, definition in (
            METRIC_DEFINITIONS.items()
        ):

            if key not in metrics:
                continue

            name, unit = definition

            value = float(metrics[key])

            if not math.isfinite(value):
                continue

            metric_data.append({
                "MetricName": name,
                "Dimensions": dimensions,
                "Timestamp": timestamp,
                "Value": value,
                "Unit": unit,
                "StorageResolution": 60
            })

        metric_data.append({
            "MetricName": "SuccessfulQueries",
            "Dimensions": dimensions,
            "Timestamp": timestamp,
            "Value": 1,
            "Unit": "Count"
        })

        try:

            self.client.put_metric_data(
                Namespace=CLOUDWATCH_NAMESPACE,
                MetricData=metric_data
            )

            return True

        except Exception as error:

            self.logger.warning(
                json.dumps({
                    "event": "metric_publish_failed",
                    "backend": backend,
                    "error_type": type(error).__name__
                })
            )

            return False
