
from unittest.mock import Mock

from src.monitoring.metrics import MetricsPublisher

from src.common.config import CLOUDWATCH_NAMESPACE


def sample_result():

    return {
        "backend": "in_memory",
        "top_k": 5,
        "retrieved_chunks": 5,

        "metrics": {
            "vector_search_latency_ms": 134.564,
            "end_to_end_latency_ms": 1259.967,
            "generation_input_tokens": 3351,
            "generation_output_tokens": 108
        }
    }


def test_disabled_monitoring():

    client = Mock()

    publisher = MetricsPublisher(
        enabled=False,
        client=client
    )

    assert publisher.publish(
        sample_result()
    ) is True

    client.put_metric_data.assert_not_called()


def test_cloudwatch_metric_publishing():

    client = Mock()

    publisher = MetricsPublisher(
        enabled=True,
        client=client
    )

    assert publisher.publish(
        sample_result()
    ) is True

    client.put_metric_data.assert_called_once()

    arguments = (
        client.put_metric_data.call_args.kwargs
    )

    assert (
        arguments["Namespace"]
        == CLOUDWATCH_NAMESPACE
    )

    names = {
        item["MetricName"]
        for item in arguments["MetricData"]
    }

    assert "VectorSearchLatency" in names
    assert "EndToEndLatency" in names
    assert "SuccessfulQueries" in names


def test_backend_dimension():

    client = Mock()

    publisher = MetricsPublisher(
        enabled=True,
        client=client
    )

    publisher.publish(
        sample_result()
    )

    arguments = (
        client.put_metric_data.call_args.kwargs
    )

    for metric in arguments["MetricData"]:

        assert metric["Dimensions"] == [
            {
                "Name": "Backend",
                "Value": "in_memory"
            }
        ]


def test_monitoring_failure():

    client = Mock()

    client.put_metric_data.side_effect = (
        RuntimeError("Simulated AWS error")
    )

    publisher = MetricsPublisher(
        enabled=True,
        client=client
    )

    assert publisher.publish(
        sample_result()
    ) is False
