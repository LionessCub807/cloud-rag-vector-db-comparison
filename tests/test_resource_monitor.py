
import time

import pytest

from src.benchmark.resource_monitor import (
    ResourceMonitor
)


def test_invalid_sampling_interval():

    with pytest.raises(ValueError):

        ResourceMonitor(
            interval_seconds=0
        )


def test_empty_summary():

    monitor = ResourceMonitor()

    assert monitor.summary() == {
        "sample_count": 0
    }


def test_resource_sampling():

    monitor = ResourceMonitor(
        interval_seconds=0.05
    )

    with monitor:

        time.sleep(0.25)

    assert len(monitor.samples) >= 1

    sample = monitor.samples[0]

    assert "system_cpu_percent" in sample

    assert "system_memory_percent" in sample

    assert "process_memory_mib" in sample

    assert "network_bytes_sent" in sample

    assert sample["process_memory_mib"] > 0

    assert sample["available_memory_mib"] >= 0


def test_resource_summary():

    monitor = ResourceMonitor(
        interval_seconds=0.05
    )

    with monitor:

        time.sleep(0.25)

    summary = monitor.summary()

    assert summary["sample_count"] >= 1

    assert (
        summary["peak_system_cpu_percent"]
        >= summary["mean_system_cpu_percent"]
    )

    assert summary["peak_process_memory_mib"] > 0

    assert summary["network_bytes_sent"] >= 0

    assert summary["network_bytes_received"] >= 0


def test_duplicate_start():

    monitor = ResourceMonitor(
        interval_seconds=0.05
    )

    monitor.start()

    try:

        with pytest.raises(RuntimeError):

            monitor.start()

    finally:

        monitor.stop()


def test_monitor_restart():

    monitor = ResourceMonitor(
        interval_seconds=0.05
    )

    with monitor:

        time.sleep(0.15)

    with monitor:

        time.sleep(0.15)

    assert monitor.summary()["sample_count"] >= 1


def test_stop_before_start():

    monitor = ResourceMonitor()

    monitor.stop()

    assert monitor.summary()["sample_count"] == 0
