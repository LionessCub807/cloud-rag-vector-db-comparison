
import threading
import time

from datetime import datetime, timezone

import psutil


class ResourceMonitor:

    def __init__(self, interval_seconds=1.0):

        if interval_seconds <= 0:

            raise ValueError(
                "Sampling interval must be positive"
            )

        self.interval_seconds = interval_seconds

        self.process = psutil.Process()

        self.samples = []

        self._stop_event = threading.Event()

        self._thread = None

        self._start_time = None

        self._initial_network = None

    def _collect_sample(self):

        memory = psutil.virtual_memory()

        process_memory = self.process.memory_info()

        network = psutil.net_io_counters()

        return {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "elapsed_seconds": round(
                time.perf_counter()
                - self._start_time,
                3
            ),

            "system_cpu_percent": (
                psutil.cpu_percent(interval=None)
            ),

            "system_memory_percent": (
                memory.percent
            ),

            "available_memory_mib": round(
                memory.available / (1024 ** 2),
                3
            ),

            "process_cpu_percent": (
                self.process.cpu_percent(
                    interval=None
                )
            ),

            "process_memory_mib": round(
                process_memory.rss / (1024 ** 2),
                3
            ),

            "process_thread_count": (
                self.process.num_threads()
            ),

            "network_bytes_sent": (
                network.bytes_sent
                - self._initial_network.bytes_sent
            ),

            "network_bytes_received": (
                network.bytes_recv
                - self._initial_network.bytes_recv
            )
        }

    def _monitor_loop(self):

        while not self._stop_event.wait(
            self.interval_seconds
        ):

            self.samples.append(
                self._collect_sample()
            )

    def start(self):

        if self._thread is not None:

            raise RuntimeError(
                "Resource monitor is already running"
            )

        self.samples = []

        self._stop_event.clear()

        self._start_time = time.perf_counter()

        self._initial_network = (
            psutil.net_io_counters()
        )

        # Initialize non-blocking CPU measurements.
        psutil.cpu_percent(interval=None)

        self.process.cpu_percent(interval=None)

        self._thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True
        )

        self._thread.start()

    def stop(self):

        if self._thread is None:

            return

        self._stop_event.set()

        self._thread.join()

        self._thread = None

    def summary(self):

        if not self.samples:

            return {
                "sample_count": 0
            }

        sample_count = len(self.samples)

        return {
            "sample_count": sample_count,

            "sampling_interval_seconds": (
                self.interval_seconds
            ),

            "mean_system_cpu_percent": round(
                sum(
                    sample["system_cpu_percent"]
                    for sample in self.samples
                ) / sample_count,
                3
            ),

            "peak_system_cpu_percent": max(
                sample["system_cpu_percent"]
                for sample in self.samples
            ),

            "mean_process_cpu_percent": round(
                sum(
                    sample["process_cpu_percent"]
                    for sample in self.samples
                ) / sample_count,
                3
            ),

            "peak_process_cpu_percent": max(
                sample["process_cpu_percent"]
                for sample in self.samples
            ),

            "peak_system_memory_percent": max(
                sample["system_memory_percent"]
                for sample in self.samples
            ),

            "minimum_available_memory_mib": min(
                sample["available_memory_mib"]
                for sample in self.samples
            ),

            "peak_process_memory_mib": max(
                sample["process_memory_mib"]
                for sample in self.samples
            ),

            "peak_process_thread_count": max(
                sample["process_thread_count"]
                for sample in self.samples
            ),

            "network_bytes_sent": (
                self.samples[-1]["network_bytes_sent"]
            ),

            "network_bytes_received": (
                self.samples[-1]["network_bytes_received"]
            )
        }

    def __enter__(self):

        self.start()

        return self

    def __exit__(
        self,
        exception_type,
        exception_value,
        traceback
    ):

        self.stop()
