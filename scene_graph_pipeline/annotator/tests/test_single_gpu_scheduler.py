"""Tests for the memory-aware single GPU scheduler."""

import threading
import time
import unittest

from annotator.scripts.run_scene_graph_v3_bridge_eval import (
    _parse_episode_indices,
)
from annotator.services.single_gpu_scheduler import (
    GIB,
    MemorySnapshot,
    SchedulerConfig,
    SingleGpuInferenceScheduler,
)


class _MemoryMonitor:
    def __init__(self, used=10 * GIB, total=46 * GIB):
        self.used = used
        self.total = total

    def snapshot(self):
        return MemorySnapshot(
            total_bytes=self.total,
            used_bytes=self.used,
            free_bytes=self.total - self.used,
            timestamp=time.monotonic(),
        )


class _IntermittentMemoryMonitor(_MemoryMonitor):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def snapshot(self):
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("temporary NVML failure")
        return super().snapshot()


class SingleGpuSchedulerTest(unittest.TestCase):
    def test_sparse_episode_selection_is_stable_and_deduplicated(self):
        self.assertEqual(
            _parse_episode_indices("699, 632,699, 660"),
            [699, 632, 660],
        )
        self.assertIsNone(_parse_episode_indices(None))
        with self.assertRaises(ValueError):
            _parse_episode_indices(" ")
        with self.assertRaises(ValueError):
            _parse_episode_indices("1,-2")

    def test_batches_compatible_tasks_and_preserves_results(self):
        calls = []
        scheduler = SingleGpuInferenceScheduler(
            SchedulerConfig(batch_wait_ms=20, max_wait_ms=30),
            memory_monitor=_MemoryMonitor(),
        )

        def handler(payloads):
            calls.append(list(payloads))
            return [value * 2 for value in payloads]

        scheduler.register_handler("grounding", "detect", handler)
        futures = [
            scheduler.submit_future(
                "grounding", "detect", value, max_batch_size=4,
            )
            for value in range(4)
        ]
        self.assertEqual([future.result(timeout=2) for future in futures],
                         [0, 2, 4, 6])
        scheduler.stop()
        self.assertEqual(calls, [[0, 1, 2, 3]])
        self.assertEqual(scheduler.stats()["tasks"], 4)

    def test_priority_orders_waiting_work(self):
        scheduler = SingleGpuInferenceScheduler(
            SchedulerConfig(batch_wait_ms=0),
            memory_monitor=_MemoryMonitor(),
        )
        order = []
        gate = threading.Event()

        def handler(payloads):
            if payloads == ["blocking"]:
                gate.wait(timeout=2)
            order.extend(payloads)
            return payloads

        scheduler.register_handler("sam2", "video", handler)
        first = scheduler.submit_future(
            "sam2", "video", "blocking", priority=10,
        )
        time.sleep(0.02)
        low = scheduler.submit_future("sam2", "video", "low", priority=20)
        high = scheduler.submit_future("sam2", "video", "high", priority=1)
        gate.set()
        self.assertEqual(first.result(timeout=2), "blocking")
        self.assertEqual(high.result(timeout=2), "high")
        self.assertEqual(low.result(timeout=2), "low")
        scheduler.stop()
        self.assertEqual(order, ["blocking", "high", "low"])

    def test_memory_admission_trims_before_dispatch(self):
        monitor = _MemoryMonitor(used=39 * GIB)
        scheduler = SingleGpuInferenceScheduler(
            SchedulerConfig(
                memory_limit_bytes=40 * GIB,
                memory_reserve_bytes=6 * GIB,
                memory_poll_ms=1,
                memory_wait_timeout_s=1,
            ),
            memory_monitor=monitor,
        )
        trims = []

        def trim():
            trims.append(True)
            monitor.used = 30 * GIB

        scheduler.register_trimmer("cotracker", trim)
        scheduler.register_handler("sam2", "video", lambda xs: xs)
        result = scheduler.submit(
            "sam2", "video", "ok",
            estimated_peak_delta_bytes=4 * GIB,
            timeout=2,
        )
        scheduler.stop()
        self.assertEqual(result, "ok")
        self.assertEqual(trims, [True])

    def test_oom_batch_is_split_and_retried(self):
        scheduler = SingleGpuInferenceScheduler(
            SchedulerConfig(batch_wait_ms=20, oom_retries=1),
            memory_monitor=_MemoryMonitor(),
        )
        calls = []

        def handler(payloads):
            calls.append(list(payloads))
            if len(payloads) > 1:
                raise RuntimeError("CUDA out of memory")
            return payloads

        scheduler.register_handler("da3", "infer", handler)
        futures = [
            scheduler.submit_future(
                "da3", "infer", value, max_batch_size=2,
            )
            for value in (1, 2)
        ]
        self.assertEqual([future.result(timeout=2) for future in futures],
                         [1, 2])
        scheduler.stop()
        self.assertEqual(calls[0], [1, 2])
        self.assertIn([1], calls)
        self.assertIn([2], calls)

    def test_reports_scheduler_phase_timings_and_monitor_backend(self):
        monitor = _MemoryMonitor()
        scheduler = SingleGpuInferenceScheduler(
            SchedulerConfig(batch_wait_ms=0),
            memory_monitor=monitor,
        )
        scheduler.register_handler("da3", "infer", lambda values: values)

        self.assertEqual(
            scheduler.submit("da3", "infer", "ok", timeout=2),
            "ok",
        )
        scheduler.stop()

        telemetry = scheduler.telemetry()
        self.assertEqual(len(telemetry), 1)
        self.assertGreaterEqual(telemetry[0]["batch_collect_s"], 0.0)
        self.assertGreaterEqual(telemetry[0]["admission_s"], 0.0)
        self.assertGreaterEqual(
            telemetry[0]["memory_after_sample_s"],
            0.0,
        )
        stats = scheduler.stats()
        self.assertEqual(stats["memory_monitor_backend"], "_MemoryMonitor")
        self.assertIn("admission_total_s", stats)

    def test_full_queue_applies_backpressure_instead_of_failing(self):
        scheduler = SingleGpuInferenceScheduler(
            SchedulerConfig(
                batch_wait_ms=0,
                max_queue_size=1,
                queue_put_timeout_s=1,
            ),
            memory_monitor=_MemoryMonitor(),
        )
        entered = threading.Event()
        release = threading.Event()

        def handler(values):
            if values == ["blocking"]:
                entered.set()
                release.wait(timeout=2)
            return values

        scheduler.register_handler("sam2", "video", handler)
        first = scheduler.submit_future("sam2", "video", "blocking")
        self.assertTrue(entered.wait(timeout=1))
        second = scheduler.submit_future("sam2", "video", "queued")
        submitted = []

        def submit_third():
            submitted.append(
                scheduler.submit_future("sam2", "video", "backpressured")
            )

        producer = threading.Thread(target=submit_third)
        producer.start()
        time.sleep(0.02)
        self.assertTrue(producer.is_alive())
        release.set()
        producer.join(timeout=1)

        self.assertEqual(first.result(timeout=1), "blocking")
        self.assertEqual(second.result(timeout=1), "queued")
        self.assertEqual(submitted[0].result(timeout=1), "backpressured")
        scheduler.stop()

    def test_post_dispatch_monitor_failure_does_not_kill_worker(self):
        scheduler = SingleGpuInferenceScheduler(
            SchedulerConfig(batch_wait_ms=0),
            memory_monitor=_IntermittentMemoryMonitor(),
        )
        scheduler.register_handler("da3", "infer", lambda values: values)

        self.assertEqual(
            scheduler.submit("da3", "infer", "first", timeout=2),
            "first",
        )
        self.assertEqual(
            scheduler.submit("da3", "infer", "second", timeout=2),
            "second",
        )
        scheduler.stop()

        telemetry = scheduler.telemetry()
        self.assertEqual(len(telemetry), 2)
        self.assertIsNone(telemetry[0]["memory_after_bytes"])
        self.assertIsNotNone(telemetry[1]["memory_after_bytes"])

    def test_handoff_window_resynchronizes_an_aged_partial_cohort(self):
        scheduler = SingleGpuInferenceScheduler(
            SchedulerConfig(
                batch_wait_ms=2,
                handoff_wait_ms=30,
                max_wait_ms=5,
            ),
            memory_monitor=_MemoryMonitor(),
        )
        entered = threading.Event()
        release = threading.Event()
        batches = []

        def blocker(values):
            entered.set()
            release.wait(timeout=2)
            return values

        def batched(values):
            batches.append(list(values))
            return values

        scheduler.register_handler("control", "block", blocker)
        scheduler.register_handler("da3", "infer", batched)
        first = scheduler.submit_future("control", "block", "release")
        self.assertTrue(entered.wait(timeout=1))
        aged = scheduler.submit_future(
            "da3", "infer", 0, max_batch_size=4,
        )
        time.sleep(0.02)

        siblings = []

        def awaken_and_submit():
            first.result(timeout=1)
            siblings.extend([
                scheduler.submit_future(
                    "da3", "infer", value, max_batch_size=4,
                )
                for value in (1, 2, 3)
            ])

        producer = threading.Thread(target=awaken_and_submit)
        producer.start()
        release.set()
        producer.join(timeout=1)
        self.assertEqual(aged.result(timeout=1), 0)
        self.assertEqual(
            [future.result(timeout=1) for future in siblings],
            [1, 2, 3],
        )
        scheduler.stop()
        self.assertEqual(batches, [[0, 1, 2, 3]])


if __name__ == "__main__":
    unittest.main()
