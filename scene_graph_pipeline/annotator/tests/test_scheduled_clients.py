"""Tests for model-specific dynamic batching through the GPU scheduler."""

import threading
import unittest

from annotator.services.scheduled_clients import register_model_clients
from annotator.services.single_gpu_scheduler import (
    MemorySnapshot,
    SchedulerConfig,
    SingleGpuInferenceScheduler,
)


class _MemoryMonitor:
    def snapshot(self):
        return MemorySnapshot(
            total_bytes=48 * 1024 ** 3,
            used_bytes=8 * 1024 ** 3,
            free_bytes=40 * 1024 ** 3,
            timestamp=0.0,
        )


class _ResidentServiceMemoryMonitor:
    """4090-like lane with other model weights already resident."""

    def snapshot(self):
        return MemorySnapshot(
            total_bytes=45 * 1024 ** 3,
            used_bytes=19 * 1024 ** 3,
            free_bytes=26 * 1024 ** 3,
            timestamp=0.0,
        )


class _Depth:
    timeout = 5

    def __init__(self, *, independent_batch=True):
        self.batch_sizes = []
        self.infer_calls = []
        self.independent_batch = independent_batch

    def health_check(self):
        return {
            "independent_batch": self.independent_batch,
            "batch_semantics": "independent_single_view_exact",
        }

    def infer(self, **payload):
        self.infer_calls.append(payload["image"])
        return payload["image"]

    def batch_infer(self, images, **kwargs):
        del kwargs
        self.batch_sizes.append(len(images))
        return list(images)

    def infer_multi_view(self, *args, **kwargs):
        return args, kwargs

    def trim_cache(self):
        return None


class _PreparedDepth(_Depth):
    def __init__(self):
        super().__init__(independent_batch=True)
        self.encode_threads = []
        self.request_threads = []
        self.prepared_batch_sizes = []
        self.decode_threads = []

    def encode_image(self, image):
        self.encode_threads.append(threading.current_thread().name)
        return f"encoded:{image}"

    def infer_prepared(self, encoded_image, *, decode, **kwargs):
        del kwargs
        self.assert_raw(decode)
        self.request_threads.append(threading.current_thread().name)
        return {"value": encoded_image}

    def batch_infer_prepared(self, encoded_images, *, decode, **kwargs):
        del kwargs
        self.assert_raw(decode)
        self.request_threads.append(threading.current_thread().name)
        self.prepared_batch_sizes.append(len(encoded_images))
        return [{"value": value} for value in encoded_images]

    @staticmethod
    def assert_raw(decode):
        if decode:
            raise AssertionError("response decode must run outside scheduler")

    def decode_result(self, result, *, use_binary):
        del use_binary
        self.decode_threads.append(threading.current_thread().name)
        return result["value"].removeprefix("encoded:")

    def decode_results(self, results, *, use_binary):
        return [
            self.decode_result(result, use_binary=use_binary)
            for result in results
        ]


class _Grounded:
    def __init__(self):
        self.batch_sizes = []

    def detect_and_segment(self, image, prompt, **kwargs):
        del prompt, kwargs
        return image

    def detect_and_segment_batch(self, items):
        self.batch_sizes.append(len(items))
        return [item["image"] for item in items]

    def segment_from_box_batch(self, items):
        return [
            (item["image"], tuple(item["box_xyxy"])) for item in items
        ]

    def detect_only(self, image, prompt, **kwargs):
        return image, prompt, kwargs

    def detect_eef(self, image, **kwargs):
        return image, kwargs

    def propagate_video_masks(self, frames, masks, init_frame_idx):
        return frames, masks, init_frame_idx

    def propagate_video_masks_multi_seed(self, frames, masks):
        return frames, masks

    def trim_cache(self):
        return None


class _PreparedGrounded(_Grounded):
    def __init__(self):
        super().__init__()
        self.encoded = []
        self.prepared_fields = []

    def encode_grounding_image(self, image):
        self.encoded.append(image)
        return f"png:{image}"

    def detect_and_segment_batch(self, items):
        self.prepared_fields.append([
            item.get("grounding_image_base64") for item in items
        ])
        return super().detect_and_segment_batch(items)


class _BlockingGrounded(_Grounded):
    def __init__(self):
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def detect_and_segment(self, image, prompt, **kwargs):
        del prompt, kwargs
        self.started.set()
        if not self.release.wait(timeout=2):
            raise TimeoutError("test did not release segmentation request")
        return image


class _FailingGrounded(_Grounded):
    def detect_and_segment(self, image, prompt, **kwargs):
        del image, prompt, kwargs
        raise ConnectionRefusedError("segmentation socket is unavailable")


class _CoTracker:
    timeout = 5

    def track(self, video, queries, **kwargs):
        return video, queries, kwargs

    def track_batch(self, videos, queries, **kwargs):
        return videos, queries, kwargs

    def trim_cache(self):
        return None


class ScheduledClientsTest(unittest.TestCase):
    def test_segmentation_execution_failure_generation_is_observable(self):
        scheduler = SingleGpuInferenceScheduler(
            SchedulerConfig(batch_wait_ms=0),
            memory_monitor=_MemoryMonitor(),
        )
        _, grounded, _ = register_model_clients(
            scheduler,
            depth_client=_Depth(),
            grounded_sam2_client=_FailingGrounded(),
            cotracker_client=_CoTracker(),
            grounding_url="http://unused",
        )
        token = grounded.execution_failure_token()
        with self.assertRaises(ConnectionRefusedError):
            grounded.detect_and_segment("image", "cup")
        report = grounded.execution_failures_since(token)
        self.assertEqual(report["count"], 1)
        self.assertEqual(report["total"], 1)
        self.assertIn("detect_and_segment", report["last_error"])
        self.assertIn("ConnectionRefusedError", report["last_error"])
        scheduler.stop()
        grounded.close()

    def test_cotracker_delta_preserves_reserve_with_resident_services(self):
        scheduler = SingleGpuInferenceScheduler(
            SchedulerConfig(
                batch_wait_ms=0,
                memory_limit_bytes=40 * 1024 ** 3,
                memory_reserve_bytes=6 * 1024 ** 3,
                memory_wait_timeout_s=0.01,
            ),
            memory_monitor=_ResidentServiceMemoryMonitor(),
        )
        _, _, tracker = register_model_clients(
            scheduler,
            depth_client=_Depth(),
            grounded_sam2_client=_Grounded(),
            cotracker_client=_CoTracker(),
            grounding_url="http://unused",
        )
        self.assertEqual(
            tracker.track("video", "queries"),
            ("video", "queries", {}),
        )
        row = scheduler.telemetry()[0]
        self.assertEqual(row["memory_before_bytes"], 19 * 1024 ** 3)
        scheduler.stop()

    def test_independent_gpu_lanes_remove_cross_model_head_of_line_blocking(self):
        schedulers = {
            name: SingleGpuInferenceScheduler(
                SchedulerConfig(
                    batch_wait_ms=0,
                    lane_name=name,
                    gpu_index=index,
                ),
                memory_monitor=_MemoryMonitor(),
            )
            for index, name in enumerate(
                ("depth", "segmentation", "cotracker")
            )
        }
        grounded = _BlockingGrounded()
        scheduled_depth, scheduled_grounded, scheduled_tracker = (
            register_model_clients(
                schedulers,
                depth_client=_Depth(),
                grounded_sam2_client=grounded,
                cotracker_client=_CoTracker(),
                grounding_url="http://unused",
            )
        )
        segmentation_result = []
        segmentation_thread = threading.Thread(
            target=lambda: segmentation_result.append(
                scheduled_grounded.detect_and_segment("mask", "cup")
            ),
        )
        segmentation_thread.start()
        self.assertTrue(grounded.started.wait(timeout=1))

        # DA3 and CoTracker must finish while the segmentation lane is still
        # blocked.  This is the idle-gap regression the multi-GPU topology
        # fixes in production.
        self.assertEqual(scheduled_depth.infer("depth"), "depth")
        self.assertEqual(
            scheduled_tracker.track("video", "queries"),
            ("video", "queries", {}),
        )
        self.assertTrue(segmentation_thread.is_alive())

        grounded.release.set()
        segmentation_thread.join(timeout=2)
        self.assertFalse(segmentation_thread.is_alive())
        self.assertEqual(segmentation_result, ["mask"])

        for lane in schedulers.values():
            lane.stop()
        scheduled_depth.close()
        scheduled_grounded.close()
        self.assertEqual(
            schedulers["depth"].telemetry()[0]["service"], "da3",
        )
        self.assertEqual(
            schedulers["segmentation"].telemetry()[0]["service"],
            "grounded_sam2",
        )
        self.assertEqual(
            schedulers["cotracker"].telemetry()[0]["service"], "cotracker",
        )

    def test_cross_episode_depth_requests_form_a_real_model_batch(self):
        scheduler = SingleGpuInferenceScheduler(
            SchedulerConfig(batch_wait_ms=30, max_wait_ms=50),
            memory_monitor=_MemoryMonitor(),
        )
        depth = _Depth()
        grounded = _Grounded()
        scheduled_depth, _, _ = register_model_clients(
            scheduler,
            depth_client=depth,
            grounded_sam2_client=grounded,
            cotracker_client=_CoTracker(),
            grounding_url="http://unused",
        )
        barrier = threading.Barrier(3)
        results = [None] * 3

        def call(index):
            barrier.wait()
            results[index] = scheduled_depth.infer(index)

        threads = [
            threading.Thread(target=call, args=(index,))
            for index in range(3)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        scheduler.stop()
        scheduled_depth.close()

        self.assertEqual(results, [0, 1, 2])
        self.assertEqual(depth.batch_sizes, [3])
        self.assertEqual(scheduler.stats()["tasks"], 3)
        self.assertEqual(scheduler.stats()["batches"], 1)

    def test_legacy_depth_service_never_cross_episode_batches(self):
        scheduler = SingleGpuInferenceScheduler(
            SchedulerConfig(batch_wait_ms=30, max_wait_ms=50),
            memory_monitor=_MemoryMonitor(),
        )
        depth = _Depth(independent_batch=False)
        scheduled_depth, _, _ = register_model_clients(
            scheduler,
            depth_client=depth,
            grounded_sam2_client=_Grounded(),
            cotracker_client=_CoTracker(),
            grounding_url="http://unused",
        )
        barrier = threading.Barrier(3)
        results = [None] * 3

        def call(index):
            barrier.wait()
            results[index] = scheduled_depth.infer(index)

        threads = [
            threading.Thread(target=call, args=(index,))
            for index in range(3)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        scheduler.stop()
        scheduled_depth.close()

        self.assertEqual(results, [0, 1, 2])
        self.assertEqual(sorted(depth.infer_calls), [0, 1, 2])
        self.assertEqual(depth.batch_sizes, [])
        self.assertEqual(scheduler.stats()["tasks"], 3)
        self.assertEqual(scheduler.stats()["batches"], 3)

    def test_prepares_and_decodes_depth_outside_scheduler_thread(self):
        scheduler = SingleGpuInferenceScheduler(
            SchedulerConfig(batch_wait_ms=30, max_wait_ms=50),
            memory_monitor=_MemoryMonitor(),
        )
        depth = _PreparedDepth()
        scheduled_depth, _, _ = register_model_clients(
            scheduler,
            depth_client=depth,
            grounded_sam2_client=_Grounded(),
            cotracker_client=_CoTracker(),
            grounding_url="http://unused",
        )
        barrier = threading.Barrier(3)
        results = [None] * 3

        def call(index):
            barrier.wait()
            results[index] = scheduled_depth.infer(str(index))

        threads = [
            threading.Thread(
                target=call,
                args=(index,),
                name=f"episode-{index}",
            )
            for index in range(3)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        scheduler.stop()
        scheduled_depth.close()

        self.assertEqual(results, ["0", "1", "2"])
        self.assertEqual(depth.prepared_batch_sizes, [3])
        self.assertTrue(all(name.startswith("model-request-prep")
                            for name in depth.encode_threads))
        self.assertTrue(all(name == "single-gpu-inference-scheduler"
                            for name in depth.request_threads))
        self.assertTrue(all(name.startswith("episode-")
                            for name in depth.decode_threads))

    def test_prepares_each_explicit_grounding_group_once(self):
        scheduler = SingleGpuInferenceScheduler(
            SchedulerConfig(batch_wait_ms=0),
            memory_monitor=_MemoryMonitor(),
        )
        grounded = _PreparedGrounded()
        _, scheduled_grounded, _ = register_model_clients(
            scheduler,
            depth_client=_Depth(),
            grounded_sam2_client=grounded,
            cotracker_client=_CoTracker(),
            grounding_url="http://unused",
        )
        items = [
            {"image": "frame0", "text_prompt": "cup", "group_key": 0},
            {"image": "frame0", "text_prompt": "bowl", "group_key": 0},
            {"image": "frame1", "text_prompt": "cup", "group_key": 1},
        ]

        results = scheduled_grounded.detect_and_segment_batch(items)
        scheduler.stop()
        scheduled_grounded.close()

        self.assertEqual(results, ["frame0", "frame0", "frame1"])
        self.assertCountEqual(grounded.encoded, ["frame0", "frame1"])
        self.assertEqual(
            grounded.prepared_fields,
            [["png:frame0", "png:frame0", "png:frame1"]],
        )

    def test_primary_box_prompts_stay_on_scheduled_segmentation_lane(self):
        scheduler = SingleGpuInferenceScheduler(
            SchedulerConfig(batch_wait_ms=0),
            memory_monitor=_MemoryMonitor(),
        )
        grounded = _Grounded()
        _, scheduled_grounded, _ = register_model_clients(
            scheduler,
            depth_client=_Depth(),
            grounded_sam2_client=grounded,
            cotracker_client=_CoTracker(),
            grounding_url="http://unused",
        )

        result = scheduled_grounded.segment_from_box_batch_primary([
            {"image": "frame", "box_xyxy": [1, 2, 3, 4]},
        ])
        scheduler.stop()
        scheduled_grounded.close()

        self.assertEqual(result, [("frame", (1, 2, 3, 4))])


if __name__ == "__main__":
    unittest.main()
