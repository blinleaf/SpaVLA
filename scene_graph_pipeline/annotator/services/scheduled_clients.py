"""Synchronous client proxies backed by the single-GPU inference queue."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
import threading
from typing import Dict, List

import requests

from annotator.services.single_gpu_scheduler import (
    GIB,
    SingleGpuInferenceScheduler,
)


class _RequestPreparationPool:
    """Bounded CPU stage shared by clients feeding the serialized GPU queue."""

    def __init__(self, max_workers: int):
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="model-request-prep",
        )
        self._lock = threading.Lock()
        self._closed = False

    def submit(self, function, *args) -> Future:
        with self._lock:
            if self._closed:
                raise RuntimeError("model request preparation pool is closed")
            return self._executor.submit(function, *args)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=False)


def _resolve_prepared(value):
    return value.result() if isinstance(value, Future) else value


class ScheduledDepthClient:
    def __init__(
        self,
        scheduler,
        backend,
        *,
        independent_batch=False,
        prepared_requests=False,
        max_batch_size=4,
        preparation_pool=None,
    ):
        self.scheduler = scheduler
        self.backend = backend
        self.backend_name = getattr(
            backend, "backend_name", type(backend).__name__,
        )
        self.independent_batch = bool(independent_batch)
        self.prepared_requests = bool(prepared_requests)
        self.max_batch_size = max(1, int(max_batch_size))
        self.preparation_pool = preparation_pool

    def _prepare_image(self, image):
        if self.preparation_pool is None:
            return self.backend.encode_image(image)
        return self.preparation_pool.submit(self.backend.encode_image, image)

    def close(self):
        if self.preparation_pool is not None:
            self.preparation_pool.close()

    def infer(
        self,
        image,
        resolution=504,
        return_vis=False,
        use_binary=True,
    ):
        payload = {
            "image": image,
            "resolution": resolution,
            "return_vis": return_vis,
            "use_binary": use_binary,
        }
        if self.prepared_requests:
            payload = {
                "encoded_image": self._prepare_image(image),
                "resolution": resolution,
                "return_vis": return_vis,
                "use_binary": use_binary,
            }
        result = self.scheduler.submit(
            "da3",
            "infer",
            payload,
            priority=10,
            estimated_peak_delta_bytes=8 * GIB,
            max_batch_size=(
                self.max_batch_size if self.independent_batch else 1
            ),
            timeout=self.backend.timeout + 30,
        )
        if self.prepared_requests:
            return self.backend.decode_result(result, use_binary=use_binary)
        return result

    def batch_infer(
        self,
        images,
        resolution=504,
        return_vis=False,
        use_binary=True,
    ):
        payload = {
            "images": images,
            "resolution": resolution,
            "return_vis": return_vis,
            "use_binary": use_binary,
        }
        if self.prepared_requests:
            payload = {
                "encoded_images": [
                    self._prepare_image(image) for image in images
                ],
                "resolution": resolution,
                "return_vis": return_vis,
                "use_binary": use_binary,
            }
        results = self.scheduler.submit(
            "da3",
            "batch_infer",
            payload,
            priority=10,
            estimated_peak_delta_bytes=min(12, 3 + len(images)) * GIB,
            timeout=self.backend.timeout * max(len(images), 1) + 30,
        )
        if self.prepared_requests:
            return self.backend.decode_results(
                results,
                use_binary=use_binary,
            )
        return results

    def infer_multi_view(self, *args, **kwargs):
        return self.scheduler.submit(
            "da3",
            "infer_multi_view",
            (args, kwargs),
            priority=10,
            estimated_peak_delta_bytes=12 * GIB,
            timeout=self.backend.timeout * max(len(args[0]), 1) + 30,
        )

    def health_check(self):
        return self.backend.health_check()

    def is_available(self):
        return self.backend.is_available()

    def memory_stats(self):
        return self.backend.memory_stats()

    def trim_cache(self):
        return self.backend.trim_cache()


class ScheduledGroundedSAM2Client:
    def __init__(
        self,
        scheduler,
        backend,
        *,
        prepared_grounding=False,
        max_batch_size=4,
        preparation_pool=None,
    ):
        self.scheduler = scheduler
        self.backend = backend
        self.backend_name = getattr(
            backend, "backend_name", type(backend).__name__,
        )
        self.prepare_grounding_images = bool(
            getattr(backend, "prepare_grounding_images", True)
        )
        self.prepared_grounding = bool(prepared_grounding)
        self.max_batch_size = max(1, int(max_batch_size))
        self.preparation_pool = preparation_pool
        # Some high-level recovery paths intentionally turn a failed optional
        # query into an empty result.  That is safe for a semantic miss, but a
        # socket/service failure must never be counted as a formal annotation
        # rejection.  Keep a monotonic execution-failure generation here so
        # the episode runner can detect even errors swallowed above this
        # client and mark the episode retryable.
        self._execution_failure_lock = threading.Lock()
        self._execution_failure_count = 0
        self._last_execution_failure = None

    def close(self):
        if self.preparation_pool is not None:
            self.preparation_pool.close()

    def _prepare_grounding(self, image):
        if not self.prepared_grounding:
            return None
        if self.preparation_pool is None:
            return self.backend.encode_grounding_image(image)
        return self.preparation_pool.submit(
            self.backend.encode_grounding_image,
            image,
        )

    def _submit(
        self,
        operation,
        payload,
        *,
        priority,
        estimated_gib,
        timeout=600,
        batch_key="default",
        max_batch_size=1,
    ):
        try:
            return self.scheduler.submit(
                "grounded_sam2",
                operation,
                payload,
                batch_key=batch_key,
                priority=priority,
                estimated_peak_delta_bytes=estimated_gib * GIB,
                max_batch_size=max_batch_size,
                timeout=timeout,
            )
        except Exception as exc:
            with self._execution_failure_lock:
                self._execution_failure_count += 1
                self._last_execution_failure = (
                    f"{operation}:{type(exc).__name__}: {exc}"
                )
            raise

    def execution_failure_token(self) -> int:
        """Return a generation token for episode-scoped failure accounting."""

        with self._execution_failure_lock:
            return int(self._execution_failure_count)

    def execution_failures_since(self, token: int) -> Dict[str, object]:
        """Describe model execution failures after ``token``.

        The client is shared by all in-flight episodes.  Therefore one service
        outage conservatively invalidates every episode overlapping it; this
        may retry a little extra work, but it cannot publish a graph assembled
        from missing model responses.
        """

        with self._execution_failure_lock:
            total = int(self._execution_failure_count)
            return {
                "count": max(0, total - int(token)),
                "total": total,
                "last_error": self._last_execution_failure,
            }

    def detect_and_segment(self, image, text_prompt, **kwargs):
        prepared = self._prepare_grounding(image)
        return self._submit(
            "detect_and_segment",
            (image, text_prompt, kwargs, prepared),
            priority=5,
            estimated_gib=8,
            max_batch_size=self.max_batch_size,
        )

    def detect_and_segment_batch(self, items: List[Dict]):
        if self.prepared_grounding:
            encoded_by_group = {}
            prepared_items = []
            for item_index, item in enumerate(items):
                item = dict(item)
                group_key = item.get("group_key", item_index)
                if group_key not in encoded_by_group:
                    encoded_by_group[group_key] = self._prepare_grounding(
                        item["image"]
                    )
                item["grounding_image_base64"] = encoded_by_group[group_key]
                prepared_items.append(item)
            items = prepared_items
        return self._submit(
            "detect_and_segment_batch",
            items,
            priority=5,
            estimated_gib=8,
        )

    def detect_and_segment_primary(self, image, text_prompt, **kwargs):
        return self._submit(
            "detect_and_segment_primary",
            (image, text_prompt, kwargs),
            priority=5,
            estimated_gib=8,
            max_batch_size=self.max_batch_size,
        )

    def detect_and_segment_batch_primary(self, items: List[Dict]):
        return self._submit(
            "detect_and_segment_batch_primary",
            items,
            priority=5,
            estimated_gib=8,
        )

    def segment_from_box_batch_primary(self, items: List[Dict]):
        """Schedule primary SAM box prompts on the segmentation GPU lane."""
        return self._submit(
            "segment_from_box_batch_primary",
            items,
            priority=5,
            estimated_gib=8,
        )

    def detect_only(self, image, text_prompt, **kwargs):
        prepared = self._prepare_grounding(image)
        return self._submit(
            "detect_only",
            (image, text_prompt, kwargs, prepared),
            priority=4,
            estimated_gib=4,
        )

    def detect_eef(self, image, **kwargs):
        prepared = self._prepare_grounding(image)
        return self._submit(
            "detect_eef",
            (image, kwargs, prepared),
            priority=2,
            estimated_gib=4,
        )

    def propagate_video_masks(self, frames, init_masks, init_frame_idx=0):
        return self._submit(
            "propagate_video_masks",
            (frames, init_masks, init_frame_idx),
            priority=7,
            estimated_gib=12,
            timeout=900,
        )

    def propagate_video_masks_multi_seed(
        self,
        frames,
        init_masks_by_frame,
    ):
        return self._submit(
            "propagate_video_masks_multi_seed",
            (frames, init_masks_by_frame),
            priority=7,
            estimated_gib=14,
            timeout=900,
        )

    def memory_stats(self):
        return self.backend.memory_stats()

    def trim_cache(self):
        return self.backend.trim_cache()

    def health_check(self):
        return self.backend.health_check()

    def provenance(self):
        provenance = getattr(self.backend, "provenance", None)
        if callable(provenance):
            return provenance()
        return {"configured_backend": self.backend_name}


class ScheduledCoTrackerClient:
    def __init__(self, scheduler, backend):
        self.scheduler = scheduler
        self.backend = backend

    def track(self, video, queries, **kwargs):
        # This value is the cold per-request *peak delta*, not the sum of the
        # service's historical peak and its already-resident CUDA allocation.
        # Production 4090 telemetry peaks below 20 GiB for the supported video
        # envelope.  Treating it as 22 GiB needlessly deadlocked whenever an
        # unrelated resident SAM replica occupied ~13 GiB, even though the
        # card still retained the configured 6 GiB safety reserve.
        return self.scheduler.submit(
            "cotracker",
            "track",
            (video, queries, kwargs),
            priority=1,
            estimated_peak_delta_bytes=20 * GIB,
            timeout=self.backend.timeout + 30,
        )

    def track_batch(self, videos, queries_list, **kwargs):
        return self.scheduler.submit(
            "cotracker",
            "track_batch",
            (videos, queries_list, kwargs),
            priority=1,
            estimated_peak_delta_bytes=24 * GIB,
            timeout=self.backend.timeout * max(len(videos), 1) + 30,
        )

    def health_check(self):
        return self.backend.health_check()

    def memory_stats(self):
        return self.backend.memory_stats()

    def trim_cache(self):
        return self.backend.trim_cache()


def register_model_clients(
    scheduler,
    *,
    depth_client,
    grounded_sam2_client,
    cotracker_client,
    grounding_url: str,
    model_batch_size: int = 4,
):
    """Register model calls on one scheduler or independent GPU lanes.

    ``scheduler`` remains backwards compatible with the original single-card
    deployment.  A mapping may instead provide ``depth``, ``segmentation``,
    and ``cotracker`` schedulers.  This is the production topology when the
    services live on separate physical GPUs: a long Grounded-SAM request no
    longer leaves DA3 and CoTracker idle, while every lane keeps its own NVML
    admission and OOM recovery policy.
    """

    if isinstance(scheduler, Mapping):
        missing = {
            name for name in ("depth", "segmentation", "cotracker")
            if name not in scheduler
        }
        if missing:
            raise ValueError(
                "scheduler mapping is missing lanes: "
                + ", ".join(sorted(missing))
            )
        depth_scheduler = scheduler["depth"]
        segmentation_scheduler = scheduler["segmentation"]
        cotracker_scheduler = scheduler["cotracker"]
    else:
        depth_scheduler = scheduler
        segmentation_scheduler = scheduler
        cotracker_scheduler = scheduler

    for lane_name, lane in (
        ("depth", depth_scheduler),
        ("segmentation", segmentation_scheduler),
        ("cotracker", cotracker_scheduler),
    ):
        if not isinstance(lane, SingleGpuInferenceScheduler):
            raise TypeError(
                f"{lane_name} scheduler must be a "
                "SingleGpuInferenceScheduler"
            )

    try:
        depth_health = depth_client.health_check()
    except Exception:
        depth_health = {}
    model_batch_size = max(1, min(int(model_batch_size), 4))
    depth_batch_size = model_batch_size
    if isinstance(depth_health, dict):
        depth_batch_size = min(
            depth_batch_size,
            max(1, int(depth_health.get("max_independent_batch_size", 4))),
        )
    independent_depth_batch = bool(
        isinstance(depth_health, dict)
        and depth_health.get("independent_batch")
        and depth_health.get("batch_semantics")
        == "independent_single_view_exact"
    )
    prepared_depth_requests = all(
        callable(getattr(depth_client, name, None))
        for name in (
            "encode_image",
            "infer_prepared",
            "batch_infer_prepared",
            "decode_result",
            "decode_results",
        )
    )
    prepared_grounding_requests = bool(
        getattr(grounded_sam2_client, "prepare_grounding_images", True)
    ) and callable(getattr(
        grounded_sam2_client, "encode_grounding_image", None,
    ))
    preparation_pool = (
        _RequestPreparationPool(max_workers=model_batch_size)
        if prepared_depth_requests or prepared_grounding_requests
        else None
    )

    def infer_one_depth(payload):
        if prepared_depth_requests:
            return depth_client.infer_prepared(
                _resolve_prepared(payload["encoded_image"]),
                resolution=payload["resolution"],
                return_vis=payload["return_vis"],
                use_binary=payload["use_binary"],
                decode=False,
            )
        return depth_client.infer(**payload)

    def infer_depth_batch(payloads):
        if len(payloads) == 1:
            return [infer_one_depth(payloads[0])]
        if not independent_depth_batch:
            return [infer_one_depth(payload) for payload in payloads]
        first = payloads[0]
        settings = ("resolution", "return_vis", "use_binary")
        if any(
            any(payload[key] != first[key] for key in settings)
            for payload in payloads[1:]
        ):
            return [infer_one_depth(payload) for payload in payloads]
        if prepared_depth_requests:
            return depth_client.batch_infer_prepared(
                encoded_images=[
                    _resolve_prepared(payload["encoded_image"])
                    for payload in payloads
                ],
                resolution=first["resolution"],
                return_vis=first["return_vis"],
                use_binary=first["use_binary"],
                decode=False,
            )
        return depth_client.batch_infer(
            images=[payload["image"] for payload in payloads],
            resolution=first["resolution"],
            return_vis=first["return_vis"],
            use_binary=first["use_binary"],
        )

    def infer_explicit_depth_batches(payloads):
        results = []
        for payload in payloads:
            if prepared_depth_requests:
                results.append(depth_client.batch_infer_prepared(
                    encoded_images=[
                        _resolve_prepared(value)
                        for value in payload["encoded_images"]
                    ],
                    resolution=payload["resolution"],
                    return_vis=payload["return_vis"],
                    use_binary=payload["use_binary"],
                    decode=False,
                ))
            else:
                results.append(depth_client.batch_infer(**payload))
        return results

    def call_detect_and_segment(image, prompt, kwargs, prepared):
        prepared = _resolve_prepared(prepared)
        if prepared is None:
            return grounded_sam2_client.detect_and_segment(
                image,
                prompt,
                **kwargs,
            )
        return grounded_sam2_client.detect_and_segment(
            image,
            prompt,
            grounding_image_base64=prepared,
            **kwargs,
        )

    def call_detect_only(image, prompt, kwargs, prepared):
        prepared = _resolve_prepared(prepared)
        if prepared is None:
            return grounded_sam2_client.detect_only(image, prompt, **kwargs)
        return grounded_sam2_client.detect_only(
            image,
            prompt,
            grounding_image_base64=prepared,
            **kwargs,
        )

    def call_detect_eef(image, kwargs, prepared):
        prepared = _resolve_prepared(prepared)
        if prepared is None:
            return grounded_sam2_client.detect_eef(image, **kwargs)
        return grounded_sam2_client.detect_eef(
            image,
            grounding_image_base64=prepared,
            **kwargs,
        )

    def detect_and_segment_batch(payloads):
        if len(payloads) == 1:
            image, prompt, kwargs, prepared = payloads[0]
            return [call_detect_and_segment(
                image,
                prompt,
                kwargs,
                prepared,
            )]
        items = []
        for task_index, (image, prompt, kwargs, prepared) in enumerate(payloads):
            item = {
                "image": image,
                "text_prompt": prompt,
                "grounding_image_base64": _resolve_prepared(prepared),
                **kwargs,
            }
            # Never let two episodes with the same frame index share a SAM
            # image embedding.  Only items from an explicit episode batch use
            # a common group key.
            item["group_key"] = f"scheduler_task_{task_index}"
            items.append(item)
        return grounded_sam2_client.detect_and_segment_batch(items)

    depth_scheduler.register_handler(
        "da3",
        "infer",
        infer_depth_batch,
    )
    depth_scheduler.register_handler(
        "da3",
        "batch_infer",
        infer_explicit_depth_batches,
    )
    depth_scheduler.register_handler(
        "da3",
        "infer_multi_view",
        lambda payloads: [
            depth_client.infer_multi_view(*args, **kwargs)
            for args, kwargs in payloads
        ],
    )
    segmentation_scheduler.register_handler(
        "grounded_sam2",
        "detect_and_segment",
        detect_and_segment_batch,
    )
    segmentation_scheduler.register_handler(
        "grounded_sam2",
        "detect_and_segment_batch",
        lambda payloads: [
            grounded_sam2_client.detect_and_segment_batch([
                {
                    **item,
                    "grounding_image_base64": _resolve_prepared(
                        item.get("grounding_image_base64")
                    ),
                }
                for item in items
            ])
            for items in payloads
        ],
    )
    segmentation_scheduler.register_handler(
        "grounded_sam2",
        "detect_and_segment_primary",
        lambda payloads: [
            grounded_sam2_client.detect_and_segment_primary(
                image, prompt, **kwargs,
            )
            for image, prompt, kwargs in payloads
        ],
    )
    segmentation_scheduler.register_handler(
        "grounded_sam2",
        "detect_and_segment_batch_primary",
        lambda payloads: [
            grounded_sam2_client.detect_and_segment_batch_primary(items)
            for items in payloads
        ],
    )
    segmentation_scheduler.register_handler(
        "grounded_sam2",
        "segment_from_box_batch_primary",
        lambda payloads: [
            (
                grounded_sam2_client.segment_from_box_batch_primary(items)
                if callable(getattr(
                    grounded_sam2_client,
                    "segment_from_box_batch_primary",
                    None,
                ))
                else grounded_sam2_client.segment_from_box_batch(items)
            )
            for items in payloads
        ],
    )
    segmentation_scheduler.register_handler(
        "grounded_sam2",
        "detect_only",
        lambda payloads: [
            call_detect_only(image, prompt, kwargs, prepared)
            for image, prompt, kwargs, prepared in payloads
        ],
    )
    segmentation_scheduler.register_handler(
        "grounded_sam2",
        "detect_eef",
        lambda payloads: [
            call_detect_eef(image, kwargs, prepared)
            for image, kwargs, prepared in payloads
        ],
    )
    segmentation_scheduler.register_handler(
        "grounded_sam2",
        "propagate_video_masks",
        lambda payloads: [
            grounded_sam2_client.propagate_video_masks(
                frames,
                masks,
                init_frame_idx,
            )
            for frames, masks, init_frame_idx in payloads
        ],
    )
    segmentation_scheduler.register_handler(
        "grounded_sam2",
        "propagate_video_masks_multi_seed",
        lambda payloads: [
            grounded_sam2_client.propagate_video_masks_multi_seed(
                frames,
                masks_by_frame,
            )
            for frames, masks_by_frame in payloads
        ],
    )
    cotracker_scheduler.register_handler(
        "cotracker",
        "track",
        lambda payloads: [
            cotracker_client.track(video, queries, **kwargs)
            for video, queries, kwargs in payloads
        ],
    )
    cotracker_scheduler.register_handler(
        "cotracker",
        "track_batch",
        lambda payloads: [
            cotracker_client.track_batch(videos, queries, **kwargs)
            for videos, queries, kwargs in payloads
        ],
    )

    depth_scheduler.register_trimmer("da3", depth_client.trim_cache)
    segmentation_scheduler.register_trimmer(
        "grounded_sam2", grounded_sam2_client.trim_cache,
    )
    cotracker_scheduler.register_trimmer(
        "cotracker", cotracker_client.trim_cache,
    )

    def trim_grounding():
        response = requests.post(
            f"{grounding_url.rstrip('/')}/trim_cache",
            timeout=30,
        )
        response.raise_for_status()

    segmentation_scheduler.register_trimmer("grounding_dino", trim_grounding)
    return (
        ScheduledDepthClient(
            depth_scheduler,
            depth_client,
            independent_batch=independent_depth_batch,
            prepared_requests=prepared_depth_requests,
            max_batch_size=depth_batch_size,
            preparation_pool=preparation_pool,
        ),
        ScheduledGroundedSAM2Client(
            segmentation_scheduler,
            grounded_sam2_client,
            prepared_grounding=prepared_grounding_requests,
            max_batch_size=model_batch_size,
            preparation_pool=preparation_pool,
        ),
        ScheduledCoTrackerClient(cotracker_scheduler, cotracker_client),
    )
