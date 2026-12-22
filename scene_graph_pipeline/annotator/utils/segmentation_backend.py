"""Stable primary/fallback routing for interchangeable segmentation models."""

from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
import logging
import math
import threading
import time
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image


class ResilientSegmentationClient:
    """Route to a primary backend with bounded cache and circuit breaker."""

    def __init__(
        self,
        primary,
        fallback=None,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
        cache_entries: int = 32,
        min_video_coverage: float = 0.10,
        quality_failure_threshold: int = 1,
        prefer_fallback_for_video: bool = False,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(1.0, float(cooldown_seconds))
        self.cache_entries = max(0, int(cache_entries))
        self.min_video_coverage = float(np.clip(min_video_coverage, 0.0, 1.0))
        self.quality_failure_threshold = max(1, int(quality_failure_threshold))
        self.prefer_fallback_for_video = bool(prefer_fallback_for_video)
        self.logger = logger or logging.getLogger(__name__)
        self.backend_name = (
            f"{getattr(primary, 'backend_name', type(primary).__name__)}"
            + (
                f"+{getattr(fallback, 'backend_name', type(fallback).__name__)}_fallback"
                if fallback is not None else ""
            )
        )
        self.prepare_grounding_images = bool(
            getattr(primary, "prepare_grounding_images", False)
        )
        self._lock = threading.RLock()
        self._cache: OrderedDict = OrderedDict()
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0
        self._primary_calls = 0
        self._fallback_calls = 0
        self._cache_hits = 0
        self._last_backend = None
        self._last_error = None
        self._quality_fallback_calls = 0
        self._empty_detection_fallback_calls = 0
        self._empty_detection_fallback_items = 0
        self._consecutive_quality_failures = 0
        self._video_circuit_open_until = 0.0
        self._last_video_quality = None

    @staticmethod
    def encode_grounding_image(image):
        from annotator.utils.grounded_sam2_client import GroundedSAM2Client

        return GroundedSAM2Client.encode_grounding_image(image)

    @staticmethod
    def _image_digest(image) -> str:
        array = np.asarray(image if not isinstance(image, Image.Image) else image)
        contiguous = np.ascontiguousarray(array)
        digest = hashlib.blake2b(digest_size=16)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(memoryview(contiguous).cast("B"))
        return digest.hexdigest()

    def _cache_key(self, method: str, image, prompt: str, kwargs: Dict[str, Any]):
        relevant = tuple(sorted(
            (key, repr(value)) for key, value in kwargs.items()
            if key not in {"grounding_image_base64"}
        ))
        return method, self._image_digest(image), str(prompt), relevant

    def _cached_detection(self, method, image, prompt, kwargs):
        key = self._cache_key(method, image, prompt, kwargs)
        with self._lock:
            if key in self._cache:
                self._cache_hits += 1
                value = self._cache.pop(key)
                self._cache[key] = value
                return copy.deepcopy(value)
        value = self._call(method, image, prompt, **kwargs)
        if method == "detect_and_segment":
            value = self._fallback_empty_detection(
                method,
                value,
                image,
                prompt,
                **kwargs,
            )
        if self.cache_entries:
            with self._lock:
                self._cache[key] = copy.deepcopy(value)
                while len(self._cache) > self.cache_entries:
                    self._cache.popitem(last=False)
        return value

    def _call(self, method: str, *args, **kwargs):
        now = time.monotonic()
        with self._lock:
            primary_allowed = now >= self._circuit_open_until
        if primary_allowed:
            try:
                value = getattr(self.primary, method)(*args, **kwargs)
                with self._lock:
                    self._primary_calls += 1
                    self._consecutive_failures = 0
                    self._last_backend = getattr(
                        self.primary, "backend_name", type(self.primary).__name__,
                    )
                    self._last_error = None
                return value
            except Exception as exc:
                with self._lock:
                    self._primary_calls += 1
                    self._consecutive_failures += 1
                    self._last_error = f"{type(exc).__name__}:{exc}"
                    if self._consecutive_failures >= self.failure_threshold:
                        self._circuit_open_until = now + self.cooldown_seconds
                if self.fallback is None:
                    raise
                self.logger.warning(
                    "Segmentation backend %s failed; using fallback: %s",
                    getattr(self.primary, "backend_name", type(self.primary).__name__),
                    exc,
                )
        elif self.fallback is None:
            raise RuntimeError("segmentation circuit open and no fallback configured")

        value = getattr(self.fallback, method)(*args, **kwargs)
        with self._lock:
            self._fallback_calls += 1
            self._last_backend = getattr(
                self.fallback, "backend_name", type(self.fallback).__name__,
            )
        return value

    def detect_and_segment(self, image, text_prompt, **kwargs):
        return self._cached_detection(
            "detect_and_segment", image, text_prompt, kwargs,
        )

    def detect_and_segment_primary(self, image, text_prompt, **kwargs):
        """Call the configured primary without an empty-result fallback."""
        return self.primary.detect_and_segment(image, text_prompt, **kwargs)

    def detect_only(self, image, text_prompt, **kwargs):
        return self._cached_detection("detect_only", image, text_prompt, kwargs)

    def detect_eef(self, image, **kwargs):
        value = self._call("detect_eef", image, **kwargs)
        if value is not None:
            return value
        return self._fallback_empty_detection(
            "detect_eef",
            value,
            image,
            **kwargs,
        )

    def detect_and_segment_batch(self, items):
        values = self._call("detect_and_segment_batch", items)
        if self.fallback is None:
            return values
        primary_name = getattr(
            self.primary, "backend_name", type(self.primary).__name__,
        )
        with self._lock:
            came_from_primary = self._last_backend == primary_name
        if not came_from_primary:
            return values
        empty_indices = [
            index for index, value in enumerate(values)
            if self._empty_detection(value)
        ]
        if not empty_indices:
            return values

        fallback_method = getattr(
            self.fallback, "detect_and_segment_batch", None,
        )
        fallback_items = [items[index] for index in empty_indices]
        if callable(fallback_method):
            replacements = fallback_method(fallback_items)
        else:
            replacements = [
                self.fallback.detect_and_segment(
                    item["image"],
                    item["text_prompt"],
                    **{
                        key: value
                        for key, value in item.items()
                        if key not in {"image", "text_prompt", "group_key"}
                    },
                )
                for item in fallback_items
            ]
        if len(replacements) != len(empty_indices):
            raise RuntimeError(
                "segmentation fallback returned "
                f"{len(replacements)} results for {len(empty_indices)} items"
            )
        output = list(values)
        fallback_name = getattr(
            self.fallback, "backend_name", type(self.fallback).__name__,
        )
        for index, replacement in zip(empty_indices, replacements):
            if isinstance(replacement, dict):
                replacement = copy.deepcopy(replacement)
                replacement["detection_quality_gate"] = {
                    "reason": "primary_empty_detection",
                    "primary_backend": primary_name,
                    "fallback_backend": fallback_name,
                }
            output[index] = replacement
        with self._lock:
            self._fallback_calls += 1
            self._empty_detection_fallback_calls += 1
            self._empty_detection_fallback_items += len(empty_indices)
            self._last_backend = fallback_name
        self.logger.info(
            "Segmentation detection gate rerouted %d/%d empty %s results to %s",
            len(empty_indices),
            len(items),
            primary_name,
            fallback_name,
        )
        return output

    def detect_and_segment_batch_primary(self, items):
        """Batch primary-only observations for explicit occlusion evidence."""
        return self.primary.detect_and_segment_batch(items)

    def segment_from_box_primary(self, image, box_xyxy, **kwargs):
        """Use only the primary SAM visual prompt for a geometric ROI."""
        return self.primary.segment_from_box(image, box_xyxy, **kwargs)

    def segment_from_box_batch_primary(self, items):
        """Batch primary-only SAM visual prompts without semantic fallback."""
        return self.primary.segment_from_box_batch(items)

    @staticmethod
    def _empty_detection(value) -> bool:
        if value is None:
            return True
        if not isinstance(value, dict):
            return False
        count = value.get("num_detections")
        if count is not None:
            return int(count) <= 0
        if "masks" in value or "boxes" in value:
            return len(value.get("masks", value.get("boxes", ()))) == 0
        return False

    def _fallback_empty_detection(self, method, value, *args, **kwargs):
        """Use the fallback when a successful primary RPC found nothing."""
        if not self._empty_detection(value) or self.fallback is None:
            return value
        primary_name = getattr(
            self.primary, "backend_name", type(self.primary).__name__,
        )
        with self._lock:
            came_from_primary = self._last_backend == primary_name
        if not came_from_primary:
            return value
        replacement = getattr(self.fallback, method)(*args, **kwargs)
        fallback_name = getattr(
            self.fallback, "backend_name", type(self.fallback).__name__,
        )
        if isinstance(replacement, dict):
            replacement = copy.deepcopy(replacement)
            replacement["detection_quality_gate"] = {
                "reason": "primary_empty_detection",
                "primary_backend": primary_name,
                "fallback_backend": fallback_name,
            }
        with self._lock:
            self._fallback_calls += 1
            self._empty_detection_fallback_calls += 1
            self._empty_detection_fallback_items += 1
            self._last_backend = fallback_name
        return replacement

    def propagate_video_masks(self, frames, init_masks, init_frame_idx=0):
        return self._propagate_with_quality_gate(
            "propagate_video_masks",
            frames,
            {int(init_frame_idx): init_masks},
            frames,
            init_masks,
            init_frame_idx,
        )

    def propagate_video_masks_multi_seed(self, frames, init_masks_by_frame):
        return self._propagate_with_quality_gate(
            "propagate_video_masks_multi_seed",
            frames,
            init_masks_by_frame,
            frames,
            init_masks_by_frame,
        )

    @staticmethod
    def _lookup_object_masks(masks, object_id):
        if not isinstance(masks, dict):
            return None
        if object_id in masks:
            return masks[object_id]
        return masks.get(str(object_id))

    def _video_quality(self, result, frames, init_masks_by_frame):
        """Reject propagation that only echoes seed observations."""
        frame_count = len(frames)
        expected_ids = sorted({
            int(object_id)
            for seeded in init_masks_by_frame.values()
            for object_id, mask in seeded.items()
            if np.asarray(mask, dtype=bool).any()
        })
        report = {
            "passed": True,
            "frame_count": frame_count,
            "minimum_nonseed_coverage": self.min_video_coverage,
            "objects": {},
            "reasons": [],
        }
        if frame_count <= 2 or not expected_ids:
            return report
        result_masks = result.get("masks", {}) if isinstance(result, dict) else {}
        for object_id in expected_ids:
            seeded_frames = {
                int(frame_index)
                for frame_index, seeded in init_masks_by_frame.items()
                if (
                    self._lookup_object_masks(seeded, object_id) is not None
                    and np.asarray(
                        self._lookup_object_masks(seeded, object_id),
                        dtype=bool,
                    ).any()
                )
            }
            sequence = self._lookup_object_masks(result_masks, object_id)
            nonseed_total = max(0, frame_count - len(seeded_frames))
            valid_nonseed = 0
            if sequence is not None and len(sequence) == frame_count:
                valid_nonseed = sum(
                    bool(np.asarray(mask, dtype=bool).any())
                    for frame_index, mask in enumerate(sequence)
                    if frame_index not in seeded_frames
                )
            coverage = valid_nonseed / max(nonseed_total, 1)
            required = (
                0 if nonseed_total == 0 else max(
                    1, int(math.ceil(nonseed_total * self.min_video_coverage)),
                )
            )
            report["objects"][str(object_id)] = {
                "seed_frames": sorted(seeded_frames),
                "valid_nonseed_frames": valid_nonseed,
                "nonseed_frames": nonseed_total,
                "coverage": coverage,
                "required_valid_frames": required,
            }
            if sequence is None or len(sequence) != frame_count:
                report["reasons"].append(f"object_{object_id}:invalid_sequence")
            elif valid_nonseed < required:
                report["reasons"].append(
                    f"object_{object_id}:coverage_{coverage:.3f}"
                    f"<{self.min_video_coverage:.3f}"
                )
        report["passed"] = not report["reasons"]
        return report

    def _call_video_fallback(self, method, quality, *args):
        if self.fallback is None:
            return None
        value = getattr(self.fallback, method)(*args)
        fallback_name = getattr(
            self.fallback, "backend_name", type(self.fallback).__name__,
        )
        with self._lock:
            self._fallback_calls += 1
            self._last_backend = fallback_name
        if isinstance(value, dict):
            value = copy.deepcopy(value)
            value["quality_gate"] = {
                **quality,
                "fallback_used": True,
                "fallback_backend": fallback_name,
            }
        return value

    def _propagate_with_quality_gate(
        self,
        method,
        frames,
        init_masks_by_frame,
        *call_args,
    ):
        now = time.monotonic()
        if self.prefer_fallback_for_video and self.fallback is not None:
            quality = {
                "passed": False,
                "reasons": ["primary_video_disabled_by_validation"],
                "primary_skipped": True,
            }
            return self._call_video_fallback(method, quality, *call_args)
        with self._lock:
            video_circuit_open = now < self._video_circuit_open_until
        if video_circuit_open and self.fallback is not None:
            quality = {
                "passed": False,
                "reasons": ["primary_video_quality_circuit_open"],
                "primary_skipped": True,
            }
            return self._call_video_fallback(method, quality, *call_args)

        value = self._call(method, *call_args)
        primary_name = getattr(
            self.primary, "backend_name", type(self.primary).__name__,
        )
        with self._lock:
            came_from_primary = self._last_backend == primary_name
        if not came_from_primary:
            return value

        quality = self._video_quality(value, frames, init_masks_by_frame)
        with self._lock:
            self._last_video_quality = copy.deepcopy(quality)
            if quality["passed"]:
                self._consecutive_quality_failures = 0
                return value
            self._quality_fallback_calls += 1
            self._consecutive_quality_failures += 1
            self._last_error = "quality:" + ";".join(quality["reasons"])
            if (
                self._consecutive_quality_failures
                >= self.quality_failure_threshold
            ):
                self._video_circuit_open_until = now + self.cooldown_seconds
        if self.fallback is None:
            if isinstance(value, dict):
                value = copy.deepcopy(value)
                value["quality_gate"] = {**quality, "fallback_used": False}
            return value
        self.logger.warning(
            "Segmentation video quality gate rejected %s output (%s); "
            "using fallback",
            primary_name,
            ", ".join(quality["reasons"]),
        )
        return self._call_video_fallback(method, quality, *call_args)

    def memory_stats(self):
        return self._call("memory_stats")

    def trim_cache(self):
        result = self._call("trim_cache")
        with self._lock:
            self._cache.clear()
        return result

    def disconnect(self):
        for client in (self.primary, self.fallback):
            if client is not None and hasattr(client, "disconnect"):
                client.disconnect()

    def health_check(self):
        try:
            primary = self.primary.health_check()
        except Exception as exc:
            primary = {
                "status": "error",
                "error": f"{type(exc).__name__}:{exc}",
            }
        if self.fallback is not None:
            try:
                fallback = self.fallback.health_check()
            except Exception as exc:
                fallback = {
                    "status": "error",
                    "error": f"{type(exc).__name__}:{exc}",
                }
        else:
            fallback = None
        healthy = primary.get("status") == "healthy" or (
            fallback is not None and fallback.get("status") == "healthy"
        )
        return {
            "status": "healthy" if healthy else "error",
            "backend": self.backend_name,
            "primary": primary,
            "fallback": fallback,
            "routing": self.provenance(),
        }

    def provenance(self):
        with self._lock:
            return {
                "configured_backend": self.backend_name,
                "last_backend": self._last_backend,
                "primary_calls": self._primary_calls,
                "fallback_calls": self._fallback_calls,
                "cache_hits": self._cache_hits,
                "cache_entries": len(self._cache),
                "consecutive_primary_failures": self._consecutive_failures,
                "circuit_open": time.monotonic() < self._circuit_open_until,
                "video_quality_circuit_open": (
                    time.monotonic() < self._video_circuit_open_until
                ),
                "primary_video_enabled": not self.prefer_fallback_for_video,
                "quality_fallback_calls": self._quality_fallback_calls,
                "empty_detection_fallback_calls": (
                    self._empty_detection_fallback_calls
                ),
                "empty_detection_fallback_items": (
                    self._empty_detection_fallback_items
                ),
                "consecutive_video_quality_failures": (
                    self._consecutive_quality_failures
                ),
                "last_video_quality": copy.deepcopy(self._last_video_quality),
                "last_error": self._last_error,
            }


def segmentation_backend_provenance(client) -> Dict[str, Any]:
    """Return JSON-safe backend provenance without making a network call."""
    provenance = getattr(client, "provenance", None)
    if callable(provenance):
        try:
            return dict(provenance())
        except Exception as exc:
            return {"error": f"{type(exc).__name__}:{exc}"}
    return {
        "configured_backend": getattr(
            client, "backend_name", type(client).__name__,
        )
    }


def build_segmentation_client(
    services,
    *,
    backend: Optional[str] = None,
    timeout: float = 900.0,
    logger: Optional[logging.Logger] = None,
):
    """Construct the configured backend with an optional SAM2 fallback."""
    from annotator.utils.grounded_sam2_client import GroundedSAM2Client

    selected = str(
        backend or getattr(services, "segmentation_backend", "grounded_sam2")
    ).lower()
    sam2 = GroundedSAM2Client(
        socket_path=services.grounded_sam2_socket,
        timeout=timeout,
    )
    if selected == "grounded_sam2":
        return sam2
    if selected not in {"sam3", "sam3.1"}:
        raise ValueError(
            f"unknown segmentation backend {selected!r}; expected "
            "grounded_sam2, sam3, or sam3.1"
        )
    from annotator.utils.sam3_client import SAM3Client

    socket_path = (
        services.sam31_socket if selected == "sam3.1" else services.sam3_socket
    )
    primary = SAM3Client(
        socket_path=socket_path,
        version=selected,
        timeout=timeout,
    )
    fallback = (
        sam2
        if bool(getattr(services, "segmentation_fallback_to_sam2", True))
        else None
    )
    return ResilientSegmentationClient(
        primary,
        fallback,
        min_video_coverage=float(getattr(
            services, "segmentation_min_video_coverage", 0.10,
        )),
        quality_failure_threshold=int(getattr(
            services, "segmentation_quality_failure_threshold", 1,
        )),
        prefer_fallback_for_video=not bool(getattr(
            services, "sam3_video_propagation_enabled", False,
        )),
        logger=logger,
    )
