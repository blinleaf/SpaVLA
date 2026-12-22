"""Regression tests for segmentation routing and the SAM3 RPC adapter."""

from __future__ import annotations

import io
import pickle
from types import SimpleNamespace
import numpy as np
import pytest

from annotator.pipeline.calibration.eef_tracker import EEFTracker
from annotator.services import sam3_socket_service
from annotator.utils.segmentation_backend import ResilientSegmentationClient


class _Backend:
    def __init__(self, name, *, failures=0):
        self.backend_name = name
        self.prepare_grounding_images = name == "grounded_sam2"
        self.failures = int(failures)
        self.calls = 0

    def detect_and_segment(self, image, text_prompt, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError(f"{self.backend_name} unavailable")
        return {
            "backend": self.backend_name,
            "prompt": text_prompt,
            "values": [self.calls],
        }

    def health_check(self):
        return {"status": "healthy", "model_loaded": True}


class _VideoBackend(_Backend):
    def __init__(self, name, *, seed_only=False):
        super().__init__(name)
        self.seed_only = bool(seed_only)
        self.propagation_calls = 0

    def propagate_video_masks_multi_seed(self, frames, init_masks_by_frame):
        self.propagation_calls += 1
        object_ids = sorted({
            int(object_id)
            for seeded in init_masks_by_frame.values()
            for object_id in seeded
        })
        height, width = np.asarray(frames[0]).shape[:2]
        masks = {
            object_id: [np.zeros((height, width), dtype=bool) for _ in frames]
            for object_id in object_ids
        }
        for frame_index, seeded in init_masks_by_frame.items():
            for object_id, mask in seeded.items():
                masks[int(object_id)][int(frame_index)] = np.asarray(mask, dtype=bool)
        if not self.seed_only:
            for sequence in masks.values():
                for frame_index in range(len(sequence)):
                    if not sequence[frame_index].any():
                        sequence[frame_index][1:3, 1:3] = True
        return {
            "backend": self.backend_name,
            "masks": masks,
            "scores": {
                object_id: [1.0 for _ in frames] for object_id in object_ids
            },
            "num_frames": len(frames),
            "num_objects": len(object_ids),
        }


class _DetectionBackend(_Backend):
    def __init__(self, name, *, empty=False):
        super().__init__(name)
        self.empty = bool(empty)
        self.batch_calls = 0

    def detect_and_segment(self, image, text_prompt, **kwargs):
        self.calls += 1
        count = 0 if self.empty else 1
        return {
            "backend": self.backend_name,
            "num_detections": count,
            "masks": np.ones((count, 8, 8), dtype=bool),
            "detection_scores": np.ones(count, dtype=np.float32),
        }

    def detect_and_segment_batch(self, items):
        self.batch_calls += 1
        return [
            self.detect_and_segment(item["image"], item["text_prompt"])
            for item in items
        ]

    def segment_from_box_batch(self, items):
        self.batch_calls += 1
        return [{"box": list(item["box_xyxy"])} for item in items]


def test_detection_cache_is_bounded_and_returns_independent_values():
    primary = _Backend("sam3.1")
    client = ResilientSegmentationClient(primary, cache_entries=1)
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    first = client.detect_and_segment(image, "cup")
    first["values"].append(999)
    second = client.detect_and_segment(image, "cup")

    assert primary.calls == 1
    assert second["values"] == [1]
    assert client.provenance()["cache_hits"] == 1
    client.detect_and_segment(image, "bowl")
    assert client.provenance()["cache_entries"] == 1


def test_primary_box_prompt_never_routes_to_semantic_fallback():
    primary = _DetectionBackend("sam3.1")
    fallback = _DetectionBackend("grounded_sam2")
    client = ResilientSegmentationClient(primary, fallback)

    result = client.segment_from_box_batch_primary([
        {"image": np.zeros((8, 8, 3), dtype=np.uint8),
         "box_xyxy": [1, 2, 6, 7]},
    ])

    assert result == [{"box": [1, 2, 6, 7]}]
    assert primary.batch_calls == 1
    assert fallback.batch_calls == 0


def test_primary_failures_open_circuit_and_route_to_fallback():
    primary = _Backend("sam3.1", failures=10)
    fallback = _Backend("grounded_sam2")
    client = ResilientSegmentationClient(
        primary,
        fallback,
        failure_threshold=2,
        cooldown_seconds=60,
        cache_entries=0,
    )
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    for prompt in ("cup", "bowl", "plate"):
        assert client.detect_and_segment(image, prompt)["backend"] == "grounded_sam2"

    assert primary.calls == 2
    assert fallback.calls == 3
    provenance = client.provenance()
    assert provenance["circuit_open"]
    assert provenance["last_backend"] == "grounded_sam2"
    assert provenance["fallback_calls"] == 3
    assert not client.prepare_grounding_images


def test_health_survives_a_backend_health_exception():
    primary = _Backend("sam3.1")
    primary.health_check = lambda: (_ for _ in ()).throw(RuntimeError("down"))
    fallback = _Backend("grounded_sam2")
    result = ResilientSegmentationClient(primary, fallback).health_check()
    assert result["status"] == "healthy"
    assert result["primary"]["status"] == "error"
    assert result["fallback"]["status"] == "healthy"


def test_empty_detection_gate_replaces_and_caches_primary_result():
    primary = _DetectionBackend("sam3.1", empty=True)
    fallback = _DetectionBackend("grounded_sam2", empty=False)
    client = ResilientSegmentationClient(primary, fallback, cache_entries=2)
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    first = client.detect_and_segment(image, "black robot gripper")
    second = client.detect_and_segment(image, "black robot gripper")

    assert first["backend"] == "grounded_sam2"
    assert first["detection_quality_gate"]["reason"] == "primary_empty_detection"
    assert second["backend"] == "grounded_sam2"
    assert primary.calls == 1
    assert fallback.calls == 1
    provenance = client.provenance()
    assert provenance["empty_detection_fallback_calls"] == 1
    assert provenance["empty_detection_fallback_items"] == 1
    assert provenance["cache_hits"] == 1


def test_empty_batch_items_are_rerouted_in_one_fallback_batch():
    primary = _DetectionBackend("sam3.1", empty=True)
    fallback = _DetectionBackend("grounded_sam2", empty=False)
    client = ResilientSegmentationClient(primary, fallback)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    items = [
        {"image": image, "text_prompt": "gripper", "group_key": index}
        for index in range(3)
    ]

    results = client.detect_and_segment_batch(items)

    assert [result["backend"] for result in results] == [
        "grounded_sam2",
        "grounded_sam2",
        "grounded_sam2",
    ]
    assert primary.batch_calls == 1
    assert fallback.batch_calls == 1
    provenance = client.provenance()
    assert provenance["empty_detection_fallback_calls"] == 1
    assert provenance["empty_detection_fallback_items"] == 3


def test_video_quality_gate_falls_back_and_opens_method_specific_circuit():
    primary = _VideoBackend("sam3.1", seed_only=True)
    fallback = _VideoBackend("grounded_sam2", seed_only=False)
    client = ResilientSegmentationClient(
        primary,
        fallback,
        min_video_coverage=0.10,
        quality_failure_threshold=1,
        cooldown_seconds=60,
    )
    frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(10)]
    seed = np.zeros((8, 8), dtype=bool)
    seed[2:5, 3:6] = True

    first = client.propagate_video_masks_multi_seed(frames, {0: {"7": seed}})
    assert first["backend"] == "grounded_sam2"
    assert first["quality_gate"]["fallback_used"]
    assert "coverage_0.000" in first["quality_gate"]["reasons"][0]
    assert primary.propagation_calls == 1
    assert fallback.propagation_calls == 1

    second = client.propagate_video_masks_multi_seed(frames, {0: {7: seed}})
    assert second["quality_gate"]["primary_skipped"]
    assert primary.propagation_calls == 1
    assert fallback.propagation_calls == 2

    # The propagation circuit is deliberately method-specific: SAM3 detection
    # remains available after poor video tracking.
    detection = client.detect_and_segment(frames[0], "cup")
    assert detection["backend"] == "sam3.1"
    provenance = client.provenance()
    assert provenance["video_quality_circuit_open"]
    assert provenance["quality_fallback_calls"] == 1


def test_validated_video_disable_routes_directly_to_fallback():
    primary = _VideoBackend("sam3.1", seed_only=True)
    fallback = _VideoBackend("grounded_sam2", seed_only=False)
    client = ResilientSegmentationClient(
        primary,
        fallback,
        prefer_fallback_for_video=True,
    )
    frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(5)]
    seed = np.ones((8, 8), dtype=bool)

    result = client.propagate_video_masks_multi_seed(
        frames, {0: {1: seed}},
    )

    assert primary.propagation_calls == 0
    assert fallback.propagation_calls == 1
    assert result["quality_gate"]["primary_skipped"]
    assert result["quality_gate"]["reasons"] == [
        "primary_video_disabled_by_validation",
    ]
    assert not client.provenance()["primary_video_enabled"]


def test_eef_sparse_detection_uses_one_multi_seed_video_state():
    class _SparseEEFClient:
        def __init__(self):
            self.detected_items = None
            self.propagation_calls = 0

        def detect_and_segment_batch(self, items):
            self.detected_items = items
            mask = np.zeros((8, 8), dtype=bool)
            mask[2:5, 3:6] = True
            return [
                {
                    "num_detections": 1,
                    "detection_scores": np.asarray([0.8], dtype=np.float32),
                    "masks": np.asarray([mask]),
                }
                for _ in items
            ]

        def propagate_video_masks_multi_seed(self, frames, init_masks_by_frame):
            self.propagation_calls += 1
            mask = next(iter(next(iter(init_masks_by_frame.values())).values()))
            return {
                "masks": {0: [mask.copy() for _ in frames]},
                "scores": {0: [0.75 for _ in frames]},
            }

    backend = _SparseEEFClient()
    tracker = EEFTracker(
        SimpleNamespace(
            eef_prompt="gripper",
            eef_box_threshold=0.2,
            eef_text_threshold=0.15,
            eef_detection_reference_frames=3,
            eef_propagation_min_coverage=0.8,
            eef_seed_area_outlier_ratio=3.0,
        ),
        backend,
        None,
    )
    frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(10)]

    masks, scores = tracker.detect_eef_masks(frames)

    assert len(backend.detected_items) == 3
    assert backend.propagation_calls == 1
    assert all(mask.any() for mask in masks)
    assert len(scores) == len(frames)


def test_sam3_detection_adapter_normalizes_boxes_and_mask_dimension():
    outputs = {
        "out_binary_masks": np.ones((1, 1, 6, 8), dtype=bool),
        "out_probs": np.array([0.75], dtype=np.float32),
        "out_boxes_xywh": np.array([[0.25, 0.5, 0.5, 0.25]], dtype=np.float32),
    }
    result = sam3_socket_service._format_detection(outputs, "cup", 8, 6, 5)
    assert result["masks"].shape == (1, 6, 8)
    np.testing.assert_allclose(result["boxes"][0], [2.0, 3.0, 6.0, 4.5])


def test_sam3_empty_seed_propagation_skips_model_session(monkeypatch):
    class _UnexpectedPredictor:
        def handle_request(self, *_args, **_kwargs):
            raise AssertionError("empty seeds must not allocate a video session")

    monkeypatch.setattr(sam3_socket_service, "PREDICTOR", _UnexpectedPredictor())
    frames = [np.zeros((6, 8, 3), dtype=np.uint8) for _ in range(3)]
    result = sam3_socket_service._propagate_masks(frames, {0: {}})
    assert result["num_frames"] == 3
    assert result["num_objects"] == 0
    assert result["masks"] == {}


def test_sam3_rejects_invalid_seed_mask_before_allocating_session(monkeypatch):
    class _UnexpectedPredictor:
        def handle_request(self, *_args, **_kwargs):
            raise AssertionError("validation must happen before model allocation")

    monkeypatch.setattr(sam3_socket_service, "PREDICTOR", _UnexpectedPredictor())
    frames = [np.zeros((6, 8, 3), dtype=np.uint8)]
    with pytest.raises(ValueError, match="expected"):
        sam3_socket_service._propagate_masks(
            frames,
            {0: {7: np.ones((4, 4), dtype=bool)}},
        )


def test_sam3_request_unpickler_maps_numpy_two_private_modules():
    unpickler = sam3_socket_service._NumpyCompatUnpickler(io.BytesIO())
    resolved = unpickler.find_class("numpy._core.numeric", "_frombuffer")
    from numpy.core.numeric import _frombuffer

    assert resolved is _frombuffer
    payload = pickle.dumps({"array": np.arange(4)}, protocol=pickle.HIGHEST_PROTOCOL)
    np.testing.assert_array_equal(
        sam3_socket_service._load_request(payload)["array"],
        np.arange(4),
    )


def test_sam3_point_propagation_passes_explicit_seed_frame(monkeypatch):
    class _Predictor:
        def __init__(self):
            self.stream_request = None

        def handle_request(self, request):
            if request["type"] == "start_session":
                return {"session_id": "test"}
            return {"frame_index": request.get("frame_index", 0), "outputs": {}}

        def handle_stream_request(self, request):
            self.stream_request = request
            return iter(())

    predictor = _Predictor()
    monkeypatch.setattr(sam3_socket_service, "PREDICTOR", predictor)
    frames = [np.zeros((6, 8, 3), dtype=np.uint8) for _ in range(3)]
    mask = np.zeros((6, 8), dtype=bool)
    mask[2:5, 3:6] = True
    result = sam3_socket_service._propagate_masks(frames, {1: {4: mask}})
    assert predictor.stream_request["start_frame_index"] == 1
    assert np.array_equal(result["masks"][4][1], mask)


def test_sam31_box_initialization_maps_internal_ids_back_to_scene_ids(monkeypatch):
    height, width = 8, 10
    left = np.zeros((height, width), dtype=bool)
    left[2:6, 1:4] = True
    right = np.zeros((height, width), dtype=bool)
    right[1:5, 6:9] = True

    class _Predictor:
        def __init__(self):
            self.geometry_request = None
            self.stream_request = None

        def handle_request(self, request):
            if request["type"] == "start_session":
                return {"session_id": "box-test"}
            if request["type"] == "close_session":
                return {"status": "closed"}
            if "bounding_boxes" in request:
                self.geometry_request = request
                # Deliberately reverse output order and use model-private IDs.
                return {
                    "frame_index": request["frame_index"],
                    "outputs": {
                        "out_obj_ids": np.array([11, 10]),
                        "out_probs": np.array([0.8, 0.9], dtype=np.float32),
                        "out_binary_masks": np.stack([right, left]),
                    },
                }
            if "points" in request:
                masks_by_id = {10: left, 11: right}
                internal_id = request["obj_id"]
                return {
                    "frame_index": request["frame_index"],
                    "outputs": {
                        "out_obj_ids": np.array([internal_id]),
                        "out_probs": np.array([0.95], dtype=np.float32),
                        "out_binary_masks": np.stack([masks_by_id[internal_id]]),
                    },
                }
            raise AssertionError(f"unexpected request: {request['type']}")

        def handle_stream_request(self, request):
            self.stream_request = request
            outputs = {
                "out_obj_ids": np.array([10, 11]),
                "out_probs": np.array([0.9, 0.8], dtype=np.float32),
                "out_binary_masks": np.stack([left, right]),
            }
            return iter(
                {"frame_index": frame_index, "outputs": outputs}
                for frame_index in range(3)
            )

    predictor = _Predictor()
    monkeypatch.setattr(sam3_socket_service, "PREDICTOR", predictor)
    monkeypatch.setitem(sam3_socket_service.SERVICE_CONFIG, "version", "sam3.1")
    frames = [np.zeros((height, width, 3), dtype=np.uint8) for _ in range(3)]
    result = sam3_socket_service._propagate_masks(
        frames,
        {1: {2: left, 9: right}},
    )

    assert predictor.stream_request["start_frame_index"] == 1
    assert predictor.geometry_request["bounding_box_labels"] == [1, 1]
    np.testing.assert_allclose(
        predictor.geometry_request["bounding_boxes"],
        [[0.1, 0.25, 0.3, 0.5], [0.6, 0.125, 0.3, 0.5]],
    )
    assert result["object_id_map"] == {2: 10, 9: 11}
    assert all(mask.any() for mask in result["masks"][2])
    assert all(mask.any() for mask in result["masks"][9])
    assert result["prompt_diagnostics"][2]["match_iou"] == pytest.approx(1.0)
    assert result["prompt_diagnostics"][2]["refinements"] == []
    assert result["prompt_diagnostics"][9]["refinements"] == []
