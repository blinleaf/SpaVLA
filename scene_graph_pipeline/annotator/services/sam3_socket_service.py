#!/usr/bin/env python3
"""SAM 3 / SAM 3.1 socket service with Grounded-SAM2-compatible RPCs.

The annotator can switch segmentation backends without changing its scene-graph
code.  SAM 3.1's Object Multiplex predictor is used for joint multi-object video
tracking; SAM 3 uses the same public predictor API as a compatibility backend.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import io
import os
from pathlib import Path
import pickle
import signal
import socket
import socketserver
import struct
import threading
import time
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch


MAX_MESSAGE_BYTES = 2 * 1024**3
PREDICTOR = None
MODEL_LOCK = threading.RLock()
SERVICE_STATE: Dict[str, Any] = {
    "started_at": time.time(),
    "requests": 0,
    "failures": 0,
    "inference_seconds": 0.0,
    "last_request_seconds": 0.0,
    "active_sessions": 0,
    "batch_items": 0,
    "batch_image_sessions": 0,
    "batch_reused_session_items": 0,
    "batch_image_backbone_cache_hits": 0,
}
SERVICE_CONFIG: Dict[str, Any] = {}


class _NumpyCompatUnpickler(pickle.Unpickler):
    """Read NumPy 2 requests in the isolated NumPy 1 SAM3 environment."""

    def find_class(self, module: str, name: str):
        if module == "numpy._core" or module.startswith("numpy._core."):
            module = "numpy.core" + module[len("numpy._core"):]
        return super().find_class(module, name)


def _load_request(payload: bytes):
    return _NumpyCompatUnpickler(io.BytesIO(payload)).load()


def _as_pil(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    array = np.asarray(image)
    if array.dtype != np.uint8:
        if array.size and float(np.nanmax(array)) <= 1.0:
            array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
        else:
            array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array).convert("RGB")


def _prompt_phrases(text_prompt: str) -> List[str]:
    phrases = [
        phrase.strip(" .\t\r\n")
        for phrase in str(text_prompt).split(".")
        if phrase.strip(" .\t\r\n")
    ]
    return phrases or [str(text_prompt).strip()]


def _boxes_xywh_to_xyxy(
    boxes: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    if len(boxes) == 0:
        return boxes
    # SAM 3 returns normalized top-left XYWH.
    boxes[:, [0, 2]] *= float(width)
    boxes[:, [1, 3]] *= float(height)
    boxes[:, 2] += boxes[:, 0]
    boxes[:, 3] += boxes[:, 1]
    return boxes


def _format_detection(
    outputs: Mapping[str, Any],
    prompt: str,
    width: int,
    height: int,
    max_detections: int,
) -> Dict[str, Any]:
    masks = np.asarray(
        outputs.get("out_binary_masks", np.zeros((0, height, width), bool)),
        dtype=bool,
    )
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3:
        raise ValueError(
            "SAM output masks must have shape (N,H,W) or (N,1,H,W), "
            f"got {masks.shape}"
        )
    scores = np.asarray(
        outputs.get("out_probs", np.ones(len(masks), dtype=np.float32)),
        dtype=np.float32,
    ).reshape(-1)
    boxes = _boxes_xywh_to_xyxy(
        outputs.get("out_boxes_xywh", np.zeros((len(masks), 4))),
        width,
        height,
    )
    count = min(len(masks), len(scores), len(boxes), int(max_detections))
    order = np.argsort(scores[:count])[::-1]
    return {
        "boxes": boxes[:count][order],
        "detection_scores": scores[:count][order],
        "sam_scores": scores[:count][order],
        "labels": [prompt] * count,
        "phrases": [prompt] * count,
        "masks": masks[:count][order],
        "num_detections": count,
        "backend": SERVICE_CONFIG.get("version", "sam3.1"),
    }


def _merge_detections(results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not results:
        return {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "detection_scores": np.zeros(0, dtype=np.float32),
            "sam_scores": np.zeros(0, dtype=np.float32),
            "labels": [],
            "phrases": [],
            "masks": np.zeros((0, 0, 0), dtype=bool),
            "num_detections": 0,
            "backend": SERVICE_CONFIG.get("version", "sam3.1"),
        }
    return {
        "boxes": np.concatenate([value["boxes"] for value in results], axis=0),
        "detection_scores": np.concatenate(
            [value["detection_scores"] for value in results], axis=0,
        ),
        "sam_scores": np.concatenate(
            [value["sam_scores"] for value in results], axis=0,
        ),
        "labels": sum((list(value["labels"]) for value in results), []),
        "phrases": sum((list(value["phrases"]) for value in results), []),
        "masks": np.concatenate([value["masks"] for value in results], axis=0),
        "num_detections": sum(
            int(value["num_detections"]) for value in results
        ),
        "backend": SERVICE_CONFIG.get("version", "sam3.1"),
    }


def _limit_detections(
    result: Dict[str, Any],
    max_detections: int,
) -> Dict[str, Any]:
    """Apply one request item's cap after merging compound-prompt phrases."""
    if int(result["num_detections"]) <= int(max_detections):
        return result
    order = np.argsort(result["detection_scores"])[::-1][:max_detections]
    for key in ("boxes", "detection_scores", "sam_scores", "masks"):
        result[key] = result[key][order]
    result["labels"] = [result["labels"][index] for index in order]
    result["phrases"] = [result["phrases"][index] for index in order]
    result["num_detections"] = len(order)
    return result


def _close_session(session_id: str) -> None:
    try:
        PREDICTOR.handle_request({
            "type": "close_session",
            "session_id": session_id,
            "run_gc_collect": False,
        })
    finally:
        SERVICE_STATE["active_sessions"] = max(
            0, int(SERVICE_STATE["active_sessions"]) - 1,
        )


def _detect_one(
    image: Any,
    text_prompt: str,
    *,
    box_threshold: float,
    max_detections: int,
) -> Dict[str, Any]:
    pil_image = _as_pil(image)
    width, height = pil_image.size
    results = []
    for prompt in _prompt_phrases(text_prompt):
        session = PREDICTOR.handle_request({
            "type": "start_session",
            "resource_path": [pil_image],
            "offload_video_to_cpu": False,
            "offload_state_to_cpu": False,
        })
        session_id = session["session_id"]
        SERVICE_STATE["active_sessions"] += 1
        try:
            response = PREDICTOR.handle_request({
                "type": "add_prompt",
                "session_id": session_id,
                "frame_index": 0,
                "text": prompt,
                "output_prob_thresh": float(box_threshold),
            })
            results.append(_format_detection(
                response["outputs"],
                prompt,
                width,
                height,
                max_detections=max_detections,
            ))
        finally:
            _close_session(session_id)
    return _limit_detections(_merge_detections(results), max_detections)


def _segment_from_box(
    image: Any,
    box_xyxy: Sequence[float],
    *,
    output_prob_thresh: float,
    max_detections: int,
) -> Dict[str, Any]:
    """Segment one image from an absolute-pixel box visual prompt.

    This is intentionally a separate RPC from text detection.  Callers must
    already have an independently validated geometric ROI and remain
    responsible for semantic/metric association of the returned mask.
    """

    pil_image = _as_pil(image)
    width, height = pil_image.size
    box = np.asarray(box_xyxy, dtype=np.float64).reshape(-1)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError("box_xyxy must contain four finite values")
    x0, y0, x1, y1 = box.tolist()
    x0 = float(np.clip(x0, 0.0, max(width - 1.0, 0.0)))
    y0 = float(np.clip(y0, 0.0, max(height - 1.0, 0.0)))
    x1 = float(np.clip(x1, x0 + 1.0, float(width)))
    y1 = float(np.clip(y1, y0 + 1.0, float(height)))
    normalized_xywh = [[
        x0 / float(width),
        y0 / float(height),
        (x1 - x0) / float(width),
        (y1 - y0) / float(height),
    ]]
    session = PREDICTOR.handle_request({
        "type": "start_session",
        "resource_path": [pil_image],
        "offload_video_to_cpu": False,
        "offload_state_to_cpu": False,
    })
    session_id = session["session_id"]
    SERVICE_STATE["active_sessions"] += 1
    try:
        response = PREDICTOR.handle_request({
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": 0,
            "bounding_boxes": normalized_xywh,
            "bounding_box_labels": [1],
            "output_prob_thresh": float(output_prob_thresh),
        })
        result = _format_detection(
            response.get("outputs", {}),
            "geometric_box_prompt",
            width,
            height,
            max_detections=max_detections,
        )
        result.update({
            "prompt_type": "box_xyxy",
            "prompt_box_xyxy": [x0, y0, x1, y1],
        })
        return result
    finally:
        _close_session(session_id)


def _segment_from_box_batch(
    items: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Bounded batch wrapper for independent visual box prompts."""

    return [
        _segment_from_box(
            item["image"],
            item["box_xyxy"],
            output_prob_thresh=float(item.get("output_prob_thresh", 0.0)),
            max_detections=int(item.get("max_detections", 3)),
        )
        for item in items
    ]


def _same_image(left: Any, right: Any) -> bool:
    """Defensively verify that a client group key really denotes one frame."""
    if left is right:
        return True
    try:
        left_array = np.asarray(left)
        right_array = np.asarray(right)
        return (
            left_array.shape == right_array.shape
            and left_array.dtype == right_array.dtype
            and np.array_equal(left_array, right_array)
        )
    except Exception:
        return False


def _partition_batch_items(
    items: Sequence[Mapping[str, Any]],
) -> List[List[Tuple[int, Mapping[str, Any]]]]:
    """Group equal-image items by group_key while preserving request order."""
    groups: List[List[Tuple[int, Mapping[str, Any]]]] = []
    group_indices: Dict[Any, List[int]] = {}
    for item_index, item in enumerate(items):
        group_key = item.get("group_key", item_index)
        try:
            hash(group_key)
        except TypeError:
            group_key = ("unhashable", item_index)
        candidate_indices = group_indices.setdefault(group_key, [])
        matched_group_index = None
        for group_index in candidate_indices:
            if _same_image(groups[group_index][0][1]["image"], item["image"]):
                matched_group_index = group_index
                break
        if matched_group_index is None:
            matched_group_index = len(groups)
            groups.append([])
            candidate_indices.append(matched_group_index)
        groups[matched_group_index].append((item_index, item))
    return groups


@contextmanager
def _shared_image_backbone_cache():
    """Cache SAM3.1's prompt-independent visual backbone within one frame.

    The public ``add_prompt`` API resets semantic/tracking state for every text
    prompt.  That reset also discards visual features, even though all items in
    this context were verified to contain the exact same image.  Intercept only
    ``forward_image`` for the lifetime of one group; text encoding, grounding,
    thresholds, NMS, and masks still run independently for every prompt.
    """
    if (
        not SERVICE_CONFIG.get("reuse_image_backbone", True)
        or SERVICE_CONFIG.get("version", "sam3.1") != "sam3.1"
    ):
        yield
        return
    model = getattr(PREDICTOR, "model", None)
    detector = getattr(model, "detector", None)
    backbone = getattr(detector, "backbone", None)
    original_forward = getattr(backbone, "forward_image", None)
    if not callable(original_forward):
        yield
        return

    cached_output = None

    def cached_forward_image(image):
        nonlocal cached_output
        if cached_output is None:
            cached_output = original_forward(image)
        else:
            SERVICE_STATE["batch_image_backbone_cache_hits"] += 1
        # The caller merges this mapping into a fresh backbone_out.  Returning
        # a shallow copy prevents downstream dictionary edits from touching the
        # cache while retaining the immutable inference tensors.
        return dict(cached_output)

    try:
        setattr(backbone, "forward_image", cached_forward_image)
    except (AttributeError, TypeError):
        yield
        return
    try:
        yield
    finally:
        setattr(backbone, "forward_image", original_forward)


def _detect_shared_image_items(
    indexed_items: Sequence[Tuple[int, Mapping[str, Any]]],
) -> List[Tuple[int, Dict[str, Any]]]:
    """Run all independent text prompts for one image in one SAM session."""
    if not indexed_items:
        return []
    pil_image = _as_pil(indexed_items[0][1]["image"])
    width, height = pil_image.size
    session = PREDICTOR.handle_request({
        "type": "start_session",
        "resource_path": [pil_image],
        "offload_video_to_cpu": False,
        "offload_state_to_cpu": False,
    })
    session_id = session["session_id"]
    SERVICE_STATE["active_sessions"] += 1
    try:
        indexed_results = []
        with _shared_image_backbone_cache():
            for item_index, item in indexed_items:
                box_threshold = float(item.get("box_threshold", 0.25))
                max_detections = int(item.get("max_detections", 50))
                phrase_results = []
                for prompt in _prompt_phrases(item.get("text_prompt", "object")):
                    response = PREDICTOR.handle_request({
                        "type": "add_prompt",
                        "session_id": session_id,
                        "frame_index": 0,
                        "text": prompt,
                        "output_prob_thresh": box_threshold,
                    })
                    phrase_results.append(_format_detection(
                        response["outputs"],
                        prompt,
                        width,
                        height,
                        max_detections=max_detections,
                    ))
                indexed_results.append((
                    item_index,
                    _limit_detections(
                        _merge_detections(phrase_results), max_detections,
                    ),
                ))
        return indexed_results
    finally:
        _close_session(session_id)


def _detect_batch(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Detect a batch, reusing frame setup only when image identity is verified."""
    if not SERVICE_CONFIG.get("grouped_detection", True):
        return [
            _detect_one(
                item["image"],
                item.get("text_prompt", "object"),
                box_threshold=float(item.get("box_threshold", 0.25)),
                max_detections=int(item.get("max_detections", 50)),
            )
            for item in items
        ]

    groups = _partition_batch_items(items)
    results: List[Dict[str, Any] | None] = [None] * len(items)
    for indexed_group in groups:
        for item_index, result in _detect_shared_image_items(indexed_group):
            results[item_index] = result
    if any(result is None for result in results):
        raise RuntimeError("SAM3 grouped detection produced an incomplete batch")
    SERVICE_STATE["batch_items"] += len(items)
    SERVICE_STATE["batch_image_sessions"] += len(groups)
    SERVICE_STATE["batch_reused_session_items"] += max(0, len(items) - len(groups))
    return list(results)


def _sample_positive_points(mask: np.ndarray, max_points: int = 1) -> List[List[float]]:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    height, width = mask.shape
    # A row-wise quantile can land repeatedly on thin mask boundaries.  The
    # official SAM3.1 interactive example uses one positive click; choose the
    # deepest interior pixel so that click has the largest boundary margin.
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    points = []
    work = distance.copy()
    suppress_radius = max(3, int(round(min(height, width) * 0.02)))
    for _ in range(max(1, int(max_points))):
        row, column = np.unravel_index(int(np.argmax(work)), work.shape)
        if work[row, column] <= 0:
            break
        points.append([
            float(column) / max(float(width), 1.0),
            float(row) / max(float(height), 1.0),
        ])
        cv2.circle(work, (int(column), int(row)), suppress_radius, 0.0, -1)
    return points


def _mask_to_normalized_xywh(mask: np.ndarray) -> List[float]:
    """Return a tight normalized top-left XYWH box for a non-empty mask."""
    mask = np.asarray(mask, dtype=bool)
    rows, columns = np.nonzero(mask)
    if len(rows) == 0:
        raise ValueError("cannot derive a box from an empty mask")
    height, width = mask.shape
    x0, x1 = int(columns.min()), int(columns.max()) + 1
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    return [
        float(x0) / float(width),
        float(y0) / float(height),
        float(x1 - x0) / float(width),
        float(y1 - y0) / float(height),
    ]


def _prompt_output_arrays(
    outputs: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize predictor prompt/stream outputs to aligned NumPy arrays."""
    object_ids = np.asarray(outputs.get("out_obj_ids", []), dtype=np.int64).reshape(-1)
    probabilities = np.asarray(
        outputs.get("out_probs", []), dtype=np.float32,
    ).reshape(-1)
    masks = np.asarray(outputs.get("out_binary_masks", []), dtype=bool)
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim == 1 and masks.size == 0:
        masks = np.zeros((0, 0, 0), dtype=bool)
    if masks.ndim != 3:
        raise ValueError(f"predictor masks must be NxHxW, got {masks.shape}")
    count = min(len(object_ids), len(masks))
    return object_ids[:count], probabilities[:count], masks[:count]


def _match_prompt_masks(
    outputs: Mapping[str, Any],
    requested_masks: Mapping[int, np.ndarray],
    *,
    excluded_internal_ids: Iterable[int] = (),
) -> Dict[int, Tuple[int, float]]:
    """Greedily associate predictor IDs with requested IDs using mask IoU."""
    internal_ids, _probabilities, output_masks = _prompt_output_arrays(outputs)
    excluded = {int(value) for value in excluded_internal_ids}
    candidates = []
    for requested_id, requested_mask in requested_masks.items():
        requested_mask = np.asarray(requested_mask, dtype=bool)
        for output_index, internal_id_raw in enumerate(internal_ids):
            internal_id = int(internal_id_raw)
            if internal_id in excluded:
                continue
            output_mask = output_masks[output_index]
            if output_mask.shape != requested_mask.shape:
                continue
            intersection = int(np.logical_and(requested_mask, output_mask).sum())
            if intersection <= 0:
                continue
            union = int(np.logical_or(requested_mask, output_mask).sum())
            iou = float(intersection / max(union, 1))
            candidates.append((iou, int(requested_id), internal_id))

    matches: Dict[int, Tuple[int, float]] = {}
    used_internal_ids = set(excluded)
    # Sorting IDs as secondary keys makes ties deterministic across runs.
    for iou, requested_id, internal_id in sorted(
        candidates, key=lambda item: (-item[0], item[1], item[2]),
    ):
        if requested_id in matches or internal_id in used_internal_ids:
            continue
        matches[requested_id] = (internal_id, iou)
        used_internal_ids.add(internal_id)
    return matches


def _propagate_masks(
    frames: Sequence[Any],
    init_masks_by_frame: Mapping[int, Mapping[int, np.ndarray]],
) -> Dict[str, Any]:
    pil_frames = [_as_pil(frame) for frame in frames]
    if not pil_frames:
        return {"masks": {}, "scores": {}, "num_frames": 0, "num_objects": 0}
    height, width = np.asarray(pil_frames[0]).shape[:2]
    all_object_ids = sorted({
        int(object_id)
        for masks in init_masks_by_frame.values()
        for object_id in masks
    })
    if not all_object_ids:
        return {
            "masks": {},
            "scores": {},
            "num_frames": len(pil_frames),
            "num_objects": 0,
            "backend": SERVICE_CONFIG.get("version", "sam3.1"),
        }
    for frame_index, seeded in init_masks_by_frame.items():
        frame_index = int(frame_index)
        if not 0 <= frame_index < len(pil_frames):
            raise ValueError(
                f"seed frame {frame_index} is outside [0, {len(pil_frames)})"
            )
        for object_id, mask in seeded.items():
            if np.asarray(mask).shape != (height, width):
                raise ValueError(
                    f"seed mask for object {object_id} has shape "
                    f"{np.asarray(mask).shape}; expected {(height, width)}"
                )
    nonempty_seeds_by_frame = {
        int(frame_index): {
            int(object_id): np.asarray(mask, dtype=bool)
            for object_id, mask in seeded.items()
            if np.asarray(mask, dtype=bool).any()
        }
        for frame_index, seeded in init_masks_by_frame.items()
    }
    nonempty_seeds_by_frame = {
        frame_index: seeded
        for frame_index, seeded in nonempty_seeds_by_frame.items()
        if seeded
    }
    prompted_frames = sorted(nonempty_seeds_by_frame)
    if not prompted_frames:
        return {
            "masks": {
                object_id: [
                    np.zeros((height, width), dtype=bool) for _ in pil_frames
                ]
                for object_id in all_object_ids
            },
            "scores": {
                object_id: [0.0 for _ in pil_frames]
                for object_id in all_object_ids
            },
            "num_frames": len(pil_frames),
            "num_objects": len(all_object_ids),
            "backend": SERVICE_CONFIG.get("version", "sam3.1"),
        }
    session = PREDICTOR.handle_request({
        "type": "start_session",
        "resource_path": pil_frames,
        "offload_video_to_cpu": bool(
            SERVICE_CONFIG.get("offload_video_to_cpu", False)
        ),
        "offload_state_to_cpu": False,
    })
    session_id = session["session_id"]
    SERVICE_STATE["active_sessions"] += 1
    prompt_diagnostics: Dict[int, Dict[str, Any]] = {}
    internal_by_requested: Dict[int, int] = {}
    requested_by_internal: Dict[int, int] = {}
    try:
        # A semantic/geometric SAM3 prompt resets the inference state.  Initialize
        # all visible objects in one call on the reference frame with the most
        # seeds, then use tracker point prompts only for subsequent refinement.
        anchor_frame = min(
            prompted_frames,
            key=lambda frame_index: (
                -len(nonempty_seeds_by_frame[frame_index]), frame_index,
            ),
        )
        anchor_seeds = nonempty_seeds_by_frame[anchor_frame]
        geometry_seeds = dict(anchor_seeds)
        if SERVICE_CONFIG.get("version") == "sam3" and len(geometry_seeds) > 1:
            # The original SAM3 visual-prompt API accepts exactly one initial box.
            largest_id = max(
                geometry_seeds,
                key=lambda object_id: int(geometry_seeds[object_id].sum()),
            )
            geometry_seeds = {largest_id: geometry_seeds[largest_id]}
        geometry_response = PREDICTOR.handle_request({
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": anchor_frame,
            "bounding_boxes": [
                _mask_to_normalized_xywh(mask)
                for mask in geometry_seeds.values()
            ],
            "bounding_box_labels": [1] * len(geometry_seeds),
            "output_prob_thresh": 0.0,
        })
        geometry_outputs = geometry_response.get("outputs", {})
        geometry_matches = _match_prompt_masks(geometry_outputs, geometry_seeds)
        returned_ids, _returned_probs, returned_masks = _prompt_output_arrays(
            geometry_outputs,
        )
        for requested_id, mask in geometry_seeds.items():
            match = geometry_matches.get(requested_id)
            if match is not None:
                internal_id, iou = match
                internal_by_requested[requested_id] = internal_id
                requested_by_internal[internal_id] = requested_id
            else:
                internal_id, iou = None, 0.0
            prompt_diagnostics[requested_id] = {
                "initialization": "box" if match is not None else "box_unmatched",
                "frame_index": anchor_frame,
                "internal_object_id": internal_id,
                "match_iou": iou,
                "box_xywh": _mask_to_normalized_xywh(mask),
                "returned_object_ids": returned_ids.tolist(),
                "returned_mask_areas": [
                    int(returned_mask.sum()) for returned_mask in returned_masks
                ],
                "refinements": [],
            }

        next_free_internal_id = max(
            [*all_object_ids, *requested_by_internal.keys(), -1],
        ) + 1
        for frame_index in prompted_frames:
            for object_id, mask in nonempty_seeds_by_frame[frame_index].items():
                if (
                    frame_index == anchor_frame
                    and object_id in internal_by_requested
                ):
                    # The geometry prompt already initialized this exact
                    # object on the anchor frame.  Adding a single positive
                    # point immediately afterwards changes SAM3.1 from the
                    # full box mask to the tiny clicked sub-part and can leave
                    # the video tracker with no usable conditioning output.
                    # Additional-frame seeds remain point refinements.
                    continue
                if object_id in internal_by_requested:
                    point_internal_id = internal_by_requested[object_id]
                else:
                    while True:
                        point_internal_id = next_free_internal_id
                        next_free_internal_id += 1
                        if point_internal_id not in requested_by_internal:
                            break
                points = _sample_positive_points(mask)
                if not points:
                    continue
                prompt_response = PREDICTOR.handle_request({
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": int(frame_index),
                    "points": points,
                    "point_labels": [1] * len(points),
                    "obj_id": int(point_internal_id),
                    "rel_coordinates": True,
                })
                prompt_outputs = prompt_response.get("outputs", {})
                point_ids, _point_probs, point_masks = _prompt_output_arrays(
                    prompt_outputs,
                )
                if object_id not in internal_by_requested:
                    matches = _match_prompt_masks(
                        prompt_outputs,
                        {object_id: mask},
                        excluded_internal_ids=requested_by_internal,
                    )
                    match = matches.get(object_id)
                    if match is not None:
                        matched_internal_id, match_iou = match
                        internal_by_requested[object_id] = matched_internal_id
                        requested_by_internal[matched_internal_id] = object_id
                    else:
                        matched_internal_id, match_iou = None, 0.0
                    previous = prompt_diagnostics.get(object_id, {})
                    prompt_diagnostics[object_id] = {
                        **previous,
                        "initialization": (
                            "point" if match is not None else "point_unmatched"
                        ),
                        "frame_index": int(frame_index),
                        "internal_object_id": matched_internal_id,
                        "match_iou": match_iou,
                        "returned_object_ids": point_ids.tolist(),
                        "returned_mask_areas": [
                            int(point_mask.sum()) for point_mask in point_masks
                        ],
                        "refinements": list(previous.get("refinements", [])),
                    }
                diagnostic = prompt_diagnostics.setdefault(int(object_id), {
                    "initialization": "unmapped",
                    "frame_index": int(frame_index),
                    "internal_object_id": internal_by_requested.get(object_id),
                    "match_iou": 0.0,
                    "returned_object_ids": point_ids.tolist(),
                    "returned_mask_areas": [
                        int(point_mask.sum()) for point_mask in point_masks
                    ],
                    "refinements": [],
                })
                diagnostic["refinements"].append({
                    "frame_index": int(frame_index),
                    "mode": "positive_point",
                    "point": points[0],
                    "returned_object_ids": point_ids.tolist(),
                    "returned_mask_areas": [
                        int(point_mask.sum()) for point_mask in point_masks
                    ],
                })

        frame_outputs: Dict[int, Mapping[str, Any]] = {}
        for response in PREDICTOR.handle_stream_request({
            "type": "propagate_in_video",
            "session_id": session_id,
            "propagation_direction": "both",
            # Point prompts update the nested tracker state, not the outer
            # detector's previous_stages_out.  Supplying an explicit seed
            # frame avoids the public predictor treating a valid VOS session
            # as an unprompted text-tracking session.
            "start_frame_index": anchor_frame,
        }):
            frame_outputs[int(response["frame_index"])] = response["outputs"]

        masks = {
            object_id: [np.zeros((height, width), dtype=bool) for _ in pil_frames]
            for object_id in all_object_ids
        }
        scores = {
            object_id: [0.0 for _ in pil_frames] for object_id in all_object_ids
        }
        for frame_index, outputs in frame_outputs.items():
            if not 0 <= frame_index < len(pil_frames):
                continue
            ids, probs, frame_masks = _prompt_output_arrays(outputs)
            for index, object_id_raw in enumerate(ids):
                object_id = requested_by_internal.get(int(object_id_raw))
                if object_id is None or index >= len(frame_masks):
                    continue
                masks[object_id][frame_index] = frame_masks[index]
                scores[object_id][frame_index] = (
                    float(probs[index]) if index < len(probs) else 1.0
                )

        # Preserve user-provided seed observations exactly.
        for frame_index, seeded in init_masks_by_frame.items():
            for object_id, mask in seeded.items():
                object_id = int(object_id)
                if object_id in masks:
                    masks[object_id][int(frame_index)] = np.asarray(mask, dtype=bool)
                    scores[object_id][int(frame_index)] = max(
                        scores[object_id][int(frame_index)], 1.0,
                    )
        return {
            "masks": masks,
            "scores": scores,
            "num_frames": len(pil_frames),
            "num_objects": len(all_object_ids),
            "backend": SERVICE_CONFIG.get("version", "sam3.1"),
            "prompt_diagnostics": prompt_diagnostics,
            "object_id_map": {
                int(requested_id): int(internal_id)
                for requested_id, internal_id in internal_by_requested.items()
            },
        }
    finally:
        _close_session(session_id)


def _memory_stats() -> Dict[str, Any]:
    result = {
        "backend": SERVICE_CONFIG.get("version", "sam3.1"),
        "checkpoint": SERVICE_CONFIG.get("checkpoint"),
        "checkpoint_bytes": SERVICE_CONFIG.get("checkpoint_bytes"),
        "grouped_detection": bool(
            SERVICE_CONFIG.get("grouped_detection", True)
        ),
        "reuse_image_backbone": bool(
            SERVICE_CONFIG.get("reuse_image_backbone", True)
        ),
        "cuda_visible_devices": SERVICE_CONFIG.get("cuda_visible_devices"),
        "physical_gpu_index": SERVICE_CONFIG.get("physical_gpu_index"),
        "uptime_seconds": time.time() - float(SERVICE_STATE["started_at"]),
        **SERVICE_STATE,
    }
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        result.update({
            "device": str(torch.cuda.current_device()),
            "free_bytes": int(free),
            "total_bytes": int(total),
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "reserved_bytes": int(torch.cuda.memory_reserved()),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        })
    return result


def _dispatch(request: Mapping[str, Any]) -> Dict[str, Any]:
    command = request.get("command")
    if command in ("detect_and_segment", "detect_only"):
        result = _detect_one(
            request["image"],
            request.get("text_prompt", "object"),
            box_threshold=float(request.get("box_threshold", 0.25)),
            max_detections=int(request.get("max_detections", 50)),
        )
        if command == "detect_only":
            result.pop("masks", None)
            result.pop("sam_scores", None)
        return result
    if command == "detect_and_segment_batch":
        return {
            "results": _detect_batch(request.get("items", [])),
            "backend": SERVICE_CONFIG.get("version", "sam3.1"),
        }
    if command == "segment_from_box":
        return _segment_from_box(
            request["image"],
            request["box_xyxy"],
            output_prob_thresh=float(
                request.get("output_prob_thresh", 0.0)
            ),
            max_detections=int(request.get("max_detections", 3)),
        )
    if command == "segment_from_box_batch":
        return {
            "results": _segment_from_box_batch(request.get("items", [])),
            "backend": SERVICE_CONFIG.get("version", "sam3.1"),
        }
    if command == "propagate_video_masks":
        frame_index = int(request.get("init_frame_idx", 0))
        return _propagate_masks(
            request.get("frames", []),
            {frame_index: request.get("init_masks", {})},
        )
    if command == "propagate_video_masks_multi_seed":
        return _propagate_masks(
            request.get("frames", []),
            request.get("init_masks_by_frame", {}),
        )
    if command == "memory_stats":
        return _memory_stats()
    if command == "trim_cache":
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"status": "ok", **_memory_stats()}
    raise ValueError(f"unsupported command: {command!r}")


class _ThreadingUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class _RequestHandler(socketserver.BaseRequestHandler):
    def _recv_exact(self, size: int) -> bytes | None:
        data = bytearray(size)
        view = memoryview(data)
        offset = 0
        while offset < size:
            count = self.request.recv_into(view[offset:], size - offset)
            if count == 0:
                return None
            offset += count
        return bytes(data)

    def handle(self) -> None:
        while True:
            header = self._recv_exact(4)
            if header is None:
                return
            length = struct.unpack(">I", header)[0]
            if length > MAX_MESSAGE_BYTES:
                return
            payload = self._recv_exact(length)
            if payload is None:
                return
            started = time.perf_counter()
            try:
                request = _load_request(payload)
                # The public predictor applies BF16 autocast to prompt
                # insertion but (in the current SAM3 release) not to the full
                # propagation generator.  Keeping one outer autocast context
                # prevents BF16 activations from reaching FP32 convolution
                # biases on PyTorch 2.7 while preserving the intended model
                # precision and memory footprint.
                with MODEL_LOCK, torch.inference_mode(), torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=torch.cuda.is_available(),
                ):
                    response = _dispatch(request)
                SERVICE_STATE["requests"] += 1
            except Exception as exc:
                SERVICE_STATE["failures"] += 1
                response = {"error": f"{type(exc).__name__}: {exc}"}
            elapsed = time.perf_counter() - started
            SERVICE_STATE["last_request_seconds"] = elapsed
            SERVICE_STATE["inference_seconds"] += elapsed
            encoded = pickle.dumps(response, protocol=pickle.HIGHEST_PROTOCOL)
            self.request.sendall(struct.pack(">I", len(encoded)))
            self.request.sendall(encoded)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", default="/tmp/sam3.1.sock")
    parser.add_argument("--version", choices=("sam3", "sam3.1"), default="sam3.1")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--max-objects", type=int, default=16)
    parser.add_argument("--multiplex-count", type=int, default=16)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--warm-up", action="store_true")
    parser.add_argument("--use-fa3", action="store_true")
    parser.add_argument("--offload-video-to-cpu", action="store_true")
    parser.add_argument(
        "--grouped-detection",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Reuse one SAM session for equal-image batch items sharing group_key. "
            "Use --no-grouped-detection for the legacy one-session-per-item path."
        ),
    )
    parser.add_argument(
        "--reuse-image-backbone",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Cache prompt-independent SAM3.1 visual features inside a verified "
            "same-frame group. Use --no-reuse-image-backbone for rollback."
        ),
    )
    return parser.parse_args()


def main() -> int:
    global PREDICTOR
    args = _parse_args()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    physical_gpu_index = None
    if cuda_visible_devices is not None:
        visible_tokens = [
            value.strip() for value in cuda_visible_devices.split(",")
            if value.strip()
        ]
        if len(visible_tokens) == 1 and visible_tokens[0].isdigit():
            physical_gpu_index = int(visible_tokens[0])
    SERVICE_CONFIG.update({
        "version": args.version,
        "checkpoint": str(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "offload_video_to_cpu": bool(args.offload_video_to_cpu),
        "grouped_detection": bool(args.grouped_detection),
        "reuse_image_backbone": bool(args.reuse_image_backbone),
        "cuda_visible_devices": cuda_visible_devices,
        "physical_gpu_index": physical_gpu_index,
    })
    # Some single-GPU schedulers export blank rank fields. SAM expects integers.
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        if key in os.environ and not os.environ[key].strip():
            del os.environ[key]
    from sam3.model_builder import build_sam3_predictor

    PREDICTOR = build_sam3_predictor(
        checkpoint_path=str(checkpoint),
        version=args.version,
        compile=bool(args.compile),
        warm_up=bool(args.warm_up),
        max_num_objects=int(args.max_objects),
        multiplex_count=int(args.multiplex_count),
        use_fa3=bool(args.use_fa3),
        use_rope_real=bool(args.use_fa3),
        async_loading_frames=False,
    )
    socket_path = Path(args.socket)
    if socket_path.exists():
        socket_path.unlink()
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    server = _ThreadingUnixServer(str(socket_path), _RequestHandler)
    os.chmod(socket_path, 0o600)

    def stop_server(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop_server)
    signal.signal(signal.SIGINT, stop_server)
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        server.server_close()
        if socket_path.exists():
            socket_path.unlink()
        if hasattr(PREDICTOR, "shutdown"):
            PREDICTOR.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
