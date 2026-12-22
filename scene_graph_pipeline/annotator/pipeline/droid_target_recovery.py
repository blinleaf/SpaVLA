"""Metric-gated visual-prompt recovery for DROID operated objects.

The box supplied to SAM3.1 is only a visual prompt.  A returned mask becomes
an operated-object observation only when both fixed RGB-D views independently
back-project it to the same base-frame point.  An identity-bound RoboInter
object box may instead establish target semantics in one fixed view; the mask
still comes from SAM3.1 and its geometry still comes from DROID GT depth.
When direct wrist target RGB-D is available, it remains a strict third gate for
generic box prompts.  For an identity-bound human-reviewed fixed-view mask it
is diagnostic only because the moving view can expose a different surface.
No box pixels, EEF pixels, or monocular depth are ever published as object
geometry.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from annotator.datasets.droid.gt_multiview import (
    annotation_to_depth_index,
    project_base_point,
)
from annotator.pipeline.droid_gt_geometry import _mask_to_base_points
from annotator.pipeline.metric_3d.robot_cad import get_robot_cad_profile
from annotator.visualization.episode_objects import (
    TrackedObjectInstance,
    _rgb_color_consistency,
)


_COLOR_WORDS = frozenset({
    "black", "blue", "brown", "copper", "gray", "green", "grey",
    "orange", "pink", "purple", "red", "silver", "white", "yellow",
})

# RoboInter occasionally annotates the articulated assembly rather than the
# small operated part named by its object list (for example, the whole door
# for ``black door handle``).  These pairs are deliberately explicit: a large
# reviewed mask must never be relabelled as an arbitrary nearby object.
_ARTICULATED_PARENT_HEADS = {
    "button": frozenset({
        "bin", "board", "coffeemaker", "machine", "oven", "remote",
        "stove", "toaster",
    }),
    "handle": frozenset({
        "cabinet", "clamp", "door", "drawer", "faucet", "tap",
    }),
    "knob": frozenset({
        "clamp", "faucet", "oven", "stove", "stovetop", "tap",
    }),
    "latch": frozenset({"bin", "cabinet", "door", "drawer", "lid"}),
    "lever": frozenset({"dispenser", "machine", "toaster"}),
    "switch": frozenset({
        "adapter", "cord", "lamp", "machine", "strip", "toaster",
    }),
}

_MINIMUM_REVIEWED_PARENT_MASK_AREA_RATIO = 0.06
_MINIMUM_REVIEWED_PARENT_BOX_AREA_RATIO = 0.08
_REVIEWED_PAIR_BASE_ERROR_M = 0.040

_DROID_CAD = get_robot_cad_profile("droid")
if _DROID_CAD is None:  # pragma: no cover - import-time invariant
    raise RuntimeError("the pinned DROID Franka Hand CAD profile is missing")
_DROID_TCP_FROM_GRIPPER_M = np.asarray(
    _DROID_CAD.tcp_from_gripper_xyz_m, dtype=np.float64,
)


def _tokens(value: Any) -> tuple[str, ...]:
    return tuple(
        token[:-1] if len(token) > 3 and token.endswith("s") else token
        for token in re.findall(r"[a-z0-9]+", str(value or "").lower())
    )


def _semantic_match(value: Any, requested: Any) -> bool:
    left, right = set(_tokens(value)), set(_tokens(requested))
    if not left or not right:
        return False
    left_colors, right_colors = left & _COLOR_WORDS, right & _COLOR_WORDS
    if left_colors and right_colors and left_colors.isdisjoint(right_colors):
        return False
    return left <= right or right <= left


def _unique_target_head(
    requested_target: str,
    expected_object_labels: Sequence[str],
) -> bool:
    words = _tokens(requested_target)
    if not words:
        return False
    head = words[-1]
    return sum(
        bool(_tokens(label) and _tokens(label)[-1] == head)
        for label in expected_object_labels
    ) == 1


def _reviewed_articulated_parent_label(
    requested_target: str,
    expected_object_labels: Sequence[str],
    task_instruction: str,
    *,
    median_mask_area_ratio: float,
    median_box_area_ratio: float,
) -> Optional[str]:
    """Resolve one explicit part/assembly mismatch, or fail closed.

    The rule needs four independent signals: an operated-part head noun, a
    compatible parent in the authoritative object list, that parent's head in
    the task instruction, and both a reviewed mask and its human box that are
    implausibly large for the named part.  This is semantic routing only; it
    does not manufacture metric geometry.
    """

    target_tokens = _tokens(requested_target)
    if not target_tokens:
        return None
    parent_heads = _ARTICULATED_PARENT_HEADS.get(target_tokens[-1])
    if not parent_heads:
        return None
    if (
        float(median_mask_area_ratio)
        < _MINIMUM_REVIEWED_PARENT_MASK_AREA_RATIO
        or float(median_box_area_ratio)
        < _MINIMUM_REVIEWED_PARENT_BOX_AREA_RATIO
    ):
        return None
    instruction_tokens = set(_tokens(task_instruction))
    candidates = []
    for label in expected_object_labels:
        label_tokens = _tokens(label)
        if (
            not label_tokens
            or _semantic_match(label, requested_target)
            or label_tokens[-1] not in parent_heads
            or label_tokens[-1] not in instruction_tokens
        ):
            continue
        candidates.append(str(label))
    return candidates[0] if len(candidates) == 1 else None


def _subsample(values: Sequence[int], maximum: int) -> list[int]:
    ordered = sorted(set(int(value) for value in values))
    if len(ordered) <= maximum:
        return ordered
    positions = np.linspace(0, len(ordered) - 1, maximum).round().astype(int)
    return list(dict.fromkeys(ordered[int(position)] for position in positions))


def _priority_subsample(
    values: Sequence[int],
    priorities: Sequence[int],
    maximum: int,
) -> list[int]:
    """Retain interaction/end-point evidence before uniform coverage."""

    ordered = sorted(set(int(value) for value in values))
    if len(ordered) <= int(maximum):
        return ordered
    selected: list[int] = []
    for raw_priority in priorities:
        if not ordered:
            break
        priority = int(raw_priority)
        nearest = min(ordered, key=lambda value: (abs(value - priority), value))
        if nearest not in selected:
            selected.append(nearest)
        if len(selected) >= int(maximum):
            return sorted(selected)
    for value in _subsample(ordered, int(maximum)):
        if value not in selected:
            selected.append(value)
        if len(selected) >= int(maximum):
            break
    return sorted(selected)


def _mask_center(mask: np.ndarray) -> Optional[np.ndarray]:
    rows, columns = np.where(np.asarray(mask, dtype=bool))
    if not len(rows):
        return None
    return np.asarray(
        [float(np.median(columns)), float(np.median(rows))],
        dtype=np.float64,
    )


def _candidate_masks(result: Mapping[str, Any]) -> list[tuple[np.ndarray, float]]:
    masks = np.asarray(result.get("masks", ()), dtype=bool)
    scores = np.asarray(
        result.get("detection_scores", result.get("sam_scores", ())),
        dtype=np.float64,
    ).reshape(-1)
    if masks.ndim != 3:
        return []
    count = min(len(masks), len(scores))
    return [
        (masks[index], float(scores[index]))
        for index in np.argsort(scores[:count])[::-1]
    ]


def _minimum_points_to_mask_distance_px(
    mask: np.ndarray,
    points: np.ndarray,
) -> Optional[float]:
    """Return the closest annotated contact point to a direct SAM pixel."""

    rows, columns = np.where(np.asarray(mask, dtype=bool))
    pixels = np.stack((columns, rows), axis=1).astype(np.float64)
    contact_points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not len(pixels) or not len(contact_points):
        return None
    return float(np.sqrt(np.min(np.sum(
        np.square(contact_points[:, None, :] - pixels[None, :, :]),
        axis=2,
    ))))


def _mask_fraction_inside_box(
    mask: np.ndarray,
    box_xyxy: np.ndarray,
) -> float:
    """Fraction of direct mask pixels inside an identity-bound human box."""

    boolean = np.asarray(mask, dtype=bool)
    if boolean.ndim != 2:
        return 0.0
    area = int(boolean.sum())
    if area <= 0:
        return 0.0
    height, width = boolean.shape
    box = np.asarray(box_xyxy, dtype=np.float64).reshape(-1)
    if box.shape != (4,) or not np.isfinite(box).all():
        return 0.0
    x0 = max(0, min(width, int(math.floor(box[0]))))
    y0 = max(0, min(height, int(math.floor(box[1]))))
    x1 = max(0, min(width, int(math.ceil(box[2]))))
    y1 = max(0, min(height, int(math.ceil(box[3]))))
    if x0 >= x1 or y0 >= y1:
        return 0.0
    return float(boolean[y0:y1, x0:x1].sum() / area)


def _metric_mask_intersection(
    mask: np.ndarray,
    depth_mm: np.ndarray,
    camera: Any,
    center_base: np.ndarray,
    *,
    radius_m: float,
) -> Optional[np.ndarray]:
    """Keep only direct SAM pixels supported near an independent 3-D centre."""

    boolean = np.asarray(mask, dtype=bool)
    rows, columns = np.where(boolean)
    if len(rows) < 20:
        return None
    depth_m = np.asarray(depth_mm)[rows, columns].astype(np.float64) / 1000.0
    finite = np.isfinite(depth_m) & (depth_m > 0.05) & (depth_m < 5.0)
    if int(finite.sum()) < 20:
        return None
    rows, columns, depth_m = rows[finite], columns[finite], depth_m[finite]
    x = (
        (columns.astype(np.float64) - camera.K[0, 2])
        * depth_m / camera.K[0, 0]
    )
    y = (
        (rows.astype(np.float64) - camera.K[1, 2])
        * depth_m / camera.K[1, 1]
    )
    points_camera = np.stack(
        (x, y, depth_m, np.ones_like(depth_m)), axis=1,
    )
    points_base = (camera.cam_to_base @ points_camera.T).T[:, :3]
    keep = np.linalg.norm(
        points_base - np.asarray(center_base, dtype=np.float64), axis=1,
    ) <= float(radius_m)
    if int(keep.sum()) < 20:
        return None
    refined = np.zeros_like(boolean)
    refined[rows[keep], columns[keep]] = True
    return refined


def _new_target_instance(
    requested_target: str,
    *,
    instance_id: str,
    n_frames: int,
    selected: Mapping[int, Mapping[str, Any]],
    semantic_from_wrist: bool,
    semantic_from_robointer: bool = False,
    metric_validated: bool = True,
) -> TrackedObjectInstance:
    masks: list[Optional[np.ndarray]] = [None] * n_frames
    scores = [0.0] * n_frames
    for frame_index, item in selected.items():
        masks[int(frame_index)] = np.asarray(item["mask"], dtype=bool).copy()
        scores[int(frame_index)] = float(item["score"])
    observed = sorted(selected)
    confidence = float(np.median([
        float(item["score"]) for item in selected.values()
    ]))
    segmentation_sources = sorted(set(
        str(item.get("segmentation_source") or "unknown")
        for item in selected.values()
    ))
    has_reviewed_mask = (
        "robointer_human_reviewed_sam2_mask" in segmentation_sources
    )
    has_formal_robointer_box = any(
        bool(item.get("formal_robointer_box")) for item in selected.values()
    )
    has_reviewed_identity = any(
        bool(item.get("reviewed_target_identity_bound"))
        for item in selected.values()
    )
    uses_visual_box_prompt = any(
        bool(item.get("formal_robointer_box"))
        or str(item.get("segmentation_source") or "")
        == "sam31_direct_box_prompt"
        for item in selected.values()
    )
    reviewed_identity_sources = sorted(set(
        str(item.get("reviewed_identity_source"))
        for item in selected.values()
        if item.get("reviewed_identity_source")
    ))
    reviewed_direct_frames = sorted(
        int(frame_index) for frame_index, item in selected.items()
        if str(item.get("segmentation_source") or "")
        == "robointer_human_reviewed_sam2_mask"
    )
    reviewed_contact_frames = sorted(
        int(frame_index) for frame_index, item in selected.items()
        if str(item.get("segmentation_source") or "")
        == "robointer_human_reviewed_sam2_mask"
        and item.get("contact_point_to_mask_distance_px") is not None
    )
    metric_filtered_frames = sorted(
        int(frame_index) for frame_index, item in selected.items()
        if bool(item.get("metric_filtered"))
    )
    return TrackedObjectInstance(
        instance_id=instance_id,
        label=str(requested_target),
        display_name=str(requested_target),
        masks=masks,
        scores=scores,
        raw_masks=[None if mask is None else mask.copy() for mask in masks],
        metric_masks=(
            [] if metric_validated else [None] * n_frames
        ),
        amodal_masks=[None] * n_frames,
        reference_frame_indices=tuple(observed),
        first_visible_frame=observed[0],
        last_visible_frame=observed[-1],
        identity_confidence=float(np.clip(0.80 * confidence, 0.55, 0.90)),
        semantic_confidence=float(np.clip(
            (
                0.92 if semantic_from_robointer else
                0.85 if semantic_from_wrist else 0.65
            ) * confidence,
            0.50,
            0.95,
        )),
        identity_flags=[
            (
                "droid_metric_cross_view_box_prompt_recovery"
                if metric_validated else
                "droid_reviewed_target_visibility_recovery"
            ),
            *(
                ["box_is_visual_prompt_not_mask"]
                if uses_visual_box_prompt else []
            ),
            *(
                [
                    "robointer_human_reviewed_sam2_direct_mask",
                    *(
                        ["reviewed_mask_intersected_with_droid_gt_depth"]
                        if metric_validated else
                        ["reviewed_visibility_separate_from_metric_masks"]
                    ),
                ]
                if has_reviewed_mask else []
            ),
            *(
                ["robointer_contact_point_mask_verified"]
                if reviewed_contact_frames else []
            ),
            *(
                ["sam_mask_intersected_with_independent_metric_support"]
                if metric_filtered_frames else []
            ),
            (
                (
                    (
                        "identity_bound_robointer_box_plus_droid_gt_depth"
                        if metric_validated else
                        "identity_bound_robointer_box_without_metric_depth"
                    )
                    if has_formal_robointer_box else
                    (
                        "identity_bound_single_reviewed_track_plus_droid_gt_depth"
                        if metric_validated else
                        "identity_bound_single_reviewed_track_without_metric_depth"
                    )
                    if has_reviewed_identity else
                    "identity_bound_robointer_cross_view_plus_droid_gt_depth"
                ) if semantic_from_robointer else
                "same_target_wrist_rgbd_cross_validated"
                if semantic_from_wrist
                else "eef_contact_dual_fixed_rgbd_cross_validated"
            ),
        ],
        recovery_diagnostics={
            "source": (
                "droid_metric_cross_view_box_prompt_recovery"
                if metric_validated else
                "droid_reviewed_target_visibility_recovery"
            ),
            "direct_segmentation_sources": segmentation_sources,
            "direct_frame_indices": observed,
            "reviewed_direct_frame_indices": reviewed_direct_frames,
            "reviewed_contact_frame_indices": reviewed_contact_frames,
            "mask_pixels_synthesized": False,
            "metric_geometry_synthesized": False,
            "metric_masks_separated_from_visibility": bool(
                not metric_validated
            ),
            "metric_filtered_frame_indices": metric_filtered_frames,
            "robointer_semantic_box": bool(has_formal_robointer_box),
            "reviewed_target_identity_bound": bool(has_reviewed_identity),
            "reviewed_identity_sources": reviewed_identity_sources,
        },
    )


def _new_reviewed_parent_instance(
    parent_label: str,
    *,
    instance_id: str,
    n_frames: int,
    selected: Mapping[int, Mapping[str, Any]],
) -> TrackedObjectInstance:
    """Create an assembly track from directly reviewed masks only."""

    masks: list[Optional[np.ndarray]] = [None] * n_frames
    scores = [0.0] * n_frames
    for frame_index, item in selected.items():
        masks[int(frame_index)] = np.asarray(item["mask"], dtype=bool).copy()
        scores[int(frame_index)] = float(item["score"])
    observed = sorted(int(value) for value in selected)
    confidence = float(np.median([
        float(item["score"]) for item in selected.values()
    ]))
    return TrackedObjectInstance(
        instance_id=instance_id,
        label=str(parent_label),
        display_name=str(parent_label),
        masks=masks,
        scores=scores,
        raw_masks=[None if mask is None else mask.copy() for mask in masks],
        amodal_masks=[None] * n_frames,
        reference_frame_indices=tuple(observed),
        first_visible_frame=observed[0],
        last_visible_frame=observed[-1],
        identity_confidence=float(np.clip(0.86 * confidence, 0.70, 0.92)),
        semantic_confidence=float(np.clip(0.90 * confidence, 0.75, 0.95)),
        identity_flags=[
            "robointer_human_reviewed_sam2_direct_mask",
            "articulated_part_parent_semantic_routing",
            "parent_identity_bound_by_object_list_instruction_and_extent",
        ],
        recovery_diagnostics={
            "source": "robointer_reviewed_articulated_parent_routing",
            "direct_segmentation_sources": [
                "robointer_human_reviewed_sam2_mask"
            ],
            "reviewed_direct_frame_indices": observed,
            "mask_pixels_synthesized": False,
            "metric_geometry_synthesized": False,
        },
    )


def _merge_reviewed_parent_masks(
    instance: TrackedObjectInstance,
    selected: Mapping[int, Mapping[str, Any]],
    *,
    n_frames: int,
) -> dict[str, Any]:
    """Merge stronger direct reviewed assembly masks into one parent track."""

    masks = list(instance.masks[:n_frames])
    masks.extend([None] * (n_frames - len(masks)))
    if len(instance.raw_masks) == len(instance.masks):
        raw_masks = list(instance.raw_masks[:n_frames])
        raw_masks.extend([None] * (n_frames - len(raw_masks)))
    else:
        raw_masks = [
            None if mask is None else np.asarray(mask, dtype=bool).copy()
            for mask in masks
        ]
    scores = list(instance.scores[:n_frames])
    scores.extend([0.0] * (n_frames - len(scores)))
    filled, replaced, confirmed = [], [], []
    for raw_frame_index, item in selected.items():
        frame_index = int(raw_frame_index)
        candidate = np.asarray(item["mask"], dtype=bool).copy()
        previous = raw_masks[frame_index]
        if previous is None or int(np.asarray(previous, dtype=bool).sum()) < 20:
            filled.append(frame_index)
        elif _mask_iou(previous, candidate) < 0.10:
            replaced.append(frame_index)
        else:
            confirmed.append(frame_index)
        masks[frame_index] = candidate.copy()
        raw_masks[frame_index] = candidate
        scores[frame_index] = float(item["score"])
    observed = [
        index for index, mask in enumerate(raw_masks)
        if mask is not None and int(np.asarray(mask, dtype=bool).sum()) >= 20
    ]
    instance.masks = masks
    instance.raw_masks = raw_masks
    instance.scores = scores
    instance.reference_frame_indices = tuple(sorted(set([
        *instance.reference_frame_indices, *selected,
    ])))
    instance.first_visible_frame = observed[0] if observed else None
    instance.last_visible_frame = observed[-1] if observed else None
    instance.identity_confidence = max(float(instance.identity_confidence), 0.86)
    instance.semantic_confidence = max(float(instance.semantic_confidence), 0.90)
    instance.identity_flags = list(dict.fromkeys([
        *instance.identity_flags,
        "robointer_human_reviewed_sam2_direct_mask",
        "articulated_part_parent_semantic_routing",
        "parent_identity_bound_by_object_list_instruction_and_extent",
    ]))
    diagnostics = dict(instance.recovery_diagnostics or {})
    diagnostics.update({
        "reviewed_parent_routing_applied": True,
        "reviewed_direct_frame_indices": sorted(int(value) for value in selected),
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
    })
    instance.recovery_diagnostics = diagnostics
    return {
        "mode": "enriched_existing",
        "instance_id": instance.instance_id,
        "filled_frame_indices": sorted(filled),
        "replaced_conflict_frame_indices": sorted(replaced),
        "confirmed_frame_indices": sorted(confirmed),
        "direct_frames_after": len(observed),
    }


def _direct_mask_count(instance: TrackedObjectInstance) -> int:
    source = (
        instance.raw_masks
        if len(instance.raw_masks) == len(instance.masks)
        else instance.masks
    )
    return sum(
        mask is not None and int(np.asarray(mask, dtype=bool).sum()) >= 20
        for mask in source
    )


def _mask_iou(first: Any, second: Any) -> float:
    if first is None or second is None:
        return 0.0
    left = np.asarray(first, dtype=bool)
    right = np.asarray(second, dtype=bool)
    if left.shape != right.shape:
        return 0.0
    union = int(np.logical_or(left, right).sum())
    if union <= 0:
        return 0.0
    return float(np.logical_and(left, right).sum() / union)


def _select_existing_target_instance(
    instances: Sequence[TrackedObjectInstance],
    requested_target: str,
    selected: Mapping[int, Mapping[str, Any]],
) -> Optional[TrackedObjectInstance]:
    """Resolve an existing semantic track with formal-mask overlap."""

    matches = [
        instance for instance in instances
        if _semantic_match(instance.label, requested_target)
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        return None
    ranked = []
    for instance in matches:
        source = (
            instance.raw_masks
            if len(instance.raw_masks) == len(instance.masks)
            else instance.masks
        )
        overlaps = [
            _mask_iou(
                source[int(frame_index)]
                if int(frame_index) < len(source) else None,
                item.get("mask"),
            )
            for frame_index, item in selected.items()
        ]
        positive = [value for value in overlaps if value >= 0.10]
        ranked.append((
            len(positive),
            float(np.median(positive)) if positive else 0.0,
            _direct_mask_count(instance),
            float(instance.identity_confidence),
            instance,
        ))
    ranked.sort(key=lambda row: row[:4], reverse=True)
    best = ranked[0]
    runner_up = ranked[1]
    if best[0] <= 0:
        return None
    if best[:2] == runner_up[:2]:
        return None
    return best[-1]


def _merge_selected_target_masks(
    instance: TrackedObjectInstance,
    selected: Mapping[int, Mapping[str, Any]],
    *,
    n_frames: int,
    semantic_from_robointer: bool,
) -> dict[str, Any]:
    """Fill/replace a target track only with independently gated masks."""

    masks = list(instance.masks[:n_frames])
    masks.extend([None] * (n_frames - len(masks)))
    if len(instance.raw_masks) == len(instance.masks):
        raw_masks = list(instance.raw_masks[:n_frames])
        raw_masks.extend([None] * (n_frames - len(raw_masks)))
    else:
        raw_masks = [
            None if mask is None else np.asarray(mask, dtype=bool).copy()
            for mask in masks
        ]
    scores = list(instance.scores[:n_frames])
    scores.extend([0.0] * (n_frames - len(scores)))
    filled: list[int] = []
    replaced_conflicts: list[int] = []
    confirmed: list[int] = []
    for raw_frame_index, item in selected.items():
        frame_index = int(raw_frame_index)
        candidate = np.asarray(item["mask"], dtype=bool).copy()
        previous = raw_masks[frame_index]
        if previous is None or int(np.asarray(previous, dtype=bool).sum()) < 20:
            filled.append(frame_index)
        elif _mask_iou(previous, candidate) < 0.10:
            replaced_conflicts.append(frame_index)
        else:
            confirmed.append(frame_index)
        # The replacement is still a direct segmentation mask. It has already
        # passed fixed-view GT-depth validation (and contact/wrist validation
        # when those observations exist), whereas the old text-grounded mask
        # has not passed this identity-bound test.
        masks[frame_index] = candidate.copy()
        raw_masks[frame_index] = candidate
        scores[frame_index] = float(item["score"])
    instance.masks = masks
    instance.raw_masks = raw_masks
    instance.scores = scores
    observed = [
        index for index, mask in enumerate(raw_masks)
        if mask is not None and int(np.asarray(mask, dtype=bool).sum()) >= 20
    ]
    instance.reference_frame_indices = tuple(sorted(set([
        *instance.reference_frame_indices, *selected,
    ])))
    instance.first_visible_frame = observed[0] if observed else None
    instance.last_visible_frame = observed[-1] if observed else None
    confidence = float(np.median([
        float(item["score"]) for item in selected.values()
    ]))
    segmentation_sources = sorted(set(
        str(item.get("segmentation_source") or "unknown")
        for item in selected.values()
    ))
    reviewed_direct_frames = sorted(
        int(frame_index) for frame_index, item in selected.items()
        if str(item.get("segmentation_source") or "")
        == "robointer_human_reviewed_sam2_mask"
    )
    reviewed_contact_frames = sorted(
        int(frame_index) for frame_index, item in selected.items()
        if str(item.get("segmentation_source") or "")
        == "robointer_human_reviewed_sam2_mask"
        and item.get("contact_point_to_mask_distance_px") is not None
    )
    has_formal_robointer_box = any(
        bool(item.get("formal_robointer_box")) for item in selected.values()
    )
    has_reviewed_identity = any(
        bool(item.get("reviewed_target_identity_bound"))
        for item in selected.values()
    )
    uses_visual_box_prompt = any(
        bool(item.get("formal_robointer_box"))
        or str(item.get("segmentation_source") or "")
        == "sam31_direct_box_prompt"
        for item in selected.values()
    )
    reviewed_identity_sources = sorted(set(
        str(item.get("reviewed_identity_source"))
        for item in selected.values()
        if item.get("reviewed_identity_source")
    ))
    instance.identity_confidence = max(
        float(instance.identity_confidence),
        float(np.clip(0.80 * confidence, 0.55, 0.90)),
    )
    if semantic_from_robointer:
        instance.semantic_confidence = max(
            float(instance.semantic_confidence),
            float(np.clip(0.92 * confidence, 0.50, 0.95)),
        )
    instance.identity_flags = list(dict.fromkeys([
        *instance.identity_flags,
        "droid_metric_cross_view_box_prompt_recovery",
        *(
            ["box_is_visual_prompt_not_mask"]
            if uses_visual_box_prompt else []
        ),
        *(
            ["identity_bound_robointer_box_plus_droid_gt_depth"]
            if has_formal_robointer_box else
            ["identity_bound_single_reviewed_track_plus_droid_gt_depth"]
            if has_reviewed_identity else
            ["identity_bound_robointer_cross_view_plus_droid_gt_depth"]
            if semantic_from_robointer else []
        ),
        "formal_metric_masks_merged_into_existing_target",
        *(
            [
                "robointer_human_reviewed_sam2_direct_mask",
                "reviewed_mask_intersected_with_droid_gt_depth",
            ]
            if "robointer_human_reviewed_sam2_mask" in segmentation_sources
            else []
        ),
        *(
            ["robointer_contact_point_mask_verified"]
            if reviewed_contact_frames else []
        ),
    ]))
    diagnostics = dict(instance.recovery_diagnostics or {})
    diagnostics.update({
        "metric_box_enrichment_applied": True,
        "metric_box_enrichment_frame_indices": sorted(int(v) for v in selected),
        "metric_box_filled_frame_indices": sorted(filled),
        "metric_box_replaced_conflict_frame_indices": sorted(
            replaced_conflicts
        ),
        "metric_box_confirmed_frame_indices": sorted(confirmed),
        "direct_segmentation_sources": segmentation_sources,
        "reviewed_direct_frame_indices": reviewed_direct_frames,
        "reviewed_contact_frame_indices": reviewed_contact_frames,
        "robointer_semantic_box": bool(has_formal_robointer_box),
        "reviewed_target_identity_bound": bool(has_reviewed_identity),
        "reviewed_identity_sources": reviewed_identity_sources,
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
    })
    instance.recovery_diagnostics = diagnostics
    return {
        "instance_id": instance.instance_id,
        "filled_frame_indices": sorted(filled),
        "replaced_conflict_frame_indices": sorted(replaced_conflicts),
        "confirmed_frame_indices": sorted(confirmed),
        "direct_frames_after": len(observed),
    }


def _snapshot_metric_masks(
    instance: TrackedObjectInstance,
    *,
    n_frames: int,
) -> None:
    """Freeze the masks that may contribute DROID GT-depth observations.

    Target recovery subsequently adds dense human-reviewed masks for temporal
    visibility.  Those masks are trustworthy segmentation, but their depth is
    not necessarily available or mutually consistent in every frame.  Taking
    this snapshot before the visibility merge keeps the two contracts
    independent.
    """

    source = (
        instance.raw_masks
        if len(instance.raw_masks) == len(instance.masks)
        else instance.masks
    )
    metric_masks = list(source[:n_frames])
    metric_masks.extend([None] * (n_frames - len(metric_masks)))
    instance.metric_masks = [
        None if mask is None else np.asarray(mask, dtype=bool).copy()
        for mask in metric_masks
    ]


def _merge_reviewed_target_visibility_masks(
    instance: TrackedObjectInstance,
    selected: Mapping[int, Mapping[str, Any]],
    *,
    n_frames: int,
) -> dict[str, Any]:
    """Publish direct reviewed visibility without widening metric evidence."""

    masks = list(instance.masks[:n_frames])
    masks.extend([None] * (n_frames - len(masks)))
    if len(instance.raw_masks) == len(instance.masks):
        raw_masks = list(instance.raw_masks[:n_frames])
        raw_masks.extend([None] * (n_frames - len(raw_masks)))
    else:
        raw_masks = [
            None if mask is None else np.asarray(mask, dtype=bool).copy()
            for mask in masks
        ]
    scores = list(instance.scores[:n_frames])
    scores.extend([0.0] * (n_frames - len(scores)))
    filled, replaced, confirmed = [], [], []
    for raw_frame_index, item in selected.items():
        frame_index = int(raw_frame_index)
        candidate = np.asarray(item["mask"], dtype=bool).copy()
        previous = raw_masks[frame_index]
        if previous is None or int(np.asarray(previous, dtype=bool).sum()) < 20:
            filled.append(frame_index)
        elif _mask_iou(previous, candidate) < 0.10:
            replaced.append(frame_index)
        else:
            confirmed.append(frame_index)
        masks[frame_index] = candidate.copy()
        raw_masks[frame_index] = candidate
        scores[frame_index] = max(scores[frame_index], float(item["score"]))
    instance.masks = masks
    instance.raw_masks = raw_masks
    instance.scores = scores
    observed = [
        index for index, mask in enumerate(raw_masks)
        if mask is not None and int(np.asarray(mask, dtype=bool).sum()) >= 20
    ]
    reviewed_frames = sorted(int(value) for value in selected)
    instance.reference_frame_indices = tuple(sorted(set([
        *instance.reference_frame_indices, *reviewed_frames,
    ])))
    instance.first_visible_frame = observed[0] if observed else None
    instance.last_visible_frame = observed[-1] if observed else None
    instance.identity_flags = list(dict.fromkeys([
        *instance.identity_flags,
        "robointer_human_reviewed_sam2_direct_mask",
        "reviewed_visibility_separate_from_metric_masks",
    ]))
    diagnostics = dict(instance.recovery_diagnostics or {})
    diagnostics.update({
        "reviewed_direct_frame_indices": reviewed_frames,
        "reviewed_visibility_frame_indices": reviewed_frames,
        "reviewed_visibility_masks_merged": True,
        "metric_masks_separated_from_visibility": True,
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
    })
    instance.recovery_diagnostics = diagnostics
    return {
        "reviewed_visibility_frame_indices": reviewed_frames,
        "reviewed_visibility_filled_frame_indices": sorted(filled),
        "reviewed_visibility_replaced_frame_indices": sorted(replaced),
        "reviewed_visibility_confirmed_frame_indices": sorted(confirmed),
        "direct_frames_after": len(observed),
    }


def merge_sam31_metric_masks_into_reviewed_target(
    instances: Sequence[TrackedObjectInstance],
    sam31_instances: Sequence[TrackedObjectInstance],
    requested_target: str,
    *,
    n_frames: int,
    minimum_common_frames: int = 3,
) -> dict[str, Any]:
    """Attach direct SAM3.1 metric candidates to one reviewed identity.

    A RoboInter mask is authoritative *visibility/identity* evidence, but a
    missing or inconsistent depth sample below that mask must not become
    geometry.  Conversely, discarding a well aligned SAM3.1 target mask in
    that situation loses valid DROID GT depth.  This helper keeps those two
    contracts separate: the reviewed mask remains in ``raw_masks``/``masks``;
    only strongly aligned, direct SAM3.1 pixels are copied to ``metric_masks``
    for the ordinary GT-depth and cross-view geometry checks downstream.

    No pixels are synthesized and no depth value is inspected here.  A text
    track must agree with the reviewed track in at least three common frames,
    over at least half of all common frames.  A near-tied second track is
    rejected so duplicate same-category objects cannot be silently merged.
    """

    minimum_frames = max(3, int(minimum_common_frames))
    report: dict[str, Any] = {
        "status": "not_merged",
        "policy": "reviewed_identity_sam31_metric_mask_alignment_v1",
        "requested_target": str(requested_target),
        "minimum_common_frames": minimum_frames,
        "minimum_strong_fraction": 0.50,
        "minimum_overlap_coefficient": 0.45,
        "maximum_area_factor": 8.0,
        "maximum_center_distance_image_diagonal_ratio": 0.06,
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
        "reviewed_mask_depth_used": False,
        "candidate_diagnostics": [],
    }
    if n_frames <= 0:
        report["reason"] = "empty_timeline"
        return report

    reviewed_required_flags = {
        "robointer_human_reviewed_sam2_direct_mask",
        "reviewed_visibility_separate_from_metric_masks",
    }
    reviewed_targets = [
        instance for instance in instances
        if _semantic_match(instance.label, requested_target)
        and reviewed_required_flags.issubset(set(instance.identity_flags))
    ]
    if len(reviewed_targets) != 1:
        report["reason"] = (
            "reviewed_target_missing" if not reviewed_targets
            else "reviewed_target_ambiguous"
        )
        report["reviewed_target_count"] = len(reviewed_targets)
        return report
    reviewed = reviewed_targets[0]
    reviewed_source = (
        reviewed.raw_masks
        if len(reviewed.raw_masks) == len(reviewed.masks)
        else reviewed.masks
    )

    def valid_mask_at(
        source: Sequence[Optional[np.ndarray]], frame_index: int,
    ) -> Optional[np.ndarray]:
        if frame_index >= len(source) or source[frame_index] is None:
            return None
        mask = np.asarray(source[frame_index], dtype=bool)
        if mask.ndim != 2 or int(mask.sum()) < 20:
            return None
        return mask

    ranked: list[tuple[tuple[Any, ...], TrackedObjectInstance, dict[str, Any]]] = []
    for candidate in sam31_instances:
        if not _semantic_match(candidate.label, requested_target):
            continue
        candidate_source = (
            candidate.raw_masks
            if len(candidate.raw_masks) == len(candidate.masks)
            else candidate.masks
        )
        frame_rows: list[dict[str, Any]] = []
        for frame_index in range(n_frames):
            reviewed_mask = valid_mask_at(reviewed_source, frame_index)
            candidate_mask = valid_mask_at(candidate_source, frame_index)
            if reviewed_mask is None or candidate_mask is None:
                continue
            if reviewed_mask.shape != candidate_mask.shape:
                continue
            reviewed_area = int(reviewed_mask.sum())
            candidate_area = int(candidate_mask.sum())
            intersection = int(np.logical_and(
                reviewed_mask, candidate_mask,
            ).sum())
            union = reviewed_area + candidate_area - intersection
            overlap_coefficient = float(
                intersection / max(1, min(reviewed_area, candidate_area))
            )
            iou = float(intersection / max(1, union))
            area_factor = float(max(
                reviewed_area / max(1, candidate_area),
                candidate_area / max(1, reviewed_area),
            ))
            reviewed_center = _mask_center(reviewed_mask)
            candidate_center = _mask_center(candidate_mask)
            diagonal = float(np.hypot(*reviewed_mask.shape))
            center_distance = (
                float(np.linalg.norm(reviewed_center - candidate_center))
                if reviewed_center is not None and candidate_center is not None
                else math.inf
            )
            maximum_center_distance = max(4.0, 0.06 * diagonal)
            strong = bool(
                overlap_coefficient >= 0.45
                and area_factor <= 8.0
                and center_distance <= maximum_center_distance
            )
            frame_rows.append({
                "frame_index": int(frame_index),
                "strong": strong,
                "overlap_coefficient": overlap_coefficient,
                "iou": iou,
                "area_factor": area_factor,
                "center_distance_px": center_distance,
            })
        strong_rows = [row for row in frame_rows if row["strong"]]
        common_count = len(frame_rows)
        strong_count = len(strong_rows)
        strong_fraction = float(strong_count / max(1, common_count))
        median_overlap = float(np.median([
            row["overlap_coefficient"] for row in strong_rows
        ])) if strong_rows else 0.0
        median_iou = float(np.median([
            row["iou"] for row in strong_rows
        ])) if strong_rows else 0.0
        median_area_factor = float(np.median([
            row["area_factor"] for row in strong_rows
        ])) if strong_rows else math.inf
        median_center_distance = float(np.median([
            row["center_distance_px"] for row in strong_rows
        ])) if strong_rows else math.inf
        eligible = bool(
            common_count >= minimum_frames
            and strong_count >= minimum_frames
            and strong_fraction >= 0.50
        )
        diagnostics = {
            "instance_id": candidate.instance_id,
            "label": candidate.label,
            "eligible": eligible,
            "common_frames": common_count,
            "strong_frames": strong_count,
            "strong_fraction": round(strong_fraction, 4),
            "median_overlap_coefficient": round(median_overlap, 4),
            "median_iou": round(median_iou, 4),
            "median_area_factor": (
                round(median_area_factor, 4)
                if math.isfinite(median_area_factor) else None
            ),
            "median_center_distance_px": (
                round(median_center_distance, 3)
                if math.isfinite(median_center_distance) else None
            ),
            "strong_frame_indices": [
                int(row["frame_index"]) for row in strong_rows
            ],
        }
        report["candidate_diagnostics"].append(diagnostics)
        if eligible:
            rank = (
                strong_count,
                strong_fraction,
                median_overlap,
                median_iou,
                -median_center_distance,
                float(candidate.identity_confidence),
            )
            ranked.append((rank, candidate, diagnostics))

    if not ranked:
        report["reason"] = "no_persistent_sam31_alignment"
        return report
    ranked.sort(key=lambda row: row[0], reverse=True)
    best_rank, selected, selected_diagnostics = ranked[0]
    if len(ranked) > 1:
        runner_rank, runner, runner_diagnostics = ranked[1]
        near_tie = bool(
            int(runner_rank[0]) >= int(best_rank[0]) - 1
            and float(runner_rank[1]) >= float(best_rank[1]) - 0.10
            and float(runner_rank[2]) >= float(best_rank[2]) - 0.08
        )
        if near_tie:
            report.update({
                "reason": "multiple_sam31_tracks_near_tied",
                "best_candidate_instance_id": selected.instance_id,
                "runner_up_instance_id": runner.instance_id,
                "best_candidate": selected_diagnostics,
                "runner_up_candidate": runner_diagnostics,
            })
            return report

    selected_source = (
        selected.raw_masks
        if len(selected.raw_masks) == len(selected.masks)
        else selected.masks
    )
    existing_metric = list(getattr(reviewed, "metric_masks", ())[:n_frames])
    existing_metric.extend([None] * (n_frames - len(existing_metric)))
    aligned_frames = set(selected_diagnostics["strong_frame_indices"])
    filled, retained = [], []
    for frame_index in sorted(aligned_frames):
        candidate_mask = valid_mask_at(selected_source, frame_index)
        if candidate_mask is None:
            continue
        if existing_metric[frame_index] is None:
            existing_metric[frame_index] = candidate_mask.copy()
            filled.append(frame_index)
        else:
            retained.append(frame_index)
    reviewed.metric_masks = existing_metric
    reviewed.identity_flags = list(dict.fromkeys([
        *reviewed.identity_flags,
        "sam31_metric_mask_identity_confirmed_by_reviewed_visibility",
        "sam31_metric_masks_pending_droid_gt_geometry_validation",
    ]))
    diagnostics = dict(reviewed.recovery_diagnostics or {})
    diagnostics.update({
        "sam31_metric_mask_alignment_policy": report["policy"],
        "sam31_metric_mask_source_instance_id": selected.instance_id,
        "sam31_metric_mask_frame_indices": sorted(set([
            *filled, *retained,
        ])),
        "sam31_metric_mask_filled_frame_indices": filled,
        "sam31_metric_mask_existing_retained_frame_indices": retained,
        "sam31_metric_masks_pending_gt_validation": True,
        "reviewed_mask_depth_used": False,
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
    })
    reviewed.recovery_diagnostics = diagnostics
    report.update({
        "status": "merged",
        "reason": "persistent_sam31_mask_aligned_to_reviewed_target",
        "reviewed_instance_id": reviewed.instance_id,
        "selected_candidate_instance_id": selected.instance_id,
        "selected_candidate": selected_diagnostics,
        "filled_frame_indices": filled,
        "existing_metric_frame_indices_retained": retained,
        "metric_frame_count_after": sum(
            mask is not None for mask in reviewed.metric_masks
        ),
    })
    return report


def recover_droid_target_from_metric_box_prompts(
    *,
    segmentation_client: Any,
    images_by_camera: Mapping[str, Sequence[Any]],
    cameras: Mapping[str, Any],
    target_anchor_schedules: Mapping[str, Mapping[str, Any]],
    wrist_geometry: Sequence[Any],
    eef_positions_base: np.ndarray,
    hand_masks_by_camera: Mapping[str, Sequence[Any]],
    instances_by_camera: Mapping[str, Sequence[TrackedObjectInstance]],
    requested_target: str,
    expected_object_labels: Sequence[str],
    eef_quaternions_wxyz: Optional[np.ndarray] = None,
    task_instruction: str = "",
    external_box_prompts_by_camera: Optional[
        Mapping[str, Mapping[int, Sequence[float]]]
    ] = None,
    external_contact_points_by_camera: Optional[
        Mapping[str, Mapping[int, Sequence[Sequence[float]]]]
    ] = None,
    external_mask_loader: Optional[
        Callable[
            [str, Sequence[int]],
            tuple[Iterable[Mapping[str, Any]], Mapping[str, Any]],
        ]
    ] = None,
    maximum_metric_error_m: float = 0.032,
    maximum_contact_point_error_px: float = 8.0,
    maximum_frames: int = 8,
    dense_external_box_prompts: bool = False,
    dense_reviewed_masks_by_camera: Optional[Mapping[str, bool]] = None,
    single_reviewed_track_candidates_by_camera: Optional[
        Mapping[str, bool]
    ] = None,
) -> tuple[dict[str, list[TrackedObjectInstance]], dict[str, Any]]:
    """Recover a missing or too-sparse target with metric-validated SAM boxes."""

    output = {
        name: list(instances_by_camera.get(name, ()))
        for name in ("ext1_cam", "ext2_cam")
    }
    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "droid_metric_cross_view_direct_mask_recovery_v2",
        "requested_target": str(requested_target),
        "box_is_visual_prompt_not_mask": True,
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
        "maximum_metric_error_m": float(maximum_metric_error_m),
        "reviewed_pair_base_error_m": float(
            max(maximum_metric_error_m, _REVIEWED_PAIR_BASE_ERROR_M)
        ),
        "maximum_contact_point_error_px": float(
            maximum_contact_point_error_px
        ),
        "queried_frames": [],
        "accepted_frame_indices": [],
        "external_box_source": None,
        "external_direct_mask_source": None,
    }
    if set(output) != {"ext1_cam", "ext2_cam"} or any(
        name not in images_by_camera or name not in cameras for name in output
    ):
        report["reason"] = "two_fixed_camera_contract_missing"
        return output, report
    n_frames = len(images_by_camera["ext1_cam"])
    if n_frames == 0 or len(images_by_camera["ext2_cam"]) != n_frames:
        report["reason"] = "fixed_rgb_timeline_invalid"
        return output, report
    direct_before = {
        camera_name: max((
            sum(
                mask is not None and int(np.asarray(mask, dtype=bool).sum()) >= 20
                for mask in (instance.raw_masks or instance.masks)
            )
            for instance in output[camera_name]
            if _semantic_match(instance.label, requested_target)
        ), default=0)
        for camera_name in output
    }
    report["direct_frames_before"] = direct_before

    external_boxes: dict[str, dict[int, np.ndarray]] = {
        "ext1_cam": {}, "ext2_cam": {},
    }
    for camera_name in external_boxes:
        for raw_frame, raw_box in (
            (external_box_prompts_by_camera or {}).get(camera_name, {})
        ).items():
            try:
                frame_index = int(raw_frame)
                box = np.asarray(raw_box, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError):
                continue
            if (
                box.shape == (4,)
                and np.isfinite(box).all()
                and 0 <= frame_index < n_frames
                and 0 <= box[0] < box[2] <= 320
                and 0 <= box[1] < box[3] <= 180
            ):
                external_boxes[camera_name][frame_index] = box
    has_external_boxes = any(external_boxes.values())
    boxless_reviewed_candidates = {
        camera_name: bool(
            (single_reviewed_track_candidates_by_camera or {}).get(
                camera_name, False
            )
            and not external_boxes[camera_name]
        )
        for camera_name in ("ext1_cam", "ext2_cam")
    }
    has_boxless_reviewed_candidates = any(
        boxless_reviewed_candidates.values()
    )
    report.update({
        "external_box_source": (
            "identity_bound_robointer_object_box"
            if has_external_boxes else None
        ),
        "external_direct_mask_source": (
            "robointer_human_reviewed_sam2_mask"
            if external_mask_loader is not None
            and (has_external_boxes or has_boxless_reviewed_candidates)
            else None
        ),
        "boxless_single_reviewed_track_candidates_by_camera": dict(
            boxless_reviewed_candidates
        ),
        "boxless_reviewed_identity_policy": (
            "exact_object_list_single_track_plus_color_or_existing_iou_"
            "plus_optional_strict_peer_cross_view_then_dual_fixed_"
            "droid_gt_depth"
        ),
    })
    # If ordinary text prompting missed the operated target in *both* fixed
    # views, sparse reviewed frames are not enough to distinguish a genuine
    # occlusion from a visible-mask hole.  An identity-bound RoboInter box is
    # strong enough to request the direct mask densely; every returned mask
    # still passes the normal box/contact/GT-depth/cross-view gates below.
    # This is deliberately not enabled for generic EEF crops.
    auto_dense_external_box_prompts = bool(
        has_external_boxes
        and max(direct_before.values(), default=0) == 0
    )
    # ``dense_external_box_prompts`` means that every *formal* RoboInter box
    # should be consumed.  It must not disable the generic EEF/contact box
    # path when an episode has no formal boxes at all.  Previously deformable
    # tasks set this option unconditionally, then the request loop discarded
    # every frame because ``formal_box is None``; no SAM request was issued.
    effective_dense_external_box_prompts = bool(
        has_external_boxes
        and (dense_external_box_prompts or auto_dense_external_box_prompts)
    )
    minimum_existing_direct = max(3, int(math.ceil(0.08 * n_frames)))
    dense_existing_direct = max(6, int(math.ceil(0.20 * n_frames)))
    report["minimum_existing_direct_frames"] = minimum_existing_direct
    report["dense_existing_direct_frames"] = dense_existing_direct
    both_fixed_views_have_minimum_direct = all(
        int(direct_before.get(camera_name, 0)) >= minimum_existing_direct
        for camera_name in ("ext1_cam", "ext2_cam")
    )
    one_fixed_view_has_dense_direct = bool(
        max(direct_before.values(), default=0) >= dense_existing_direct
    )
    report["existing_direct_skip_contract"] = {
        "both_fixed_views_have_minimum_direct": bool(
            both_fixed_views_have_minimum_direct
        ),
        "one_fixed_view_has_dense_direct": bool(
            one_fixed_view_has_dense_direct
        ),
    }
    if (
        (
            both_fixed_views_have_minimum_direct
            or one_fixed_view_has_dense_direct
        )
        and not has_external_boxes
    ):
        report["reason"] = "direct_fixed_target_already_exists"
        return output, report
    # A RoboInter object box is bound to the exact raw episode, fixed view,
    # source frame and manipulated-object subtask.  It therefore resolves a
    # duplicate category (for example two towels) more strongly than a head-
    # noun uniqueness heuristic. Generic EEF/wrist crops retain that gate.
    if (
        not has_external_boxes
        and not _unique_target_head(requested_target, expected_object_labels)
    ):
        report["reason"] = "object_list_target_category_not_unique"
        return output, report
    external_contact_points: dict[str, dict[int, np.ndarray]] = {
        "ext1_cam": {}, "ext2_cam": {},
    }
    for camera_name in external_contact_points:
        for raw_frame, raw_points in (
            (external_contact_points_by_camera or {}).get(camera_name, {})
        ).items():
            try:
                frame_index = int(raw_frame)
                points = np.asarray(raw_points, dtype=np.float64).reshape(-1, 2)
            except (TypeError, ValueError):
                continue
            if (
                0 <= frame_index < n_frames
                and len(points)
                and np.isfinite(points).all()
            ):
                external_contact_points[camera_name][frame_index] = points

    wrist_by_frame = {
        int(index): item
        for index, item in enumerate(wrist_geometry[:n_frames])
        if bool(getattr(item, "valid", False))
        and getattr(item, "center_base", None) is not None
        and np.asarray(item.center_base).shape == (3,)
        and np.isfinite(item.center_base).all()
    }
    semantic_from_wrist = len(wrist_by_frame) >= 3
    if has_external_boxes:
        external_frames = sorted(set(
            frame_index for boxes in external_boxes.values()
            for frame_index in boxes
        ))
        schedule_priorities = []
        for schedule in target_anchor_schedules.values():
            schedule_priorities.extend(
                int(value) for value in (
                    schedule.get("grasp_frame"),
                    schedule.get("release_frame"),
                )
                if value is not None
            )
        contact_priorities = sorted(set(
            frame_index
            for points_by_frame in external_contact_points.values()
            for frame_index in points_by_frame
        ))
        wrist_priorities = sorted(set(wrist_by_frame) & set(external_frames))
        endpoint_priorities = (
            [external_frames[0], external_frames[-1]]
            if external_frames else []
        )
        frame_indices = (
            external_frames
            if effective_dense_external_box_prompts
            else _priority_subsample(
                external_frames,
                [
                    *contact_priorities,
                    *schedule_priorities,
                    *wrist_priorities,
                    *endpoint_priorities,
                ],
                max(12, int(maximum_frames)),
            )
        )
        evidence_mode = "identity_bound_robointer_object_box"
    elif semantic_from_wrist:
        wrist_frame_indices = _subsample(
            list(wrist_by_frame), max(3, int(maximum_frames)),
        )
        grasp_frames = [
            int(schedule["grasp_frame"])
            for schedule in target_anchor_schedules.values()
            if schedule.get("grasp_frame") is not None
        ]
        contact_frame_indices: list[int] = []
        if grasp_frames and len(set(grasp_frames)) == 1:
            grasp = grasp_frames[0]
            contact_frame_indices = [
                grasp + offset for offset in (-3, 0, 3)
                if 0 <= grasp + offset < n_frames
                and grasp + offset not in wrist_by_frame
            ]
        frame_indices = sorted(set([
            *wrist_frame_indices, *contact_frame_indices,
        ]))
        evidence_mode = "same_target_wrist_rgbd_plus_grasp_contact"
    elif has_boxless_reviewed_candidates:
        # A single human-reviewed track has no target-owned box, so its pixels
        # cannot be assumed to be the object.  Stream the exact 5 Hz timeline
        # for identity selection below; only a colour/existing-mask match plus
        # dual fixed-view GT geometry can promote it to a target observation.
        frame_indices = _subsample(
            list(range(n_frames)), max(3, int(maximum_frames)),
        )
        evidence_mode = (
            "exact_object_list_single_reviewed_track_dual_fixed_rgbd"
        )
    else:
        grasp_frames = [
            int(schedule["grasp_frame"])
            for schedule in target_anchor_schedules.values()
            if schedule.get("grasp_frame") is not None
        ]
        if not grasp_frames or len(set(grasp_frames)) != 1:
            report["reason"] = "wrist_metric_and_unique_grasp_anchor_missing"
            return output, report
        grasp = grasp_frames[0]
        frame_indices = sorted(set(
            index for offset in (-5, -3, -1, 1, 3, 5)
            for index in [grasp + offset]
            if 0 <= index < n_frames
        ))
        frame_indices = _subsample(frame_indices, max(4, int(maximum_frames)))
        evidence_mode = "eef_contact_dual_fixed_rgbd"
    if len(frame_indices) < 3:
        report["reason"] = "metric_box_query_frames_insufficient"
        return output, report

    raw_candidates: list[dict[str, Any]] = []
    official_mask_reports: dict[str, dict[str, Any]] = {}
    official_candidate_frames: dict[str, set[int]] = {
        "ext1_cam": set(), "ext2_cam": set(),
    }
    official_basic_rejections: dict[str, int] = {}
    official_requested_frames: dict[str, list[int]] = {
        "ext1_cam": [], "ext2_cam": [],
    }

    def reject_official(reason: str) -> None:
        official_basic_rejections[reason] = (
            official_basic_rejections.get(reason, 0) + 1
        )

    # Human-reviewed SAM2 masks are direct segmentation evidence, not geometry.
    # A target-owned box binds identity directly.  A boxless single-track asset
    # is only a *candidate*: exact object-list ownership plus colour or an
    # existing-mask overlap must bind its identity below.  Every selected mask
    # still passes DROID GT-depth and cross-view gates. The stream retains only
    # requested 5 Hz frames, avoiding multi-GiB eager float64 allocations.
    if external_mask_loader is not None and (
        has_external_boxes or has_boxless_reviewed_candidates
    ):
        for camera_name in ("ext1_cam", "ext2_cam"):
            boxless_candidate = bool(
                boxless_reviewed_candidates[camera_name]
            )
            if not external_boxes[camera_name] and not boxless_candidate:
                continue
            try:
                # The caller has already inspected the NPZ header before GPU
                # inference.  A single human-reviewed track can therefore be
                # streamed at every exact target-owned box frame without a
                # track-selection ambiguity.  This normally adds no archive
                # scan I/O because the sparse endpoint sample already forces
                # a sequential ZIP read to the end; it only retains the
                # intervening bool masks (about 58 KiB each).  Multi-track
                # assets keep the sparse selection path below.
                if boxless_candidate:
                    load_frame_indices = list(range(n_frames))
                elif bool((dense_reviewed_masks_by_camera or {}).get(
                    camera_name, False
                )):
                    load_frame_indices = sorted(external_boxes[camera_name])
                else:
                    load_frame_indices = list(frame_indices)
                official_requested_frames[camera_name] = list(
                    load_frame_indices
                )
                observations, loader_report = external_mask_loader(
                    camera_name, load_frame_indices,
                )
                official_mask_reports[camera_name] = dict(loader_report)
                for observation in observations:
                    frame_index = int(observation["frame_idx"])
                    formal_box = external_boxes[camera_name].get(frame_index)
                    if formal_box is None and not boxless_candidate:
                        reject_official("official_mask_without_target_box")
                        continue
                    mask = np.asarray(observation["mask"], dtype=bool)
                    height, width = np.asarray(
                        images_by_camera[camera_name][frame_index]
                    ).shape[:2]
                    if mask.shape != (height, width):
                        reject_official("official_mask_shape_invalid")
                        continue
                    area = int(mask.sum())
                    if area < 20 or area > int(0.65 * height * width):
                        reject_official("official_mask_area_invalid")
                        continue
                    if formal_box is not None:
                        prompt_box = formal_box.copy()
                        box_overlap = _mask_fraction_inside_box(
                            mask, formal_box
                        )
                        if box_overlap < 0.20:
                            reject_official(
                                "official_mask_target_box_mismatch"
                            )
                            continue
                        pixel = np.asarray([
                            0.5 * (formal_box[0] + formal_box[2]),
                            0.5 * (formal_box[1] + formal_box[3]),
                        ])
                    else:
                        rows, columns = np.where(mask)
                        prompt_box = np.asarray([
                            float(columns.min()), float(rows.min()),
                            float(columns.max() + 1), float(rows.max() + 1),
                        ])
                        box_overlap = 0.0
                        pixel = _mask_center(mask)
                        if pixel is None:
                            reject_official("official_mask_center_invalid")
                            continue
                    side = max(
                        float(prompt_box[2] - prompt_box[0]),
                        float(prompt_box[3] - prompt_box[1]),
                    )
                    raw_candidates.append({
                        "mask": mask.copy(),
                        "score": 1.0,
                        "camera": camera_name,
                        "frame_idx": frame_index,
                        "box_side_px": side,
                        "anchor_pixel": pixel,
                        "formal_robointer_box": formal_box is not None,
                        "prompt_box_xyxy": prompt_box,
                        "segmentation_source": (
                            "robointer_human_reviewed_sam2_mask"
                        ),
                        "track_index": int(observation["track_index"]),
                        "box_overlap_fraction": float(box_overlap),
                        "boxless_single_reviewed_track": bool(
                            boxless_candidate
                        ),
                        "reviewed_target_identity_bound": bool(
                            formal_box is not None
                        ),
                        "reviewed_identity_source": (
                            "identity_bound_robointer_object_box"
                            if formal_box is not None else None
                        ),
                    })
                    official_candidate_frames[camera_name].add(frame_index)
            except Exception as exc:
                official_mask_reports[camera_name] = {
                    "status": "rejected",
                    "source": "robointer_human_reviewed_sam2_mask",
                    "reason": "official_mask_stream_invalid",
                    "error": f"{type(exc).__name__}: {exc}",
                }

    # Multi-track files represent multiple manipulated entities. Resolve a
    # single track per view from an existing semantic target first, then named
    # colour, then a clearly dominant human-box support margin. Ambiguous files
    # fall back to a fresh SAM3.1 box query instead of assuming track zero.
    official_track_selection: dict[str, dict[str, Any]] = {}
    requested_has_color = bool(set(_tokens(requested_target)) & _COLOR_WORDS)
    for camera_name in ("ext1_cam", "ext2_cam"):
        rows = [
            item for item in raw_candidates
            if item["camera"] == camera_name
            and item["segmentation_source"]
            == "robointer_human_reviewed_sam2_mask"
        ]
        for item in rows:
            frame_index = int(item["frame_idx"])
            mask = np.asarray(item["mask"], dtype=bool)
            item["preselection_color_score"] = _rgb_color_consistency(
                np.asarray(images_by_camera[camera_name][frame_index]),
                mask,
                requested_target,
            )
            overlap = 0.0
            for instance in output[camera_name]:
                if not _semantic_match(instance.label, requested_target):
                    continue
                source_masks = (
                    instance.raw_masks
                    if len(instance.raw_masks) == len(instance.masks)
                    else instance.masks
                )
                if frame_index < len(source_masks):
                    overlap = max(
                        overlap,
                        _mask_iou(source_masks[frame_index], mask),
                    )
            item["preselection_existing_iou"] = overlap
        by_track: dict[int, list[dict[str, Any]]] = {}
        for item in rows:
            by_track.setdefault(int(item["track_index"]), []).append(item)
        summaries = []
        for track_index, track_rows in sorted(by_track.items()):
            identity = [
                float(item["preselection_existing_iou"])
                for item in track_rows
                if float(item["preselection_existing_iou"]) >= 0.10
            ]
            colors = [
                float(item["preselection_color_score"])
                for item in track_rows
            ]
            box_support = [
                float(item["box_overlap_fraction"])
                for item in track_rows
            ]
            mask_area_ratios = []
            box_area_ratios = []
            for item in track_rows:
                frame_index = int(item["frame_idx"])
                height, width = np.asarray(
                    images_by_camera[camera_name][frame_index]
                ).shape[:2]
                image_area = max(1, int(height) * int(width))
                mask_area_ratios.append(
                    float(np.asarray(item["mask"], dtype=bool).sum())
                    / image_area
                )
                box = np.asarray(item["prompt_box_xyxy"], dtype=np.float64)
                box_area_ratios.append(
                    max(0.0, float(box[2] - box[0]))
                    * max(0.0, float(box[3] - box[1]))
                    / image_area
                )
            summaries.append({
                "track_index": int(track_index),
                "candidate_frames": len(track_rows),
                "existing_target_iou_frames": len(identity),
                "median_existing_target_iou": (
                    float(np.median(identity)) if identity else 0.0
                ),
                "median_requested_color_score": (
                    float(np.median(colors)) if colors else 0.0
                ),
                "median_box_overlap_fraction": (
                    float(np.median(box_support)) if box_support else 0.0
                ),
                "median_mask_area_ratio": (
                    float(np.median(mask_area_ratios))
                    if mask_area_ratios else 0.0
                ),
                "median_box_area_ratio": (
                    float(np.median(box_area_ratios))
                    if box_area_ratios else 0.0
                ),
            })
        chosen_track: Optional[int] = None
        peer_candidate_track: Optional[int] = None
        selection_reason = "no_usable_official_track"
        boxless_mode = bool(boxless_reviewed_candidates[camera_name])
        if len(summaries) == 1:
            only = summaries[0]
            if not boxless_mode:
                chosen_track = int(only["track_index"])
                selection_reason = "single_official_track"
            elif int(only["existing_target_iou_frames"]) >= 3:
                chosen_track = int(only["track_index"])
                selection_reason = (
                    "boxless_single_track_existing_target_iou"
                )
            elif (
                requested_has_color
                and float(only["median_requested_color_score"]) >= 0.08
            ):
                chosen_track = int(only["track_index"])
                selection_reason = (
                    "boxless_single_track_requested_color"
                )
            else:
                peer_candidate_track = int(only["track_index"])
                selection_reason = (
                    "boxless_single_track_identity_unverified"
                )
        elif summaries and not boxless_mode:
            identity_rank = sorted(
                summaries,
                key=lambda item: (
                    item["existing_target_iou_frames"],
                    item["median_existing_target_iou"],
                ),
                reverse=True,
            )
            if (
                identity_rank[0]["existing_target_iou_frames"] > 0
                and (
                    identity_rank[0]["existing_target_iou_frames"]
                    > identity_rank[1]["existing_target_iou_frames"]
                    or identity_rank[0]["median_existing_target_iou"]
                    >= identity_rank[1]["median_existing_target_iou"] + 0.10
                )
            ):
                chosen_track = int(identity_rank[0]["track_index"])
                selection_reason = "existing_semantic_target_iou"
            elif requested_has_color:
                color_rank = sorted(
                    summaries,
                    key=lambda item: item["median_requested_color_score"],
                    reverse=True,
                )
                if (
                    color_rank[0]["median_requested_color_score"] >= 0.08
                    and color_rank[0]["median_requested_color_score"]
                    >= color_rank[1]["median_requested_color_score"] + 0.05
                ):
                    chosen_track = int(color_rank[0]["track_index"])
                    selection_reason = "requested_color_clear_margin"
            if chosen_track is None:
                support_rank = sorted(
                    summaries,
                    key=lambda item: (
                        item["candidate_frames"],
                        item["median_box_overlap_fraction"],
                    ),
                    reverse=True,
                )
                required_margin = max(
                    3,
                    int(math.ceil(
                        0.50 * support_rank[1]["candidate_frames"]
                    )),
                )
                if (
                    support_rank[0]["candidate_frames"] >= 3
                    and support_rank[0]["candidate_frames"]
                    >= support_rank[1]["candidate_frames"] + required_margin
                    and support_rank[0]["median_box_overlap_fraction"] >= 0.50
                ):
                    chosen_track = int(support_rank[0]["track_index"])
                    selection_reason = "human_box_support_clear_margin"
                else:
                    selection_reason = "multiple_official_tracks_ambiguous"
        elif summaries:
            selection_reason = "boxless_multiple_tracks_not_permitted"
        official_track_selection[camera_name] = {
            "status": "selected" if chosen_track is not None else "not_selected",
            "selected_track_index": chosen_track,
            "peer_candidate_track_index": peer_candidate_track,
            "selection_reason": selection_reason,
            "track_summaries": summaries,
        }
        if chosen_track is None:
            if peer_candidate_track is None:
                raw_candidates = [
                    item for item in raw_candidates
                    if not (
                        item["camera"] == camera_name
                        and item["segmentation_source"]
                        == "robointer_human_reviewed_sam2_mask"
                    )
                ]
            else:
                for item in raw_candidates:
                    if (
                        item["camera"] == camera_name
                        and item["segmentation_source"]
                        == "robointer_human_reviewed_sam2_mask"
                        and int(item["track_index"])
                        == peer_candidate_track
                    ):
                        item["peer_cross_view_identity_candidate"] = True
                raw_candidates = [
                    item for item in raw_candidates
                    if not (
                        item["camera"] == camera_name
                        and item["segmentation_source"]
                        == "robointer_human_reviewed_sam2_mask"
                        and int(item["track_index"])
                        != peer_candidate_track
                    )
                ]
        else:
            reviewed_identity_source = (
                "exact_object_list_single_reviewed_track_existing_target_iou"
                if selection_reason
                == "boxless_single_track_existing_target_iou" else
                "exact_object_list_single_reviewed_track_color"
                if selection_reason
                == "boxless_single_track_requested_color" else
                "identity_bound_robointer_object_box"
            )
            for item in raw_candidates:
                if (
                    item["camera"] == camera_name
                    and item["segmentation_source"]
                    == "robointer_human_reviewed_sam2_mask"
                    and int(item["track_index"]) == chosen_track
                ):
                    item["reviewed_target_identity_bound"] = True
                    item["reviewed_identity_source"] = (
                        reviewed_identity_source
                    )
                    item["peer_cross_view_identity_candidate"] = False
            raw_candidates = [
                item for item in raw_candidates
                if not (
                    item["camera"] == camera_name
                    and item["segmentation_source"]
                    == "robointer_human_reviewed_sam2_mask"
                    and int(item["track_index"]) != chosen_track
                )
            ]
    # A colour/IoU-confirmed single reviewed track in one calibrated fixed
    # view may act as the semantic anchor for the sole boxless track in the
    # other view.  Keep the peer only as an unbound candidate here.  It is
    # promoted later solely on repeated <=3.2 cm same-frame GT-3D agreement;
    # two unverified tracks can never validate each other.
    strongly_bound_boxless_cameras = {
        camera_name
        for camera_name, selection in official_track_selection.items()
        if selection.get("status") == "selected"
        and selection.get("selection_reason") in {
            "boxless_single_track_existing_target_iou",
            "boxless_single_track_requested_color",
        }
    }
    for camera_name in ("ext1_cam", "ext2_cam"):
        selection = official_track_selection.get(camera_name, {})
        pending_track = selection.get("peer_candidate_track_index")
        other_name = (
            "ext2_cam" if camera_name == "ext1_cam" else "ext1_cam"
        )
        peer_anchor_available = bool(
            pending_track is not None
            and other_name in strongly_bound_boxless_cameras
        )
        selection["peer_anchor_camera"] = (
            other_name if peer_anchor_available else None
        )
        if pending_track is not None and not peer_anchor_available:
            raw_candidates = [
                item for item in raw_candidates
                if not (
                    item["camera"] == camera_name
                    and item["segmentation_source"]
                    == "robointer_human_reviewed_sam2_mask"
                    and int(item["track_index"]) == int(pending_track)
                )
            ]

    for camera_name in ("ext1_cam", "ext2_cam"):
        official_candidate_frames[camera_name] = {
            int(item["frame_idx"])
            for item in raw_candidates
            if item["camera"] == camera_name
            and item["segmentation_source"]
            == "robointer_human_reviewed_sam2_mask"
        }

    # A human-reviewed file can describe the moving articulated assembly while
    # its paired RoboInter box/object field names only the small operated part.
    # Relabeling those pixels as the part corrupts both target motion and the
    # required parent reference.  Route only an explicitly recognised, large
    # part/parent mismatch to the unique parent and invalidate the target-box
    # recovery for the episode.  The caller will restore ordinary text-prompt
    # SAM3.1 for the part, so no parent pixels can silently become the target.
    reviewed_parent_routing: dict[str, dict[str, Any]] = {}
    routed_parent_ids: dict[str, str] = {}
    existing_ids = {
        instance.instance_id
        for instances in output.values()
        for instance in instances
    }
    for camera_name in ("ext1_cam", "ext2_cam"):
        if not external_boxes[camera_name]:
            continue
        selection = official_track_selection.get(camera_name) or {}
        selected_track = selection.get("selected_track_index")
        if selected_track is None:
            continue
        summary = next((
            item for item in selection.get("track_summaries", ())
            if int(item["track_index"]) == int(selected_track)
        ), None)
        if summary is None:
            continue
        parent_label = _reviewed_articulated_parent_label(
            requested_target,
            expected_object_labels,
            task_instruction,
            median_mask_area_ratio=float(
                summary.get("median_mask_area_ratio") or 0.0
            ),
            median_box_area_ratio=float(
                summary.get("median_box_area_ratio") or 0.0
            ),
        )
        if parent_label is None:
            continue
        selected_rows = {
            int(item["frame_idx"]): item
            for item in raw_candidates
            if item["camera"] == camera_name
            and item["segmentation_source"]
            == "robointer_human_reviewed_sam2_mask"
            and int(item["track_index"]) == int(selected_track)
        }
        if len(selected_rows) < 3:
            continue
        existing = _select_existing_target_instance(
            output[camera_name], parent_label, selected_rows,
        )
        if parent_label not in routed_parent_ids:
            canonical = max(
                (
                    instance
                    for instances in output.values()
                    for instance in instances
                    if _semantic_match(instance.label, parent_label)
                ),
                key=_direct_mask_count,
                default=None,
            )
            if canonical is not None:
                routed_parent_ids[parent_label] = canonical.instance_id
            else:
                slug = re.sub(
                    r"[^a-z0-9]+", "_", parent_label.lower()
                ).strip("_") or "parent"
                suffix = 1
                while f"{slug}_{suffix:02d}" in existing_ids:
                    suffix += 1
                routed_parent_ids[parent_label] = f"{slug}_{suffix:02d}"
                existing_ids.add(routed_parent_ids[parent_label])
        parent_id = routed_parent_ids[parent_label]
        if existing is None:
            created = _new_reviewed_parent_instance(
                parent_label,
                instance_id=parent_id,
                n_frames=n_frames,
                selected=selected_rows,
            )
            output[camera_name].append(created)
            merge = {
                "mode": "created",
                "instance_id": created.instance_id,
                "direct_frames_after": _direct_mask_count(created),
            }
        else:
            # Both fixed-view text passes use deterministic semantic IDs in the
            # normal case. Canonicalise a unique matched parent if one view was
            # assigned a different local suffix.
            existing.instance_id = parent_id
            merge = _merge_reviewed_parent_masks(
                existing, selected_rows, n_frames=n_frames,
            )
        reviewed_parent_routing[camera_name] = {
            "status": "routed",
            "requested_part": str(requested_target),
            "parent_label": str(parent_label),
            "official_track_index": int(selected_track),
            "direct_frame_indices": sorted(selected_rows),
            "median_mask_area_ratio": float(
                summary["median_mask_area_ratio"]
            ),
            "median_box_area_ratio": float(
                summary["median_box_area_ratio"]
            ),
            "minimum_mask_area_ratio": (
                _MINIMUM_REVIEWED_PARENT_MASK_AREA_RATIO
            ),
            "minimum_box_area_ratio": (
                _MINIMUM_REVIEWED_PARENT_BOX_AREA_RATIO
            ),
            "merge": merge,
        }

    if reviewed_parent_routing:
        report.update({
            "reason": "reviewed_mask_reassigned_to_articulated_parent",
            "articulated_parent_routing_by_camera": reviewed_parent_routing,
            "target_box_identity_invalidated": True,
            "sam31_box_request_count": 0,
            "request_count": 0,
            "official_mask_reports_by_camera": official_mask_reports,
            "official_track_selection_by_camera": official_track_selection,
            "official_mask_basic_rejection_counts": official_basic_rejections,
            "official_direct_mask_frame_indices_by_camera": {
                name: sorted(values)
                for name, values in official_candidate_frames.items()
            },
            "deferred_target_policy": "restore_text_prompt_sam31",
        })
        return output, report

    requests: list[dict[str, Any]] = []
    request_meta: list[
        tuple[str, int, float, np.ndarray, bool, np.ndarray]
    ] = []
    for camera_name in ("ext1_cam", "ext2_cam"):
        schedule = target_anchor_schedules[camera_name]
        scheduled_points = np.asarray(
            schedule.get("points_2d", ()), dtype=np.float64,
        )
        for frame_index in frame_indices:
            formal_box = external_boxes[camera_name].get(frame_index)
            if frame_index in official_candidate_frames[camera_name]:
                continue
            # Dense formal recovery is reserved for targets that cannot use a
            # rigid EEF transform to complete missing geometry. Query only
            # camera(s) carrying an identity-bound human box; generic crops in
            # the other view add latency without equivalent semantic evidence.
            if effective_dense_external_box_prompts and formal_box is None:
                continue
            if formal_box is not None:
                pixel = np.asarray([
                    0.5 * (formal_box[0] + formal_box[2]),
                    0.5 * (formal_box[1] + formal_box[3]),
                ])
            elif frame_index in wrist_by_frame:
                pixel, depth, valid = project_base_point(
                    np.asarray(
                        wrist_by_frame[frame_index].center_base,
                        dtype=np.float64,
                    ),
                    cameras[camera_name].K,
                    cameras[camera_name].cam_to_base,
                )
                if not valid or depth <= 0.05:
                    continue
            else:
                if scheduled_points.shape != (n_frames, 2):
                    continue
                pixel = scheduled_points[frame_index]
            height, width = np.asarray(
                images_by_camera[camera_name][frame_index]
            ).shape[:2]
            if not (
                np.isfinite(pixel).all()
                and 0 <= pixel[0] < width and 0 <= pixel[1] < height
            ):
                continue
            if formal_box is not None:
                width_px = float(formal_box[2] - formal_box[0])
                height_px = float(formal_box[3] - formal_box[1])
                side_boxes = [(max(width_px, height_px), formal_box)]
            else:
                side_boxes = []
                for side in (16.0, 24.0, 36.0):
                    half = side / 2.0
                    side_boxes.append((side, np.asarray([
                        float(pixel[0] - half), float(pixel[1] - half),
                        float(pixel[0] + half), float(pixel[1] + half),
                    ])))
            for side, prompt_box in side_boxes:
                requests.append({
                    "image": images_by_camera[camera_name][frame_index],
                    "box_xyxy": prompt_box.tolist(),
                    "output_prob_thresh": 0.0,
                    "max_detections": 2,
                })
                request_meta.append(
                    (
                        camera_name, frame_index, side, np.asarray(pixel),
                        formal_box is not None, np.asarray(prompt_box),
                    )
                )
    report.update({
        "evidence_mode": evidence_mode,
        "queried_frames": frame_indices,
        "request_count": len(requests),
        "sam31_box_request_count": len(requests),
        "official_direct_mask_candidate_count": len(raw_candidates),
        "official_direct_mask_frame_indices_by_camera": {
            name: sorted(values)
            for name, values in official_candidate_frames.items()
        },
        "official_mask_reports_by_camera": official_mask_reports,
        "official_track_selection_by_camera": official_track_selection,
        "official_mask_basic_rejection_counts": official_basic_rejections,
        "official_requested_frame_indices_by_camera": (
            official_requested_frames
        ),
        "dense_reviewed_masks_by_camera": {
            name: bool((dense_reviewed_masks_by_camera or {}).get(name, False))
            for name in ("ext1_cam", "ext2_cam")
        },
        "external_box_frame_indices_by_camera": {
            name: sorted(values) for name, values in external_boxes.items()
        },
        "external_contact_frame_indices_by_camera": {
            name: sorted(values)
            for name, values in external_contact_points.items()
        },
    })
    method = getattr(segmentation_client, "segment_from_box_batch_primary", None)
    if requests and not callable(method):
        report["reason"] = "primary_sam_box_prompt_unavailable"
        return output, report
    try:
        results = list(method(requests)) if requests else []
    except Exception as exc:
        report.update({
            "reason": "primary_sam_box_prompt_failed",
            "error": f"{type(exc).__name__}: {exc}",
        })
        return output, report
    if len(results) != len(requests):
        report["reason"] = "primary_sam_box_result_count_mismatch"
        return output, report

    candidates: dict[str, dict[int, list[dict[str, Any]]]] = {
        "ext1_cam": {}, "ext2_cam": {},
    }
    # These masks pass the human track/box/contact/appearance identity checks
    # below, but intentionally do not need valid depth.  They are retained for
    # visibility and temporal consistency only.  ``selected_by_camera`` later
    # remains the stricter subset that also passes DROID metric gates.
    reviewed_visibility_by_camera: dict[
        str, dict[int, dict[str, Any]]
    ] = {"ext1_cam": {}, "ext2_cam": {}}
    rejection_counts: dict[str, int] = dict(official_basic_rejections)
    candidate_metric_samples: list[dict[str, Any]] = []

    def reject(reason: str) -> None:
        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1

    for result, metadata in zip(results, request_meta):
        (
            camera_name, frame_index, side, anchor_pixel,
            formal_robointer_box, prompt_box,
        ) = metadata
        for mask, score in _candidate_masks(result):
            raw_candidates.append({
                "mask": mask,
                "score": float(score),
                "camera": camera_name,
                "frame_idx": int(frame_index),
                "box_side_px": float(side),
                "anchor_pixel": anchor_pixel,
                "formal_robointer_box": bool(formal_robointer_box),
                "prompt_box_xyxy": prompt_box,
                "segmentation_source": "sam31_direct_box_prompt",
                "track_index": None,
                "boxless_single_reviewed_track": False,
                "reviewed_target_identity_bound": bool(
                    formal_robointer_box
                ),
                "reviewed_identity_source": (
                    "identity_bound_robointer_object_box"
                    if formal_robointer_box else None
                ),
                "box_overlap_fraction": (
                    _mask_fraction_inside_box(mask, prompt_box)
                    if formal_robointer_box else None
                ),
            })

    eef_positions = np.asarray(eef_positions_base, dtype=np.float64)
    contact_positions = eef_positions
    contact_workspace_reference = "eef_origin_compatibility_fallback"
    quaternions = np.asarray(
        eef_quaternions_wxyz
        if eef_quaternions_wxyz is not None else (),
        dtype=np.float64,
    )
    if (
        eef_positions.shape == (n_frames, 3)
        and np.isfinite(eef_positions).all()
        and quaternions.shape == (n_frames, 4)
        and np.isfinite(quaternions).all()
        and np.all(np.linalg.norm(quaternions, axis=1) > 1e-8)
    ):
        normalized = quaternions / np.linalg.norm(
            quaternions, axis=1, keepdims=True,
        )
        tcp_offsets = Rotation.from_quat(
            normalized[:, [1, 2, 3, 0]]
        ).apply(np.tile(_DROID_TCP_FROM_GRIPPER_M, (n_frames, 1)))
        contact_positions = eef_positions + tcp_offsets
        contact_workspace_reference = "droid_franka_cad_grasp_tcp"
    report.update({
        "contact_workspace_reference": contact_workspace_reference,
        "tcp_from_gripper_xyz_m": _DROID_TCP_FROM_GRIPPER_M.tolist(),
        "maximum_contact_workspace_distance_m": 0.12,
    })
    for raw_candidate in raw_candidates:
        mask = np.asarray(raw_candidate["mask"], dtype=bool)
        score = float(raw_candidate["score"])
        camera_name = str(raw_candidate["camera"])
        frame_index = int(raw_candidate["frame_idx"])
        side = float(raw_candidate["box_side_px"])
        anchor_pixel = np.asarray(
            raw_candidate["anchor_pixel"], dtype=np.float64,
        )
        formal_robointer_box = bool(
            raw_candidate["formal_robointer_box"]
        )
        reviewed_target_identity_bound = bool(
            raw_candidate.get("reviewed_target_identity_bound")
            or formal_robointer_box
        )
        peer_cross_view_identity_candidate = bool(
            raw_candidate.get("peer_cross_view_identity_candidate")
        )
        prompt_box = np.asarray(
            raw_candidate["prompt_box_xyxy"], dtype=np.float64,
        )
        segmentation_source = str(raw_candidate["segmentation_source"])
        track_index = raw_candidate.get("track_index")
        camera = cameras[camera_name]
        height, width = np.asarray(
            images_by_camera[camera_name][frame_index]
        ).shape[:2]
        depth_index = annotation_to_depth_index(
            frame_index,
            stride=camera.source_frame_stride,
            phase=camera.source_frame_phase,
        )
        sample: dict[str, Any] = {
                "camera": camera_name,
                "frame_idx": int(frame_index),
                "box_side_px": int(side),
                "mask_score": round(float(score), 4),
                "formal_robointer_box": bool(formal_robointer_box),
                "reviewed_target_identity_bound": bool(
                    reviewed_target_identity_bound
                ),
                "reviewed_identity_source": raw_candidate.get(
                    "reviewed_identity_source"
                ),
                "peer_cross_view_identity_candidate": bool(
                    peer_cross_view_identity_candidate
                ),
                "prompt_box_xyxy": prompt_box.tolist(),
                "segmentation_source": segmentation_source,
                "official_track_index": track_index,
                "box_overlap_fraction": raw_candidate.get(
                    "box_overlap_fraction"
                ),
            }
        # Both supported sources pass the exact same gates below. Keeping the
        # shared block explicit avoids a separate, weaker path for reviewed
        # masks.
        if segmentation_source:
            if segmentation_source == "sam31_direct_box_prompt":
                sample["sam_score"] = round(float(score), 4)
            if mask.shape != (height, width):
                reject("mask_shape_invalid")
                continue
            area = int(mask.sum())
            sample["raw_mask_area_px"] = area
            maximum_area = int(
                0.65 * height * width
                if (
                    reviewed_target_identity_bound
                    or peer_cross_view_identity_candidate
                ) else 0.03 * height * width
            )
            if area < 20 or area > maximum_area:
                reject("mask_area_outside_tiny_target_bound")
                continue
            contact_point_error = None
            annotated_contact_points = external_contact_points[
                camera_name
            ].get(frame_index)
            if formal_robointer_box and annotated_contact_points is not None:
                contact_point_error = _minimum_points_to_mask_distance_px(
                    mask, annotated_contact_points,
                )
                sample["contact_point_to_mask_distance_px"] = (
                    round(float(contact_point_error), 3)
                    if contact_point_error is not None else None
                )
                if (
                    contact_point_error is None
                    or contact_point_error
                    > float(maximum_contact_point_error_px)
                ):
                    reject("robointer_contact_point_mask_mismatch")
                    if len(candidate_metric_samples) < 96:
                        sample["decision"] = (
                            "robointer_contact_point_mask_mismatch"
                        )
                        candidate_metric_samples.append(sample)
                    continue
            center_uv = _mask_center(mask)
            if (
                center_uv is None
                or float(np.linalg.norm(center_uv - anchor_pixel))
                > max(8.0, 0.55 * side)
            ):
                reject("mask_center_outside_metric_prompt")
                continue
            if score < 0.50:
                reject("sam_box_score_low")
                continue
            color_score = _rgb_color_consistency(
                np.asarray(images_by_camera[camera_name][frame_index]),
                mask,
                requested_target,
            )
            color_contradiction = bool(
                set(_tokens(requested_target)) & _COLOR_WORDS
                and color_score < 0.08
            )
            sample["requested_color_consistency"] = round(
                float(color_score), 4
            )
            # Identity-bound human annotation is stronger than a brittle RGB
            # color heuristic on thin/occluded targets. Keep the score as an
            # audit signal, but only generic crops may be vetoed by it.
            if color_contradiction and (
                reviewed_target_identity_bound
                or peer_cross_view_identity_candidate
            ):
                sample["requested_color_contradiction_advisory"] = True
            elif color_contradiction:
                reject("requested_color_contradiction")
                continue
            if (
                segmentation_source
                == "robointer_human_reviewed_sam2_mask"
                and reviewed_target_identity_bound
            ):
                reviewed_visibility_by_camera[camera_name][frame_index] = {
                    **raw_candidate,
                    "mask": mask.copy(),
                    "score": float(score),
                    "contact_point_to_mask_distance_px": contact_point_error,
                }
            observation = _mask_to_base_points(
                mask,
                camera.depth_mm[depth_index],
                camera,
                erode_px=1,
            )
            if observation is None:
                reject("fixed_gt_depth_backprojection_invalid")
                continue
            wrist_error = None
            metric_filtered = False
            has_wrist_metric = frame_index in wrist_by_frame
            if has_wrist_metric:
                wrist_center = np.asarray(
                    wrist_by_frame[frame_index].center_base,
                    dtype=np.float64,
                )
                wrist_error = float(np.linalg.norm(
                    observation.center_base - wrist_center
                ))
                sample["raw_wrist_center_error_m"] = round(wrist_error, 5)
                # The RoboInter mask and box are human-reviewed in this exact
                # fixed view, and the fixed camera already passed the episode
                # 8 px calibration audit.  A moving wrist view can observe a
                # different visible surface (or retain a partial hand mask),
                # so its centre is valuable diagnostics but must not veto the
                # stronger identity-bound fixed RGB-D observation.  Generic
                # EEF box prompts retain the strict three-view gate below.
                if (
                    wrist_error > float(maximum_metric_error_m)
                    and (
                        reviewed_target_identity_bound
                        or peer_cross_view_identity_candidate
                    )
                ):
                    sample["wrist_metric_disagreement_advisory"] = True
                elif wrist_error > float(maximum_metric_error_m):
                    wrist_extents = np.asarray(
                        getattr(
                            wrist_by_frame[frame_index], "extents_m", (),
                        ),
                        dtype=np.float64,
                    ).reshape(-1)
                    half_diagonal = (
                        0.5 * float(np.linalg.norm(wrist_extents))
                        if wrist_extents.shape == (3,)
                        and np.isfinite(wrist_extents).all()
                        else 0.0
                    )
                    refine_radius = min(
                        0.060,
                        float(maximum_metric_error_m)
                        + min(0.028, half_diagonal),
                    )
                    refined = _metric_mask_intersection(
                        mask,
                        camera.depth_mm[depth_index],
                        camera,
                        wrist_center,
                        radius_m=refine_radius,
                    )
                    if refined is not None:
                        refined_observation = _mask_to_base_points(
                            refined,
                            camera.depth_mm[depth_index],
                            camera,
                            erode_px=0,
                        )
                    else:
                        refined_observation = None
                    if refined_observation is not None:
                        refined_error = float(np.linalg.norm(
                            refined_observation.center_base - wrist_center
                        ))
                        sample.update({
                            "metric_intersection_radius_m": round(
                                refine_radius, 5
                            ),
                            "metric_intersection_area_px": int(refined.sum()),
                            "refined_wrist_center_error_m": round(
                                refined_error, 5
                            ),
                        })
                        if refined_error <= float(maximum_metric_error_m):
                            mask = refined
                            area = int(mask.sum())
                            observation = refined_observation
                            wrist_error = refined_error
                            metric_filtered = True
                            color_score = _rgb_color_consistency(
                                np.asarray(
                                    images_by_camera[camera_name][frame_index]
                                ),
                                mask,
                                requested_target,
                            )
                    if wrist_error > float(maximum_metric_error_m):
                        reject("fixed_wrist_metric_disagreement")
                        if len(candidate_metric_samples) < 96:
                            sample["decision"] = (
                                "fixed_wrist_metric_disagreement"
                            )
                            candidate_metric_samples.append(sample)
                        continue
                if (
                    metric_filtered
                    and not (
                        reviewed_target_identity_bound
                        or peer_cross_view_identity_candidate
                    )
                    and set(_tokens(requested_target)) & _COLOR_WORDS
                    and color_score < 0.08
                ):
                    reject("requested_color_contradiction_after_metric_filter")
                    continue
            elif not (
                reviewed_target_identity_bound
                or peer_cross_view_identity_candidate
            ) and (
                contact_positions.shape != (n_frames, 3)
                or not np.isfinite(contact_positions[frame_index]).all()
                or float(np.linalg.norm(
                    observation.center_base - contact_positions[frame_index]
                )) > 0.12
            ):
                reject(
                    "candidate_outside_grasp_tcp_contact_workspace"
                    if contact_workspace_reference
                    == "droid_franka_cad_grasp_tcp"
                    else "candidate_outside_eef_contact_workspace"
                )
                continue
            robot_overlap = 0.0
            hand_masks = hand_masks_by_camera.get(camera_name, ())
            if frame_index < len(hand_masks) and hand_masks[frame_index] is not None:
                hand = np.asarray(hand_masks[frame_index], dtype=bool)
                if hand.shape == mask.shape:
                    robot_overlap = float(
                        np.logical_and(mask, hand).sum() / max(area, 1)
                    )
            existing_target_iou = 0.0
            for instance in output[camera_name]:
                if not _semantic_match(instance.label, requested_target):
                    continue
                source_masks = (
                    instance.raw_masks
                    if len(instance.raw_masks) == len(instance.masks)
                    else instance.masks
                )
                if frame_index < len(source_masks):
                    existing_target_iou = max(
                        existing_target_iou,
                        _mask_iou(source_masks[frame_index], mask),
                    )
            candidates[camera_name].setdefault(frame_index, []).append({
                "mask": mask.copy(),
                "score": float(score),
                "center_base": observation.center_base.copy(),
                "metric_error_m": wrist_error,
                "color_score": float(color_score),
                "robot_overlap": robot_overlap,
                "box_side_px": side,
                "mask_area_px": area,
                "valid_depth_ratio": float(observation.valid_depth_ratio),
                "radial_extent_p90_m": float(np.percentile(
                    np.linalg.norm(
                        observation.points_base
                        - observation.center_base[None, :],
                        axis=1,
                    ),
                    90,
                )),
                "metric_filtered": metric_filtered,
                "metric_reference": (
                    "identity_bound_robointer_box_plus_droid_gt_depth"
                    if formal_robointer_box else
                    "identity_bound_single_reviewed_track_plus_droid_gt_depth"
                    if reviewed_target_identity_bound else
                    "pending_peer_single_reviewed_track_plus_droid_gt_depth"
                    if peer_cross_view_identity_candidate else
                    "direct_wrist_target_rgbd"
                    if has_wrist_metric else "eef_grasp_contact"
                ),
                "formal_robointer_box": bool(formal_robointer_box),
                "reviewed_target_identity_bound": bool(
                    reviewed_target_identity_bound
                ),
                "reviewed_identity_source": raw_candidate.get(
                    "reviewed_identity_source"
                ),
                "peer_cross_view_identity_candidate": bool(
                    peer_cross_view_identity_candidate
                ),
                "contact_point_to_mask_distance_px": contact_point_error,
                "segmentation_source": segmentation_source,
                "official_track_index": track_index,
                "box_overlap_fraction": float(
                    raw_candidate.get("box_overlap_fraction") or 0.0
                ),
                "existing_target_iou": float(existing_target_iou),
            })
            if len(candidate_metric_samples) < 96:
                sample.update({
                    "decision": "candidate",
                    "final_wrist_center_error_m": (
                        round(float(wrist_error), 5)
                        if wrist_error is not None else None
                    ),
                    "final_mask_area_px": area,
                    "metric_filtered": metric_filtered,
                })
                candidate_metric_samples.append(sample)

    # ``frame_indices`` is the bounded fresh-SAM query schedule.  A vetted
    # single-track reviewed archive can contribute direct masks on additional
    # exact box frames without issuing those queries.  Keep those observations
    # in the metric/cross-view selection timeline; otherwise they are streamed
    # successfully above and then silently discarded by the sparse query cap.
    selection_frame_indices = sorted(set(frame_indices).union(
        *(set(values) for values in official_candidate_frames.values())
    ))
    selected_by_camera: dict[str, dict[int, dict[str, Any]]] = {
        "ext1_cam": {}, "ext2_cam": {},
    }
    pair_rows = []
    pair_diagnostics = []
    peer_cross_view_support: dict[str, list[int]] = {
        "ext1_cam": [], "ext2_cam": [],
    }

    def reviewed_pair_gate(
        first: Mapping[str, Any],
        second: Mapping[str, Any],
    ) -> float:
        """Bound view-dependent visible-surface centre displacement.

        The strict 3.2 cm gate remains the published metric-uncertainty
        contract.  For identity association only, two exact human-reviewed
        masks use a bounded 4 cm base tolerance plus half of their measured
        radial extents because opposite cameras expose different surfaces of
        an extended object.  The total is capped at 15 cm.  Downstream fusion
        still averages centres only within 6.4 cm; larger accepted identity
        pairs become a single fixed-view measurement.
        """

        if not (
            bool(first.get("reviewed_target_identity_bound"))
            and bool(second.get("reviewed_target_identity_bound"))
        ):
            return float(maximum_metric_error_m)
        reviewed_base_error = max(
            float(maximum_metric_error_m), _REVIEWED_PAIR_BASE_ERROR_M,
        )
        surface_allowance = 0.5 * (
            float(first.get("radial_extent_p90_m") or 0.0)
            + float(second.get("radial_extent_p90_m") or 0.0)
        )
        return min(
            0.15,
            max(
                float(maximum_metric_error_m),
                reviewed_base_error + surface_allowance,
            ),
        )

    for frame_index in selection_frame_indices:
        left = candidates["ext1_cam"].get(frame_index, ())
        right = candidates["ext2_cam"].get(frame_index, ())
        pairs = []
        raw_pair_distances = [
            float(np.linalg.norm(
                first["center_base"] - second["center_base"]
            ))
            for first in left for second in right
        ]
        raw_pair_gates = [
            reviewed_pair_gate(first, second)
            for first in left for second in right
        ]
        if raw_pair_distances:
            pair_diagnostics.append({
                "frame_idx": int(frame_index),
                "ext1_candidate_count": len(left),
                "ext2_candidate_count": len(right),
                "minimum_fixed_view_center_error_m": round(
                    min(raw_pair_distances), 5
                ),
                "within_gate_pair_count": sum(
                    value <= gate
                    for value, gate in zip(
                        raw_pair_distances, raw_pair_gates
                    )
                ),
                "maximum_candidate_gate_m": round(
                    max(raw_pair_gates), 5
                ),
            })
        for first in left:
            for second in right:
                first_peer = bool(
                    first.get("peer_cross_view_identity_candidate")
                )
                second_peer = bool(
                    second.get("peer_cross_view_identity_candidate")
                )
                first_bound = bool(
                    first.get("reviewed_target_identity_bound")
                )
                second_bound = bool(
                    second.get("reviewed_target_identity_bound")
                )
                peer_identity_pair = bool(
                    (first_peer and second_bound)
                    or (second_peer and first_bound)
                )
                if (first_peer or second_peer) and not peer_identity_pair:
                    continue
                distance = float(np.linalg.norm(
                    first["center_base"] - second["center_base"]
                ))
                pair_gate = reviewed_pair_gate(first, second)
                if distance > pair_gate:
                    continue
                # A geometric box that merely returned the robot in both
                # views is not an object observation.  Partial contact is
                # allowed, but both masks cannot be mostly CAD hand pixels.
                if min(first["robot_overlap"], second["robot_overlap"]) > 0.80:
                    continue
                semantic_rank = (
                    2.0 * float(first.get("existing_target_iou") or 0.0)
                    + 2.0 * float(second.get("existing_target_iou") or 0.0)
                    + (
                        float(first.get("color_score") or 0.0)
                        + float(second.get("color_score") or 0.0)
                        if requested_has_color else 0.0
                    )
                    + 0.25 * float(
                        first.get("box_overlap_fraction") or 0.0
                    )
                    + 0.25 * float(
                        second.get("box_overlap_fraction") or 0.0
                    )
                )
                pairs.append((
                    -semantic_rank,
                    distance
                    + 0.25 * float(first.get("metric_error_m") or 0.0)
                    + 0.25 * float(second.get("metric_error_m") or 0.0),
                    -(first["score"] + second["score"]),
                    first,
                    second,
                    distance,
                    pair_gate,
                ))
        if not pairs:
            continue
        _, _, _, first, second, distance, pair_gate = min(
            pairs, key=lambda row: row[:3]
        )
        first = dict(first)
        second = dict(second)
        peer_promoted = False
        for camera_name, item in (
            ("ext1_cam", first), ("ext2_cam", second),
        ):
            if not item.get("peer_cross_view_identity_candidate"):
                continue
            item.update({
                "reviewed_target_identity_bound": True,
                "reviewed_identity_source": (
                    "exact_object_list_single_reviewed_track_"
                    "strict_peer_cross_view"
                ),
                "peer_cross_view_identity_promoted": True,
            })
            peer_cross_view_support[camera_name].append(frame_index)
            peer_promoted = True
        selected_by_camera["ext1_cam"][frame_index] = first
        selected_by_camera["ext2_cam"][frame_index] = second
        pair_rows.append({
            "frame_idx": frame_index,
            "fixed_view_center_error_m": round(distance, 5),
            "fixed_view_acceptance_gate_m": round(pair_gate, 5),
            "fixed_view_acceptance_mode": (
                "strict_peer_cross_view_identity_agreement"
                if peer_promoted else
                "strict_center_agreement"
                if distance <= float(maximum_metric_error_m)
                else "reviewed_extent_aware_identity_agreement"
            ),
            "ext1_wrist_error_m": (
                round(float(first["metric_error_m"]), 5)
                if first["metric_error_m"] is not None else None
            ),
            "ext2_wrist_error_m": (
                round(float(second["metric_error_m"]), 5)
                if second["metric_error_m"] is not None else None
            ),
            "ext1_box_side_px": int(first["box_side_px"]),
            "ext2_box_side_px": int(second["box_side_px"]),
            "ext1_metric_filtered": bool(first["metric_filtered"]),
            "ext2_metric_filtered": bool(second["metric_filtered"]),
            "ext1_segmentation_source": first.get("segmentation_source"),
            "ext2_segmentation_source": second.get("segmentation_source"),
            "ext1_official_track_index": first.get("official_track_index"),
            "ext2_official_track_index": second.get("official_track_index"),
        })

    if has_external_boxes:
        maximum_formal_support = max(
            (len(value) for value in external_boxes.values()), default=0,
        )
        minimum_direct = max(3, min(
            6,
            maximum_formal_support,
            int(math.ceil(0.05 * n_frames)),
        ))
    else:
        minimum_direct = max(
            3, min(int(maximum_frames), int(math.ceil(0.08 * n_frames)))
        )
    # When a direct target mask in the independently moving wrist RGB-D view
    # already established target semantics, one calibrated fixed RGB-D view is
    # a second independent metric observation.  Do not require the other fixed
    # camera to see a target that is genuinely outside its FOV.  Whenever both
    # fixed views do return candidates on the same frame, only the mutually
    # consistent pair above is eligible; conflicting fixed observations are
    # never downgraded to single-view evidence.
    if semantic_from_wrist or has_external_boxes:
        for camera_name in ("ext1_cam", "ext2_cam"):
            other_name = (
                "ext2_cam" if camera_name == "ext1_cam" else "ext1_cam"
            )
            for frame_index in selection_frame_indices:
                if frame_index in selected_by_camera[camera_name]:
                    continue
                own = candidates[camera_name].get(frame_index, ())
                other = candidates[other_name].get(frame_index, ())
                has_formal_own = any(
                    bool(item.get("formal_robointer_box")) for item in own
                )
                has_formal_other = any(
                    bool(item.get("formal_robointer_box")) for item in other
                )
                if (
                    not own
                    or (
                        bool(other)
                        and not (has_formal_own and not has_formal_other)
                    )
                    or (
                        frame_index not in wrist_by_frame
                        and not has_formal_own
                    )
                ):
                    continue
                selected_by_camera[camera_name][frame_index] = min(
                    own,
                    key=lambda item: (
                        -float(item.get("existing_target_iou") or 0.0),
                        -(
                            float(item.get("color_score") or 0.0)
                            if requested_has_color else 0.0
                        ),
                        -float(item.get("box_overlap_fraction") or 0.0),
                        (
                            float(item["metric_error_m"])
                            if item.get("metric_error_m") is not None
                            else math.inf
                        ),
                        -float(item.get("color_score") or 0.0),
                        -float(item.get("score") or 0.0),
                    ),
                )

    accepted_by_camera = {
        name: sorted(selected_by_camera[name]) for name in selected_by_camera
    }
    eligible_cameras = [
        name for name, frames in accepted_by_camera.items()
        if len(frames) >= minimum_direct
    ]
    accepted_frames = sorted(set(
        frame_index for name in eligible_cameras
        for frame_index in accepted_by_camera[name]
    ))
    peer_cross_view_promoted_cameras = []
    for camera_name, support_frames in peer_cross_view_support.items():
        selection = official_track_selection.get(camera_name, {})
        unique_support = sorted(set(int(value) for value in support_frames))
        selection["peer_cross_view_support_frame_indices"] = unique_support
        selection["minimum_peer_cross_view_support_frames"] = minimum_direct
        if (
            len(unique_support) >= minimum_direct
            and camera_name in eligible_cameras
            and selection.get("peer_candidate_track_index") is not None
        ):
            selection.update({
                "status": "selected",
                "selected_track_index": int(
                    selection["peer_candidate_track_index"]
                ),
                "selection_reason": (
                    "boxless_single_track_strict_peer_cross_view"
                ),
            })
            peer_cross_view_promoted_cameras.append(camera_name)
    report.update({
        "minimum_direct_frames": minimum_direct,
        "accepted_frame_indices": accepted_frames,
        "accepted_frame_indices_by_camera": accepted_by_camera,
        "eligible_fixed_cameras": eligible_cameras,
        "accepted_cross_view_pairs": pair_rows,
        "peer_cross_view_identity_promoted_cameras": (
            peer_cross_view_promoted_cameras
        ),
        "peer_cross_view_support_frame_indices_by_camera": {
            name: sorted(set(int(value) for value in frames))
            for name, frames in peer_cross_view_support.items()
            if frames
        },
        "cross_view_pair_diagnostics": pair_diagnostics,
        "candidate_rejection_counts": rejection_counts,
        "candidate_metric_samples": candidate_metric_samples,
        "dense_external_box_prompts": bool(
            effective_dense_external_box_prompts
        ),
        "dense_external_box_prompts_requested": bool(
            dense_external_box_prompts
        ),
        "dense_external_box_prompts_auto_reason": (
            "target_absent_from_both_fixed_text_prompt_tracks"
            if auto_dense_external_box_prompts else None
        ),
    })
    reviewed_visibility_cameras = [
        name for name in ("ext1_cam", "ext2_cam")
        if len(reviewed_visibility_by_camera.get(name, {})) >= minimum_direct
    ]
    merge_cameras = [
        name for name in ("ext1_cam", "ext2_cam")
        if name in eligible_cameras or name in reviewed_visibility_cameras
    ]
    if not merge_cameras:
        report["reason"] = "metric_cross_view_box_support_insufficient"
        return output, report

    existing_ids = {
        instance.instance_id
        for instances in output.values()
        for instance in instances
    }
    slug = re.sub(
        r"[^a-z0-9]+", "_", requested_target.lower()
    ).strip("_") or "target"
    selected_existing = {
        camera_name: _select_existing_target_instance(
            output[camera_name],
            requested_target,
            (
                reviewed_visibility_by_camera.get(camera_name, {})
                or selected_by_camera[camera_name]
            ),
        )
        for camera_name in merge_cameras
    }
    canonical_existing = max(
        (value for value in selected_existing.values() if value is not None),
        key=_direct_mask_count,
        default=None,
    )
    if canonical_existing is not None:
        instance_id = canonical_existing.instance_id
    else:
        suffix = 1
        while f"{slug}_{suffix:02d}" in existing_ids:
            suffix += 1
        instance_id = f"{slug}_{suffix:02d}"
    merge_rows: dict[str, dict[str, Any]] = {}
    authoritative_target_instances: dict[
        str, TrackedObjectInstance
    ] = {}
    for camera_name in merge_cameras:
        metric_selected = selected_by_camera[camera_name]
        reviewed_visibility = reviewed_visibility_by_camera.get(
            camera_name, {}
        )
        metric_eligible = camera_name in eligible_cameras
        selected_for_identity = (
            metric_selected if metric_eligible else reviewed_visibility
        )
        reviewed_semantic_identity = any(
            bool(item.get("reviewed_target_identity_bound"))
            for item in selected_for_identity.values()
        )
        semantic_from_reviewed_evidence = bool(
            has_external_boxes or reviewed_semantic_identity
        )
        existing = selected_existing.get(camera_name)
        if existing is None:
            created = _new_target_instance(
                requested_target,
                instance_id=instance_id,
                n_frames=n_frames,
                selected=(
                    metric_selected if metric_eligible
                    else reviewed_visibility
                ),
                semantic_from_wrist=semantic_from_wrist,
                semantic_from_robointer=semantic_from_reviewed_evidence,
                metric_validated=metric_eligible,
            )
            output[camera_name].append(created)
            target_instance = created
            merge_rows[camera_name] = {
                "mode": (
                    "created" if metric_eligible
                    else "created_reviewed_visibility_only"
                ),
                "instance_id": created.instance_id,
                "direct_frames_after": _direct_mask_count(created),
            }
        else:
            target_instance = existing
            merge_rows[camera_name] = {"mode": (
                "enriched_existing" if metric_eligible
                else "enriched_existing_reviewed_visibility_only"
            )}
            if metric_eligible:
                merge_rows[camera_name].update(
                    _merge_selected_target_masks(
                        existing,
                        metric_selected,
                        n_frames=n_frames,
                        semantic_from_robointer=(
                            semantic_from_reviewed_evidence
                        ),
                    )
                )
        # Freeze the geometry source before adding reviewed masks whose depth
        # did not pass the fixed-view gates.  DROID GT fusion consumes
        # ``metric_masks`` while temporal validation consumes ``raw_masks``.
        if metric_eligible or existing is not None:
            _snapshot_metric_masks(target_instance, n_frames=n_frames)
        if reviewed_visibility:
            merge_rows[camera_name].update(
                _merge_reviewed_target_visibility_masks(
                    target_instance,
                    reviewed_visibility,
                    n_frames=n_frames,
                )
            )
        authoritative_target_instances[camera_name] = target_instance

    # The target-owned RoboInter box identifies the operated instance more
    # strongly than generic same-label text proposals.  Do not delete those
    # proposals here: a task can genuinely mention several objects of the
    # same category (for example one plate placed between two other plates).
    # Instead expose the authoritative instance ID and retain the competitors;
    # temporal target validation gives the formal identity deterministic
    # priority only after its independent behaviour gate passes.
    authoritative_ids = {
        camera_name: str(instance.instance_id)
        for camera_name, instance in authoritative_target_instances.items()
    }
    same_semantic_competitors = {
        camera_name: sorted(set(
            str(instance.instance_id)
            for instance in output[camera_name]
            if instance is not authoritative
            and _semantic_match(instance.label, requested_target)
        ))
        for camera_name, authoritative in (
            authoritative_target_instances.items()
        )
    }
    same_semantic_competitors = {
        name: values for name, values in same_semantic_competitors.items()
        if values
    }
    accepted_reviewed_items = [
        item
        for frames in selected_by_camera.values()
        for item in frames.values()
        if item.get("segmentation_source")
        == "robointer_human_reviewed_sam2_mask"
    ]
    accepted_boxless_reviewed_identity = any(
        bool(item.get("reviewed_target_identity_bound"))
        and not bool(item.get("formal_robointer_box"))
        for item in accepted_reviewed_items
    )
    accepted_reviewed_identity = any(
        bool(item.get("reviewed_target_identity_bound"))
        for item in accepted_reviewed_items
    )
    report.update({
        "status": "passed" if eligible_cameras else "visibility_only",
        "reason": (
            "reviewed_target_visibility_recovered_without_metric_depth"
            if not eligible_cameras else
            "reviewed_direct_masks_single_track_enriched_target"
            if accepted_boxless_reviewed_identity else
            "reviewed_direct_masks_robointer_box_enriched_target"
            if accepted_reviewed_items else
            "direct_sam_masks_robointer_box_enriched_existing_target"
            if any(
                row.get("mode") == "enriched_existing"
                for row in merge_rows.values()
            ) else
            "direct_sam_masks_dual_fixed_rgbd_validated"
            if len(eligible_cameras) == 2 and pair_rows
            else "direct_sam_masks_robointer_box_single_fixed_rgbd_validated"
            if has_external_boxes
            else "direct_sam_masks_fixed_wrist_rgbd_validated"
        ),
        "target_instance_updates": merge_rows,
        "accepted_segmentation_sources_by_camera": {
            name: sorted(set(
                str(item.get("segmentation_source") or "unknown")
                for item in frames.values()
            ))
            for name, frames in selected_by_camera.items()
            if name in eligible_cameras
        },
        "reviewed_visibility_frame_indices_by_camera": {
            name: sorted(int(value) for value in frames)
            for name, frames in reviewed_visibility_by_camera.items()
            if frames
        },
        "metric_masks_separated_from_visibility": any(
            bool(reviewed_visibility_by_camera.get(name))
            for name in merge_cameras
        ),
        "authoritative_target_instance_ids_by_camera": authoritative_ids,
        "retained_same_semantic_competitor_ids_by_camera": (
            same_semantic_competitors
        ),
        "same_semantic_selection_policy": (
            "retain_all_and_prefer_formal_identity_after_behavior_gate"
            if has_external_boxes else
            "retain_all_and_prefer_reviewed_single_track_after_behavior_gate"
            if accepted_reviewed_identity else
            "retain_all_and_use_semantic_behavior_ranking"
        ),
        "quarantined_same_semantic_instance_ids_by_camera": {},
        "direct_frames_after": {
            name: int(
                merge_rows.get(name, {}).get("direct_frames_after", 0)
            )
            for name in selected_by_camera
        },
    })
    return output, report
