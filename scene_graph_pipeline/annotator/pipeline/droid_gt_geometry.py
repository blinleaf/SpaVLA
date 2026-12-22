"""DROID fixed-camera GT-depth fusion for the formal scene graph.

Two external cameras are fixed in the robot base frame and are the only metric
geometry sources.  The wrist camera is intentionally absent from this module:
without a validated per-frame hand-eye transform its RGB/depth cannot be
published in the base coordinate frame.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from annotator.datasets.droid.gt_loader import DROIDFixedCamera
from annotator.datasets.droid.gt_multiview import (
    annotation_to_depth_index,
    project_base_point,
)
from annotator.pipeline.scene_graph.hybrid_scene_graph import FrameGeometry
from annotator.visualization.episode_objects import TrackedObjectInstance


FUSED_SOURCE = "droid_gt_depth_fused_fixed_views"
SINGLE_VIEW_SOURCE = "droid_gt_depth_single_fixed_view"
TEMPORAL_MASK_SOURCE = "droid_gt_depth_temporal_mask_prediction"
STATIONARY_BOUNDARY_HOLD_SOURCE = (
    "droid_direct_rgbd_stationary_boundary_hold"
)
DROID_STATIC_CONTEXT_SOURCE = "droid_static_context_metric_consensus"


@dataclass
class DROIDMetricAlignment:
    """Primary-camera transform adapter consumed by deformation diagnostics."""

    R_cb: np.ndarray
    t_cb: np.ndarray
    scale: float = 1.0
    depth_bias: float = 0.0
    quality_status: str = "ok"
    approximate: bool = False
    fallback_source: Optional[str] = None
    calibration_contract: str = "droid_fixed_multiview_gripper_depth_verified"
    quality_report: dict[str, Any] = None

    @classmethod
    def from_camera(
        cls,
        camera: DROIDFixedCamera,
        *,
        preflight: Mapping[str, Any],
        minimum_external_iou: float,
    ) -> "DROIDMetricAlignment":
        return cls(
            R_cb=np.asarray(camera.cam_to_base[:3, :3], dtype=np.float64),
            t_cb=np.asarray(camera.cam_to_base[:3, 3], dtype=np.float64),
            quality_report={
                "publishable": preflight.get("status") == "passed",
                "metric_contract": "fixed_cam_to_base_gripper_depth_verified",
                "reasons": list(preflight.get("quality_warnings") or ()),
                "minimum_external_gt_iou": float(minimum_external_iou),
                "cross_view_median_abs_error_m": preflight.get(
                    "cross_view_median_abs_error_m"
                ),
                "cross_view_inlier_10cm": preflight.get(
                    "cross_view_inlier_10cm"
                ),
                "visual_absolute_calibration": preflight.get(
                    "visual_absolute_calibration"
                ),
            },
        )


@dataclass
class _ViewObservation:
    points_base: np.ndarray
    center_base: np.ndarray
    score: float
    mask_area_px: int
    mask_aspect_ratio: float
    valid_depth_ratio: float
    camera_name: str
    # A depth sample is still metric when its image footprint came from
    # temporal propagation, but it is not an independent visual observation.
    # Keep that distinction before rigid/temporal model fitting rather than
    # repairing provenance only after those models have already consumed it.
    direct_mask: bool = True


@dataclass
class DROIDInstanceUnion:
    """Canonical instances and their per-fixed-view source tracks."""

    instances: list[TrackedObjectInstance]
    sources: dict[str, dict[str, Optional[TrackedObjectInstance]]]
    observations: dict[
        str, dict[str, list[Optional[_ViewObservation]]]
    ]
    association: dict[str, Any]


@dataclass
class DROIDGeometryResult:
    frame_geometry: dict[str, list[FrameGeometry]]
    association: dict[str, Any]
    per_instance_diagnostics: dict[str, Any]


def _valid_mask(mask: Any, shape: tuple[int, int]) -> Optional[np.ndarray]:
    if mask is None:
        return None
    result = np.asarray(mask, dtype=bool)
    if result.shape != shape or int(result.sum()) < 20:
        return None
    return result


def _mask_aspect(mask: np.ndarray) -> float:
    rows, columns = np.where(mask)
    if not len(rows):
        return 0.0
    return float(
        (columns.max() - columns.min() + 1)
        / max(1, rows.max() - rows.min() + 1)
    )


def _mask_to_base_points(
    mask: Any,
    depth_mm: np.ndarray,
    camera: DROIDFixedCamera,
    *,
    erode_px: int = 2,
    maximum_points: int = 5000,
) -> Optional[_ViewObservation]:
    boolean = _valid_mask(mask, tuple(depth_mm.shape))
    if boolean is None:
        return None
    original_area = int(boolean.sum())
    if erode_px > 0:
        kernel_size = 2 * int(erode_px) + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        eroded = cv2.erode(boolean.astype(np.uint8), kernel).astype(bool)
        # Small objects lose their entire footprint under a fixed erosion.
        if int(eroded.sum()) >= max(20, int(0.20 * original_area)):
            boolean = eroded

    rows, columns = np.where(boolean)
    depth_m = depth_mm[rows, columns].astype(np.float64) / 1000.0
    finite = np.isfinite(depth_m) & (depth_m > 0.05) & (depth_m < 5.0)
    valid_ratio = float(np.mean(finite)) if finite.size else 0.0
    if int(finite.sum()) < 20:
        return None
    rows = rows[finite]
    columns = columns[finite]
    depth_m = depth_m[finite]

    # Remove boundary/background leakage without forcing a thin rigid prior.
    # The MAD floor retains genuine depth extent on towels, drawers and doors.
    depth_median = float(np.median(depth_m))
    depth_mad = float(np.median(np.abs(depth_m - depth_median)))
    depth_gate = max(0.04, 4.5 * 1.4826 * depth_mad)
    keep = np.abs(depth_m - depth_median) <= depth_gate
    if int(keep.sum()) >= 20:
        rows, columns, depth_m = rows[keep], columns[keep], depth_m[keep]

    x = (columns.astype(np.float64) - camera.K[0, 2]) * depth_m / camera.K[0, 0]
    y = (rows.astype(np.float64) - camera.K[1, 2]) * depth_m / camera.K[1, 1]
    camera_points = np.stack((x, y, depth_m, np.ones_like(depth_m)), axis=1)
    base_points = (camera.cam_to_base @ camera_points.T).T[:, :3]
    center = np.median(base_points, axis=0)
    radial = np.linalg.norm(base_points - center, axis=1)
    radial_median = float(np.median(radial))
    radial_mad = float(np.median(np.abs(radial - radial_median)))
    radial_gate = max(0.03, radial_median + 4.5 * 1.4826 * radial_mad)
    keep = radial <= radial_gate
    if int(keep.sum()) >= 20:
        base_points = base_points[keep]
    if len(base_points) > maximum_points:
        indices = np.linspace(
            0, len(base_points) - 1, maximum_points, dtype=np.int64
        )
        base_points = base_points[indices]
    return _ViewObservation(
        points_base=base_points,
        center_base=np.median(base_points, axis=0),
        score=1.0,
        mask_area_px=original_area,
        mask_aspect_ratio=_mask_aspect(np.asarray(mask, dtype=bool)),
        valid_depth_ratio=valid_ratio,
        camera_name=camera.name,
    )


def _fit_robust_obb(
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 20:
        raise ValueError("at least 20 finite 3-D points are required")
    origin = np.median(points, axis=0)
    centered = points - origin
    covariance = np.cov(centered, rowvar=False)
    values, vectors = np.linalg.eigh(covariance)
    rotation = vectors[:, np.argsort(values)[::-1]]
    if np.linalg.det(rotation) < 0:
        rotation[:, -1] *= -1.0
    coordinates = centered @ rotation
    lower = np.percentile(coordinates, 2.0, axis=0)
    upper = np.percentile(coordinates, 98.0, axis=0)
    extents = np.maximum(upper - lower, 1e-4)
    center = origin + rotation @ (0.5 * (lower + upper))
    if not (
        np.isfinite(center).all()
        and np.isfinite(extents).all()
        and np.isfinite(rotation).all()
        and float(np.max(extents)) < 2.0
    ):
        raise ValueError("invalid robust OBB")
    return center, extents, rotation


def _track_observations(
    instance: TrackedObjectInstance,
    camera: DROIDFixedCamera,
    n_frames: int,
) -> list[Optional[_ViewObservation]]:
    result: list[Optional[_ViewObservation]] = []
    metric_masks = getattr(instance, "metric_masks", ())
    has_metric_mask_contract = len(metric_masks) == len(instance.masks)
    raw_masks = (
        metric_masks
        if has_metric_mask_contract
        else instance.raw_masks
        if len(instance.raw_masks) == len(instance.masks)
        else []
    )
    for frame_index in range(n_frames):
        depth_index = annotation_to_depth_index(
            frame_index,
            stride=camera.source_frame_stride,
            phase=camera.source_frame_phase,
        )
        raw_mask = (
            raw_masks[frame_index] if frame_index < len(raw_masks) else None
        )
        current_mask = (
            instance.masks[frame_index]
            if frame_index < len(instance.masks) else None
        )
        shape = tuple(camera.depth_mm[depth_index].shape)
        direct_mask = _valid_mask(raw_mask, shape)
        mask = (
            direct_mask
            if direct_mask is not None
            else None
            if has_metric_mask_contract
            else current_mask
        )
        observation = _mask_to_base_points(
            mask, camera.depth_mm[depth_index], camera
        )
        if observation is not None:
            observation.direct_mask = direct_mask is not None
            if frame_index < len(instance.scores):
                observation.score = float(instance.scores[frame_index])
        result.append(observation)
    return result


def _association_cost(
    first: Sequence[Optional[_ViewObservation]],
    second: Sequence[Optional[_ViewObservation]],
) -> tuple[float, int]:
    direct_distances = [
        float(np.linalg.norm(left.center_base - right.center_base))
        for left, right in zip(first, second)
        if left is not None and right is not None
        and left.direct_mask and right.direct_mask
    ]
    distances = direct_distances or [
        float(np.linalg.norm(left.center_base - right.center_base))
        for left, right in zip(first, second)
        if left is not None and right is not None
    ]
    if distances:
        return float(np.median(distances)), len(distances)
    first_centers = [item.center_base for item in first if item is not None]
    second_centers = [item.center_base for item in second if item is not None]
    if not first_centers or not second_centers:
        return math.inf, 0
    return float(np.linalg.norm(
        np.median(np.stack(first_centers), axis=0)
        - np.median(np.stack(second_centers), axis=0)
    )), 0


def build_fixed_view_instance_union(
    primary_instances: Sequence[TrackedObjectInstance],
    secondary_instances: Sequence[TrackedObjectInstance],
    *,
    primary_camera: DROIDFixedCamera,
    secondary_camera: DROIDFixedCamera,
    n_frames: int,
    maximum_association_distance_m: float = 0.25,
) -> DROIDInstanceUnion:
    """Associate same-semantic tracks in base space and retain view-only nodes."""

    primary = list(primary_instances)
    secondary = list(secondary_instances)
    primary_observations = {
        id(instance): _track_observations(instance, primary_camera, n_frames)
        for instance in primary
    }
    secondary_observations = {
        id(instance): _track_observations(instance, secondary_camera, n_frames)
        for instance in secondary
    }
    sources: dict[str, dict[str, Optional[TrackedObjectInstance]]] = {
        instance.instance_id: {
            primary_camera.name: instance,
            secondary_camera.name: None,
        }
        for instance in primary
    }
    canonical_observations = {
        instance.instance_id: {
            primary_camera.name: primary_observations[id(instance)],
            secondary_camera.name: [None] * n_frames,
        }
        for instance in primary
    }
    association_rows = []
    paired_secondary: set[int] = set()
    labels = sorted({instance.label.casefold() for instance in primary + secondary})
    for normalized_label in labels:
        left = [
            instance for instance in primary
            if instance.label.casefold() == normalized_label
        ]
        right = [
            instance for instance in secondary
            if instance.label.casefold() == normalized_label
        ]
        if not left or not right:
            continue
        cost = np.full((len(left), len(right)), 1e6, dtype=np.float64)
        support = np.zeros_like(cost, dtype=np.int64)
        reviewed_identity = np.zeros_like(cost, dtype=bool)
        for row_index, first in enumerate(left):
            for column_index, second in enumerate(right):
                required_identity_flags = {
                    "robointer_human_reviewed_sam2_direct_mask",
                    "reviewed_visibility_separate_from_metric_masks",
                }
                categorical_identity = bool(
                    first.instance_id == second.instance_id
                    and required_identity_flags.issubset(
                        set(first.identity_flags)
                    )
                    and required_identity_flags.issubset(
                        set(second.identity_flags)
                    )
                )
                if categorical_identity:
                    # Both tracks originate from the same exact
                    # episode/frame/target-owned RoboInter annotation.  This
                    # associates identity only; their empty metric timelines
                    # remain empty and cannot create a 3-D observation.
                    cost[row_index, column_index] = -1.0
                    reviewed_identity[row_index, column_index] = True
                    continue
                value, count = _association_cost(
                    primary_observations[id(first)],
                    secondary_observations[id(second)],
                )
                # A visibility-only reviewed target deliberately has no
                # metric masks.  Keep that pair unmatchable without passing
                # an all-inf row/column to SciPy's Hungarian solver, which
                # raises ``cost matrix is infeasible``.  The finite sentinel
                # is far above the formal association threshold and is
                # discarded below, so this changes no valid pairing.
                cost[row_index, column_index] = (
                    value if math.isfinite(value) else 1e6
                )
                support[row_index, column_index] = count
        row_indices, column_indices = linear_sum_assignment(cost)
        for row_index, column_index in zip(row_indices, column_indices):
            distance = float(cost[row_index, column_index])
            categorical_identity = bool(
                reviewed_identity[row_index, column_index]
            )
            if (
                not categorical_identity
                and (
                    not math.isfinite(distance)
                    or distance > maximum_association_distance_m
                )
            ):
                continue
            first, second = left[row_index], right[column_index]
            sources[first.instance_id][secondary_camera.name] = second
            canonical_observations[first.instance_id][
                secondary_camera.name
            ] = secondary_observations[id(second)]
            paired_secondary.add(id(second))
            association_rows.append({
                "canonical_instance_id": first.instance_id,
                "secondary_instance_id": second.instance_id,
                "label": first.label,
                "median_center_distance_m": (
                    None if categorical_identity else round(distance, 5)
                ),
                "co_visible_frames": int(support[row_index, column_index]),
                "status": (
                    "associated_by_identity_bound_reviewed_target"
                    if categorical_identity else "associated"
                ),
            })

    canonical = list(primary)
    used_ids = {instance.instance_id for instance in canonical}
    for secondary_instance in secondary:
        if id(secondary_instance) in paired_secondary:
            continue
        base_id = f"{secondary_instance.instance_id}__{secondary_camera.name}"
        canonical_id = base_id
        suffix = 2
        while canonical_id in used_ids:
            canonical_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(canonical_id)
        proxy = replace(
            secondary_instance,
            instance_id=canonical_id,
            display_name=secondary_instance.display_name,
            masks=[None] * n_frames,
            scores=[0.0] * n_frames,
            raw_masks=[None] * n_frames,
            amodal_masks=[None] * n_frames,
            identity_confidence=float(
                np.clip(secondary_instance.identity_confidence * 0.9, 0.0, 1.0)
            ),
            identity_flags=sorted(set([
                *secondary_instance.identity_flags,
                "secondary_fixed_view_only",
            ])),
        )
        canonical.append(proxy)
        sources[canonical_id] = {
            primary_camera.name: None,
            secondary_camera.name: secondary_instance,
        }
        canonical_observations[canonical_id] = {
            primary_camera.name: [None] * n_frames,
            secondary_camera.name: secondary_observations[id(secondary_instance)],
        }
        association_rows.append({
            "canonical_instance_id": canonical_id,
            "secondary_instance_id": secondary_instance.instance_id,
            "label": secondary_instance.label,
            "median_center_distance_m": None,
            "co_visible_frames": 0,
            "status": "secondary_view_only_retained",
        })

    for display_index, instance in enumerate(canonical, start=1):
        instance.display_index = display_index
    return DROIDInstanceUnion(
        instances=canonical,
        sources=sources,
        observations=canonical_observations,
        association={
            "coordinate_frame": "robot_base",
            "method": "same_semantic_hungarian_median_gt_depth_center",
            "maximum_distance_m": float(maximum_association_distance_m),
            "primary_camera": primary_camera.name,
            "secondary_camera": secondary_camera.name,
            "pairs": association_rows,
        },
    )


def build_fused_frame_geometry(
    instance_union: DROIDInstanceUnion,
    *,
    cameras: Mapping[str, DROIDFixedCamera],
    n_frames: int,
    maximum_fusion_disagreement_m: float = 0.064,
    hard_disagreement_m: float = 0.25,
) -> DROIDGeometryResult:
    """Fuse equal-weight external point sets into base-frame frame geometry."""

    frame_geometry: dict[str, list[FrameGeometry]] = {}
    diagnostics: dict[str, Any] = {}
    for canonical in instance_union.instances:
        observations = instance_union.observations[canonical.instance_id]
        frames: list[FrameGeometry] = []
        fused_frames = single_frames = disagreement_frames = 0
        previous_center: Optional[np.ndarray] = None
        for frame_index in range(n_frames):
            all_available = [
                observation_list[frame_index]
                for observation_list in observations.values()
                if observation_list[frame_index] is not None
            ]
            if not all_available:
                frames.append(FrameGeometry(
                    frame_idx=frame_index,
                    center_base=None,
                    extents_m=None,
                    rotation_base=None,
                    confidence=0.0,
                    valid=False,
                    source="droid_gt_depth_unobserved",
                    quality_flags=["no_fixed_view_metric_observation"],
                ))
                continue

            direct_available = [
                item for item in all_available if item.direct_mask
            ]
            # One direct fixed-view mask is stronger evidence than a second
            # flow-propagated footprint. Never average the latter into an
            # independent observation or let it create two-view support.
            available = direct_available or all_available
            predicted_only = not direct_available
            selected = list(available)
            flags: list[str] = []
            cross_view_distance = None
            source = SINGLE_VIEW_SOURCE
            if len(available) >= 2:
                cross_view_distance = float(np.linalg.norm(
                    available[0].center_base - available[1].center_base
                ))
                if cross_view_distance <= maximum_fusion_disagreement_m:
                    source = FUSED_SOURCE
                    if predicted_only:
                        flags.append("two_temporal_masks_metric_depth_agree")
                    else:
                        fused_frames += 1
                        flags.append("two_fixed_views_agree")
                elif cross_view_distance > hard_disagreement_m:
                    disagreement_frames += 1
                    frames.append(FrameGeometry(
                        frame_idx=frame_index,
                        center_base=None,
                        extents_m=None,
                        rotation_base=None,
                        confidence=0.0,
                        valid=False,
                        source="droid_gt_depth_cross_view_conflict",
                        mask_area_px=max(item.mask_area_px for item in available),
                        mask_aspect_ratio=float(np.median([
                            item.mask_aspect_ratio for item in available
                        ])),
                        quality_flags=[
                            "cross_view_object_geometry_conflict",
                            f"cross_view_center_delta_gt_{hard_disagreement_m:.2f}m",
                        ],
                        uncertainty_m=cross_view_distance / 2.0,
                    ))
                    continue
                else:
                    # A moderate disagreement is often a partial occlusion. Use
                    # temporal continuity only to select one direct metric view;
                    # never average incompatible point clouds.
                    if previous_center is not None:
                        selected = [min(
                            available,
                            key=lambda item: float(np.linalg.norm(
                                item.center_base - previous_center
                            )),
                        )]
                    else:
                        selected = [max(
                            available,
                            key=lambda item: (
                                item.score,
                                item.valid_depth_ratio,
                                len(item.points_base),
                            ),
                        )]
                    source = SINGLE_VIEW_SOURCE
                    if not predicted_only:
                        single_frames += 1
                    flags.append("moderate_cross_view_disagreement_single_view")
            else:
                if not predicted_only:
                    single_frames += 1
                flags.append("single_fixed_view_visible")

            if predicted_only:
                source = TEMPORAL_MASK_SOURCE
                flags.append("metric_depth_sample_from_temporal_mask")

            # Cap each camera equally so a denser depth mask cannot dominate.
            per_view_limit = min(len(item.points_base) for item in selected)
            point_sets = []
            for item in selected:
                if len(item.points_base) > per_view_limit:
                    indices = np.linspace(
                        0, len(item.points_base) - 1,
                        per_view_limit,
                        dtype=np.int64,
                    )
                    point_sets.append(item.points_base[indices])
                else:
                    point_sets.append(item.points_base)
            points = np.concatenate(point_sets, axis=0)
            try:
                center, extents, rotation = _fit_robust_obb(points)
            except ValueError:
                frames.append(FrameGeometry(
                    frame_idx=frame_index,
                    center_base=None,
                    extents_m=None,
                    rotation_base=None,
                    confidence=0.0,
                    valid=False,
                    source="droid_gt_depth_obb_invalid",
                    quality_flags=["robust_obb_fit_failed"],
                ))
                continue

            score = float(np.median([item.score for item in selected]))
            depth_quality = float(np.median([
                item.valid_depth_ratio for item in selected
            ]))
            point_quality = min(1.0, math.sqrt(len(points) / 400.0))
            view_quality = 1.0 if source == FUSED_SOURCE else 0.78
            agreement_quality = (
                math.exp(-cross_view_distance / 0.10)
                if cross_view_distance is not None and source == FUSED_SOURCE
                else 1.0
            )
            confidence = float(np.clip(
                score * depth_quality * point_quality
                * view_quality * agreement_quality,
                0.0,
                1.0,
            ))
            uncertainty = (
                max(0.005, cross_view_distance / 2.0)
                if cross_view_distance is not None and source == FUSED_SOURCE
                else 0.025
            )
            previous_center = center
            frames.append(FrameGeometry(
                frame_idx=frame_index,
                center_base=center,
                extents_m=extents,
                rotation_base=rotation,
                confidence=confidence,
                valid=True,
                source=source,
                mask_area_px=max(item.mask_area_px for item in selected),
                mask_aspect_ratio=float(np.median([
                    item.mask_aspect_ratio for item in selected
                ])),
                quality_flags=flags,
                uncertainty_m=uncertainty,
            ))

        # At an episode boundary there is no previous centre for selecting
        # between two partly occluded direct masks.  A single bad mask can
        # therefore shift an otherwise valid two-view average and later be
        # trimmed by temporal CV, leaving frame 0/last as an unnecessary N/A.
        # Use a short, stationary *direct GT-depth* neighbourhood to choose
        # one of the actual camera observations at that boundary.  This does
        # not interpolate a 3-D point and does not turn flow into evidence.
        boundary_reselected: list[int] = []
        boundary_stationary_held: list[int] = []

        def reselect_boundary(
            frame_index: int,
            support_indices: Sequence[int],
        ) -> None:
            support = [
                frames[index].center_base
                for index in support_indices
                if 0 <= index < len(frames)
                and frames[index].valid
                and frames[index].center_base is not None
                and frames[index].source in {FUSED_SOURCE, SINGLE_VIEW_SOURCE}
            ]
            if len(support) < 5:
                return
            support_array = np.stack(support)
            stable_center = np.median(support_array, axis=0)
            support_spread = float(np.percentile(
                np.linalg.norm(support_array - stable_center, axis=1), 95,
            ))
            if support_spread > 0.012:
                return
            current = frames[frame_index]
            if (
                current.valid
                and current.center_base is not None
                and float(np.linalg.norm(
                    current.center_base - stable_center
                )) <= 0.032
            ):
                return
            available = [
                observation_list[frame_index]
                for observation_list in observations.values()
                if observation_list[frame_index] is not None
                and observation_list[frame_index].direct_mask
            ]
            if not available:
                return
            selected = min(
                available,
                key=lambda item: float(np.linalg.norm(
                    item.center_base - stable_center
                )),
            )
            residual = float(np.linalg.norm(
                selected.center_base - stable_center
            ))
            if residual > 0.032:
                return
            try:
                center, extents, rotation = _fit_robust_obb(
                    selected.points_base
                )
            except ValueError:
                return
            point_quality = min(
                1.0, math.sqrt(len(selected.points_base) / 400.0)
            )
            current.center_base = center
            current.extents_m = extents
            current.rotation_base = rotation
            current.confidence = float(np.clip(
                selected.score * selected.valid_depth_ratio
                * point_quality * 0.78,
                0.0,
                1.0,
            ))
            current.valid = True
            current.source = SINGLE_VIEW_SOURCE
            current.mask_area_px = selected.mask_area_px
            current.mask_aspect_ratio = selected.mask_aspect_ratio
            current.quality_flags = sorted(set([
                *current.quality_flags,
                "boundary_direct_view_selected_by_metric_consensus",
            ]))
            current.uncertainty_m = 0.025
            boundary_reselected.append(frame_index)

        def hold_unobserved_boundary(
            frame_index: int,
            support_indices: Sequence[int],
        ) -> None:
            """Fill at most two edge frames from strict stationary 3-D support."""

            current = frames[frame_index]
            if (
                current.valid
                or current.source != "droid_gt_depth_unobserved"
            ):
                return
            support = [
                frames[index]
                for index in support_indices
                if 0 <= index < len(frames)
                and frames[index].valid
                and frames[index].source in {FUSED_SOURCE, SINGLE_VIEW_SOURCE}
                and frames[index].center_base is not None
                and np.isfinite(frames[index].center_base).all()
            ]
            if len(support) < 5:
                return
            nearest_gap = min(
                abs(int(item.frame_idx) - int(frame_index))
                for item in support
            )
            if nearest_gap > 2:
                return
            centers = np.stack([
                np.asarray(item.center_base, dtype=np.float64)
                for item in support
            ])
            center = np.median(centers, axis=0)
            spread = float(np.percentile(
                np.linalg.norm(centers - center, axis=1), 95,
            ))
            if spread > 0.012:
                return
            uncertainty_values = []
            for item in support:
                try:
                    value = float(item.uncertainty_m)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    uncertainty_values.append(value)
            uncertainty = max(
                0.005,
                spread,
                float(np.median(uncertainty_values))
                if uncertainty_values else 0.0,
            )
            if uncertainty > 0.032:
                return
            extent_rows = [
                np.asarray(item.extents_m, dtype=np.float64)
                for item in support
                if item.extents_m is not None
                and np.isfinite(item.extents_m).all()
            ]
            extents = (
                np.median(np.stack(extent_rows), axis=0)
                if extent_rows else None
            )
            nearest = min(
                support,
                key=lambda item: abs(int(item.frame_idx) - int(frame_index)),
            )
            current.center_base = center
            current.extents_m = extents
            current.rotation_base = (
                None if nearest.rotation_base is None
                else np.asarray(nearest.rotation_base, dtype=np.float64).copy()
            )
            current.confidence = float(np.clip(
                0.60 * np.median([
                    float(item.confidence) for item in support
                ]),
                0.10,
                0.70,
            ))
            current.valid = True
            current.source = STATIONARY_BOUNDARY_HOLD_SOURCE
            current.quality_flags = sorted(set([
                *current.quality_flags,
                "five_frame_direct_fixed_rgbd_stationary_consensus",
                "episode_boundary_metric_hold",
                "mask_pixels_not_synthesized",
            ]))
            current.uncertainty_m = uncertainty
            boundary_stationary_held.append(frame_index)

        boundary_width = min(2, n_frames)
        support_width = min(8, max(0, n_frames - boundary_width))
        if support_width >= 5:
            for frame_index in range(boundary_width):
                reselect_boundary(
                    frame_index,
                    range(boundary_width, boundary_width + support_width),
                )
                hold_unobserved_boundary(
                    frame_index,
                    range(boundary_width, boundary_width + support_width),
                )
            for frame_index in range(n_frames - boundary_width, n_frames):
                reselect_boundary(
                    frame_index,
                    range(
                        n_frames - boundary_width - support_width,
                        n_frames - boundary_width,
                    ),
                )
                hold_unobserved_boundary(
                    frame_index,
                    range(
                        n_frames - boundary_width - support_width,
                        n_frames - boundary_width,
                    ),
                )
        frame_geometry[canonical.instance_id] = frames
        diagnostics[canonical.instance_id] = {
            "label": canonical.label,
            "valid_frames": sum(item.valid for item in frames),
            "fused_two_fixed_view_frames": fused_frames,
            "single_fixed_view_frames": single_frames,
            "hard_cross_view_conflict_frames": disagreement_frames,
            "boundary_direct_view_reselected_frames": boundary_reselected,
            "boundary_stationary_metric_hold_frames": (
                boundary_stationary_held
            ),
            "temporal_mask_metric_frames": sum(
                item.source == TEMPORAL_MASK_SOURCE for item in frames
            ),
        }
    return DROIDGeometryResult(
        frame_geometry=frame_geometry,
        association=instance_union.association,
        per_instance_diagnostics=diagnostics,
    )


def complete_droid_stationary_context_geometry(
    geometry: Sequence[FrameGeometry],
    *,
    motion_state: Optional[str] = None,
    excluded_direct_frame_indices: Optional[Sequence[int]] = None,
    minimum_direct_anchors: int = 5,
    minimum_inlier_fraction: float = 0.75,
    minimum_temporal_span_ratio: float = 0.60,
    maximum_error_m: float = 0.032,
) -> tuple[list[FrameGeometry], dict[str, Any]]:
    """Denoise a non-operated DROID object from sparse direct RGB-D anchors.

    A secondary-only context object has no primary-view optical-flow states,
    so the generic scene-graph consensus cannot mark it ``state_frozen``.
    DROID nevertheless has a stronger domain contract: the operated object is
    selected explicitly and other scene objects are stationary.  Apply that
    contract only when at least five direct fixed-camera GT-depth anchors span
    most of the episode and a 75% robust subset agrees within 3.2 cm.  A
    non-operated object marked ``moving`` by image-space temporal evidence may
    override that label only through a stricter metric gate: at least eight
    direct anchors, 85% inliers, and 80% episode span.  If the temporal pass
    explicitly identifies robot-occluded anchors, they may instead be removed
    before fitting; that path still requires five clean direct anchors, 80%
    inliers, 80% episode span, and the same 3.2 cm bound.  This handles a
    stationary plate/table briefly covered by the gripper or cleaning cloth
    without weakening the metric threshold.  No mask pixels or monocular
    geometry are created.
    """

    result = list(geometry)
    normalized_motion = str(motion_state or "unknown").strip().lower()
    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "droid_nonoperated_direct_rgbd_stationary_consensus_v1",
        "motion_state": normalized_motion,
        "minimum_direct_anchors": int(minimum_direct_anchors),
        "minimum_inlier_fraction": float(minimum_inlier_fraction),
        "minimum_temporal_span_ratio": float(minimum_temporal_span_ratio),
        "maximum_error_m": float(maximum_error_m),
        "direct_anchor_indices": [],
        "eligible_direct_anchor_indices": [],
        "excluded_robot_occluded_direct_anchor_indices": [],
        "inlier_anchor_indices": [],
        "filled_frame_indices": [],
        "denoised_direct_frame_indices": [],
        "mask_pixels_synthesized": False,
        "metric_geometry_inferred": False,
    }
    metric_motion_override = normalized_motion == "moving"
    if normalized_motion not in {"", "static", "unknown", "moving"}:
        report["reason"] = "context_has_nonstatic_temporal_evidence"
        return result, report
    direct_sources = {FUSED_SOURCE, SINGLE_VIEW_SOURCE}
    all_direct = [
        item for item in result
        if item.valid
        and item.source in direct_sources
        and item.center_base is not None
        and np.asarray(item.center_base).shape == (3,)
        and np.isfinite(item.center_base).all()
    ]
    report["direct_anchor_indices"] = [
        int(item.frame_idx) for item in all_direct
    ]
    requested_exclusions = {
        int(value) for value in (excluded_direct_frame_indices or ())
    }
    clean_direct = [
        item for item in all_direct
        if int(item.frame_idx) not in requested_exclusions
    ]
    excluded_direct = [
        item for item in all_direct
        if int(item.frame_idx) in requested_exclusions
    ]
    denominator = max(1, len(result) - 1)
    clean_span = (
        float(
            (max(item.frame_idx for item in clean_direct)
             - min(item.frame_idx for item in clean_direct)) / denominator
        )
        if len(clean_direct) >= 2 else 0.0
    )
    clean_occlusion_override = bool(
        metric_motion_override
        and excluded_direct
        and len(clean_direct) >= max(5, int(minimum_direct_anchors))
        and clean_span >= max(0.80, float(minimum_temporal_span_ratio))
    )
    direct = clean_direct if clean_occlusion_override else all_direct
    report.update({
        "eligible_direct_anchor_indices": [
            int(item.frame_idx) for item in direct
        ],
        "excluded_robot_occluded_direct_anchor_indices": [
            int(item.frame_idx) for item in excluded_direct
        ],
        "robot_occlusion_clean_anchor_override_requested": bool(
            metric_motion_override and excluded_direct
        ),
        "robot_occlusion_clean_anchor_override_applied": bool(
            clean_occlusion_override
        ),
        "clean_direct_anchor_temporal_span_ratio": round(clean_span, 4),
    })
    required = max(
        5 if clean_occlusion_override else
        8 if metric_motion_override else 5,
        int(minimum_direct_anchors),
    )
    required_inlier_fraction = max(
        0.80 if clean_occlusion_override else
        0.85 if metric_motion_override else 0.0,
        float(minimum_inlier_fraction),
    )
    required_temporal_span = max(
        0.80 if metric_motion_override else 0.0,
        float(minimum_temporal_span_ratio),
    )
    report.update({
        "metric_motion_override_requested": metric_motion_override,
        "effective_minimum_direct_anchors": required,
        "effective_minimum_inlier_fraction": required_inlier_fraction,
        "effective_minimum_temporal_span_ratio": required_temporal_span,
    })
    if len(direct) < required:
        failure = "stationary_direct_anchor_support_insufficient"
        report["reason"] = (
            "context_has_nonstatic_temporal_evidence"
            if metric_motion_override else failure
        )
        if metric_motion_override:
            report["metric_motion_override_failure_reason"] = failure
        return result, report
    temporal_span = float(
        (max(item.frame_idx for item in direct)
         - min(item.frame_idx for item in direct)) / denominator
    )
    report["direct_anchor_temporal_span_ratio"] = round(temporal_span, 4)
    if temporal_span < required_temporal_span:
        failure = "stationary_direct_anchors_temporally_local"
        report["reason"] = (
            "context_has_nonstatic_temporal_evidence"
            if metric_motion_override else failure
        )
        if metric_motion_override:
            report["metric_motion_override_failure_reason"] = failure
        return result, report

    centers = np.stack([
        np.asarray(item.center_base, dtype=np.float64) for item in direct
    ])
    initial_center = np.median(centers, axis=0)
    residuals = np.linalg.norm(centers - initial_center, axis=1)
    inliers = residuals <= float(maximum_error_m)
    minimum_inliers = max(
        required,
        int(math.ceil(required_inlier_fraction * len(direct))),
    )
    if int(inliers.sum()) < minimum_inliers:
        failure = "stationary_direct_anchor_consensus_insufficient"
        report.update({
            "reason": (
                "context_has_nonstatic_temporal_evidence"
                if metric_motion_override else failure
            ),
            "inlier_fraction": round(float(np.mean(inliers)), 4),
        })
        if metric_motion_override:
            report["metric_motion_override_failure_reason"] = failure
        return result, report
    retained = [item for item, keep in zip(direct, inliers) if keep]
    retained_centers = centers[inliers]
    center = np.median(retained_centers, axis=0)
    final_residuals = np.linalg.norm(retained_centers - center, axis=1)
    spread = float(np.percentile(final_residuals, 95))
    inlier_span = float(
        (max(item.frame_idx for item in retained)
         - min(item.frame_idx for item in retained)) / denominator
    )
    uncertainty_values = []
    for item in retained:
        try:
            value = float(item.uncertainty_m)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            uncertainty_values.append(value)
    uncertainty = max(
        spread,
        float(np.median(uncertainty_values))
        if uncertainty_values else 0.0,
    )
    report.update({
        "inlier_anchor_indices": [int(item.frame_idx) for item in retained],
        "inlier_fraction": round(float(np.mean(inliers)), 4),
        "inlier_temporal_span_ratio": round(inlier_span, 4),
        "stationary_center_spread_p95_m": round(spread, 5),
        "validation_uncertainty_m": round(uncertainty, 5),
    })
    if (
        inlier_span < required_temporal_span
        or uncertainty > float(maximum_error_m)
    ):
        failure = "stationary_metric_consensus_not_global_or_precise"
        report["reason"] = (
            "context_has_nonstatic_temporal_evidence"
            if metric_motion_override else failure
        )
        if metric_motion_override:
            report["metric_motion_override_failure_reason"] = failure
        return result, report

    extent_rows = [
        np.asarray(item.extents_m, dtype=np.float64)
        for item in retained
        if item.extents_m is not None
        and np.asarray(item.extents_m).shape == (3,)
        and np.isfinite(item.extents_m).all()
    ]
    extents = np.median(np.stack(extent_rows), axis=0) if extent_rows else None
    rotation = next((
        np.asarray(item.rotation_base, dtype=np.float64)
        for item in retained
        if item.rotation_base is not None
        and np.asarray(item.rotation_base).shape == (3, 3)
        and np.isfinite(item.rotation_base).all()
    ), None)
    confidence = float(np.clip(
        0.80 * np.median([item.confidence for item in retained]),
        0.10, 0.80,
    ))
    direct_indices = {int(item.frame_idx) for item in all_direct}
    filled = []
    denoised = []
    for index, previous in enumerate(result):
        if index in direct_indices:
            denoised.append(index)
        else:
            filled.append(index)
        result[index] = replace(
            previous,
            center_base=center.copy(),
            extents_m=None if extents is None else extents.copy(),
            rotation_base=None if rotation is None else rotation.copy(),
            confidence=confidence,
            valid=True,
            source=DROID_STATIC_CONTEXT_SOURCE,
            quality_flags=sorted(set([
                *(previous.quality_flags or ()),
                "nonoperated_droid_object_static_contract",
                "five_plus_direct_fixed_rgbd_global_consensus",
                "mask_pixels_not_synthesized",
            ])),
            uncertainty_m=uncertainty,
        )
    report.update({
        "status": "passed",
        "reason": "nonoperated_context_completed_from_direct_rgbd_consensus",
        "temporal_motion_overridden_by_metric_consensus": (
            metric_motion_override
        ),
        "filled_frame_indices": filled,
        "denoised_direct_frame_indices": denoised,
        "metric_geometry_inferred": bool(filled),
    })
    return result, report


def primary_metric_depths(
    camera: DROIDFixedCamera,
    n_frames: int,
) -> list[np.ndarray]:
    """Return primary-view metric depth aligned to 7.5fps masks."""

    return [
        camera.depth_mm[annotation_to_depth_index(
            frame_index,
            stride=camera.source_frame_stride,
            phase=camera.source_frame_phase,
        )].astype(
            np.float32
        ) / 1000.0
        for frame_index in range(n_frames)
    ]


def project_eef_trajectory(
    eef_positions_base: np.ndarray,
    camera: DROIDFixedCamera,
) -> tuple[np.ndarray, np.ndarray]:
    """Project authoritative base-frame EEF positions into a fixed camera."""

    positions = np.asarray(eef_positions_base, dtype=np.float64)
    points = np.full((len(positions), 2), np.nan, dtype=np.float64)
    visible = np.zeros(len(positions), dtype=bool)
    for index, position in enumerate(positions):
        pixel, z, finite = project_base_point(
            position, camera.K, camera.cam_to_base
        )
        points[index] = pixel
        visible[index] = bool(
            finite and z > 0
            and 0 <= pixel[0] < 320 and 0 <= pixel[1] < 180
        )
    return points, visible
