"""Hybrid object-only scene graph for fixed-camera robot manipulation scenes."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import logging
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from annotator.pipeline.metric_3d.metric_estimator import MetricEstimator
from annotator.pipeline.scene_graph.episode_scene import per_frame_center_base
from annotator.pipeline.scene_graph.temporal_object_graph import (
    MANIPULATED_OBJECT_VALIDATION_VERSION,
    METRIC_COMPLETE_POLICY_VERSION,
    MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
    MAX_OCCLUSION_TRANSITION_FRAMES,
    MAX_OCCLUSION_TRANSITION_VISIBLE_FRACTION,
    MIN_MANIPULATED_DIRECT_MASK_RATIO,
    classify_manipulation_action,
    classify_annotation_failure,
    summarize_mask_timeline,
)
from annotator.utils.instruction_objects import (
    droid_instruction_has_multiple_operated_objects,
    droid_instruction_operates_label,
)


# The visualization entry point configures this shared episode logger.  Using
# its name keeps model-validation diagnostics beside the rest of the episode
# audit trail instead of dropping them on an unconfigured module logger.
logger = logging.getLogger("scene_graph")


AXIS_CONVENTION = {
    "frame": "robot_base",
    "delta_definition": "source.center_base - target.center_base",
    "x": {"positive": "front", "negative": "behind"},
    "y": {"positive": "left", "negative": "right"},
    "z": {"positive": "above", "negative": "below"},
}

DEFORMABLE_OBJECT_HINTS = (
    "cloth",
    "curtain",
    "towel",
    "rag",
    "fabric",
    "napkin",
    "blanket",
    "garment",
    "hoodie",
    "jacket",
    "coat",
    "shirt",
    "pants",
    "shorts",
    "sock",
    "sweater",
    "rope",
    "cord",
    "band",
    "elastic",
    "cable",
    "wire",
    "bag",
    "sack",
    "paper",
    "dough",
    "sponge",
)

BACKGROUND_OBJECT_HINTS = (
    "wall",
    "backsplash",
    "camera mount",
    "side panel",
    "back panel",
    "cabinet front",
    "oven door",
    "floor",
)

# These may remain useful graph context, but camera/depth jitter must not make
# them the operated object when there is no explicit upstream target.
STRUCTURAL_MANIPULATION_HINTS = BACKGROUND_OBJECT_HINTS + (
    "table",
    "countertop",
    "surface",
    "sink",
    "dish rack",
    "stove",
    "cabinet",
    "platform",
)

CONTAINER_OBJECT_HINTS = (
    "bowl",
    "cup",
    "mug",
    "pot",
    "pan",
    "box",
    "basket",
    "bin",
    "tray",
    "container",
    "sink",
    "basin",
    "drawer",
)

SEMANTIC_CONFLICT_MIN_MARGIN = 0.15
IDENTITY_COLOR_TOKENS = {
    "black", "blue", "brown", "gray", "green", "grey", "orange",
    "pink", "purple", "red", "silver", "teal", "white", "yellow",
}
SEMANTIC_ALIAS_FAMILIES = (
    {"cup", "mug"},
    {"pan", "pot", "skillet"},
    {"cloth", "fabric", "napkin", "rag", "towel"},
    {"block", "brick", "cube"},
)
SEMANTIC_CONFLICT_MIN_WINNER_SCORE = 0.35
EEF_FALLBACK_MAX_DISTANCE_M = 0.18
EEF_FALLBACK_MIN_SELECTION_MARGIN = 0.05
MOTION_FALLBACK_MIN_SPAN_M = 0.04


def _finite_vector(value, length: int = 3) -> Optional[np.ndarray]:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size < length or not np.isfinite(array[:length]).all():
        return None
    return array[:length]


def _json_vector(value, digits: int = 4) -> Optional[List[float]]:
    array = _finite_vector(value)
    if array is None:
        return None
    return [round(float(item), digits) for item in array]


def _json_matrix(value, digits: int = 5) -> Optional[List[List[float]]]:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3, 3) or not np.isfinite(array).all():
        return None
    return [[round(float(item), digits) for item in row] for row in array]


@dataclass
class FrameGeometry:
    frame_idx: int
    center_base: Optional[np.ndarray]
    extents_m: Optional[np.ndarray]
    rotation_base: Optional[np.ndarray]
    confidence: float
    valid: bool
    source: str
    mask_area_px: Optional[int] = None
    mask_aspect_ratio: Optional[float] = None
    quality_flags: List[str] = field(default_factory=list)
    uncertainty_m: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_idx": int(self.frame_idx),
            "valid": bool(self.valid),
            "center_base": _json_vector(self.center_base),
            "extents_m": _json_vector(self.extents_m),
            "rotation_base": _json_matrix(self.rotation_base),
            "confidence": round(float(np.clip(self.confidence, 0.0, 1.0)), 4),
            "source": self.source,
            "mask_area_px": (
                int(self.mask_area_px) if self.mask_area_px is not None else None
            ),
            "mask_aspect_ratio": (
                round(float(self.mask_aspect_ratio), 4)
                if self.mask_aspect_ratio is not None
                and np.isfinite(self.mask_aspect_ratio)
                else None
            ),
            "quality_flags": list(self.quality_flags),
            "uncertainty_m": (
                round(float(self.uncertainty_m), 4)
                if self.uncertainty_m is not None
                and np.isfinite(self.uncertainty_m)
                else None
            ),
            # Explicit semantics for production validators.  ``uncertainty_m``
            # remains as a compatibility alias.
            "uncertainty_p95_m": (
                round(float(self.uncertainty_m), 4)
                if self.uncertainty_m is not None
                and np.isfinite(self.uncertainty_m)
                else None
            ),
        }


@dataclass
class HybridObjectNode:
    label: str
    role: str
    geometry_status: str
    center_base: Optional[np.ndarray]
    extents_m: Optional[np.ndarray]
    rotation_base: Optional[np.ndarray]
    center_std_m: Optional[np.ndarray]
    confidence: float
    n_observations: int
    observation_ratio: float
    shape_mode: str = "static"
    shape_change_ratio: Optional[float] = None
    shape_prior: str = "rigid"
    shape_evidence: Dict[str, Any] = field(default_factory=dict)
    trajectory_span_m: Optional[float] = None
    endpoint_displacement_m: Optional[float] = None
    interaction_evidence: Optional[str] = None
    frame_geometry: Optional[List[FrameGeometry]] = None
    quality_flags: List[str] = field(default_factory=list)
    semantic_label: Optional[str] = None
    display_name: Optional[str] = None
    relation_eligible: bool = True
    identity_confidence: float = 1.0
    semantic_confidence: float = 1.0
    identity_flags: List[str] = field(default_factory=list)
    reference_frame_indices: List[int] = field(default_factory=list)
    first_visible_frame: Optional[int] = None
    last_visible_frame: Optional[int] = None
    display_index: Optional[int] = None
    temporal_states: List[Dict[str, Any]] = field(default_factory=list)
    motion_state: str = "unknown"
    motion_evidence: Dict[str, Any] = field(default_factory=dict)
    motion_segments: List[Dict[str, Any]] = field(default_factory=list)
    identity_events: List[Dict[str, Any]] = field(default_factory=list)
    geometry_source: Optional[str] = None
    geometry_uncertainty_p95_m: Optional[float] = None
    required_for_instruction: bool = False
    retention_reasons: List[str] = field(default_factory=list)
    instruction_role: str = "context"
    instance_kind: str = "object"
    aggregate_component_counts: List[int] = field(default_factory=list)

    @property
    def relation_ready(self) -> bool:
        return (
            self.relation_eligible
            and self.identity_confidence >= 0.5
            and self.center_base is not None
            and self.geometry_status == "valid"
        )

    def to_dict(self) -> Dict[str, Any]:
        mask_timeline = summarize_mask_timeline(self.temporal_states)
        payload = {
            "instance_id": self.label,
            "label": self.semantic_label or self.label,
            "display_name": self.display_name or self.semantic_label or self.label,
            "display_index": (
                int(self.display_index) if self.display_index is not None else None
            ),
            "role": self.role,
            "instance_kind": self.instance_kind,
            "required_for_instruction": bool(self.required_for_instruction),
            "retention_reasons": list(self.retention_reasons),
            "instruction_role": self.instruction_role,
            "relation_eligible": bool(self.relation_eligible),
            "identity_confidence": round(
                float(np.clip(self.identity_confidence, 0.0, 1.0)), 4,
            ),
            "semantic_confidence": round(
                float(np.clip(self.semantic_confidence, 0.0, 1.0)), 4,
            ),
            "identity_flags": list(self.identity_flags),
            "reference_frame_indices": [
                int(index) for index in self.reference_frame_indices
            ],
            "first_visible_frame": (
                int(self.first_visible_frame)
                if self.first_visible_frame is not None else None
            ),
            "last_visible_frame": (
                int(self.last_visible_frame)
                if self.last_visible_frame is not None else None
            ),
            "geometry_status": self.geometry_status,
            "geometry_source": self.geometry_source,
            "geometry_uncertainty_p95_m": (
                round(float(self.geometry_uncertainty_p95_m), 4)
                if self.geometry_uncertainty_p95_m is not None
                and np.isfinite(self.geometry_uncertainty_p95_m)
                else None
            ),
            "center_base": _json_vector(self.center_base),
            "extents_m": _json_vector(self.extents_m),
            "rotation_base": _json_matrix(self.rotation_base),
            "center_std_m": _json_vector(self.center_std_m),
            "confidence": round(float(np.clip(self.confidence, 0.0, 1.0)), 4),
            "n_observations": int(self.n_observations),
            "observation_ratio": round(float(self.observation_ratio), 4),
            "shape_mode": self.shape_mode,
            "shape_prior": self.shape_prior,
            "shape_evidence": self.shape_evidence,
            "shape_change_ratio": (
                round(float(self.shape_change_ratio), 4)
                if self.shape_change_ratio is not None and np.isfinite(self.shape_change_ratio)
                else None
            ),
            "trajectory_span_m": (
                round(float(self.trajectory_span_m), 4)
                if self.trajectory_span_m is not None and np.isfinite(self.trajectory_span_m)
                else None
            ),
            "endpoint_displacement_m": (
                round(float(self.endpoint_displacement_m), 4)
                if self.endpoint_displacement_m is not None
                and np.isfinite(self.endpoint_displacement_m)
                else None
            ),
            "interaction_evidence": self.interaction_evidence,
            "temporal_states": mask_timeline["temporal_states"],
            "motion_state": self.motion_state,
            "motion_evidence": dict(self.motion_evidence),
            "motion_segments": list(self.motion_segments),
            "identity_events": list(self.identity_events),
            "quality_flags": list(self.quality_flags),
            "segmentation": mask_timeline["segmentation"],
        }
        if self.instance_kind == "aggregate":
            payload["aggregate_component_counts"] = [
                int(value) for value in self.aggregate_component_counts
            ]
        if self.frame_geometry is not None:
            payload["frame_geometry"] = [item.to_dict() for item in self.frame_geometry]
        return payload


@dataclass
class HybridSceneGraph:
    n_frames: int
    manipulated_object: Optional[str]
    manipulated_object_source: str
    nodes: List[HybridObjectNode]
    static_edges: List[Dict[str, Any]]
    dynamic_edges: List[Dict[str, Any]]
    snapshots: Dict[str, Any]
    identity_conflicts: List[Dict[str, Any]]
    quality: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)
    graph_mode: str = "metric_3d"
    manipulated_objects: List[str] = field(default_factory=list)
    active_object_segments: List[Dict[str, Any]] = field(default_factory=list)
    occlusion_edges: List[Dict[str, Any]] = field(default_factory=list)
    motion_policy: Dict[str, Any] = field(default_factory=dict)
    discarded_instances: List[Dict[str, Any]] = field(default_factory=list)
    deformation_events: List[Dict[str, Any]] = field(default_factory=list)
    manipulated_object_validation: Dict[str, Any] = field(default_factory=dict)
    fatal_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        instances = [node.to_dict() for node in self.nodes]
        fatal_reasons = list(dict.fromkeys(str(value) for value in self.fatal_reasons))
        success = not fatal_reasons
        recovery_failure_code = str(
            self.motion_policy.get("manipulated_object_recovery", {}).get(
                "failure_code", "",
            )
        ).strip()
        # Recovery is an intermediate attempt.  A later independent
        # validation can verify the selected physical instance, in which case
        # an old recovery failure must not masquerade as the graph rejection
        # code (for example, when the graph is rejected for missing geometry).
        if self.manipulated_object_validation.get("status") == "verified":
            recovery_failure_code = ""
        calibration_status = str(
            self.quality.get("calibration_status", "unknown")
        )
        calibration_confidence = {
            "ok": 1.0,
            "weak": 0.5,
            "invalid": 0.2,
        }.get(calibration_status, 0.0)
        return {
            "schema_version": 3,
            # ``success`` means a metric graph was actually produced.  It is
            # deliberately separate from calibration.success: a low-quality
            # but still metric transform may be published with low confidence,
            # while a missing transform must be rejected instead of replaced
            # by image-space relations.
            "success": bool(success),
            "graph_type": "instance_spatiotemporal",
            "graph_mode": self.graph_mode if success else "metric_3d_rejected",
            "coordinate_frame": AXIS_CONVENTION,
            "n_frames": int(self.n_frames),
            "manipulated_object": self.manipulated_object,
            "manipulated_object_source": self.manipulated_object_source,
            "manipulated_objects": list(
                self.manipulated_objects
                or ([self.manipulated_object] if self.manipulated_object else [])
            ),
            "manipulated_object_validation": dict(
                self.manipulated_object_validation
            ),
            "active_object_segments": list(self.active_object_segments),
            "motion_policy": dict(self.motion_policy),
            "quality": self.quality,
            "annotation_status": {
                "success": bool(success),
                "metric_only": True,
                "confidence": round(float(np.clip(
                    self.quality.get("confidence", 0.0), 0.0, 1.0,
                )), 4),
                "reasons": fatal_reasons or list(
                    self.quality.get("reasons") or ()
                ),
                **({
                    "failure_stage": "metric_scene_graph",
                    "failure_code": recovery_failure_code
                    or classify_annotation_failure(
                        fatal_reasons or self.quality.get("reasons") or (),
                    ),
                } if not success else {}),
            },
            "calibration": {
                "success": calibration_status in {"ok", "weak"},
                "publishable": calibration_status in {"ok", "weak"},
                "trusted": calibration_status == "ok",
                "status": calibration_status,
                "confidence": calibration_confidence,
                "reasons": (
                    [] if calibration_status == "ok"
                    else [f"calibration_{calibration_status}"]
                ),
            },
            "metadata": self.metadata,
            "annotation_policy": {
                "version": METRIC_COMPLETE_POLICY_VERSION,
                "retained_instance_ids": [node.label for node in self.nodes],
                "discarded_instances": list(self.discarded_instances),
                "successful_graph_requires_complete_metric": True,
                "successful_graph_requires_verified_target": True,
            },
            "identity_conflicts": self.identity_conflicts,
            "instances": instances,
            # Compatibility alias for the pre-V3 hybrid artifact.
            "nodes": instances,
            # A rejection is a diagnostic record, never a partially usable
            # graph. Strip measurements that may have been constructed before
            # a late contract gate failed (for example an incomplete operated
            # mask timeline), so resumable production outputs remain valid.
            "static_edges": self.static_edges if success else [],
            "dynamic_edges": self.dynamic_edges if success else [],
            "occlusion_edges": self.occlusion_edges if success else [],
            "deformation_events": (
                list(self.deformation_events) if success else []
            ),
            "snapshots": self.snapshots if success else [],
        }


def _mask_center_base(mask, depth, intrinsics, alignment) -> Optional[np.ndarray]:
    if mask is None or depth is None:
        return None
    mask = np.asarray(mask).astype(bool)
    if int(mask.sum()) < 20:
        return None
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    if int(eroded.sum()) >= 20:
        mask = eroded
    return per_frame_center_base(mask, depth, intrinsics, alignment)


def _aggregate_mask_center_base(
    mask, depth, intrinsics, alignment,
) -> Tuple[Optional[np.ndarray], int]:
    """Use component medians so one large pellet cluster cannot own the center."""
    if mask is None or depth is None:
        return None, 0
    binary = np.asarray(mask, dtype=np.uint8)
    if int(binary.sum()) < 20:
        return None, 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8,
    )
    centers, weights = [], []
    for component in range(1, count):
        area = int(stats[component, cv2.CC_STAT_AREA])
        if area < 10:
            continue
        center = per_frame_center_base(
            labels == component, depth, intrinsics, alignment,
        )
        if center is None or not np.isfinite(center).all():
            continue
        centers.append(np.asarray(center, dtype=np.float64))
        # Square-root weighting preserves aggregate mass without allowing a
        # merged local cluster to dominate every individual component.
        weights.append(math.sqrt(float(area)))
    if not centers:
        return _mask_center_base(mask, depth, intrinsics, alignment), 0
    points = np.stack(centers)
    weight_array = np.asarray(weights, dtype=np.float64)
    estimate = np.average(points, axis=0, weights=weight_array)
    for _ in range(20):
        distances = np.linalg.norm(points - estimate, axis=1)
        if float(np.min(distances)) < 1e-8:
            estimate = points[int(np.argmin(distances))]
            break
        updated_weights = weight_array / np.maximum(distances, 1e-8)
        updated = np.average(points, axis=0, weights=updated_weights)
        if float(np.linalg.norm(updated - estimate)) < 1e-6:
            estimate = updated
            break
        estimate = updated
    return estimate, len(centers)


def _apply_static_geometry_episode_consensus(
    frames: Sequence[FrameGeometry],
    temporal_states: Optional[Sequence[Mapping[str, Any]]],
) -> bool:
    """Freeze a known-static object's geometry from its clearest GT anchors.

    This operates on already-metric ``FrameGeometry`` values, so it is shared
    by the ordinary mask/depth estimator and DROID's precomputed two-view
    geometry.  Only temporal states explicitly marked ``state_frozen`` can
    contribute; motion candidates therefore cannot be made static merely by
    this denoiser.
    """

    if not temporal_states:
        return False
    states = list(temporal_states)
    frozen_candidates = [
        item for item in frames
        if item.valid
        and item.center_base is not None
        and item.frame_idx < len(states)
        and bool(states[item.frame_idx].get("state_frozen", False))
    ]
    candidates = [
        item for item in frozen_candidates
        if not bool(states[item.frame_idx].get("robot_occluded", False))
        and states[item.frame_idx].get("visibility_state") == "visible"
    ]
    candidate_source = "robot_clear_frames"
    if len(candidates) < 3 and len(frozen_candidates) >= 3:
        # Large support surfaces can intersect some part of the arm in every
        # frame. Their publishable masks already exclude robot pixels, so use
        # the least-occluded valid 40% as conservative metric anchors.
        def occlusion_rank(item):
            state = states[item.frame_idx]
            fraction = state.get("occlusion_fraction")
            try:
                fraction = float(fraction)
            except (TypeError, ValueError):
                fraction = 1.0 if state.get("robot_occluded", False) else 0.0
            if not np.isfinite(fraction):
                fraction = 1.0
            visibility_rank = {
                "visible": 0,
                "partially_occluded": 1,
                "fully_occluded": 2,
                "out_of_view": 3,
            }.get(str(state.get("visibility_state")), 2)
            return (
                float(np.clip(fraction, 0.0, 1.0)),
                visibility_rank,
                -float(item.confidence),
                item.frame_idx,
            )

        ranked = sorted(frozen_candidates, key=occlusion_rank)
        fallback_count = min(
            len(ranked), max(3, int(math.ceil(0.40 * len(ranked)))),
        )
        candidates = ranked[:fallback_count]
        candidate_source = "lowest_robot_occlusion_40pct"
    if len(candidates) < 3:
        return False
    centers = np.stack([
        np.asarray(item.center_base, dtype=np.float64) for item in candidates
    ])
    initial_center = np.median(centers, axis=0)
    residuals = np.linalg.norm(centers - initial_center, axis=1)
    residual_median = float(np.median(residuals))
    residual_mad = float(np.median(
        np.abs(residuals - residual_median)
    )) + 1e-6
    inliers = residuals <= max(
        0.03,
        residual_median + 3.0 * 1.4826 * residual_mad,
    )
    if int(inliers.sum()) < 3:
        return False
    retained = [item for item, keep in zip(candidates, inliers) if keep]
    retained_centers = centers[inliers]
    consensus_center = np.median(retained_centers, axis=0)
    retained_residuals = np.linalg.norm(
        retained_centers - consensus_center, axis=1,
    )
    uncertainty_p95 = float(np.percentile(retained_residuals, 95))
    extents = [
        np.asarray(item.extents_m, dtype=np.float64)
        for item in retained if item.extents_m is not None
        and np.isfinite(item.extents_m).all()
    ]
    consensus_extents = (
        np.median(np.stack(extents), axis=0) if extents else None
    )
    rotations = [
        np.asarray(item.rotation_base, dtype=np.float64)
        for item in retained if item.rotation_base is not None
        and np.asarray(item.rotation_base).shape == (3, 3)
        and np.isfinite(item.rotation_base).all()
    ]
    consensus_rotation = rotations[len(rotations) // 2] if rotations else None
    consensus_confidence = float(np.clip(np.median([
        item.confidence for item in retained
    ]), 0.0, 1.0))
    quality_flags = ["static_geometry_episode_consensus"]
    if candidate_source != "robot_clear_frames":
        quality_flags.append("static_geometry_lowest_occlusion_consensus")
        consensus_confidence *= 0.85
    if uncertainty_p95 > 0.03:
        quality_flags.append("static_consensus_high_dispersion")
        consensus_confidence *= 0.75
    for item in frames:
        item.center_base = consensus_center.copy()
        item.extents_m = (
            consensus_extents.copy()
            if consensus_extents is not None else item.extents_m
        )
        item.rotation_base = (
            consensus_rotation.copy()
            if consensus_rotation is not None else item.rotation_base
        )
        item.confidence = consensus_confidence
        item.valid = True
        item.source = "static_episode_consensus"
        item.uncertainty_m = max(uncertainty_p95, 0.005)
        item.quality_flags = sorted(set(item.quality_flags + quality_flags))
    return True


def estimate_geometry_series(
    *,
    label: str,
    semantic_label: Optional[str] = None,
    masks: Sequence,
    mask_scores: Optional[Sequence[float]],
    per_frame_depth: Sequence,
    intrinsics: np.ndarray,
    alignment,
    metric_estimator: MetricEstimator,
    dynamic: bool,
    seed_metrics=None,
    full_geometry_frame_indices: Optional[Sequence[int]] = None,
    base_geometry: Optional[Sequence[FrameGeometry]] = None,
    temporal_states: Optional[Sequence[Mapping[str, Any]]] = None,
    aggregate: bool = False,
) -> List[FrameGeometry]:
    """Estimate base-frame geometry, using per-frame OBBs only when needed."""
    result: List[FrameGeometry] = []
    n_frames = max(len(masks), len(per_frame_depth))
    seed_extents = None
    seed_rotation = None
    if seed_metrics is not None:
        seed_extents = _finite_vector(getattr(seed_metrics, "obb_extents", None))
        seed_rotation = getattr(seed_metrics, "obb_rotation", None)
    full_geometry_frames = {
        int(index) for index in (full_geometry_frame_indices or ())
    }
    for frame_idx in range(n_frames):
        mask = masks[frame_idx] if frame_idx < len(masks) else None
        depth = per_frame_depth[frame_idx] if frame_idx < len(per_frame_depth) else None
        mask_area_px = None
        mask_aspect_ratio = None
        if mask is not None:
            mask_array = np.asarray(mask).astype(bool)
            mask_area_px = int(mask_array.sum())
            if mask_area_px > 0:
                rows, cols = np.where(mask_array)
                width = int(cols.max() - cols.min() + 1)
                height = int(rows.max() - rows.min() + 1)
                mask_aspect_ratio = width / max(float(height), 1.0)
        score = (
            float(mask_scores[frame_idx])
            if mask_scores is not None and frame_idx < len(mask_scores) else 0.5
        )
        base_item = (
            base_geometry[frame_idx]
            if base_geometry is not None and frame_idx < len(base_geometry)
            else None
        )
        center = (
            None
            if base_item is None or base_item.center_base is None
            else np.asarray(base_item.center_base, dtype=np.float64).copy()
        )
        aggregate_component_count = 0
        aggregate_center = None
        if aggregate:
            aggregate_center, aggregate_component_count = (
                _aggregate_mask_center_base(
                    mask, depth, intrinsics, alignment,
                )
            )
        if center is None:
            center = (
                aggregate_center if aggregate_center is not None
                else _mask_center_base(mask, depth, intrinsics, alignment)
            )
        extents = (
            np.asarray(base_item.extents_m, dtype=np.float64).copy()
            if base_item is not None and base_item.extents_m is not None
            else seed_extents
        )
        rotation = (
            np.asarray(base_item.rotation_base, dtype=np.float64).copy()
            if base_item is not None and base_item.rotation_base is not None
            else seed_rotation
        )
        confidence = float(np.clip(score, 0.0, 1.0))
        flags: List[str] = []
        source = (
            "reused_mask_depth_center"
            if base_item is not None and center is not None
            else "mask_depth_center"
        )

        use_full_geometry = (
            frame_idx in full_geometry_frames
            or (dynamic and full_geometry_frame_indices is None)
        )
        if center is not None and use_full_geometry:
            try:
                metrics = metric_estimator.estimate_single_frame(
                    mask=np.asarray(mask).astype(bool),
                    depth=np.asarray(depth),
                    intrinsics=intrinsics,
                    use_obb=True,
                    enable_filtering=True,
                    object_name=semantic_label or label,
                    alignment_3d=alignment,
                )
                metric_center = _finite_vector(
                    getattr(metrics, "obb_center", None)
                    if getattr(metrics, "obb_center", None) is not None
                    else metrics.center
                )
                metric_extents = _finite_vector(getattr(metrics, "obb_extents", None))
                if metric_center is not None:
                    center = metric_center
                if aggregate_center is not None:
                    center = aggregate_center
                if metric_extents is not None and np.all(metric_extents > 0):
                    extents = metric_extents
                rotation = getattr(metrics, "obb_rotation", None)
                confidence *= float(np.clip(metrics.confidence, 0.0, 1.0))
                flags.extend(sorted(getattr(metrics, "quality_flags", set())))
                source = "per_frame_obb"
                if aggregate:
                    source = "aggregate_component_obb"
                    flags.append(
                        f"aggregate_metric_components:{aggregate_component_count}"
                    )
            except Exception as exc:
                flags.append(f"obb_failed:{type(exc).__name__}")

        valid = center is not None
        if not valid:
            confidence = 0.0
            flags.append("geometry_unavailable")
        result.append(FrameGeometry(
            frame_idx=frame_idx,
            center_base=center,
            extents_m=extents,
            rotation_base=rotation,
            confidence=confidence,
            valid=valid,
            source=source,
            mask_area_px=mask_area_px,
            mask_aspect_ratio=mask_aspect_ratio,
            quality_flags=flags,
            uncertainty_m=(
                0.005 + 0.03 * (1.0 - confidence) if valid else None
            ),
        ))
    if not dynamic:
        _apply_static_geometry_episode_consensus(result, temporal_states)
    return result


def _rotation_from_wxyz(quaternion: Any) -> Optional[np.ndarray]:
    """Convert a finite WXYZ quaternion without adding a scipy dependency."""
    if quaternion is None:
        return None
    value = np.asarray(quaternion, dtype=np.float64).reshape(-1)
    if value.size < 4 or not np.isfinite(value[:4]).all():
        return None
    w, x, y, z = value[:4]
    norm = float(np.linalg.norm((w, x, y, z)))
    if norm < 1e-8:
        return None
    w, x, y, z = (item / norm for item in (w, x, y, z))
    return np.asarray([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _complete_verified_rigid_occlusion_gaps(
    frames: List[FrameGeometry],
    measurement_indices: Sequence[int],
    *,
    eef_positions: Optional[np.ndarray],
    eef_quaternions: Optional[np.ndarray],
    gripper_open_fraction: Optional[np.ndarray],
    temporal_states: Mapping[int, Mapping[str, Any]],
    gap_frames: int = 4,
) -> List[Dict[str, Any]]:
    """Fill one extra rigid gap frame only from local metric evidence.

    The normal interpolation allowance remains three frames.  A four-frame
    gap is completed only when it is entirely explained by robot occlusion,
    nearby direct semantic observations establish identity, and both metric
    boundary estimates stay within the unchanged 3.2 cm uncertainty contract.
    A constant gripper-frame offset is preferred while the gripper is closed.
    During a pre-contact approach, a short static interval may instead use
    bounded metric interpolation when its two endpoints differ by at most
    3 cm and the propagated uncertainty remains within that same contract. If
    grasp rotation or centroid visibility changes the gripper offset, a
    time-varying offset is admitted only after at least six nearby direct
    metric anchors pass leave-one-out validation. No image-space fallback is
    used by any branch.
    """
    if (
        gap_frames != 4
        or eef_positions is None
        or eef_quaternions is None
        or gripper_open_fraction is None
    ):
        return []
    eef = np.asarray(eef_positions, dtype=np.float64)
    quaternions = np.asarray(eef_quaternions, dtype=np.float64)
    opening = np.asarray(gripper_open_fraction, dtype=np.float64).reshape(-1)
    if (
        eef.ndim != 2 or eef.shape[1] < 3
        or quaternions.ndim != 2 or quaternions.shape[1] < 4
        or len(eef) < len(frames)
        or len(quaternions) < len(frames)
        or len(opening) < len(frames)
    ):
        return []
    eef = eef[:len(frames), :3]
    quaternions = quaternions[:len(frames), :4]
    opening = np.clip(opening[:len(frames)], 0.0, 1.0)

    measurement_anchors = sorted(set(
        int(index) for index in measurement_indices
        if 0 <= int(index) < len(frames)
        and frames[int(index)].valid
        and frames[int(index)].center_base is not None
        and np.isfinite(frames[int(index)].center_base).all()
    ))
    # The strict three-frame cleaner and flow/depth fusion can provide a valid
    # metric boundary that is not an original direct-depth measurement.  Use
    # every bounded metric frame to locate the actual contiguous invalid gap;
    # retain ``measurement_anchors`` separately for cross-validation support.
    # Otherwise a four-frame missing interval bracketed by flow-validated
    # metric frames appears as a five- or six-frame gap between the nearest
    # original measurements and is never considered.
    boundary_anchors = [
        index for index, item in enumerate(frames)
        if item.valid
        and item.center_base is not None
        and np.isfinite(item.center_base).all()
        and float(item.uncertainty_m or 0.0)
        <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
    ]
    diagnostics: List[Dict[str, Any]] = []

    def bounded_occlusion_flow(state: Mapping[str, Any]) -> bool:
        try:
            value = float(state.get("flow_visible_fraction"))
        except (TypeError, ValueError):
            # Compatibility for older temporal payloads: the original rigid
            # completion contract already required an explicit moving/contact
            # state before flow-visible provenance was added.
            return bool(
                str(state.get("motion_state", "")) == "moving"
                and str(state.get("interaction_state", ""))
                in {"actively_manipulated", "passively_moved"}
            )
        return math.isfinite(value) and value <= 0.65

    for left, right in zip(boundary_anchors, boundary_anchors[1:]):
        if right - left - 1 != gap_frames:
            continue
        gap_indices = list(range(left + 1, right))
        interval = list(range(left, right + 1))
        endpoint_states = [
            temporal_states.get(left, {}), temporal_states.get(right, {}),
        ]
        direct_indices = [
            int(index) for index, state in temporal_states.items()
            if bool(state.get("observed", False))
            and str(state.get("mask_source", "")).lower().endswith("observed")
        ]
        semantic_boundary_support = all(
            any(abs(index - boundary) <= 4 for index in direct_indices)
            for boundary in (left, right)
        )
        metric_boundaries = all(
            frames[index].valid
            and frames[index].center_base is not None
            and np.isfinite(frames[index].center_base).all()
            and float(frames[index].uncertainty_m or 0.0)
            <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
            for index in (left, right)
        )
        gap_states = [temporal_states.get(index, {}) for index in gap_indices]
        occlusion_supported = bool(gap_states) and all(
            state
            and not bool(state.get("observed", False))
            and bool(state.get("robot_occluded", False))
            and state.get("flow_collision_instance") is None
            and (
                "occluded" in str(state.get("mask_source", "")).lower()
                or str(state.get("mask_source", "")).lower() == "none"
                or "occluded" in str(state.get(
                    "publication_visibility_state", "",
                )).lower()
            )
            and bounded_occlusion_flow(state)
            for state in gap_states
        )
        finite_pose = bool(
            np.isfinite(eef[interval]).all()
            and np.isfinite(quaternions[interval]).all()
            and np.isfinite(opening[interval]).all()
        )
        closed_ratio = (
            float(np.mean(opening[interval] <= 0.45))
            if finite_pose else 0.0
        )
        rotations = [
            _rotation_from_wxyz(quaternions[index])
            for index in interval
        ] if finite_pose else []
        valid_rotations = bool(rotations) and all(
            rotation is not None for rotation in rotations
        )
        candidate_diagnostic: Dict[str, Any] = {
            "gap": [gap_indices[0], gap_indices[-1]],
            "anchors": [left, right],
            "direct_endpoints": all(
                bool(state.get("observed", False))
                and str(state.get("mask_source", "")).lower().endswith(
                    "observed"
                )
                for state in endpoint_states
            ),
            "semantic_boundary_support": semantic_boundary_support,
            "metric_boundaries": metric_boundaries,
            "occlusion_supported": occlusion_supported,
            "closed_ratio": round(closed_ratio, 4),
        }
        metric_endpoint_displacement = (
            float(np.linalg.norm(
                np.asarray(frames[right].center_base, dtype=np.float64)
                - np.asarray(frames[left].center_base, dtype=np.float64)
            ))
            if metric_boundaries else float("inf")
        )
        metric_endpoint_uncertainty = (
            max(
                0.005,
                float(frames[left].uncertainty_m or 0.0),
                float(frames[right].uncertainty_m or 0.0),
            )
            if metric_boundaries else float("inf")
        )
        metric_interpolation_uncertainty = math.hypot(
            metric_endpoint_uncertainty,
            0.5 * metric_endpoint_displacement,
        )
        static_precontact_interval = bool(
            gap_states
            and all(
                str(state.get("interaction_state", "none")) == "none"
                for state in gap_states
            )
        )
        metric_interpolation_supported = bool(
            semantic_boundary_support
            and metric_boundaries
            and occlusion_supported
            and static_precontact_interval
            and metric_endpoint_displacement <= 0.03
            and metric_interpolation_uncertainty
            <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        )
        candidate_diagnostic.update({
            "static_precontact_interval": static_precontact_interval,
            "metric_endpoint_displacement_m": (
                round(metric_endpoint_displacement, 4)
                if np.isfinite(metric_endpoint_displacement) else None
            ),
            "metric_interpolation_uncertainty_m": (
                round(metric_interpolation_uncertainty, 4)
                if np.isfinite(metric_interpolation_uncertainty) else None
            ),
        })
        pose_interpolation_supported = bool(
            semantic_boundary_support
            and metric_boundaries
            and occlusion_supported
            and finite_pose
            and valid_rotations
            and closed_ratio >= 0.80
        )
        if metric_interpolation_supported and not pose_interpolation_supported:
            for frame_idx in gap_indices:
                alpha = (frame_idx - left) / float(right - left)
                item = frames[frame_idx]
                item.center_base = (
                    (1.0 - alpha) * np.asarray(frames[left].center_base)
                    + alpha * np.asarray(frames[right].center_base)
                )
                item.extents_m = None
                if (
                    frames[left].extents_m is not None
                    and frames[right].extents_m is not None
                ):
                    item.extents_m = (
                        (1.0 - alpha) * frames[left].extents_m
                        + alpha * frames[right].extents_m
                    )
                item.rotation_base = None
                nearest_gap = min(frame_idx - left, right - frame_idx)
                item.confidence = float(np.clip(
                    0.50 * min(
                        frames[left].confidence, frames[right].confidence,
                    ) * (0.98 ** nearest_gap),
                    0.10,
                    0.65,
                ))
                item.valid = True
                item.source = "bounded_metric_occlusion_interpolation"
                item.uncertainty_m = math.hypot(
                    metric_interpolation_uncertainty,
                    0.00025 * nearest_gap,
                )
                item.quality_flags = sorted(set(
                    item.quality_flags
                    + [
                        "four_frame_robot_occlusion_gap",
                        "bounded_metric_precontact_interpolation",
                    ]
                ))
            candidate_diagnostic.update({
                "accepted": True,
                "filled": gap_indices,
                "selected_model": "bounded_metric_precontact",
            })
            diagnostics.append(candidate_diagnostic)
            continue
        if not pose_interpolation_supported:
            candidate_diagnostic["accepted"] = False
            diagnostics.append(candidate_diagnostic)
            continue

        left_rotation = rotations[0]
        right_rotation = rotations[-1]
        left_offset = left_rotation.T @ (
            np.asarray(frames[left].center_base, dtype=np.float64) - eef[left]
        )
        right_offset = right_rotation.T @ (
            np.asarray(frames[right].center_base, dtype=np.float64) - eef[right]
        )
        offset_disagreement = float(np.linalg.norm(
            right_offset - left_offset,
        ))
        maximum_offset = float(max(
            np.linalg.norm(left_offset), np.linalg.norm(right_offset),
        ))
        endpoint_uncertainty = max(
            0.005,
            float(frames[left].uncertainty_m or 0.0),
            float(frames[right].uncertainty_m or 0.0),
        )
        coupling_residual = 0.50 * offset_disagreement
        constant_model_uncertainty = max(
            endpoint_uncertainty, coupling_residual,
        )
        eef_steps = np.linalg.norm(np.diff(eef[interval], axis=0), axis=1)
        maximum_eef_step = float(np.max(eef_steps)) if len(eef_steps) else 0.0

        def direct_support(index: int) -> bool:
            state = temporal_states.get(index, {})
            return bool(
                frames[index].valid
                and frames[index].center_base is not None
                and float(frames[index].uncertainty_m or 0.0)
                <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
                and bool(state.get("observed", False))
                and str(state.get(
                    "mask_source", "",
                )).lower().endswith("observed")
                and str(state.get("interaction_state", ""))
                in {"actively_manipulated", "passively_moved"}
                and np.isfinite(eef[index]).all()
                and np.isfinite(quaternions[index]).all()
                and np.isfinite(opening[index])
                and opening[index] <= 0.45
            )

        left_support = [
            index for index in measurement_anchors
            if index <= left and direct_support(index)
        ][-4:]
        right_support = [
            index for index in measurement_anchors
            if index >= right and direct_support(index)
        ][:4]
        support_indices = left_support + right_support
        maximum_support_span = max(
            12, int(math.ceil(0.40 * len(frames))),
        )
        time_varying_model = None
        time_varying_cv_p95 = float("inf")
        boundary_cv_max = float("inf")
        if (
            len(left_support) >= 2
            and len(right_support) >= 2
            and len(support_indices) >= 6
            and support_indices[-1] - support_indices[0]
            <= maximum_support_span
        ):
            support_rotations = {
                index: _rotation_from_wxyz(quaternions[index])
                for index in support_indices
            }

            def represented_offset(index: int, model: str) -> np.ndarray:
                world_offset = (
                    np.asarray(
                        frames[index].center_base, dtype=np.float64,
                    ) - eef[index]
                )
                if model == "gripper_frame":
                    return support_rotations[index].T @ world_offset
                return world_offset

            def offset_prediction(
                frame_idx: int,
                available: Sequence[int],
                model: str,
            ) -> Optional[np.ndarray]:
                before = max((
                    index for index in available if index < frame_idx
                ), default=None)
                after = min((
                    index for index in available if index > frame_idx
                ), default=None)
                if before is None or after is None:
                    return None
                alpha = (frame_idx - before) / float(after - before)
                return (
                    (1.0 - alpha) * represented_offset(before, model)
                    + alpha * represented_offset(after, model)
                )

            model_scores = []
            for model in ("gripper_frame", "base_frame"):
                if (
                    model == "gripper_frame"
                    and any(
                        support_rotations[index] is None
                        for index in support_indices
                    )
                ):
                    continue
                errors: Dict[int, float] = {}
                for held_out in support_indices[1:-1]:
                    training = [
                        index for index in support_indices
                        if index != held_out
                    ]
                    predicted_offset = offset_prediction(
                        held_out, training, model,
                    )
                    if predicted_offset is None:
                        continue
                    predicted_center = eef[held_out] + (
                        support_rotations[held_out] @ predicted_offset
                        if model == "gripper_frame"
                        else predicted_offset
                    )
                    errors[held_out] = float(np.linalg.norm(
                        predicted_center
                        - np.asarray(frames[held_out].center_base),
                    ))
                if (
                    len(errors) < 4
                    or left not in errors
                    or right not in errors
                ):
                    continue
                p95 = float(np.percentile(list(errors.values()), 95))
                boundary_error = max(errors[left], errors[right])
                model_scores.append((p95, boundary_error, model))
            if model_scores:
                (
                    time_varying_cv_p95,
                    boundary_cv_max,
                    time_varying_model,
                ) = min(model_scores)

        constant_model_valid = bool(
            offset_disagreement
            <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
            and maximum_offset <= 0.25
            and maximum_eef_step <= 0.08
            and constant_model_uncertainty
            <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        )
        time_varying_model_valid = bool(
            time_varying_model is not None
            and time_varying_cv_p95
            <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
            and boundary_cv_max
            <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
            and maximum_offset <= 0.25
            and maximum_eef_step <= 0.08
        )
        selected_model = (
            "constant_gripper_frame" if constant_model_valid
            else time_varying_model if time_varying_model_valid
            else None
        )
        model_uncertainty = (
            constant_model_uncertainty
            if selected_model == "constant_gripper_frame"
            else max(endpoint_uncertainty, time_varying_cv_p95)
        )
        maximum_prediction_uncertainty = math.hypot(
            model_uncertainty, 0.00025 * int(math.ceil(gap_frames / 2.0)),
        )
        candidate_diagnostic.update({
            "offset_disagreement_m": round(offset_disagreement, 4),
            "maximum_offset_m": round(maximum_offset, 4),
            "endpoint_uncertainty_m": round(endpoint_uncertainty, 4),
            "model_uncertainty_m": round(model_uncertainty, 4),
            "maximum_eef_step_m": round(maximum_eef_step, 4),
            "support_anchors": support_indices,
            "time_varying_model": time_varying_model,
            "time_varying_cv_p95_m": (
                round(time_varying_cv_p95, 4)
                if np.isfinite(time_varying_cv_p95) else None
            ),
            "boundary_cv_max_m": (
                round(boundary_cv_max, 4)
                if np.isfinite(boundary_cv_max) else None
            ),
            "selected_model": selected_model,
        })
        if (
            selected_model is None
            or maximum_prediction_uncertainty
            > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        ):
            candidate_diagnostic["accepted"] = False
            diagnostics.append(candidate_diagnostic)
            continue

        for frame_idx in gap_indices:
            alpha = (frame_idx - left) / float(right - left)
            rotation = rotations[frame_idx - left]
            if selected_model == "base_frame":
                left_world_offset = (
                    np.asarray(frames[left].center_base) - eef[left]
                )
                right_world_offset = (
                    np.asarray(frames[right].center_base) - eef[right]
                )
                world_offset = (
                    (1.0 - alpha) * left_world_offset
                    + alpha * right_world_offset
                )
                center = eef[frame_idx] + world_offset
            else:
                local_offset = (
                    (1.0 - alpha) * left_offset + alpha * right_offset
                )
                center = eef[frame_idx] + rotation @ local_offset
            extents = None
            if (
                frames[left].extents_m is not None
                and frames[right].extents_m is not None
            ):
                extents = (
                    (1.0 - alpha) * frames[left].extents_m
                    + alpha * frames[right].extents_m
                )
            nearest_gap = min(frame_idx - left, right - frame_idx)
            uncertainty = math.hypot(
                model_uncertainty, 0.00025 * nearest_gap,
            )
            item = frames[frame_idx]
            item.center_base = center
            item.extents_m = extents
            item.rotation_base = None
            item.confidence = float(np.clip(
                0.55 * min(
                    frames[left].confidence, frames[right].confidence,
                ) * (0.98 ** nearest_gap),
                0.10,
                0.70,
            ))
            item.valid = True
            item.source = (
                "verified_rigid_occlusion_pose_interpolation"
                if selected_model == "constant_gripper_frame"
                else "cross_validated_local_eef_offset_interpolation"
            )
            item.uncertainty_m = uncertainty
            item.quality_flags = sorted(set(
                item.quality_flags
                + [
                    "four_frame_robot_occlusion_gap",
                    (
                        "verified_local_object_to_eef_pose"
                        if selected_model == "constant_gripper_frame"
                        else "cross_validated_time_varying_eef_offset"
                    ),
                ]
            ))
        candidate_diagnostic["accepted"] = True
        candidate_diagnostic["filled"] = gap_indices
        diagnostics.append(candidate_diagnostic)
    if diagnostics:
        logger.info(
            "Verified rigid occlusion gap completion: %s", diagnostics,
        )
    return diagnostics


def _complete_prismatic_articulation(
    frames: List[FrameGeometry],
    measurement_indices: Sequence[int],
    *,
    eef_positions: Optional[np.ndarray],
    gripper_open_fraction: Optional[np.ndarray],
    temporal_states: Mapping[int, Mapping[str, Any]],
) -> bool:
    """Complete a long, occluded drawer trajectory from metric endpoints.

    A drawer center is constrained to the line between independently measured
    pre- and post-action metric endpoints.  The closed-gripper EEF trajectory
    supplies only the scalar progress along that line.  The model is admitted
    when endpoint dispersion, gripper/object travel disagreement, and EEF
    path straightness all satisfy the production 3.2 cm contract.
    """
    logger.info(
        "Prismatic articulation completion attempt: measurements=%s "
        "eef=%s gripper_open=%s",
        [int(index) for index in measurement_indices],
        eef_positions is not None,
        gripper_open_fraction is not None,
    )
    if eef_positions is None or gripper_open_fraction is None:
        return False
    eef = np.asarray(eef_positions, dtype=np.float64)
    opening = np.asarray(gripper_open_fraction, dtype=np.float64).reshape(-1)
    if (
        eef.ndim != 2
        or eef.shape[1] < 3
        or len(eef) < len(frames)
        or len(opening) < len(frames)
    ):
        return False
    eef = eef[:len(frames), :3]
    opening = np.clip(opening[:len(frames)], 0.0, 1.0)
    if not np.isfinite(eef).all() or not np.isfinite(opening).all():
        return False

    anchors = sorted(
        int(index) for index in measurement_indices
        if 0 <= int(index) < len(frames)
        and frames[int(index)].valid
        and frames[int(index)].center_base is not None
        and np.isfinite(frames[int(index)].center_base).all()
    )
    if len(anchors) < 4:
        return False
    gaps = np.diff(np.asarray(anchors, dtype=np.int64))
    if gaps.size == 0:
        return False
    split = int(np.argmax(gaps)) + 1
    largest_gap = int(gaps[split - 1])
    if largest_gap < max(5, int(math.ceil(0.20 * len(frames)))):
        return False
    before = anchors[:split]
    after = anchors[split:]
    if not before or not after or max(len(before), len(after)) < 3:
        return False
    logger.info(
        "Prismatic articulation endpoint split: before=%s after=%s gap=%d",
        before,
        after,
        largest_gap,
    )

    def directly_observed(index: int) -> bool:
        state = temporal_states.get(index, {})
        if "observed" in state:
            return bool(state.get("observed"))
        source = str(frames[index].source).lower()
        return not source.startswith(("flow_", "eef_", "temporal_"))

    # A one-sample endpoint is allowed only when it is a direct observation;
    # the other endpoint must carry the three-sample stability check above.
    if not any(directly_observed(index) for index in before):
        return False
    if not any(directly_observed(index) for index in after):
        return False

    def endpoint(indices: Sequence[int]) -> Tuple[np.ndarray, float]:
        centers = np.stack([
            np.asarray(frames[index].center_base, dtype=np.float64)
            for index in indices
        ])
        center = np.median(centers, axis=0)
        residuals = np.linalg.norm(centers - center, axis=1)
        dispersion = (
            float(np.percentile(residuals, 95))
            if len(residuals) > 1 else 0.0
        )
        return center, dispersion

    start_center, start_dispersion = endpoint(before)
    end_center, end_dispersion = endpoint(after)
    endpoint_dispersion = max(start_dispersion, end_dispersion)
    if endpoint_dispersion > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M:
        return False
    object_delta = end_center - start_center
    object_travel = float(np.linalg.norm(object_delta))
    if object_travel < 0.04 or object_travel > 0.40:
        return False

    gap_start = before[-1] + 1
    gap_stop = after[0]
    closed = opening <= 0.35
    closed_runs: List[Tuple[int, int]] = []
    run_start = None
    for index in range(gap_start, gap_stop):
        if closed[index] and run_start is None:
            run_start = index
        elif not closed[index] and run_start is not None:
            closed_runs.append((run_start, index - 1))
            run_start = None
    if run_start is not None:
        closed_runs.append((run_start, gap_stop - 1))
    closed_runs = [
        run for run in closed_runs if run[1] - run[0] + 1 >= 5
    ]
    if not closed_runs:
        return False
    grip_start, grip_end = max(
        closed_runs, key=lambda run: run[1] - run[0] + 1,
    )
    if not any(opening[index] >= 0.55 for index in range(
        gap_start, grip_start,
    )):
        return False
    if not any(opening[index] >= 0.55 for index in range(
        grip_end + 1, gap_stop,
    )):
        return False

    grip_indices = list(range(grip_start, grip_end + 1))
    interaction_ratio = float(np.mean([
        temporal_states.get(index, {}).get("interaction_state")
        in {"actively_manipulated", "passively_moved"}
        for index in grip_indices
    ]))
    missing_gap_indices = [
        index for index in range(before[-1] + 1, after[0])
        if not frames[index].valid
    ]
    occlusion_ratio = float(np.mean([
        bool(temporal_states.get(index, {}).get("robot_occluded"))
        or "occluded" in str(
            temporal_states.get(index, {}).get("mask_source", ""),
        ).lower()
        for index in missing_gap_indices
    ])) if missing_gap_indices else 0.0
    if interaction_ratio < 0.35 or occlusion_ratio < 0.30:
        return False
    logger.info(
        "Prismatic articulation evidence: grip=%d..%d "
        "interaction=%.3f occlusion=%.3f endpoint_dispersion=%.4fm",
        grip_start,
        grip_end,
        interaction_ratio,
        occlusion_ratio,
        endpoint_dispersion,
    )

    eef_track = eef[grip_start:grip_end + 1]
    eef_delta = eef_track[-1] - eef_track[0]
    eef_travel = float(np.linalg.norm(eef_delta))
    if eef_travel < 0.04:
        return False
    eef_axis = eef_delta / eef_travel
    relative_track = eef_track - eef_track[0]
    projected_m = relative_track @ eef_axis
    perpendicular = relative_track - np.outer(projected_m, eef_axis)
    perpendicular_p95 = float(np.percentile(
        np.linalg.norm(perpendicular, axis=1), 95,
    ))
    arc_length = float(np.sum(np.linalg.norm(
        np.diff(eef_track, axis=0), axis=1,
    )))
    backtrack_m = float(np.sum(np.maximum(0.0, -np.diff(projected_m))))
    travel_disagreement = abs(object_travel - eef_travel)
    if (
        travel_disagreement > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        or perpendicular_p95 > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        or arc_length > 1.35 * eef_travel
        or backtrack_m > 0.015
    ):
        logger.info(
            "Prismatic articulation completion rejected: object=%.4fm "
            "eef=%.4fm disagreement=%.4fm perpendicular_p95=%.4fm "
            "arc_ratio=%.3f backtrack=%.4fm",
            object_travel,
            eef_travel,
            travel_disagreement,
            perpendicular_p95,
            arc_length / eef_travel,
            backtrack_m,
        )
        return False

    def endpoint_uncertainty(indices: Sequence[int]) -> float:
        values = np.asarray([
            float(frames[index].uncertainty_m or 0.0) for index in indices
        ], dtype=np.float64)
        # A three-or-more-frame endpoint is itself a robust median estimate;
        # one noisy direct depth sample must not veto the consensus.  A sparse
        # one/two-frame endpoint receives no such reduction.
        return float(
            np.median(values) if len(values) >= 3 else np.max(values)
        )

    start_uncertainty = endpoint_uncertainty(before)
    end_uncertainty = endpoint_uncertainty(after)
    endpoint_bound = max(
        0.005,
        endpoint_dispersion,
        start_uncertainty,
        end_uncertainty,
    )
    model_uncertainty = math.hypot(endpoint_bound, travel_disagreement)
    if model_uncertainty > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M:
        logger.info(
            "Prismatic articulation completion rejected: "
            "endpoint_uncertainty=%.4f/%.4fm endpoint_bound=%.4fm "
            "travel_disagreement=%.4fm combined=%.4fm",
            start_uncertainty,
            end_uncertainty,
            endpoint_bound,
            travel_disagreement,
            model_uncertainty,
        )
        return False

    progress = np.zeros(len(frames), dtype=np.float64)
    closed_progress = np.maximum.accumulate(np.clip(
        projected_m / eef_travel, 0.0, 1.0,
    ))
    progress[grip_start:grip_end + 1] = closed_progress
    progress[grip_end + 1:] = 1.0
    anchor_extents = [
        np.asarray(frames[index].extents_m, dtype=np.float64)
        for index in before + after
        if frames[index].extents_m is not None
        and np.isfinite(frames[index].extents_m).all()
    ]
    extents = (
        np.median(np.stack(anchor_extents), axis=0)
        if anchor_extents else None
    )
    anchor_confidence = float(np.median([
        frames[index].confidence for index in before + after
    ]))
    filled = []
    for index, item in enumerate(frames):
        if item.valid:
            continue
        nearest_endpoint_gap = min(
            abs(index - before[-1]), abs(after[0] - index),
        )
        uncertainty = math.hypot(
            model_uncertainty, 0.00025 * nearest_endpoint_gap,
        )
        if uncertainty > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M:
            continue
        item.center_base = (
            start_center + progress[index] * object_delta
        )
        item.extents_m = None if extents is None else extents.copy()
        item.rotation_base = None
        item.confidence = float(np.clip(
            0.65 * anchor_confidence, 0.10, 0.75,
        ))
        item.valid = True
        item.source = "articulated_prismatic_eef_progress_prediction"
        item.uncertainty_m = uncertainty
        item.quality_flags = sorted(set(
            item.quality_flags
            + [
                "metric_endpoint_constrained_prismatic_articulation",
                "progress_from_closed_gripper_eef_trajectory",
            ]
        ))
        filled.append(index)
    logger.info(
        "Prismatic articulation completion accepted: anchors=%s|%s "
        "grip=%d..%d object=%.4fm eef=%.4fm disagreement=%.4fm "
        "endpoint_dispersion=%.4fm perpendicular_p95=%.4fm "
        "uncertainty=%.4fm filled=%s",
        before,
        after,
        grip_start,
        grip_end,
        object_travel,
        eef_travel,
        travel_disagreement,
        endpoint_dispersion,
        perpendicular_p95,
        model_uncertainty,
        filled,
    )
    return bool(filled)


def _complete_stationary_articulated_control(
    frames: List[FrameGeometry],
    measurement_indices: Sequence[int],
    *,
    temporal_states: Mapping[int, Mapping[str, Any]],
) -> bool:
    """Complete a fixed switch/button centre from direct GT-depth anchors.

    Pressing or toggling a mounted control changes its state, not its base-frame
    location.  Three direct fixed-camera SAM+depth measurements are enough only
    when leave-one-out centre error and the reported depth uncertainty both
    satisfy the unchanged 3.2 cm production bound.  With six or more direct
    masks, a coordinate-wise median may additionally reject at most 25% of
    depth samples (typically robot pixels inside a tiny mask); at least 75%
    must independently support the same 3.2 cm ball.  This deliberately does
    not apply to doors, drawers, handles, or other moving articulations.
    """
    direct = []
    for index in sorted(set(int(value) for value in measurement_indices)):
        if not 0 <= index < len(frames):
            continue
        item = frames[index]
        state = temporal_states.get(index, {})
        mask_source = state.get("mask_source")
        # GT depth makes a measurement metric; it does not make a propagated
        # mask an independent observation.  In particular, a flow mask that
        # drifted onto the background still produces a perfectly valid-looking
        # ``droid_gt_depth_*`` point.  Only direct SAM masks may anchor the
        # stationary-control model.  Older callers that do not publish a mask
        # source retain the explicit ``observed`` contract.
        directly_observed = bool(state.get("observed", False)) and (
            mask_source is None
            or str(mask_source) in {"sam31_observed", "sam_observed"}
        )
        if (
            directly_observed and item.valid and item.center_base is not None
            and np.isfinite(item.center_base).all()
        ):
            direct.append(index)
    if len(direct) < 3:
        return False

    centers = np.stack([
        np.asarray(frames[index].center_base, dtype=np.float64)
        for index in direct
    ])
    cv_errors = []
    for held_out in range(len(direct)):
        training = np.delete(centers, held_out, axis=0)
        prediction = np.median(training, axis=0)
        cv_errors.append(float(np.linalg.norm(
            centers[held_out] - prediction,
        )))
    cv_p95 = float(np.percentile(cv_errors, 95))
    center = np.median(centers, axis=0)
    center_residuals = np.linalg.norm(centers - center, axis=1)
    consensus_local_indices = np.flatnonzero(
        center_residuals
        <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
    ).tolist()
    robust_consensus = bool(
        len(direct) >= 6
        and len(consensus_local_indices) >= 6
        and len(consensus_local_indices)
        >= int(math.ceil(0.75 * len(direct)))
    )
    if cv_p95 <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M:
        retained = list(direct)
        trimmed = []
        validation_error = cv_p95
    elif robust_consensus:
        retained = [direct[index] for index in consensus_local_indices]
        trimmed = [index for index in direct if index not in set(retained)]
        validation_error = float(np.percentile(
            center_residuals[consensus_local_indices], 95,
        ))
    else:
        retained = []
        trimmed = []
        validation_error = cv_p95
    anchor_uncertainty = (
        float(np.median([
            max(0.005, float(frames[index].uncertainty_m or 0.0))
            for index in retained
        ]))
        if retained else float("inf")
    )
    model_uncertainty = max(
        0.005, validation_error, anchor_uncertainty,
    )
    if model_uncertainty > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M:
        logger.info(
            "Stationary articulated control rejected: direct=%s "
            "cv_p95=%.4fm robust=%s anchor_uncertainty=%s",
            direct, cv_p95, robust_consensus,
            (
                f"{anchor_uncertainty:.4f}m"
                if math.isfinite(anchor_uncertainty) else "n/a"
            ),
        )
        direct_set = set(direct)
        for index, item in enumerate(frames):
            if index in direct_set:
                continue
            item.valid = False
            item.center_base = None
            item.extents_m = None
            item.rotation_base = None
            item.confidence = 0.0
            item.source = "stationary_control_consensus_rejected"
            item.uncertainty_m = None
            item.quality_flags = sorted(set(
                item.quality_flags
                + ["stationary_control_requires_direct_metric_consensus"]
            ))
        return False

    extent_values = [
        np.asarray(frames[index].extents_m, dtype=np.float64)
        for index in retained
        if frames[index].extents_m is not None
        and np.isfinite(frames[index].extents_m).all()
    ]
    extents = (
        np.median(np.stack(extent_values), axis=0)
        if extent_values else None
    )
    confidence = float(np.median([
        frames[index].confidence for index in retained
    ]))
    completed = []
    direct_set = set(direct)
    trimmed_set = set(trimmed)
    anchor_indices = np.asarray(retained, dtype=np.int64)
    for index, item in enumerate(frames):
        nearest_gap = int(np.min(np.abs(anchor_indices - index)))
        uncertainty = math.hypot(model_uncertainty, 0.0001 * nearest_gap)
        if uncertainty > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M:
            continue
        item.center_base = center.copy()
        item.extents_m = None if extents is None else extents.copy()
        item.rotation_base = None
        item.confidence = float(np.clip(
            (
                0.85 if index in direct_set else 0.60
            ) * confidence * (0.997 ** nearest_gap),
            0.10, 0.85,
        ))
        item.valid = True
        item.source = (
            "stationary_control_trimmed_direct_denoised"
            if index in trimmed_set else
            "stationary_control_direct_denoised"
            if index in direct_set else
            "stationary_control_cv_endpoint_hold"
        )
        item.uncertainty_m = uncertainty
        item.quality_flags = sorted(set(
            item.quality_flags
            + [
                "fixed_articulated_control",
                "cross_validated_direct_gt_depth_center",
                *(
                    ["robot_depth_outlier_removed_by_direct_consensus"]
                    if index in trimmed_set else []
                ),
            ]
        ))
        completed.append(index)
    logger.info(
        "Stationary articulated control accepted: direct=%s cv_p95=%.4fm "
        "robust=%s retained=%s trimmed=%s uncertainty=%.4fm completed=%d",
        direct, cv_p95, robust_consensus, retained, trimmed,
        model_uncertainty, len(completed),
    )
    return len(completed) == len(frames)


def clean_dynamic_geometry(
    frames: List[FrameGeometry],
    eef_positions: Optional[np.ndarray] = None,
    eef_quaternions: Optional[np.ndarray] = None,
    gripper_states: Optional[np.ndarray] = None,
    gripper_open_fraction: Optional[np.ndarray] = None,
    temporal_states: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_rigid_eef_prediction: bool = True,
    articulation_model: Optional[str] = None,
    max_interpolation_gap: int = 3,
    enforce_manipulator_workspace: bool = False,
    operated_semantic_label: Optional[str] = None,
) -> List[FrameGeometry]:
    """Reject jumps, fill bounded gaps, then use verified EEF rigid coupling.

    EEF propagation is admitted only after metric anchors agree on one
    object-to-EEF offset and only for frames carrying independent interaction,
    proximity, or robot-occlusion evidence.  A deformable object may use the
    same cross-validated rule for its centroid, but never inherits a rigid
    orientation or extent from the gripper.
    """
    del gripper_states  # Kept for API compatibility; use normalized opening.
    cleaned = [
        FrameGeometry(
            frame_idx=item.frame_idx,
            center_base=(
                None if item.center_base is None
                else np.asarray(item.center_base, dtype=np.float64).copy()
            ),
            extents_m=(
                None if item.extents_m is None
                else np.asarray(item.extents_m, dtype=np.float64).copy()
            ),
            rotation_base=(
                None if item.rotation_base is None
                else np.asarray(item.rotation_base, dtype=np.float64).copy()
            ),
            confidence=item.confidence,
            valid=item.valid,
            source=item.source,
            mask_area_px=item.mask_area_px,
            mask_aspect_ratio=item.mask_aspect_ratio,
            quality_flags=list(item.quality_flags),
            uncertainty_m=item.uncertainty_m,
        )
        for item in frames
    ]
    eef_array = None
    eef_reachability_points = None
    if eef_positions is not None:
        candidate = np.asarray(eef_positions, dtype=np.float64)
        if candidate.ndim == 2 and candidate.shape[1] >= 3:
            candidate = candidate[:, :3]
            eef_array = candidate
            finite = np.isfinite(candidate).all(axis=1)
            if finite.any():
                eef_reachability_points = candidate[finite]

    # DROID's calibrated base frame also gives us a conservative physical
    # sanity check.  An operated object's OBB surface must come within 45 cm of
    # the EEF somewhere in the episode.  This is intentionally much looser
    # than contact: it tolerates large/deformable objects, TCP/flange offsets
    # and imperfect OBBs, while rejecting masks that drift onto multi-metre
    # background depth.  Reject the measurement, not the episode; subsequent
    # cross-validated completion may still fill a bounded gap.
    if (
        enforce_manipulator_workspace
        and eef_reachability_points is not None
    ):
        semantic_words = set(_normalised_words(operated_semantic_label))
        deformable_or_large = bool(
            semantic_words & set(DEFORMABLE_OBJECT_HINTS)
        )
        articulated_or_structural = bool(
            semantic_words & {
                "cabinet", "door", "drawer", "lid", "panel", "rack",
            }
        )
        small_object = bool(
            semantic_words & {
                "ball", "block", "bottle", "button", "can", "cap",
                "coin", "cube", "cup", "doll", "fork", "knife",
                "lever", "marker", "mug", "pen", "ring", "rubber",
                "screwdriver", "spoon", "switch", "toy",
            }
        )
        maximum_center_distance_m = (
            1.00 if deformable_or_large or articulated_or_structural else 0.75
        )
        maximum_extent_m = (
            1.50 if deformable_or_large or articulated_or_structural
            else 0.55 if small_object else 0.85
        )
        for item in cleaned:
            if (
                not item.valid
                or item.center_base is None
                or not np.isfinite(item.center_base).all()
            ):
                continue
            center_distance = float(np.min(np.linalg.norm(
                eef_reachability_points
                - np.asarray(item.center_base, dtype=np.float64),
                axis=1,
            )))
            maximum_observed_extent = (
                float(np.max(item.extents_m))
                if item.extents_m is not None
                and np.isfinite(item.extents_m).all()
                else 0.0
            )
            bounding_radius = 0.0
            if (
                item.extents_m is not None
                and np.isfinite(item.extents_m).all()
            ):
                bounding_radius = min(
                    1.0,
                    0.5 * float(np.linalg.norm(item.extents_m)),
                )
            surface_distance = max(0.0, center_distance - bounding_radius)
            if (
                surface_distance <= 0.45
                and center_distance <= maximum_center_distance_m
                and maximum_observed_extent <= maximum_extent_m
            ):
                continue
            item.valid = False
            item.center_base = None
            item.extents_m = None
            item.rotation_base = None
            item.confidence = 0.0
            item.source = "manipulator_workspace_outlier_rejected"
            item.uncertainty_m = None
            item.quality_flags = sorted(set(
                item.quality_flags
                + [
                    "operated_geometry_outside_manipulator_workspace",
                    f"eef_to_obb_surface_distance_m:{surface_distance:.4f}",
                    f"eef_to_center_distance_m:{center_distance:.4f}",
                    f"maximum_obb_extent_m:{maximum_observed_extent:.4f}",
                    f"maximum_allowed_obb_extent_m:{maximum_extent_m:.4f}",
                ]
            ))
    # A flow-carried mask can still sample a real depth map, but the resulting
    # center is a prediction rather than an independent observation.  If its
    # own uncertainty already exceeds the production operated-trajectory
    # bound, remove it
    # before fitting the temporal/EEF model so that verified metric anchors can
    # replace it.  Keeping it as a measurement would make the final validator
    # reject an otherwise cross-validatable trajectory.
    for item in cleaned:
        if (
            "flow_predicted" in str(item.source)
            and float(item.uncertainty_m or 0.0)
            > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        ):
            item.valid = False
            item.center_base = None
            item.extents_m = None
            item.rotation_base = None
            item.confidence = 0.0
            item.source = "flow_prediction_uncertainty_rejected"
            item.quality_flags = sorted(set(
                item.quality_flags
                + ["flow_prediction_above_metric_limit_rejected"]
            ))
    valid_indices = [index for index, item in enumerate(cleaned) if item.valid]
    steps = []
    for previous, current in zip(valid_indices, valid_indices[1:]):
        if current == previous + 1:
            steps.append(float(np.linalg.norm(
                cleaned[current].center_base - cleaned[previous].center_base
            )))
    median_step = float(np.median(steps)) if steps else 0.0
    mad_step = float(np.median(np.abs(np.asarray(steps) - median_step))) if steps else 0.0
    jump_threshold = max(0.08, median_step + 4.0 * 1.4826 * mad_step)

    previous_valid = None
    for frame_idx, item in enumerate(cleaned):
        if not item.valid:
            continue
        if previous_valid is not None and frame_idx == previous_valid + 1:
            jump = float(np.linalg.norm(item.center_base - cleaned[previous_valid].center_base))
            supported = False
            if eef_positions is not None and frame_idx < len(eef_positions):
                eef_jump = float(np.linalg.norm(
                    np.asarray(eef_positions[frame_idx]) - np.asarray(eef_positions[previous_valid])
                ))
                supported = abs(jump - eef_jump) <= max(0.04, 0.5 * jump)
            if jump > jump_threshold and not supported:
                # The ordinary forward scan cannot tell which side of a jump
                # is wrong.  DROID can occasionally provide that missing
                # direction: a direct release-frame RGB-D centre may agree
                # within 3.2 cm with an independently cross-validated rigid
                # object-to-EEF model.  If the preceding point is only a
                # single-fixed-view estimate, quarantine that weaker point
                # and retain the verified endpoint.  Never apply this rule to
                # fused fixed-view geometry or to an inferred endpoint.
                release_consensus_flags = {
                    "fixed_rgbd_rigid_grasp_release_consensus_verified",
                    "direct_fixed_wrist_gt_depth_release_consensus_verified",
                }
                release_consensus_verified = bool(
                    release_consensus_flags.intersection(
                        item.quality_flags or ()
                    )
                    and item.source in {
                        "droid_gt_depth_fused_fixed_views",
                        "droid_gt_depth_single_fixed_view",
                    }
                    and float(item.uncertainty_m or math.inf)
                    <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
                )
                preceding_single_view = bool(
                    cleaned[previous_valid].source
                    == "droid_gt_depth_single_fixed_view"
                    and not release_consensus_flags.intersection(
                        cleaned[previous_valid].quality_flags or ()
                    )
                )
                if release_consensus_verified and preceding_single_view:
                    previous_item = cleaned[previous_valid]
                    previous_item.valid = False
                    previous_item.center_base = None
                    previous_item.confidence = 0.0
                    previous_item.quality_flags = sorted(set(
                        previous_item.quality_flags
                        + [
                            "unsupported_trajectory_jump",
                            "superseded_by_verified_release_endpoint",
                        ]
                    ))
                    previous_valid = frame_idx
                    continue
                item.valid = False
                item.center_base = None
                item.confidence = 0.0
                item.quality_flags.append("unsupported_trajectory_jump")
                continue
        previous_valid = frame_idx

    # Preserve the independent metric measurements for cross-validation.  Gap
    # fills below must not validate themselves recursively.
    measurement_indices = [
        index for index, item in enumerate(cleaned)
        if item.valid and item.center_base is not None
    ]
    state_by_frame = {
        int(state.get("frame_idx", index)): state
        for index, state in enumerate(temporal_states or ())
        if isinstance(state, Mapping)
    }

    # A distributed aggregate can be split into a different subset of
    # components when the robot crosses it.  Such a SAM observation may have
    # excellent per-frame depth yet refer to a different subset centroid.  A
    # direct aggregate center is quarantined only when two independently
    # depth-sampled flow anchors bracket it within a short window and disagree
    # by more than 4 cm.  This source-aware check keeps genuine phase changes
    # at the edge of a flow segment while removing robot-cut subset jumps from
    # the temporal model.
    flow_measurements = [
        index for index in measurement_indices
        if str(cleaned[index].source).startswith("flow_")
        and float(cleaned[index].uncertainty_m or 0.0)
        <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
    ]
    aggregate_trajectory = any(
        str(cleaned[index].source) == "aggregate_component_obb"
        for index in measurement_indices
    )
    aggregate_subset_outliers: List[int] = []
    for frame_idx in list(measurement_indices):
        if str(cleaned[frame_idx].source) != "aggregate_component_obb":
            continue
        state = state_by_frame.get(frame_idx, {})
        unverified_above_limit = bool(
            not bool(state.get("observed", True))
            and float(cleaned[frame_idx].uncertainty_m or 0.0)
            > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        )
        left = next((
            index for index in reversed(flow_measurements)
            if index < frame_idx
        ), None)
        right = next((
            index for index in flow_measurements if index > frame_idx
        ), None)
        bracketed = bool(
            left is not None and right is not None
            and frame_idx - left <= 12 and right - frame_idx <= 12
        )
        residual = None
        if bracketed:
            alpha = (frame_idx - left) / float(right - left)
            predicted = (
                (1.0 - alpha) * cleaned[left].center_base
                + alpha * cleaned[right].center_base
            )
            residual = float(np.linalg.norm(
                np.asarray(cleaned[frame_idx].center_base) - predicted,
            ))
        if not unverified_above_limit and (
            residual is None or residual <= 0.04
        ):
            continue
        item = cleaned[frame_idx]
        item.valid = False
        item.center_base = None
        item.extents_m = None
        item.rotation_base = None
        item.confidence = 0.0
        item.source = "aggregate_subset_outlier_rejected"
        item.uncertainty_m = None
        item.quality_flags = sorted(set(
            item.quality_flags
            + [
                *(
                    [
                        "aggregate_subset_center_rejected_by_flow_brackets",
                        f"aggregate_subset_residual_m:{residual:.4f}",
                    ]
                    if residual is not None and residual > 0.04 else []
                ),
                *(
                    ["unverified_aggregate_metric_above_limit_rejected"]
                    if unverified_above_limit else []
                ),
            ]
        ))
        aggregate_subset_outliers.append(frame_idx)
    if aggregate_subset_outliers:
        measurement_indices = [
            index for index in measurement_indices
            if index not in set(aggregate_subset_outliers)
        ]
        logger.info(
            "Aggregate subset metric quarantine: frames=%s",
            aggregate_subset_outliers,
        )

    valid_indices = list(measurement_indices)
    for left, right in zip(valid_indices, valid_indices[1:]):
        gap = right - left - 1
        if gap <= 0 or gap > max_interpolation_gap:
            continue
        for offset in range(1, gap + 1):
            gap_item = cleaned[left + offset]
            alpha = offset / float(gap + 1)
            center = (1.0 - alpha) * cleaned[left].center_base + alpha * cleaned[right].center_base
            extents = None
            if cleaned[left].extents_m is not None and cleaned[right].extents_m is not None:
                extents = (1.0 - alpha) * cleaned[left].extents_m + alpha * cleaned[right].extents_m
            uncertainty = max(
                0.01,
                float(cleaned[left].uncertainty_m or 0.0),
                float(cleaned[right].uncertainty_m or 0.0),
            )
            if uncertainty > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M:
                continue
            cleaned[left + offset] = FrameGeometry(
                frame_idx=left + offset,
                center_base=center,
                extents_m=extents,
                rotation_base=None,
                confidence=0.5 * min(cleaned[left].confidence, cleaned[right].confidence),
                valid=True,
                source="short_gap_interpolation",
                mask_area_px=(
                    int(round(
                        (1.0 - alpha) * cleaned[left].mask_area_px
                        + alpha * cleaned[right].mask_area_px
                    ))
                    if cleaned[left].mask_area_px is not None
                    and cleaned[right].mask_area_px is not None else None
                ),
                mask_aspect_ratio=(
                    (1.0 - alpha) * cleaned[left].mask_aspect_ratio
                    + alpha * cleaned[right].mask_aspect_ratio
                    if cleaned[left].mask_aspect_ratio is not None
                    and cleaned[right].mask_aspect_ratio is not None else None
                ),
                # Retain why the original sample was quarantined.  This is
                # especially important when a verified release endpoint
                # exposes a preceding single-view depth outlier.
                quality_flags=sorted(set([
                    *(gap_item.quality_flags or ()),
                    "interpolated",
                ])),
                uncertainty_m=uncertainty,
            )

    # Most manipulation episodes contain a stationary phase before contact and
    # another after release.  Treat those phases separately: a global endpoint
    # hold cannot distinguish them and either leaves long prefix/suffix gaps or
    # incorrectly carries the post-action pose back across the manipulation.
    # A phase is usable only when interaction tracking explicitly contains an
    # active/passive segment elsewhere in the episode and its own independent
    # metric observations pass the shared <=3.2 cm p95 production bound.
    active_interaction_states = {"actively_manipulated", "passively_moved"}
    has_explicit_interaction = any(
        str(state.get("interaction_state")) in active_interaction_states
        for state in state_by_frame.values()
    )
    state_coverage = len(state_by_frame) / max(len(cleaned), 1)
    if has_explicit_interaction and state_coverage >= 0.80:
        static_runs: List[List[int]] = []
        current_run: List[int] = []
        for frame_idx in range(len(cleaned)):
            state = state_by_frame.get(frame_idx)
            explicitly_static = bool(
                state is not None
                and str(state.get("interaction_state", "none")) == "none"
            )
            if explicitly_static:
                current_run.append(frame_idx)
            elif current_run:
                static_runs.append(current_run)
                current_run = []
        if current_run:
            static_runs.append(current_run)

        for run in static_runs:
            run_measurements = [
                index for index in run if index in measurement_indices
            ]
            if len(run_measurements) < 3:
                continue
            cv_errors = []
            for held_out in run_measurements:
                training = [
                    np.asarray(cleaned[index].center_base)
                    for index in run_measurements if index != held_out
                ]
                predicted = np.median(np.stack(training), axis=0)
                cv_errors.append(float(np.linalg.norm(
                    predicted - cleaned[held_out].center_base
                )))
            phase_cv_p95 = float(np.percentile(cv_errors, 95))
            if (
                phase_cv_p95
                > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
            ):
                continue
            phase_center = np.median(np.stack([
                np.asarray(cleaned[index].center_base)
                for index in run_measurements
            ]), axis=0)
            phase_extents = [
                cleaned[index].extents_m for index in run_measurements
                if cleaned[index].extents_m is not None
                and np.isfinite(cleaned[index].extents_m).all()
            ]
            aggregate_extents = (
                np.median(np.stack(phase_extents), axis=0)
                if phase_extents else None
            )
            phase_confidence = float(np.median([
                cleaned[index].confidence for index in run_measurements
            ]))
            observed_indices = np.asarray(run_measurements, dtype=int)
            for frame_idx in run:
                item = cleaned[frame_idx]
                if item.valid:
                    continue
                nearest_gap = int(np.min(np.abs(
                    observed_indices - frame_idx
                )))
                uncertainty = math.hypot(
                    max(0.005, phase_cv_p95), 0.0001 * nearest_gap,
                )
                if uncertainty > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M:
                    continue
                item.center_base = phase_center.copy()
                item.extents_m = (
                    None if aggregate_extents is None
                    else aggregate_extents.copy()
                )
                item.rotation_base = None
                item.confidence = float(np.clip(
                    0.60 * phase_confidence * (0.995 ** nearest_gap),
                    0.10,
                    0.75,
                ))
                item.valid = True
                item.source = "static_phase_cv_prediction"
                item.uncertainty_m = uncertainty
                item.quality_flags = sorted(set(
                    item.quality_flags
                    + ["validated_static_interaction_phase_prediction"]
                ))

    quat_array = None
    if eef_quaternions is not None:
        candidate = np.asarray(eef_quaternions, dtype=np.float64)
        if candidate.ndim == 2 and candidate.shape[1] >= 4:
            quat_array = candidate[:, :4]

    if eef_array is not None:
        anchor_rows = []
        for index, item in enumerate(cleaned):
            if (
                not item.valid
                or item.center_base is None
                or index >= len(eef_array)
                or not np.isfinite(eef_array[index]).all()
            ):
                continue
            state = state_by_frame.get(index, {})
            interaction_supported = bool(
                state.get("interaction_state") == "actively_manipulated"
                or float(state.get("eef_proximity", 0.0) or 0.0) >= 0.35
                or state.get("robot_occluded", False)
            )
            if not interaction_supported:
                continue
            eef_rotation = (
                _rotation_from_wxyz(quat_array[index])
                if quat_array is not None and index < len(quat_array)
                else None
            )
            offset = np.asarray(item.center_base) - eef_array[index]
            local_offset = (
                eef_rotation.T @ offset
                if allow_rigid_eef_prediction and eef_rotation is not None
                else offset
            )
            anchor_rows.append((index, item, eef_rotation, local_offset))

        if len(anchor_rows) >= 3:
            local_offsets = np.stack([row[3] for row in anchor_rows])
            local_offset = np.median(local_offsets, axis=0)
            residuals = np.linalg.norm(local_offsets - local_offset, axis=1)
            anchor_extents = [
                row[1].extents_m for row in anchor_rows
                if row[1].extents_m is not None
                and np.isfinite(row[1].extents_m).all()
            ]
            extents = (
                np.median(np.stack(anchor_extents), axis=0)
                if anchor_extents else None
            )
            maximum_extent = float(np.max(extents)) if extents is not None else 0.08
            dispersion_limit = min(0.02, max(0.005, 0.25 * maximum_extent))
            dispersion = float(np.percentile(residuals, 80))
            coupling_cv_p95 = float("inf")
            if len(anchor_rows) >= 4:
                cv_errors = []
                for held_out in range(len(local_offsets)):
                    training_offset = np.median(np.delete(
                        local_offsets, held_out, axis=0,
                    ), axis=0)
                    cv_errors.append(float(np.linalg.norm(
                        local_offsets[held_out] - training_offset
                    )))
                coupling_cv_p95 = float(np.percentile(cv_errors, 95))
            eef_distances = np.linalg.norm(local_offsets, axis=1)
            constant_coupling_valid = bool(
                (
                    dispersion <= dispersion_limit
                    or coupling_cv_p95
                    <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
                )
                and float(np.percentile(eef_distances, 90)) <= 0.25
            )
            # A swept aggregate or deformable centroid does not maintain one
            # rigid offset from the gripper.  When the constant-offset model
            # fails, allow a piecewise-linear offset trajectory, but validate
            # it only on the independent metric measurements captured before
            # any gap fill.  The same <=3.2 cm held-out contract remains in
            # force; this changes the model class, not the error threshold.
            temporal_anchor_rows = [
                row for row in anchor_rows if row[0] in measurement_indices
            ]

            def offset_prediction(
                frame_idx: int,
                rows: Sequence[Tuple[Any, ...]],
            ) -> Tuple[Optional[np.ndarray], Optional[int]]:
                ordered = sorted(rows, key=lambda row: row[0])
                left = next((
                    row for row in reversed(ordered) if row[0] < frame_idx
                ), None)
                right = next((
                    row for row in ordered if row[0] > frame_idx
                ), None)
                if left is not None and right is not None:
                    alpha = (frame_idx - left[0]) / float(right[0] - left[0])
                    return (
                        (1.0 - alpha) * left[3] + alpha * right[3],
                        min(frame_idx - left[0], right[0] - frame_idx),
                    )
                nearest = left if left is not None else right
                if nearest is None:
                    return None, None
                return np.asarray(nearest[3]).copy(), abs(frame_idx - nearest[0])

            time_varying_cv_p95 = float("inf")
            if not allow_rigid_eef_prediction and len(temporal_anchor_rows) >= 4:
                offset_cv_errors = []
                for held_out_index, held_out in enumerate(temporal_anchor_rows):
                    predicted_offset, _ = offset_prediction(
                        held_out[0],
                        [
                            row for index, row in enumerate(temporal_anchor_rows)
                            if index != held_out_index
                        ],
                    )
                    if predicted_offset is not None:
                        offset_cv_errors.append(float(np.linalg.norm(
                            held_out[3] - predicted_offset,
                        )))
                if len(offset_cv_errors) >= 4:
                    time_varying_cv_p95 = float(np.percentile(
                        offset_cv_errors, 95,
                    ))
            use_time_varying_offset = bool(
                not constant_coupling_valid
                and not allow_rigid_eef_prediction
                and time_varying_cv_p95
                <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
            )
            coupling_valid = bool(
                constant_coupling_valid or use_time_varying_offset
            )
            logger.info(
                "Dynamic EEF coupling: anchors=%s rigid=%s "
                "dispersion=%.4fm constant_cv_p95=%s "
                "time_varying_cv_p95=%s accepted=%s",
                [int(row[0]) for row in temporal_anchor_rows],
                bool(allow_rigid_eef_prediction),
                dispersion,
                (
                    f"{coupling_cv_p95:.4f}m"
                    if np.isfinite(coupling_cv_p95) else "n/a"
                ),
                (
                    f"{time_varying_cv_p95:.4f}m"
                    if np.isfinite(time_varying_cv_p95) else "n/a"
                ),
                coupling_valid,
            )
            prediction_residual = (
                time_varying_cv_p95
                if use_time_varying_offset
                else coupling_cv_p95
                if np.isfinite(coupling_cv_p95)
                else dispersion
            )
            relative_rotation = None
            for _, item, eef_rotation, _ in anchor_rows:
                if not allow_rigid_eef_prediction:
                    break
                if eef_rotation is not None and item.rotation_base is not None:
                    relative_rotation = eef_rotation.T @ np.asarray(
                        item.rotation_base, dtype=np.float64,
                    )
                    break
            if coupling_valid:
                anchor_indices = np.asarray([row[0] for row in anchor_rows])
                anchor_confidence = float(np.median([
                    row[1].confidence for row in anchor_rows
                ]))
                for frame_idx, item in enumerate(cleaned):
                    if item.valid or frame_idx >= len(eef_array):
                        continue
                    state = state_by_frame.get(frame_idx, {})
                    allowed = bool(
                        state.get("interaction_state") == "actively_manipulated"
                        or float(state.get("eef_proximity", 0.0) or 0.0) >= 0.35
                        or state.get("robot_occluded", False)
                    )
                    if not allowed or not np.isfinite(eef_array[frame_idx]).all():
                        continue
                    eef_rotation = (
                        _rotation_from_wxyz(quat_array[frame_idx])
                        if quat_array is not None and frame_idx < len(quat_array)
                        else None
                    )
                    if use_time_varying_offset:
                        offset, nearest_gap = offset_prediction(
                            frame_idx, temporal_anchor_rows,
                        )
                        if offset is None or nearest_gap is None:
                            continue
                    else:
                        offset = (
                            eef_rotation @ local_offset
                            if allow_rigid_eef_prediction
                            and eef_rotation is not None
                            else local_offset
                        )
                        nearest_gap = int(np.min(np.abs(
                            anchor_indices - frame_idx,
                        )))
                    predicted_uncertainty = math.hypot(
                        max(0.005, prediction_residual),
                        0.0005 * nearest_gap,
                    )
                    if (
                        predicted_uncertainty
                        > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
                    ):
                        continue
                    item.center_base = eef_array[frame_idx] + offset
                    item.extents_m = (
                        None
                        if not allow_rigid_eef_prediction or extents is None
                        else extents.copy()
                    )
                    if (
                        allow_rigid_eef_prediction
                        and eef_rotation is not None
                        and relative_rotation is not None
                    ):
                        item.rotation_base = eef_rotation @ relative_rotation
                    elif not allow_rigid_eef_prediction:
                        item.rotation_base = None
                    item.confidence = float(np.clip(
                        0.65 * anchor_confidence * (0.97 ** nearest_gap),
                        0.10, 0.75,
                    ))
                    item.valid = True
                    item.source = (
                        "eef_rigid_prediction"
                        if allow_rigid_eef_prediction
                        else "eef_centroid_offset_interpolation"
                        if use_time_varying_offset
                        else "eef_centroid_prediction"
                    )
                    item.uncertainty_m = predicted_uncertainty
                    item.quality_flags = sorted(set(
                        item.quality_flags
                        + [(
                            "predicted_from_verified_object_to_eef_transform"
                            if allow_rigid_eef_prediction
                            else "predicted_from_cross_validated_time_varying_eef_offset"
                            if use_time_varying_offset
                            else "predicted_from_verified_centroid_to_eef_transform"
                        )]
                    ))

    if allow_rigid_eef_prediction:
        _complete_verified_rigid_occlusion_gaps(
            cleaned,
            measurement_indices,
            eef_positions=eef_array,
            eef_quaternions=quat_array,
            gripper_open_fraction=gripper_open_fraction,
            temporal_states=state_by_frame,
        )

    if articulation_model == "prismatic_drawer":
        _complete_prismatic_articulation(
            cleaned,
            measurement_indices,
            eef_positions=eef_array,
            gripper_open_fraction=gripper_open_fraction,
            temporal_states=state_by_frame,
        )

    # Cross-validated temporal completion covers long occlusions without
    # inventing image-space coordinates.  The model is piecewise-linear
    # between metric observations and constant only outside their range.  Its
    # p95 leave-one-observation-out error must be <=3.2 cm, and extrapolation/gap
    # distance increases the reported bound.  This is used for rigid and
    # deformable centroids.  Their optional EEF completion above transports the
    # centroid only and never assumes a rigid shape.
    def temporal_prediction(
        frame_idx: int,
        available: Sequence[int],
    ) -> Tuple[Optional[np.ndarray], Optional[int], bool]:
        indices = sorted(
            index for index in available
            if cleaned[index].center_base is not None
        )
        if not indices:
            return None, None, False
        left = next((index for index in reversed(indices) if index < frame_idx), None)
        right = next((index for index in indices if index > frame_idx), None)
        if left is not None and right is not None:
            alpha = (frame_idx - left) / float(right - left)
            center = (
                (1.0 - alpha) * cleaned[left].center_base
                + alpha * cleaned[right].center_base
            )
            return center, min(frame_idx - left, right - frame_idx), True
        nearest = left if left is not None else right
        if nearest is None:
            return None, None, False
        return (
            np.asarray(cleaned[nearest].center_base).copy(),
            abs(frame_idx - nearest),
            False,
        )

    def temporal_source_uncertainty(
        frame_idx: int, available: Sequence[int],
    ) -> float:
        """Conservatively propagate the metric anchors' reported error."""

        indices = sorted(
            index for index in available
            if cleaned[index].center_base is not None
        )
        left = next(
            (index for index in reversed(indices) if index < frame_idx), None,
        )
        right = next(
            (index for index in indices if index > frame_idx), None,
        )
        anchors = (
            [left, right] if left is not None and right is not None
            else [left if left is not None else right]
        )
        return max(
            (
                float(cleaned[index].uncertainty_m or 0.0)
                for index in anchors if index is not None
            ),
            default=0.0,
        )

    def temporal_cv_errors(available: Sequence[int]) -> Dict[int, float]:
        errors: Dict[int, float] = {}
        for held_out in available:
            predicted, _, _ = temporal_prediction(
                held_out,
                [index for index in available if index != held_out],
            )
            if predicted is not None:
                errors[held_out] = float(np.linalg.norm(
                    predicted - cleaned[held_out].center_base
                ))
        return errors

    # DA3 measurements are noisy observations, not frame-wise ground truth.
    # Find a majority-consistent trajectory by trimming at most 30% of metric
    # observations, and only when each removal materially lowers held-out p95.
    # The removed measurements are then handled exactly like missing frames and
    # receive the same explicit <=3.2 cm prediction bound.
    temporal_model_indices = list(measurement_indices)
    temporal_outliers: List[int] = []
    temporal_cv_p95 = float("inf")
    maximum_trim = int(np.floor(0.30 * len(temporal_model_indices)))
    while len(temporal_model_indices) >= 4:
        error_map = temporal_cv_errors(temporal_model_indices)
        if len(error_map) < 4:
            break
        current_p95 = float(np.percentile(list(error_map.values()), 95))
        temporal_cv_p95 = current_p95
        if current_p95 <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M:
            break
        if len(temporal_outliers) >= maximum_trim:
            break

        best_index = None
        best_p95 = current_p95
        for candidate in temporal_model_indices:
            subset = [
                index for index in temporal_model_indices
                if index != candidate
            ]
            if len(subset) < 4:
                continue
            candidate_errors = temporal_cv_errors(subset)
            if len(candidate_errors) < 4:
                continue
            candidate_p95 = float(np.percentile(
                list(candidate_errors.values()), 95,
            ))
            if candidate_p95 < best_p95:
                best_p95 = candidate_p95
                best_index = candidate
        # Avoid relabelling genuine nonlinear motion as depth noise.  A trim is
        # accepted only when it removes at least 20% of the held-out error.
        if best_index is None or best_p95 > 0.80 * current_p95:
            break
        temporal_model_indices.remove(best_index)
        temporal_outliers.append(best_index)

    logger.info(
        "Dynamic metric temporal CV: measurements=%d retained=%d "
        "trimmed=%s p95=%.4fm limit=%.4fm",
        len(measurement_indices),
        len(temporal_model_indices),
        temporal_outliers,
        temporal_cv_p95,
        MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
    )

    if (
        temporal_cv_p95 <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        and temporal_outliers
    ):
        for frame_idx in temporal_outliers:
            item = cleaned[frame_idx]
            item.valid = False
            item.center_base = None
            item.rotation_base = None
            item.confidence = 0.0
            item.source = "temporal_depth_outlier_rejected"
            item.uncertainty_m = None
            item.quality_flags = sorted(set(
                item.quality_flags
                + ["depth_observation_rejected_by_temporal_cv"]
            ))

    if temporal_cv_p95 <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M:
        observed_extents = [
            cleaned[index].extents_m for index in temporal_model_indices
            if cleaned[index].extents_m is not None
            and np.isfinite(cleaned[index].extents_m).all()
        ]
        aggregate_extents = (
            np.median(np.stack(observed_extents), axis=0)
            if observed_extents else None
        )
        observed_confidence = float(np.median([
            cleaned[index].confidence for index in temporal_model_indices
        ]))
        for frame_idx, item in enumerate(cleaned):
            if item.valid:
                continue
            center, nearest_gap, bounded = temporal_prediction(
                frame_idx, temporal_model_indices,
            )
            if center is None or nearest_gap is None:
                continue
            distance_penalty = (
                0.00025 * max(0, nearest_gap - 2)
                if bounded else 0.00050 * nearest_gap
            )
            # Cross-validated residual and temporal gap growth are independent
            # error components; combine them in quadrature.  Linear addition
            # rejected one-frame endpoints even when both components remained
            # individually well below the 3.2 cm contract.
            uncertainty = math.hypot(
                max(
                    0.005,
                    temporal_cv_p95,
                    temporal_source_uncertainty(
                        frame_idx, temporal_model_indices,
                    ),
                ),
                distance_penalty,
            )
            if uncertainty > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M:
                continue
            item.center_base = center
            item.extents_m = (
                None if aggregate_extents is None else aggregate_extents.copy()
            )
            item.rotation_base = None
            item.confidence = float(np.clip(
                0.55 * observed_confidence * (0.98 ** nearest_gap),
                0.10,
                0.70,
            ))
            item.valid = True
            item.source = (
                "temporal_cv_interpolation"
                if bounded else "temporal_cv_endpoint_hold"
            )
            item.uncertainty_m = uncertainty
            item.quality_flags = sorted(set(
                item.quality_flags
                + ["validated_metric_trajectory_prediction"]
            ))

    # One nonlinear action phase or one fragmented aggregate observation must
    # not disable otherwise well-supported occlusion gaps elsewhere in the
    # episode.  Validate each remaining bounded gap against up to four
    # independent metric anchors on either side.  The two boundary anchors are
    # never trimmed; at most 25% of extra validation anchors may be removed,
    # and the retained local p95 must still satisfy the unchanged 3.2 cm
    # production contract.
    def invalid_runs() -> List[Tuple[int, int]]:
        runs: List[Tuple[int, int]] = []
        start = None
        for index, item in enumerate(cleaned):
            if not item.valid and start is None:
                start = index
            elif item.valid and start is not None:
                runs.append((start, index - 1))
                start = None
        if start is not None:
            runs.append((start, len(cleaned) - 1))
        return runs

    eligible_local_measurements = [
        index for index in measurement_indices
        if cleaned[index].valid
        and cleaned[index].center_base is not None
        and float(cleaned[index].uncertainty_m or 0.0)
        <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
    ]
    local_completion_diagnostics = []
    maximum_local_span = max(12, int(math.ceil(0.20 * len(cleaned))))
    for gap_start, gap_end in invalid_runs():
        left_support = [
            index for index in eligible_local_measurements
            if index < gap_start
        ][-4:]
        right_support = [
            index for index in eligible_local_measurements
            if index > gap_end
        ][:4]
        if len(left_support) < 2 or len(right_support) < 2:
            continue
        left_boundary = left_support[-1]
        right_boundary = right_support[0]
        if right_boundary - left_boundary > maximum_local_span:
            continue
        local_indices = left_support + right_support
        local_trimmed: List[int] = []
        maximum_local_trim = int(np.floor(0.25 * len(local_indices)))

        def local_p95(indices: Sequence[int]) -> float:
            errors = temporal_cv_errors(indices)
            return (
                float(np.percentile(list(errors.values()), 95))
                if len(errors) >= 4 else float("inf")
            )

        local_cv_p95 = local_p95(local_indices)
        while (
            local_cv_p95 > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
            and len(local_trimmed) < maximum_local_trim
            and len(local_indices) > 4
        ):
            best_candidate = None
            best_p95 = local_cv_p95
            for candidate in local_indices:
                if candidate in {left_boundary, right_boundary}:
                    continue
                subset = [
                    index for index in local_indices
                    if index != candidate
                ]
                if (
                    sum(index < gap_start for index in subset) < 2
                    or sum(index > gap_end for index in subset) < 2
                ):
                    continue
                candidate_p95 = local_p95(subset)
                if candidate_p95 < best_p95:
                    best_p95 = candidate_p95
                    best_candidate = candidate
            if best_candidate is None:
                break
            local_indices.remove(best_candidate)
            local_trimmed.append(best_candidate)
            local_cv_p95 = best_p95
        if local_cv_p95 > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M:
            continue

        local_extents = [
            cleaned[index].extents_m for index in local_indices
            if cleaned[index].extents_m is not None
            and np.isfinite(cleaned[index].extents_m).all()
        ]
        aggregate_extents = (
            np.median(np.stack(local_extents), axis=0)
            if local_extents else None
        )
        local_confidence = float(np.median([
            cleaned[index].confidence for index in local_indices
        ]))
        filled = []
        for frame_idx in range(gap_start, gap_end + 1):
            center, nearest_gap, bounded = temporal_prediction(
                frame_idx, local_indices,
            )
            if center is None or nearest_gap is None or not bounded:
                continue
            uncertainty = math.hypot(
                max(
                    0.005,
                    local_cv_p95,
                    temporal_source_uncertainty(frame_idx, local_indices),
                ),
                0.00025 * max(0, nearest_gap - 2),
            )
            if uncertainty > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M:
                continue
            item = cleaned[frame_idx]
            item.center_base = center
            item.extents_m = (
                None if aggregate_extents is None
                else aggregate_extents.copy()
            )
            item.rotation_base = None
            item.confidence = float(np.clip(
                0.55 * local_confidence * (0.98 ** nearest_gap),
                0.10,
                0.70,
            ))
            item.valid = True
            item.source = "local_temporal_cv_interpolation"
            item.uncertainty_m = uncertainty
            item.quality_flags = sorted(set(
                item.quality_flags
                + ["validated_local_metric_trajectory_prediction"]
            ))
            filled.append(frame_idx)
        if filled:
            local_completion_diagnostics.append({
                "gap": [gap_start, gap_end],
                "anchors": list(local_indices),
                "trimmed": local_trimmed,
                "p95_m": round(local_cv_p95, 4),
                "filled": filled,
            })

    # For a very short explicitly static interval, a noisy observation on one
    # side must not veto the good side.  Hold only an independent metric anchor
    # for at most ``max_interpolation_gap`` frames and propagate its reported
    # uncertainty; never use this rule during an interaction or moving state.
    if has_explicit_interaction and state_coverage >= 0.80:
        measurement_set = set(measurement_indices)
        for gap_start, gap_end in invalid_runs():
            if gap_end - gap_start + 1 > max_interpolation_gap:
                continue
            states = [state_by_frame.get(index) for index in range(
                gap_start, gap_end + 1,
            )]
            if not states or not all(
                state is not None
                and str(state.get("interaction_state", "none")) == "none"
                and str(state.get("motion_state", "static")) == "static"
                for state in states
            ):
                continue
            candidates = []
            for index in (
                max((value for value in measurement_set if value < gap_start),
                    default=None),
                min((value for value in measurement_set if value > gap_end),
                    default=None),
            ):
                if index is None or cleaned[index].center_base is None:
                    continue
                distance = min(
                    abs(gap_start - index), abs(gap_end - index),
                )
                uncertainty = float(cleaned[index].uncertainty_m or 0.0)
                if (
                    distance <= max_interpolation_gap + 1
                    and uncertainty
                    <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
                ):
                    candidates.append((distance, uncertainty, index))
            if not candidates:
                continue
            _distance, anchor_uncertainty, anchor = min(candidates)
            for frame_idx in range(gap_start, gap_end + 1):
                distance = abs(frame_idx - anchor)
                uncertainty = math.hypot(
                    max(0.005, anchor_uncertainty), 0.0005 * distance,
                )
                if uncertainty > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M:
                    continue
                item = cleaned[frame_idx]
                item.center_base = np.asarray(
                    cleaned[anchor].center_base,
                ).copy()
                item.extents_m = (
                    None if cleaned[anchor].extents_m is None
                    else np.asarray(cleaned[anchor].extents_m).copy()
                )
                item.rotation_base = None
                item.confidence = float(np.clip(
                    0.55 * cleaned[anchor].confidence * (0.98 ** distance),
                    0.10,
                    0.70,
                ))
                item.valid = True
                item.source = "bounded_static_metric_hold"
                item.uncertainty_m = uncertainty
                item.quality_flags = sorted(set(
                    item.quality_flags
                    + ["bounded_static_hold_from_metric_anchor"]
                ))

    # The completion stages above can create a reliable metric boundary next
    # to a residual seam.  Re-run the ordinary <=3-frame interpolation rule
    # once so stage ordering alone cannot leave a tiny hole.  This pass is
    # stricter than the initial interpolation: endpoint displacement is folded
    # into uncertainty and the unchanged 3.2 cm limit still applies.
    post_completion_seams = []
    for gap_start, gap_end in invalid_runs():
        if gap_end - gap_start + 1 > max_interpolation_gap:
            continue
        left = gap_start - 1
        right = gap_end + 1
        if left < 0 or right >= len(cleaned):
            continue
        if not all(
            cleaned[index].valid
            and cleaned[index].center_base is not None
            and np.isfinite(cleaned[index].center_base).all()
            and float(cleaned[index].uncertainty_m or 0.0)
            <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
            for index in (left, right)
        ):
            continue
        endpoint_displacement = float(np.linalg.norm(
            np.asarray(cleaned[right].center_base)
            - np.asarray(cleaned[left].center_base)
        ))
        interpolation_uncertainty = math.hypot(
            max(
                0.005,
                float(cleaned[left].uncertainty_m or 0.0),
                float(cleaned[right].uncertainty_m or 0.0),
            ),
            0.5 * endpoint_displacement,
        )
        if (
            interpolation_uncertainty
            > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        ):
            continue
        gap_size = right - left - 1
        filled = []
        for offset in range(1, gap_size + 1):
            frame_idx = left + offset
            alpha = offset / float(gap_size + 1)
            item = cleaned[frame_idx]
            item.center_base = (
                (1.0 - alpha) * np.asarray(cleaned[left].center_base)
                + alpha * np.asarray(cleaned[right].center_base)
            )
            item.extents_m = None
            if (
                cleaned[left].extents_m is not None
                and cleaned[right].extents_m is not None
            ):
                item.extents_m = (
                    (1.0 - alpha) * cleaned[left].extents_m
                    + alpha * cleaned[right].extents_m
                )
            item.rotation_base = None
            nearest_gap = min(offset, gap_size + 1 - offset)
            item.confidence = float(np.clip(
                0.50 * min(
                    cleaned[left].confidence, cleaned[right].confidence,
                ) * (0.98 ** nearest_gap),
                0.10,
                0.65,
            ))
            item.valid = True
            item.source = "post_completion_metric_seam_interpolation"
            item.uncertainty_m = math.hypot(
                interpolation_uncertainty, 0.00025 * nearest_gap,
            )
            item.quality_flags = sorted(set(
                item.quality_flags
                + ["bounded_post_completion_metric_interpolation"]
            ))
            filled.append(frame_idx)
        if filled:
            post_completion_seams.append({
                "gap": [gap_start, gap_end],
                "anchors": [left, right],
                "endpoint_displacement_m": round(
                    endpoint_displacement, 4,
                ),
                "uncertainty_m": round(interpolation_uncertainty, 4),
                "filled": filled,
            })

    # Aggregate recovery occasionally returns an unverified terminal mask
    # after the robot exposes only a different component subset.  Complete a
    # short prefix/suffix only when every missing frame lacks an independent
    # observation and four or more nearby aggregate measurements pass a
    # leave-one-out constant-centroid test.  This handles a settled pile while
    # refusing to extrapolate an actively observed endpoint.
    endpoint_completion_diagnostics = []
    if aggregate_trajectory:
        maximum_endpoint_gap = max(3, int(math.ceil(0.05 * len(cleaned))))
        for gap_start, gap_end in invalid_runs():
            if (
                gap_end - gap_start + 1 > maximum_endpoint_gap
                or (gap_start != 0 and gap_end != len(cleaned) - 1)
            ):
                continue
            states = [
                state_by_frame.get(index)
                for index in range(gap_start, gap_end + 1)
            ]
            if not states or not all(
                state is not None and not bool(state.get("observed", False))
                for state in states
            ):
                continue
            aggregate_anchors = [
                index for index in measurement_indices
                if cleaned[index].valid
                and cleaned[index].center_base is not None
                and str(cleaned[index].source) == "aggregate_component_obb"
                and float(cleaned[index].uncertainty_m or 0.0)
                <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
            ]
            if gap_end == len(cleaned) - 1:
                aggregate_anchors = [
                    index for index in aggregate_anchors
                    if index < gap_start
                    and gap_start - index <= maximum_local_span
                ][-5:]
            else:
                aggregate_anchors = [
                    index for index in aggregate_anchors
                    if index > gap_end
                    and index - gap_end <= maximum_local_span
                ][:5]
            if len(aggregate_anchors) < 4:
                continue
            constant_cv_errors = []
            for held_out in aggregate_anchors:
                training = np.stack([
                    np.asarray(cleaned[index].center_base)
                    for index in aggregate_anchors if index != held_out
                ])
                predicted = np.median(training, axis=0)
                constant_cv_errors.append(float(np.linalg.norm(
                    predicted - cleaned[held_out].center_base,
                )))
            endpoint_cv_p95 = float(np.percentile(
                constant_cv_errors, 95,
            ))
            if (
                endpoint_cv_p95
                > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
            ):
                continue
            endpoint_center = np.median(np.stack([
                np.asarray(cleaned[index].center_base)
                for index in aggregate_anchors
            ]), axis=0)
            endpoint_extents = [
                cleaned[index].extents_m for index in aggregate_anchors
                if cleaned[index].extents_m is not None
                and np.isfinite(cleaned[index].extents_m).all()
            ]
            aggregate_extents = (
                np.median(np.stack(endpoint_extents), axis=0)
                if endpoint_extents else None
            )
            endpoint_confidence = float(np.median([
                cleaned[index].confidence for index in aggregate_anchors
            ]))
            nearest_anchor = (
                max(aggregate_anchors)
                if gap_end == len(cleaned) - 1
                else min(aggregate_anchors)
            )
            filled = []
            for frame_idx in range(gap_start, gap_end + 1):
                distance = abs(frame_idx - nearest_anchor)
                uncertainty = math.hypot(
                    max(0.005, endpoint_cv_p95), 0.0005 * distance,
                )
                if uncertainty > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M:
                    continue
                item = cleaned[frame_idx]
                item.center_base = endpoint_center.copy()
                item.extents_m = (
                    None if aggregate_extents is None
                    else aggregate_extents.copy()
                )
                item.rotation_base = None
                item.confidence = float(np.clip(
                    0.55 * endpoint_confidence * (0.98 ** distance),
                    0.10,
                    0.70,
                ))
                item.valid = True
                item.source = "aggregate_endpoint_consensus_prediction"
                item.uncertainty_m = uncertainty
                item.quality_flags = sorted(set(
                    item.quality_flags
                    + ["validated_aggregate_endpoint_consensus"]
                ))
                filled.append(frame_idx)
            if filled:
                endpoint_completion_diagnostics.append({
                    "gap": [gap_start, gap_end],
                    "anchors": aggregate_anchors,
                    "p95_m": round(endpoint_cv_p95, 4),
                    "filled": filled,
                })

    if local_completion_diagnostics:
        logger.info(
            "Local dynamic metric completion: %s",
            local_completion_diagnostics,
        )
    if post_completion_seams:
        logger.info(
            "Post-completion metric seams: %s",
            post_completion_seams,
        )
    if endpoint_completion_diagnostics:
        logger.info(
            "Aggregate endpoint metric completion: %s",
            endpoint_completion_diagnostics,
        )

    # A final flow/depth sample can be rejected as a trajectory jump even
    # though the preceding metric trajectory is locally stable and the object
    # is independently known to be hidden by the robot.  Complete only a
    # *single* prefix/suffix frame from three contiguous metric predecessors
    # (or successors).  This remains metric-space extrapolation, carries the
    # source uncertainty forward, and is refused for visible, collision-prone,
    # multi-frame, or high-velocity endpoints.
    bounded_dynamic_endpoint_diagnostics = []
    for gap_start, gap_end in invalid_runs():
        if gap_start != gap_end or gap_start not in {0, len(cleaned) - 1}:
            continue
        frame_idx = gap_start
        item = cleaned[frame_idx]
        state = state_by_frame.get(frame_idx, {})
        try:
            flow_visible_fraction = float(state.get("flow_visible_fraction"))
        except (TypeError, ValueError):
            continue
        interaction_state = str(state.get("interaction_state") or "none")
        source = str(item.source or "")
        candidate_uncertainty = float(item.uncertainty_m or float("inf"))
        if (
            bool(state.get("observed", False))
            or not bool(state.get("robot_occluded", False))
            or interaction_state not in {
                "actively_manipulated", "passively_moved",
            }
            or state.get("flow_collision_instance") is not None
            or not math.isfinite(flow_visible_fraction)
            or flow_visible_fraction > 0.55
            or not source.startswith("flow_")
            or not math.isfinite(candidate_uncertainty)
            or candidate_uncertainty
            > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        ):
            continue
        support = (
            list(range(len(cleaned) - 4, len(cleaned) - 1))
            if frame_idx == len(cleaned) - 1 else list(range(1, 4))
        )
        if len(cleaned) < 4 or not all(
            cleaned[index].valid
            and cleaned[index].center_base is not None
            and np.isfinite(cleaned[index].center_base).all()
            and float(cleaned[index].uncertainty_m or 0.0)
            <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
            for index in support
        ):
            continue
        support_centers = np.stack([
            np.asarray(cleaned[index].center_base, dtype=np.float64)
            for index in support
        ])
        steps = np.diff(support_centers, axis=0)
        robust_step = np.median(steps, axis=0)
        maximum_step = float(np.max(np.linalg.norm(steps, axis=1)))
        step_residual_p95 = float(np.percentile(
            np.linalg.norm(steps - robust_step, axis=1), 95,
        ))
        if maximum_step > 0.03:
            continue
        predicted_center = (
            support_centers[-1] + robust_step
            if frame_idx == len(cleaned) - 1 else
            support_centers[0] - robust_step
        )
        anchor_uncertainty = max(
            float(cleaned[index].uncertainty_m or 0.0)
            for index in support
        )
        prediction_uncertainty = math.hypot(
            max(0.005, candidate_uncertainty, anchor_uncertainty),
            step_residual_p95,
            0.0005,
        )
        if (
            prediction_uncertainty
            > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        ):
            continue
        support_extents = [
            np.asarray(cleaned[index].extents_m, dtype=np.float64)
            for index in support
            if cleaned[index].extents_m is not None
            and np.isfinite(cleaned[index].extents_m).all()
        ]
        item.center_base = predicted_center
        item.extents_m = (
            np.median(np.stack(support_extents), axis=0)
            if support_extents else None
        )
        item.rotation_base = None
        item.confidence = float(np.clip(
            0.55 * np.median([
                cleaned[index].confidence for index in support
            ]), 0.10, 0.70,
        ))
        item.valid = True
        item.source = "bounded_dynamic_endpoint_prediction"
        item.uncertainty_m = prediction_uncertainty
        item.quality_flags = sorted(set(
            item.quality_flags
            + ["metric_endpoint_extrapolated_from_stable_flow_trajectory"]
        ))
        bounded_dynamic_endpoint_diagnostics.append({
            "frame_idx": int(frame_idx),
            "support": support,
            "maximum_step_m": round(maximum_step, 4),
            "step_residual_p95_m": round(step_residual_p95, 4),
            "uncertainty_m": round(prediction_uncertainty, 4),
        })
    if bounded_dynamic_endpoint_diagnostics:
        logger.info(
            "Bounded dynamic endpoint completion: %s",
            bounded_dynamic_endpoint_diagnostics,
        )

    # Run the fixed-control model last.  Generic flow/temporal completion is
    # useful as diagnostics, but it must neither validate nor overwrite the
    # direct SAM+GT-depth consensus of a button/switch.  On model rejection the
    # helper removes every non-direct centre, making the formal graph fail
    # closed instead of publishing a spatially moving button.
    if articulation_model == "stationary_control":
        _complete_stationary_articulated_control(
            cleaned,
            measurement_indices,
            temporal_states=state_by_frame,
        )

    # Three-frame smoothing is applied only inside continuous valid segments.
    unsmoothed_centers = [
        None if item.center_base is None else item.center_base.copy()
        for item in cleaned
    ]
    for frame_idx in range(1, len(cleaned) - 1):
        window = cleaned[frame_idx - 1:frame_idx + 2]
        if all(item.valid for item in window):
            cleaned[frame_idx].center_base = (
                0.25 * unsmoothed_centers[frame_idx - 1]
                + 0.50 * unsmoothed_centers[frame_idx]
                + 0.25 * unsmoothed_centers[frame_idx + 1]
            )
    return cleaned


def _apply_temporal_geometry_provenance(
    frames: Sequence[FrameGeometry],
    temporal_info: Optional[Mapping[str, Any]],
) -> None:
    states = list((temporal_info or {}).get("temporal_states", ()))
    for item in frames:
        if not item.valid or item.frame_idx >= len(states):
            continue
        if item.source == "static_episode_consensus":
            continue
        # DROID fixed-view fusion already records whether its footprint was a
        # direct raw mask or a temporal prediction.  A primary-view flow state
        # must not relabel an independently direct observation from the second
        # fixed camera and thereby remove a real metric anchor from later
        # cross-validation.
        if item.source in {
            "droid_gt_depth_fused_fixed_views",
            "droid_gt_depth_single_fixed_view",
        }:
            continue
        state = states[item.frame_idx]
        mask_source = str(
            state.get("mask_source") or state.get("observation_source") or ""
        )
        if mask_source in {"flow_fused", "flow_predicted_visible"}:
            item.source = f"{mask_source}_depth"
            item.confidence *= 0.75 if mask_source == "flow_fused" else 0.60
            item.uncertainty_m = max(float(item.uncertainty_m or 0.0), 0.02)
            item.quality_flags = sorted(set(
                item.quality_flags + ["flow_validated_metric_prediction"]
            ))


def detect_identity_conflicts(
    masks_by_label: Mapping[str, Sequence],
    *,
    iou_threshold: float = 0.80,
    min_common_frames: int = 3,
) -> List[Dict[str, Any]]:
    conflicts = []
    for first, second in combinations(masks_by_label, 2):
        frame_ious = []
        for frame_idx, (mask_a, mask_b) in enumerate(zip(
            masks_by_label[first], masks_by_label[second],
        )):
            if mask_a is None or mask_b is None:
                continue
            a = np.asarray(mask_a).astype(bool)
            b = np.asarray(mask_b).astype(bool)
            if int(a.sum()) < 20 or int(b.sum()) < 20:
                continue
            union = int(np.logical_or(a, b).sum())
            if union == 0:
                continue
            frame_ious.append((
                int(frame_idx), float(np.logical_and(a, b).sum() / union),
            ))
        ious = [value for _, value in frame_ious]
        repeated_conflict = (
            len(ious) >= min_common_frames
            and float(np.median(ious)) >= iou_threshold
        )
        transient_exact_collision = bool(
            not repeated_conflict
            and ious
            and float(np.max(ious)) >= 0.95
        )
        if repeated_conflict or transient_exact_collision:
            conflicts.append({
                "labels": [first, second],
                "common_frames": len(ious),
                "median_mask_iou": round(float(np.median(ious)), 4),
                "max_mask_iou": round(float(np.max(ious)), 4),
                "conflict_frames": [
                    int(frame_idx) for frame_idx, value in frame_ious
                    if value >= (iou_threshold if repeated_conflict else 0.95)
                ],
                "type": (
                    "repeated_identity_conflict" if repeated_conflict
                    else "transient_frame_collision"
                ),
                "fatal": bool(repeated_conflict),
                "reason": (
                    "cross_label_mask_identity_conflict"
                    if repeated_conflict else "transient_cross_label_collision"
                ),
            })
    return conflicts


def _quarantine_transient_identity_collisions(
    conflicts: Sequence[Dict[str, Any]],
    masks_by_label: Mapping[str, List[Any]],
    scores_by_label: Mapping[str, List[float]],
    instance_identity: Mapping[str, Mapping[str, Any]],
) -> None:
    """Remove only an isolated ambiguous frame instead of poisoning a clip."""
    for conflict in conflicts:
        if conflict.get("fatal", True):
            continue
        first, second = conflict["labels"]
        actions = []
        for frame_idx in conflict.get("conflict_frames", ()):
            first_score = (
                float(scores_by_label.get(first, [])[frame_idx])
                if frame_idx < len(scores_by_label.get(first, ())) else 0.0
            )
            second_score = (
                float(scores_by_label.get(second, [])[frame_idx])
                if frame_idx < len(scores_by_label.get(second, ())) else 0.0
            )
            first_score += 0.05 * float(
                instance_identity.get(first, {}).get("semantic_confidence", 0.0)
            )
            second_score += 0.05 * float(
                instance_identity.get(second, {}).get("semantic_confidence", 0.0)
            )
            if abs(first_score - second_score) < 0.05:
                losers = (first, second)
            else:
                losers = (second,) if first_score > second_score else (first,)
            for loser in losers:
                masks = masks_by_label.get(loser, [])
                scores = scores_by_label.get(loser, [])
                if frame_idx < len(masks):
                    masks[frame_idx] = None
                if frame_idx < len(scores):
                    scores[frame_idx] = 0.0
            actions.append({
                "frame_idx": int(frame_idx),
                "removed_instances": list(losers),
            })
        conflict["resolution"] = {
            "status": "frame_quarantined",
            "frame_actions": actions,
        }


def _robust_relative_range(values: Sequence[float]) -> Optional[float]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if len(array) < 5:
        return None
    denominator = max(abs(float(np.median(array))), 1e-4)
    return float(
        (np.percentile(array, 80) - np.percentile(array, 20)) / denominator
    )


def _aggregate_node(
    instance_id: str,
    semantic_label: str,
    display_name: str,
    role: str,
    frames: List[FrameGeometry],
    *,
    conflicted: bool,
    n_frames: int,
    relation_eligible: bool = True,
    identity_confidence: float = 1.0,
    semantic_confidence: float = 1.0,
    identity_flags: Optional[Sequence[str]] = None,
    reference_frame_indices: Optional[Sequence[int]] = None,
    first_visible_frame: Optional[int] = None,
    last_visible_frame: Optional[int] = None,
    display_index: Optional[int] = None,
    temporal_info: Optional[Mapping[str, Any]] = None,
    instance_kind: str = "object",
    aggregate_component_counts: Optional[Sequence[int]] = None,
) -> HybridObjectNode:
    temporal_info = temporal_info or {}
    articulated_parent = bool(
        role == "articulated_parent"
        or {
            "articulated_part_parent_semantic_routing",
            "articulated_parent_contains_operated_part",
        } & set(identity_flags or ())
    )
    dynamic_geometry_role = bool(
        role == "manipulated_object" or articulated_parent
    )
    observed = [item for item in frames if item.valid and item.center_base is not None]
    if not observed:
        return HybridObjectNode(
            label=instance_id,
            role=role,
            geometry_status="insufficient_observations",
            center_base=None,
            extents_m=None,
            rotation_base=None,
            center_std_m=None,
            confidence=0.0,
            n_observations=0,
            observation_ratio=0.0,
            frame_geometry=frames if dynamic_geometry_role else None,
            quality_flags=["geometry_unavailable"],
            semantic_label=semantic_label,
            display_name=display_name,
            relation_eligible=relation_eligible,
            identity_confidence=identity_confidence,
            semantic_confidence=semantic_confidence,
            identity_flags=list(identity_flags or ()),
            reference_frame_indices=[
                int(index) for index in (reference_frame_indices or ())
            ],
            first_visible_frame=first_visible_frame,
            last_visible_frame=last_visible_frame,
            display_index=display_index,
            temporal_states=list(temporal_info.get("temporal_states", ())),
            motion_state=str(temporal_info.get("motion_state", "unknown")),
            motion_evidence=dict(temporal_info.get("motion_evidence", {})),
            motion_segments=list(temporal_info.get("motion_segments", ())),
            identity_events=list(temporal_info.get("identity_events", ())),
            instance_kind=str(instance_kind),
            aggregate_component_counts=[
                int(value) for value in (aggregate_component_counts or ())
            ],
        )

    centers = np.stack([item.center_base for item in observed])
    center = np.median(centers, axis=0)
    distances = np.linalg.norm(centers - center, axis=1)
    distance_median = float(np.median(distances))
    distance_mad = float(np.median(np.abs(distances - distance_median))) + 1e-6
    keep = distances <= max(0.04, distance_median + 3.0 * 1.4826 * distance_mad)
    robust_centers = centers[keep]
    center = np.median(robust_centers, axis=0)
    center_std = np.std(robust_centers, axis=0) if len(robust_centers) > 1 else np.zeros(3)

    extents_values = [item.extents_m for item in observed if item.extents_m is not None]
    extents = np.median(np.stack(extents_values), axis=0) if extents_values else None
    rotations = [item.rotation_base for item in observed if item.rotation_base is not None]
    rotation = rotations[len(rotations) // 2] if rotations else None
    confidence = float(np.median([item.confidence for item in observed]))
    confidence *= min(1.0, len(observed) / 3.0)
    confidence *= float(np.clip(identity_confidence, 0.0, 1.0))
    if not dynamic_geometry_role:
        confidence *= max(0.0, 1.0 - float(np.mean(center_std)) / 0.04)
    flags: List[str] = []
    geometry_sources = {str(item.source) for item in observed}
    geometry_source = (
        next(iter(geometry_sources))
        if len(geometry_sources) == 1
        else (
            "dynamic_frame_geometry"
            if dynamic_geometry_role
            else "multi_frame_metric_consensus"
        )
    )
    uncertainty_values = [
        float(item.uncertainty_m) for item in observed
        if item.uncertainty_m is not None
        and np.isfinite(item.uncertainty_m)
    ]
    geometry_uncertainty_p95_m = (
        float(np.percentile(uncertainty_values, 95))
        if uncertainty_values else None
    )
    for flag in sorted({
        flag for item in observed for flag in item.quality_flags
        if str(flag).startswith("static_geometry_")
    }):
        flags.append(flag)
    geometry_status = "valid"
    if conflicted:
        geometry_status = "identity_conflict"
        confidence *= 0.2
        flags.append("cross_label_mask_identity_conflict")
    elif "persistent_robot_mask_overlap" in (identity_flags or ()):
        geometry_status = "identity_rejected"
        confidence *= 0.1
        flags.append("persistent_robot_mask_overlap")
    elif identity_confidence < 0.5:
        confidence *= max(identity_confidence, 0.1)
        flags.append("identity_confidence_low")
    elif not dynamic_geometry_role and len(centers) >= 3 and float(np.linalg.norm(
        np.percentile(centers, 90, axis=0) - np.percentile(centers, 10, axis=0)
    )) > 0.04:
        if str(temporal_info.get("motion_state", "unknown")) == "static":
            # Per-frame monocular depth scale jitter can move an otherwise
            # stationary center by several centimetres.  Camera-compensated
            # optical flow is the stronger motion observation here: retain
            # relation-ready geometry but lower its confidence.
            confidence *= 0.75
            flags.append("metric_center_jitter_flow_static")
        else:
            geometry_status = "unexpected_motion"
            confidence *= 0.4
            flags.append("unexpected_static_object_motion")

    shape_mode = "static"
    shape_prior = "rigid"
    shape_evidence: Dict[str, Any] = {}
    shape_change = None
    trajectory_span = None
    endpoint_displacement = None
    interaction_evidence = None
    if role == "manipulated_object":
        trajectory_span = float(np.max(
            np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
        ))
        endpoint_displacement = float(np.linalg.norm(centers[-1] - centers[0]))
        temporal_state_by_frame = {
            int(state.get("frame_idx", frame_idx)): state
            for frame_idx, state in enumerate(
                temporal_info.get("temporal_states", ())
            )
            if isinstance(state, Mapping)
        }
        robot_excluded_frames = {
            int(frame_idx)
            for frame_idx, state in temporal_state_by_frame.items()
            if state.get(
                "shape_evidence_eligible",
                not bool(state.get("robot_occluded", False)),
            ) is False
        }
        high_quality = [
            item for item in observed
            if item.confidence >= 0.5
            and int(item.frame_idx) not in robot_excluded_frames
        ]
        if robot_excluded_frames:
            flags.append("robot_occluded_shape_frames_excluded")
        high_quality_extents = [
            np.sort(item.extents_m)
            for item in high_quality
            if item.extents_m is not None
        ]
        if len(high_quality_extents) >= 5:
            extent_array = np.stack(high_quality_extents)
            median_extent = np.maximum(np.median(extent_array, axis=0), 1e-4)
            shape_change = float(np.max(
                (np.percentile(extent_array, 80, axis=0)
                 - np.percentile(extent_array, 20, axis=0)) / median_extent
            ))
        area_change = _robust_relative_range([
            float(item.mask_area_px)
            for item in high_quality if item.mask_area_px is not None
        ])
        aspect_change = _robust_relative_range([
            float(item.mask_aspect_ratio)
            for item in high_quality if item.mask_aspect_ratio is not None
        ])
        shape_prior = (
            "aggregate"
            if str(instance_kind) == "aggregate"
            else "deformable_candidate"
            if any(hint in semantic_label.lower() for hint in DEFORMABLE_OBJECT_HINTS)
            else "rigid"
        )
        positive_signals = sum([
            shape_change is not None and shape_change > 0.25,
            area_change is not None and area_change > 0.20,
            aspect_change is not None and aspect_change > 0.20,
        ])
        shape_evidence = {
            "extent_change_ratio": (
                round(shape_change, 4) if shape_change is not None else None
            ),
            "mask_area_change_ratio": (
                round(area_change, 4) if area_change is not None else None
            ),
            "mask_aspect_change_ratio": (
                round(aspect_change, 4) if aspect_change is not None else None
            ),
            "positive_signals": int(positive_signals),
            "required_positive_signals": 2,
            "high_quality_frames": len(high_quality),
            "robot_occluded_frames_excluded": len(robot_excluded_frames),
            "robot_occlusion_aware": bool(temporal_state_by_frame),
        }
        if shape_prior == "aggregate":
            shape_mode = "deformable_observed"
            flags.append("aggregate_metric_envelope")
        elif shape_prior == "rigid":
            shape_mode = "rigid_assumed"
            if positive_signals >= 2:
                flags.append("shape_variation_ignored_by_rigid_prior")
        elif positive_signals >= 2 and len(high_quality) >= 5:
            shape_mode = "deformable_observed"
        else:
            shape_mode = "deformable_possible"
            if len(high_quality) < 5:
                flags.append("shape_evidence_insufficient")

        if (
            str(instance_kind) == "aggregate"
            and "tool_mediated_motion" in set(identity_flags or ())
        ):
            interaction_evidence = "tool_mediated_motion"
        elif bool((temporal_info.get("motion_evidence") or {}).get(
            "target_recovery_stationary_articulated_control", False,
        )):
            interaction_evidence = "articulated_state_change"
        elif shape_mode == "deformable_observed":
            interaction_evidence = "deformation"
        elif trajectory_span >= 0.04:
            interaction_evidence = "translation"
        else:
            interaction_evidence = "unverified"
            confidence *= 0.5
            flags.append("manipulated_object_interaction_unverified")
            for item in observed:
                item.confidence *= 0.5
                item.quality_flags.append(
                    "manipulated_object_interaction_unverified"
                )
    elif articulated_parent:
        trajectory_span = float(np.max(
            np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
        ))
        endpoint_displacement = float(np.linalg.norm(centers[-1] - centers[0]))
        shape_mode = "articulated_rigid"
        shape_prior = "rigid_articulated_assembly"
        interaction_evidence = "articulated_parent_motion"
        flags.append("articulated_parent_dynamic_geometry")

    return HybridObjectNode(
        label=instance_id,
        role=role,
        geometry_status=geometry_status,
        center_base=center,
        extents_m=extents,
        rotation_base=rotation,
        center_std_m=center_std,
        confidence=confidence,
        n_observations=len(observed),
        observation_ratio=len(observed) / max(n_frames, 1),
        shape_mode=shape_mode,
        shape_change_ratio=shape_change,
        shape_prior=shape_prior,
        shape_evidence=shape_evidence,
        trajectory_span_m=trajectory_span,
        endpoint_displacement_m=endpoint_displacement,
        interaction_evidence=interaction_evidence,
        frame_geometry=frames if dynamic_geometry_role else None,
        quality_flags=flags,
        geometry_source=geometry_source,
        geometry_uncertainty_p95_m=geometry_uncertainty_p95_m,
        semantic_label=semantic_label,
        display_name=display_name,
        relation_eligible=relation_eligible,
        identity_confidence=identity_confidence,
        semantic_confidence=semantic_confidence,
        identity_flags=list(identity_flags or ()),
        reference_frame_indices=[
            int(index) for index in (reference_frame_indices or ())
        ],
        first_visible_frame=first_visible_frame,
        last_visible_frame=last_visible_frame,
        display_index=display_index,
        temporal_states=list(temporal_info.get("temporal_states", ())),
        motion_state=str(temporal_info.get("motion_state", "unknown")),
        motion_evidence=dict(temporal_info.get("motion_evidence", {})),
        motion_segments=list(temporal_info.get("motion_segments", ())),
        identity_events=list(temporal_info.get("identity_events", ())),
        instance_kind=str(instance_kind),
        aggregate_component_counts=[
            int(value) for value in (aggregate_component_counts or ())
        ],
    )


def _select_manipulated_object(
    requested: Optional[str],
    geometry: Mapping[str, List[FrameGeometry]],
    *,
    semantic_labels: Optional[Mapping[str, str]] = None,
    eef_positions: Optional[np.ndarray] = None,
    gripper_states: Optional[np.ndarray] = None,
) -> Tuple[Optional[str], str, Dict[str, Any]]:
    semantic_labels = semantic_labels or {key: key for key in geometry}
    if requested in geometry:
        return requested, "object_list", {}
    normalized = (requested or "").strip().lower()
    requested_candidates = []
    if normalized:
        for instance_id in geometry:
            semantic = semantic_labels.get(instance_id, instance_id).lower()
            if (
                semantic == normalized
                or normalized in semantic
                or semantic in normalized
            ):
                requested_candidates.append(instance_id)
    if len(requested_candidates) == 1:
        return requested_candidates[0], "object_list_semantic", {}
    if len(requested_candidates) > 1:
        scores = {}
        eef_array = (
            np.asarray(eef_positions, dtype=np.float64)
            if eef_positions is not None else None
        )
        gripper_activity = None
        if gripper_states is not None:
            openings = np.asarray(gripper_states, dtype=np.float64).reshape(-1)
            if len(openings):
                gripper_activity = np.zeros(len(openings), dtype=bool)
                if len(openings) > 1:
                    changes = np.abs(np.diff(openings))
                    gripper_activity[:-1] |= changes > 0.03
                    gripper_activity[1:] |= changes > 0.03
        for instance_id in requested_candidates:
            frames = geometry[instance_id]
            valid = [
                item for item in frames
                if item.valid and item.center_base is not None
            ]
            centers = (
                np.stack([item.center_base for item in valid])
                if valid else np.empty((0, 3))
            )
            min_distance = None
            relative_stability = None
            paired = []
            if eef_array is not None:
                for item in valid:
                    if item.frame_idx < len(eef_array):
                        paired.append((
                            item.frame_idx,
                            np.asarray(item.center_base),
                            eef_array[item.frame_idx],
                        ))
            if paired:
                distances = np.asarray([
                    np.linalg.norm(center - eef)
                    for _, center, eef in paired
                ])
                min_distance = float(np.percentile(distances, 10))
                relative = np.stack([center - eef for _, center, eef in paired])
                if len(relative) >= 3:
                    relative_stability = float(np.median(
                        np.linalg.norm(np.diff(relative, axis=0), axis=1)
                    ))
                proximity_score = float(np.exp(-min_distance / 0.12))
                stability_score = (
                    float(np.exp(-relative_stability / 0.04))
                    if relative_stability is not None else 0.0
                )
                active_proximity = 0.0
                if gripper_activity is not None:
                    active_distances = [
                        distance
                        for (frame_idx, _, _), distance in zip(paired, distances)
                        if frame_idx < len(gripper_activity)
                        and gripper_activity[frame_idx]
                    ]
                    if active_distances:
                        active_proximity = float(np.exp(
                            -min(active_distances) / 0.10
                        ))
            else:
                proximity_score = 0.0
                stability_score = 0.0
                active_proximity = 0.0
            trajectory_span = (
                float(np.max(np.linalg.norm(
                    centers[:, None, :] - centers[None, :, :], axis=2,
                )))
                if len(centers) >= 2 else 0.0
            )
            motion_score = float(np.clip(trajectory_span / 0.08, 0.0, 1.0))
            total = (
                0.45 * proximity_score
                + 0.25 * stability_score
                + 0.20 * active_proximity
                + 0.10 * motion_score
            )
            scores[instance_id] = {
                "score": round(total, 4),
                "min_eef_distance_m": (
                    round(min_distance, 4) if min_distance is not None else None
                ),
                "relative_motion_step_m": (
                    round(relative_stability, 4)
                    if relative_stability is not None else None
                ),
                "trajectory_span_m": round(trajectory_span, 4),
            }
        best = max(requested_candidates, key=lambda key: scores[key]["score"])
        ordered = sorted(
            requested_candidates,
            key=lambda key: scores[key]["score"],
            reverse=True,
        )
        margin = (
            scores[ordered[0]]["score"] - scores[ordered[1]]["score"]
            if len(ordered) > 1 else 1.0
        )
        return best, "eef_interaction", {
            "candidates": scores,
            "selection_margin": round(float(margin), 4),
            "ambiguous": bool(margin < 0.10),
        }

    # An explicit semantic target is a hard identity constraint.  EEF
    # proximity cannot silently turn the destination/container into the
    # operated object when the requested target was not segmented (for
    # example ``put pear in bowl`` must never label the bowl as operated).
    if normalized:
        return None, "unknown", {
            "requested_target": normalized,
            "rejection_reasons": ["requested_semantic_target_unavailable"],
        }

    # With no upstream target, use EEF proximity plus relative-motion
    # stability instead of choosing the largest apparent object motion, which
    # is easily dominated by mask/depth drift.
    fallback_evidence: Dict[str, Any] = {
        "maximum_eef_distance_m": EEF_FALLBACK_MAX_DISTANCE_M,
        "minimum_selection_margin": EEF_FALLBACK_MIN_SELECTION_MARGIN,
        "status": "eef_positions_unavailable",
    }
    if eef_positions is not None:
        fallback_evidence["status"] = "no_eligible_metric_candidates"
        eef_array = np.asarray(eef_positions, dtype=np.float64)
        fallback_scores = {}
        for instance_id, frames in geometry.items():
            paired = [
                (
                    np.asarray(item.center_base, dtype=np.float64),
                    eef_array[item.frame_idx],
                )
                for item in frames
                if item.valid
                and item.center_base is not None
                and item.frame_idx < len(eef_array)
            ]
            if len(paired) < 3:
                continue
            centers = np.stack([item[0] for item in paired])
            eef_centers = np.stack([item[1] for item in paired])
            distances = np.linalg.norm(centers - eef_centers, axis=1)
            min_distance = float(np.percentile(distances, 10))
            relative = centers - eef_centers
            relative_step = float(np.median(
                np.linalg.norm(np.diff(relative, axis=0), axis=1)
            ))
            trajectory_span = float(np.max(np.linalg.norm(
                centers[:, None, :] - centers[None, :, :], axis=2,
            )))
            score = (
                0.55 * float(np.exp(-min_distance / 0.12))
                + 0.30 * float(np.exp(-relative_step / 0.04))
                + 0.15 * float(np.clip(trajectory_span / 0.08, 0.0, 1.0))
            )
            fallback_scores[instance_id] = {
                "score": round(score, 4),
                "min_eef_distance_m": round(min_distance, 4),
                "relative_motion_step_m": round(relative_step, 4),
                "trajectory_span_m": round(trajectory_span, 4),
            }
        if fallback_scores:
            ordered = sorted(
                fallback_scores,
                key=lambda key: fallback_scores[key]["score"],
                reverse=True,
            )
            best = ordered[0]
            margin = (
                fallback_scores[ordered[0]]["score"]
                - fallback_scores[ordered[1]]["score"]
                if len(ordered) > 1 else 1.0
            )
            rejection_reasons = []
            if (
                fallback_scores[best]["min_eef_distance_m"]
                > EEF_FALLBACK_MAX_DISTANCE_M
            ):
                rejection_reasons.append("eef_distance_exceeded")
            if margin < EEF_FALLBACK_MIN_SELECTION_MARGIN:
                rejection_reasons.append("selection_margin_too_small")
            fallback_evidence = {
                **fallback_evidence,
                "status": "rejected" if rejection_reasons else "accepted",
                "candidates": fallback_scores,
                "selection_margin": round(float(margin), 4),
                "rejection_reasons": rejection_reasons,
            }
            if not rejection_reasons:
                return best, "eef_interaction_fallback", {
                    **fallback_evidence,
                    "ambiguous": False,
                }

    best_label = None
    best_span = 0.0
    for label, frames in geometry.items():
        centers = [item.center_base for item in frames if item.valid and item.center_base is not None]
        if len(centers) < 3:
            continue
        array = np.stack(centers)
        span = float(np.max(np.linalg.norm(array[:, None, :] - array[None, :, :], axis=2)))
        if span > best_span:
            best_span = span
            best_label = label
    if best_label is not None and best_span > MOTION_FALLBACK_MIN_SPAN_M:
        return best_label, "motion_fallback", {
            "trajectory_span_m": round(best_span, 4),
            "minimum_trajectory_span_m": MOTION_FALLBACK_MIN_SPAN_M,
            "eef_fallback": fallback_evidence,
        }
    return None, "unknown", {
        "trajectory_span_m": round(best_span, 4),
        "minimum_trajectory_span_m": MOTION_FALLBACK_MIN_SPAN_M,
        "eef_fallback": fallback_evidence,
    }


def _axis_relations(delta: np.ndarray, deadband: np.ndarray) -> Dict[str, str]:
    return {
        "x": "in_front_of" if delta[0] > deadband[0] else "behind" if delta[0] < -deadband[0] else "aligned_x",
        "y": "left_of" if delta[1] > deadband[1] else "right_of" if delta[1] < -deadband[1] else "aligned_y",
        "z": "above" if delta[2] > deadband[2] else "below" if delta[2] < -deadband[2] else "aligned_z",
    }


def _inverse_relations(relations: Dict[str, str]) -> Dict[str, str]:
    inverse = {
        "in_front_of": "behind", "behind": "in_front_of",
        "left_of": "right_of", "right_of": "left_of",
        "above": "below", "below": "above",
        "aligned_x": "aligned_x", "aligned_y": "aligned_y", "aligned_z": "aligned_z",
    }
    return {axis: inverse[value] for axis, value in relations.items()}


def _node_extents(node: HybridObjectNode) -> Optional[np.ndarray]:
    extents = _finite_vector(node.extents_m)
    if extents is None or np.any(extents <= 0):
        return None
    return extents


def _surface_gap(
    source: HybridObjectNode,
    target: HybridObjectNode,
    delta: np.ndarray,
) -> Optional[float]:
    extents_a = _node_extents(source)
    extents_b = _node_extents(target)
    if extents_a is None or extents_b is None:
        return None
    separation = np.maximum(
        np.abs(delta) - 0.5 * (extents_a + extents_b),
        0.0,
    )
    return float(np.linalg.norm(separation))


def _directional_topology_relations(
    source: HybridObjectNode,
    target: HybridObjectNode,
    delta: np.ndarray,
    deadband: np.ndarray,
) -> Tuple[List[str], List[str], Optional[float]]:
    """Emit conservative proximity, support and containment relations."""
    forward: List[str] = []
    inverse: List[str] = []
    surface_gap = _surface_gap(source, target, delta)
    extents_a = _node_extents(source)
    extents_b = _node_extents(target)
    horizontal_scale = 0.05
    if extents_a is not None and extents_b is not None:
        horizontal_scale = float(np.median([
            np.linalg.norm(extents_a[:2]),
            np.linalg.norm(extents_b[:2]),
        ]))
    near_threshold = max(0.05, 0.25 * horizontal_scale)
    far_threshold = max(0.30, 4.0 * horizontal_scale)
    if surface_gap is not None and surface_gap <= near_threshold:
        forward.append("near")
        inverse.append("near")
    elif float(np.linalg.norm(delta[:2])) >= far_threshold:
        forward.append("far")
        inverse.append("far")

    if extents_a is not None and extents_b is not None:
        source_bottom = float(source.center_base[2] - 0.5 * extents_a[2])
        target_top = float(target.center_base[2] + 0.5 * extents_b[2])
        vertical_tolerance = max(0.04, float(deadband[2]))
        footprint_tolerance = np.maximum(deadband[:2], 0.01)
        source_on_target = (
            target.role == "support_surface"
            and abs(source_bottom - target_top) <= vertical_tolerance
            and np.all(
                np.abs(delta[:2])
                <= 0.5 * (extents_a[:2] + extents_b[:2])
                + footprint_tolerance
            )
        )
        if source_on_target:
            forward.append("on")
            inverse.append("supports")

        target_label = (target.semantic_label or target.label).lower()
        container_target = any(
            hint in target_label for hint in CONTAINER_OBJECT_HINTS
        )
        containment_margin = np.maximum(deadband, 0.01)
        source_fits = np.all(
            extents_a <= np.maximum(extents_b - 2.0 * containment_margin, 0.0)
        )
        center_inside = np.all(
            np.abs(delta)
            <= np.maximum(0.5 * extents_b - containment_margin, 0.0)
        )
        if container_target and source_fits and center_inside:
            forward.append("in")
            inverse.append("contains")
    return forward, inverse, surface_gap


def _relation_sample(
    source: HybridObjectNode,
    target: HybridObjectNode,
    *,
    source_center: Optional[np.ndarray] = None,
    source_confidence: Optional[float] = None,
    target_geometry: Optional[FrameGeometry] = None,
    frame_idx: Optional[int] = None,
    calibration_factor: float = 1.0,
) -> Dict[str, Any]:
    center_a = source_center if source_center is not None else source.center_base
    center_b = (
        target_geometry.center_base
        if target_geometry is not None else target.center_base
    )
    reasons = []
    trusted_geometry = (
        source.relation_ready
        and target.relation_ready
        and center_a is not None
        and (
            target_geometry is None
            or target_geometry.valid
            and target_geometry.center_base is not None
        )
    )
    if not trusted_geometry or center_a is None or center_b is None:
        reasons.append("geometry_not_relation_ready")
        payload = {
            "valid": False,
            "trusted": False,
            "delta_xyz_m": None,
            "center_distance_m": None,
            "deadband_xyz_m": None,
            "axis_relations": None,
            "inverse_axis_relations": None,
            "relations": [],
            "inverse_relations": [],
            "surface_gap_m": None,
            "abstained_axes": ["x", "y", "z"],
            "confidence": 0.0,
            "reasons": reasons,
        }
        if frame_idx is not None:
            payload["frame_idx"] = int(frame_idx)
        return payload

    delta = np.asarray(center_a) - np.asarray(center_b)
    std_a = source.center_std_m if source.center_std_m is not None else np.zeros(3)
    std_b = target.center_std_m if target.center_std_m is not None else np.zeros(3)
    if source_center is not None:
        dynamic_conf = float(source_confidence if source_confidence is not None else source.confidence)
        std_a = np.full(3, max(0.005, 0.02 * (1.0 - dynamic_conf)))
    if target_geometry is not None:
        target_dynamic_conf = float(target_geometry.confidence)
        std_b = np.full(
            3, max(0.005, 0.02 * (1.0 - target_dynamic_conf)),
        )
    deadband = np.maximum(0.03, 2.0 * np.sqrt(np.square(std_a) + np.square(std_b)))
    relations = _axis_relations(delta, deadband)
    inverse_axis_relations = _inverse_relations(relations)
    topology, inverse_topology, surface_gap = _directional_topology_relations(
        source, target, delta, deadband,
    )
    directional = [
        relation for relation in relations.values()
        if not relation.startswith("aligned_")
    ]
    inverse_directional = [
        relation for relation in inverse_axis_relations.values()
        if not relation.startswith("aligned_")
    ]
    abstained_axes = [
        axis for axis, relation in relations.items()
        if relation.startswith("aligned_")
    ]
    confidence = min(
        float(source_confidence if source_confidence is not None else source.confidence),
        float(
            target_geometry.confidence
            if target_geometry is not None else target.confidence
        ),
    ) * calibration_factor
    payload = {
        "valid": True,
        "trusted": bool(confidence >= 0.5 and calibration_factor >= 1.0),
        "delta_xyz_m": _json_vector(delta),
        "center_distance_m": round(float(np.linalg.norm(delta)), 4),
        "deadband_xyz_m": _json_vector(deadband),
        "axis_relations": relations,
        "inverse_axis_relations": inverse_axis_relations,
        "relations": directional + topology,
        "inverse_relations": inverse_directional + inverse_topology,
        "surface_gap_m": (
            round(surface_gap, 4) if surface_gap is not None else None
        ),
        "abstained_axes": abstained_axes,
        "confidence": round(float(np.clip(confidence, 0.0, 1.0)), 4),
        "reasons": reasons,
    }
    if frame_idx is not None:
        payload["frame_idx"] = int(frame_idx)
    return payload


def _compress_relation_segments(samples: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    segments = []
    current = None
    for sample in samples:
        effective_valid = bool(
            sample.get("valid") or sample.get("image_space_valid")
        )
        signature = (
            (
                tuple(sorted((sample.get("axis_relations") or {}).items())),
                tuple(sorted(sample.get("relations") or ())),
            )
            if effective_valid else (("invalid", "invalid"),)
        )
        frame_idx = int(sample["frame_idx"])
        if current is None or signature != current["signature"] or frame_idx != current["end_frame"] + 1:
            if current is not None:
                segments.append(current)
            current = {
                "signature": signature,
                "start_frame": frame_idx,
                "end_frame": frame_idx,
                "samples": [sample],
            }
        else:
            current["end_frame"] = frame_idx
            current["samples"].append(sample)
    if current is not None:
        segments.append(current)

    output = []
    for segment in segments:
        valid = [
            item for item in segment["samples"]
            if item.get("valid") or item.get("image_space_valid")
        ]
        deltas = [item["delta_xyz_m"] for item in valid if item.get("delta_xyz_m") is not None]
        output.append({
            "start_frame": segment["start_frame"],
            "end_frame": segment["end_frame"],
            "axis_relations": valid[0]["axis_relations"] if valid else None,
            "relations": valid[0].get("relations", []) if valid else [],
            "mean_delta_xyz_m": (
                _json_vector(np.mean(np.asarray(deltas), axis=0)) if deltas else None
            ),
            "mean_confidence": (
                round(float(np.mean([item["confidence"] for item in valid])), 4)
                if valid else 0.0
            ),
            "valid_samples": len(valid),
        })
    return output


def _apply_dynamic_container_events(
    samples: List[Dict[str, Any]],
    source: HybridObjectNode,
    target: HybridObjectNode,
) -> None:
    """Add entering/in relations from a persistent downward container event."""
    target_label = (target.semantic_label or target.label).lower()
    if not any(hint in target_label for hint in CONTAINER_OBJECT_HINTS):
        return
    source_extents = _node_extents(source)
    target_extents = _node_extents(target)
    if source_extents is None or target_extents is None:
        return
    horizontal_limit = np.maximum(
        0.5 * target_extents[:2] - 0.25 * source_extents[:2],
        0.01,
    )
    horizontal_fit = []
    stable_height = []
    z_values = []
    for sample in samples:
        delta = sample.get("delta_xyz_m")
        if not sample.get("valid") or delta is None:
            horizontal_fit.append(False)
            stable_height.append(False)
            z_values.append(None)
            continue
        array = np.asarray(delta, dtype=np.float64)
        fits = bool(np.all(np.abs(array[:2]) <= horizontal_limit))
        horizontal_fit.append(fits)
        stable_height.append(bool(fits and abs(float(array[2])) <= 0.03))
        z_values.append(float(array[2]))

    runs = []
    start = None
    for index, value in enumerate(stable_height + [False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if index - start >= 3:
                runs.append((start, index - 1))
            start = None
    for run_start, run_end in runs:
        lookback_start = max(0, run_start - 10)
        prior = [
            value for value in z_values[lookback_start:run_start + 1]
            if value is not None
        ]
        final = [
            value for value in z_values[run_start:run_end + 1]
            if value is not None
        ]
        if not prior or not final:
            continue
        final_height = float(np.median(final))
        descent = float(max(prior) - final_height)
        if descent < 0.02:
            continue
        for index in range(run_start, run_end + 1):
            sample = samples[index]
            if "in" not in sample["relations"]:
                sample["relations"].append("in")
            if "contains" not in sample["inverse_relations"]:
                sample["inverse_relations"].append("contains")
            sample["container_event"] = {
                "state": "in",
                "descent_m": round(descent, 4),
                "persistence_frames": int(run_end - run_start + 1),
            }
        descending_start = max(
            lookback_start,
            max(
                (
                    index for index in range(lookback_start, run_start + 1)
                    if z_values[index] is not None
                    and z_values[index] >= final_height + 0.02
                ),
                default=lookback_start,
            ),
        )
        for index in range(descending_start, run_start):
            if not horizontal_fit[index] or not samples[index].get("valid"):
                continue
            if "entering" not in samples[index]["relations"]:
                samples[index]["relations"].append("entering")
            if "receiving" not in samples[index]["inverse_relations"]:
                samples[index]["inverse_relations"].append("receiving")
            samples[index]["container_event"] = {
                "state": "entering",
                "descent_m": round(descent, 4),
                "target": target.label,
            }


def _apply_image_space_container_events(
    samples: List[Dict[str, Any]],
    source: HybridObjectNode,
    target: HybridObjectNode,
) -> None:
    """Recover entering/in when the object becomes depth-unobservable.

    An object inserted into a container often loses its metric mask exactly at
    the decisive moment.  Require three independent image cues: sustained
    horizontal containment, a clear downward trajectory, and the container in
    ``occluded_by``.  The resulting relation is explicitly approximate and
    never upgrades 2-D evidence to trusted metric geometry.
    """
    target_label = (target.semantic_label or target.label).lower()
    if not any(hint in target_label for hint in CONTAINER_OBJECT_HINTS):
        return
    source_states = {
        int(state.get("frame_idx", index)): state
        for index, state in enumerate(source.temporal_states)
    }
    target_states = {
        int(state.get("frame_idx", index)): state
        for index, state in enumerate(target.temporal_states)
    }
    if not source_states or not target_states:
        return
    target_ids = {target.label, target.semantic_label}
    evidence = []
    for sample in samples:
        frame_idx = int(sample.get("frame_idx", len(evidence)))
        source_state = source_states.get(frame_idx, {})
        target_state = target_states.get(frame_idx, {})
        center = source_state.get("center_uv")
        box = target_state.get("amodal_bbox_uv")
        row = {
            "frame_idx": frame_idx,
            "horizontal": False,
            "inside": False,
            "occluded": False,
            "y": None,
            "height": None,
            "confidence": 0.0,
        }
        if center is not None and box is not None and len(center) == 2 and len(box) == 4:
            x, y = (float(center[0]), float(center[1]))
            x0, y0, x1, y1 = (float(value) for value in box)
            height = max(y1 - y0, 1.0)
            width = max(x1 - x0, 1.0)
            row.update({
                "horizontal": bool(x0 - 0.10 * width <= x <= x1 + 0.10 * width),
                "inside": bool(
                    x0 - 0.10 * width <= x <= x1 + 0.10 * width
                    and y0 - 0.15 * height <= y <= y1 + 0.15 * height
                ),
                "y": y,
                "height": height,
                "confidence": min(
                    float(source_state.get("confidence", 0.0)),
                    float(target_state.get("confidence", 0.0)),
                ),
            })
        row["occluded"] = bool(
            target_ids.intersection(source_state.get("occluded_by") or ())
        )
        row["qualifies"] = bool(
            row["horizontal"] and row["inside"] and row["occluded"]
        )
        evidence.append(row)

    runs = []
    start = None
    for index, row in enumerate(evidence + [{"qualifies": False}]):
        if row["qualifies"] and start is None:
            start = index
        elif not row["qualifies"] and start is not None:
            if index - start >= 3:
                runs.append((start, index - 1))
            start = None

    sample_by_frame = {
        int(sample.get("frame_idx", index)): sample
        for index, sample in enumerate(samples)
    }

    def mark(index: int, state: str, descent_px: float, persistence: int) -> None:
        frame_idx = evidence[index]["frame_idx"]
        sample = sample_by_frame.get(frame_idx)
        if sample is None:
            return
        relation, inverse = (
            ("in", "contains") if state == "in"
            else ("entering", "receiving")
        )
        if relation not in sample["relations"]:
            sample["relations"].append(relation)
        if inverse not in sample["inverse_relations"]:
            sample["inverse_relations"].append(inverse)
        sample["image_space_valid"] = True
        sample["trusted"] = False
        sample["confidence"] = max(
            float(sample.get("confidence", 0.0)),
            0.5 * evidence[index]["confidence"],
        )
        sample["reasons"] = sorted(set(
            sample.get("reasons", [])
            + ["image_space_container_event_without_metric_depth"]
        ))
        sample["container_event"] = {
            "state": state,
            "coordinate_space": "image_uv",
            "descent_px": round(float(descent_px), 2),
            "persistence_frames": int(persistence),
            "target": target.label,
            "trusted": False,
        }

    for run_start, run_end in runs:
        heights = [
            row["height"] for row in evidence[run_start:run_end + 1]
            if row["height"] is not None
        ]
        y_final_values = [
            row["y"] for row in evidence[max(run_start, run_end - 4):run_end + 1]
            if row["y"] is not None
        ]
        if not heights or len(y_final_values) < 3:
            continue
        target_height = float(np.median(heights))
        final_y = float(np.median(y_final_values))
        lookback_start = max(0, run_start - 12)
        prior_y = [
            row["y"] for row in evidence[lookback_start:run_start + 1]
            if row["y"] is not None and row["horizontal"]
        ]
        if not prior_y:
            continue
        descent_px = final_y - float(min(prior_y))
        if descent_px < max(5.0, 0.10 * target_height):
            continue
        plateau_tolerance = max(4.0, 0.08 * target_height)
        plateau_start = run_end
        while (
            plateau_start > run_start
            and evidence[plateau_start - 1]["y"] is not None
            and abs(evidence[plateau_start - 1]["y"] - final_y)
            <= plateau_tolerance
        ):
            plateau_start -= 1
        if run_end - plateau_start + 1 < 3:
            plateau_start = max(run_start, run_end - 2)
        persistence = run_end - plateau_start + 1
        entering_start = next((
            index for index in range(lookback_start, plateau_start)
            if evidence[index]["horizontal"]
            and evidence[index]["y"] is not None
            and evidence[index]["y"] <= final_y - max(5.0, 0.10 * target_height)
        ), run_start)
        for index in range(entering_start, plateau_start):
            if evidence[index]["horizontal"]:
                mark(index, "entering", descent_px, persistence)
        for index in range(plateau_start, run_end + 1):
            mark(index, "in", descent_px, persistence)


def _endpoint_snapshot(
    dynamic_node: HybridObjectNode,
    targets: Sequence[HybridObjectNode],
    *,
    start: bool,
    calibration_factor: float,
) -> Dict[str, Any]:
    valid = [item for item in (dynamic_node.frame_geometry or []) if item.valid]
    if not valid:
        return {"frame_idx": None, "geometry": None, "edges": []}
    window = valid[:3] if start else valid[-3:]
    frame_idx = window[0].frame_idx if start else window[-1].frame_idx
    center = np.median(np.stack([item.center_base for item in window]), axis=0)
    extents_values = [item.extents_m for item in window if item.extents_m is not None]
    extents = np.median(np.stack(extents_values), axis=0) if extents_values else None
    confidence = float(np.median([item.confidence for item in window]))
    edges = []
    for target in targets:
        target_geometry = next((
            item for item in (target.frame_geometry or ())
            if int(item.frame_idx) == int(frame_idx)
        ), None) if target.role == "articulated_parent" else None
        edges.append({
            "source": dynamic_node.label,
            "target": target.label,
            **_relation_sample(
                dynamic_node,
                target,
                source_center=center,
                source_confidence=confidence,
                target_geometry=target_geometry,
                frame_idx=frame_idx,
                calibration_factor=calibration_factor,
            ),
        })
    return {
        "frame_idx": int(frame_idx),
        "geometry": {
            "center_base": _json_vector(center),
            "extents_m": _json_vector(extents),
            "confidence": round(confidence, 4),
        },
        "edges": edges,
    }


def _normalised_words(value: Any) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(value or "").lower())


def _task_mentions_label(label: str, task_instruction: Optional[str]) -> bool:
    """Conservatively ground task-critical stationary objects."""
    label_words = _normalised_words(label)
    task_words = _normalised_words(task_instruction)
    if not label_words or not task_words:
        return False
    label_phrase = " ".join(label_words)
    task_phrase = " ".join(task_words)
    if label_phrase in task_phrase:
        return True
    head = label_words[-1]
    if head not in task_words:
        return False
    modifiers = set(label_words[:-1])
    return not modifiers or bool(modifiers.intersection(task_words))


def _task_words_without_operated_target(
    task_instruction: Optional[str],
    requested_target: Optional[str],
) -> List[str]:
    """Remove the longest mentioned target suffix before finding references.

    An object-list label may add a visual modifier absent from language, such
    as ``black door handle`` versus ``door handle``.  Consuming that longest
    suffix prevents ``door`` inside the operated phrase from spuriously
    requiring a separate door.  A later independent occurrence remains, so
    ``push the door handle and open the door`` still requires the door.
    """

    words = _normalised_words(task_instruction)
    target_words = _normalised_words(requested_target)
    if not words or not target_words:
        return words
    candidates = [
        target_words[-length:]
        for length in range(len(target_words), 0, -1)
    ]
    # The reviewed visual identity is ``coffee pod`` while DROID language
    # consistently calls the operated object a ``k-cup``.  Consume that
    # compound target mention before looking for stationary references;
    # otherwise the ``cup`` token spuriously makes a unique measuring cup a
    # task-critical reference.  Requiring both target words keeps an ordinary
    # operated cup out of this alias.
    if {"coffee", "pod"}.issubset(target_words):
        candidates.insert(0, ["k", "cup"])
    if target_words[-1] == "marker":
        for replacement in ("sharpie", "pen"):
            candidates.insert(0, [*target_words[:-1], replacement])
            candidates.append([replacement])
    phrase = next((
        candidate for candidate in candidates
        if any(
            words[start:start + len(candidate)] == candidate
            for start in range(len(words) - len(candidate) + 1)
        )
    ), [])
    if not phrase:
        # DROID's visual object list can name an operated vessel as ``mug``
        # while its short language annotation says ``cup`` (and vice versa).
        # Consume that alias only when it occurs in the action's direct-object
        # region, before the first destination/source preposition.  This fixes
        # ``move the cup to the right`` without erasing the required reference
        # in ``put it in the cup``.
        vessel_aliases = {
            "cup": ("mug",),
            "mug": ("cup",),
        }
        reference_markers = {
            "above", "behind", "beside", "below", "from", "in", "inside",
            "into", "near", "next", "of", "on", "onto", "out", "through",
            "to", "under",
        }
        first_reference = min(
            (
                index for index, word in enumerate(words)
                if word in reference_markers
            ),
            default=len(words),
        )
        for alias in vessel_aliases.get(target_words[-1], ()):
            alias_indices = [
                index for index, word in enumerate(words) if word == alias
            ]
            if len(alias_indices) == 1 and alias_indices[0] < first_reference:
                phrase = [alias]
                break
    if not phrase:
        return words
    result: List[str] = []
    index = 0
    while index < len(words):
        if words[index:index + len(phrase)] == phrase:
            index += len(phrase)
        else:
            result.append(words[index])
            index += 1
    return result


def _task_has_explicit_multiple_actions(
    task_instruction: Optional[str],
) -> bool:
    """Recognise explicit sequential actions without treating pick/place as two.

    Bridge is single-operated-object by default.  A small number of episodes
    contain genuinely sequential clauses (for example, ``put pot ... and put
    potato ...``).  Requiring either a repeated action verb or an explicit
    temporal connector keeps ordinary ``pick and place`` language on the
    single-object path.
    """
    words = _normalised_words(task_instruction)
    if not words:
        return False
    if droid_instruction_has_multiple_operated_objects(task_instruction):
        return True
    action_stems = (
        "put", "mov", "plac", "push", "pull", "open", "clos", "fold",
        "sweep", "insert", "pour", "transfer", "stack", "unstack",
    )
    actions = [
        stem for word in words for stem in action_stems
        if word == stem or word.startswith(stem)
    ]
    if len(actions) < 2:
        return False
    repeated_action = len(set(actions)) < len(actions)
    explicit_sequence = any(
        word in {"then", "after", "before", "subsequently"}
        for word in words
    )
    return bool(repeated_action or explicit_sequence)


def _semantic_alias_compatible(first: str, second: str) -> bool:
    first_words = set(_normalised_words(first))
    second_words = set(_normalised_words(second))
    first_colors = first_words & IDENTITY_COLOR_TOKENS
    second_colors = second_words & IDENTITY_COLOR_TOKENS
    if first_colors and second_colors and first_colors != second_colors:
        return False
    return any(
        bool(first_words & family) and bool(second_words & family)
        for family in SEMANTIC_ALIAS_FAMILIES
    )


def _semantic_colors_contradict(first: str, second: str) -> bool:
    first_colors = set(_normalised_words(first)) & IDENTITY_COLOR_TOKENS
    second_colors = set(_normalised_words(second)) & IDENTITY_COLOR_TOKENS
    return bool(first_colors and second_colors and first_colors != second_colors)


def _node_relation_transition(
    dynamic: HybridObjectNode,
    target: HybridObjectNode,
) -> bool:
    valid = [
        item for item in (dynamic.frame_geometry or ())
        if item.valid and item.center_base is not None
    ]
    if len(valid) < 2 or not target.relation_ready:
        return False
    first = _relation_sample(
        dynamic, target,
        source_center=valid[0].center_base,
        source_confidence=valid[0].confidence,
    )
    last = _relation_sample(
        dynamic, target,
        source_center=valid[-1].center_base,
        source_confidence=valid[-1].confidence,
    )
    topological = {"on", "in", "contacting", "overlapping"}
    return (
        topological.intersection(first.get("relations") or ())
        != topological.intersection(last.get("relations") or ())
    )


def _calibration_publishability(alignment: Any) -> Tuple[bool, List[str]]:
    """Admit only explicitly publishable ok/weak metric calibrations."""
    reasons: List[str] = []
    rotation = np.asarray(getattr(alignment, "R_cb", None), dtype=np.float64)
    translation = np.asarray(getattr(alignment, "t_cb", None), dtype=np.float64)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        reasons.append("calibration_rotation_unavailable")
    if translation.size < 3 or not np.isfinite(translation.reshape(-1)[:3]).all():
        reasons.append("calibration_translation_unavailable")
    try:
        transform_scale = float(getattr(alignment, "scale", None))
    except (TypeError, ValueError):
        transform_scale = float("nan")
    if (
        not np.isfinite(transform_scale)
        or not 0.5 <= transform_scale <= 2.0
    ):
        reasons.append("calibration_transform_scale_invalid")
    status = str(getattr(alignment, "quality_status", "unknown"))
    report = getattr(alignment, "quality_report", None) or {}
    if not isinstance(report, Mapping) and hasattr(report, "to_dict"):
        report = report.to_dict()
    report = report if isinstance(report, Mapping) else {}
    if status not in {"ok", "weak"}:
        reasons.append(f"calibration_status_not_publishable:{status}")
        return False, reasons
    if report.get("publishable") is False:
        reasons.append("calibration_quality_report_not_publishable")
    droid_contract = str(getattr(alignment, "calibration_contract", ""))
    if droid_contract in {
        "droid_official_fixed_multiview_gt",
        "droid_fixed_multiview_gripper_depth_verified",
    }:
        # DROID geometry is already expressed in robot base coordinates from
        # two official fixed-camera transforms.  A monocular EEF reprojection
        # report is neither available nor the correct quality metric.  The
        # formal candidate manifest instead verifies each fixed transform over
        # the full gripper/depth trajectory before model inference. Sparse
        # whole-scene cross-view reprojection is optional diagnostics only.
        if report.get("metric_contract") not in {
            "official_fixed_cam_to_base_gt",
            "fixed_cam_to_base_gripper_depth_verified",
        }:
            reasons.append("droid_metric_calibration_contract_missing")
        return not reasons, reasons
    try:
        median_px = float(report.get("reproj_median_px"))
        p95_px = float(report.get("reproj_95p_px"))
    except (TypeError, ValueError):
        median_px = p95_px = float("nan")
    report_reasons = set(str(item) for item in (report.get("reasons") or ()))
    strong_fit_borderline = bool(
        report.get("publishable") is True
        and status == "weak"
        and any(
            reason.startswith(
                "borderline_holdout_supported_by_strong_fit:"
            )
            for reason in report_reasons
        )
        and np.isfinite(median_px)
        and median_px <= 22.0
    )
    if (
        not np.isfinite(median_px)
        or (median_px > 20.0 and not strong_fit_borderline)
    ):
        reasons.append("calibration_reprojection_median_unpublishable")
    if not np.isfinite(p95_px) or p95_px > 40.0:
        reasons.append("calibration_reprojection_p95_unpublishable")
    return not reasons, reasons


def _mask_bbox_payload(mask: np.ndarray) -> List[int]:
    rows, columns = np.where(np.asarray(mask, dtype=bool))
    return [
        int(columns.min()), int(rows.min()),
        int(columns.max()) + 1, int(rows.max()) + 1,
    ]


def _nearest_valid_mask_frame(
    masks: Sequence[Any],
    preferred: int,
    lower: int,
    upper: int,
) -> Optional[int]:
    candidates = sorted(
        range(max(0, lower), min(len(masks), upper + 1)),
        key=lambda value: (abs(value - preferred), value),
    )
    for frame_idx in candidates:
        mask = masks[frame_idx]
        if mask is not None and int(np.asarray(mask, dtype=bool).sum()) >= 20:
            return frame_idx
    return None


def _event_region_mask(
    mask: np.ndarray,
    eef_center_uv: Optional[Sequence[float]],
    fallback: np.ndarray,
) -> np.ndarray:
    boolean = np.asarray(mask, dtype=bool)
    height, width = boolean.shape[:2]
    # OpenCV drawing kernels do not accept bool arrays.
    region = np.zeros(boolean.shape, dtype=np.uint8)
    if eef_center_uv is not None and len(eef_center_uv) >= 2:
        center = np.asarray(eef_center_uv[:2], dtype=np.float64)
        if np.isfinite(center).all():
            rows, columns = np.where(boolean)
            object_diagonal = (
                math.hypot(
                    float(columns.max() - columns.min() + 1),
                    float(rows.max() - rows.min() + 1),
                )
                if len(rows) else 0.0
            )
            # A fixed 16%-of-image radius covers an entire small Fractal chip
            # bag and leaves no stationary region, turning a well-observed
            # deformation into a formal failure.  Bound contact locality by
            # the object footprint while preserving the former radius for a
            # large cloth/towel.
            radius = max(5, int(round(min(
                0.16 * math.hypot(width, height),
                0.30 * object_diagonal,
            ))))
            cv2.circle(
                region,
                (int(round(center[0])), int(round(center[1]))),
                radius,
                1,
                thickness=-1,
            )
            region = region.astype(bool) & boolean
    if int(region.sum()) < 20:
        region = np.asarray(fallback, dtype=bool) & boolean
    if int(region.sum()) < 20:
        return np.zeros_like(boolean)
    return region


def _register_deformation_masks(
    source_mask: np.ndarray,
    target_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Rigidly register target silhouette to source before shape differencing.

    Deformation is an object-frame change.  Comparing two masks directly in
    image coordinates confounds a chip bag's rigid translation/rotation with
    its local crumpling and can eliminate the stationary region completely.
    This helper removes only centroid translation and the unoriented PCA angle;
    scale and non-rigid shape are intentionally left untouched.
    """
    source = np.asarray(source_mask, dtype=bool)
    target = np.asarray(target_mask, dtype=bool)
    height, width = source.shape[:2]

    def pose(mask: np.ndarray) -> Tuple[np.ndarray, Optional[float]]:
        rows, columns = np.where(mask)
        center = np.asarray(
            [float(columns.mean()), float(rows.mean())], dtype=np.float64,
        )
        if len(rows) < 20:
            return center, None
        points = np.column_stack([columns, rows]).astype(np.float64)
        covariance = np.cov((points - center).T)
        values, vectors = np.linalg.eigh(covariance)
        order = np.argsort(values)
        # Near-round masks have no stable in-plane orientation.  Translation
        # alone is deterministic and avoids rotating on segmentation noise.
        elongation = math.sqrt(
            max(float(values[order[-1]]), 1e-8)
            / max(float(values[order[0]]), 1e-8)
        )
        if elongation < 1.15:
            return center, None
        axis = vectors[:, order[-1]]
        return center, float(math.atan2(axis[1], axis[0]))

    source_center, source_angle = pose(source)
    target_center, target_angle = pose(target)
    angle = 0.0
    if source_angle is not None and target_angle is not None:
        angle = source_angle - target_angle
        # PCA axes are unoriented: angles separated by pi are identical.
        angle = (angle + 0.5 * math.pi) % math.pi - 0.5 * math.pi
        angle = float(np.clip(angle, -0.5 * math.pi, 0.5 * math.pi))

    transform = cv2.getRotationMatrix2D(
        (float(target_center[0]), float(target_center[1])),
        math.degrees(angle),
        1.0,
    ).astype(np.float64)
    mapped_center = (
        transform[:, :2] @ target_center + transform[:, 2]
    )
    transform[:, 2] += source_center - mapped_center
    registered = cv2.warpAffine(
        target.astype(np.uint8),
        transform,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    inverse = cv2.invertAffineTransform(transform)
    intersection = int(np.logical_and(source, registered).sum())
    union = int(np.logical_or(source, registered).sum())
    diagnostics = {
        "method": "centroid_pca_rigid_registration",
        "target_to_source_affine": [
            [round(float(value), 6) for value in row] for row in transform
        ],
        "rotation_deg": round(math.degrees(angle), 4),
        "registered_iou": round(intersection / max(union, 1), 4),
    }
    return registered, inverse, diagnostics


def _warp_deformation_region(
    mask: np.ndarray,
    transform: np.ndarray,
) -> np.ndarray:
    height, width = mask.shape[:2]
    return cv2.warpAffine(
        np.asarray(mask, dtype=np.uint8),
        np.asarray(transform, dtype=np.float64),
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)


def _transform_image_point(
    point: Optional[Sequence[float]],
    transform: np.ndarray,
) -> Optional[List[float]]:
    if point is None or len(point) < 2:
        return None
    value = np.asarray(point[:2], dtype=np.float64)
    if not np.isfinite(value).all():
        return None
    mapped = np.asarray(transform, dtype=np.float64)[:, :2] @ value + np.asarray(
        transform, dtype=np.float64,
    )[:, 2]
    return [float(mapped[0]), float(mapped[1])]


def _fold_axis_payload(
    active: np.ndarray,
    stationary: np.ndarray,
    depth: Any,
    intrinsics: np.ndarray,
    alignment: Any,
) -> Optional[Dict[str, Any]]:
    boundary = cv2.dilate(
        np.asarray(active, dtype=np.uint8), np.ones((5, 5), np.uint8),
    ).astype(bool) & cv2.dilate(
        np.asarray(stationary, dtype=np.uint8), np.ones((5, 5), np.uint8),
    ).astype(bool)
    rows, columns = np.where(boundary)
    if len(rows) < 20:
        return None
    points = np.column_stack((columns, rows)).astype(np.float32)
    try:
        vx, vy, x0, y0 = cv2.fitLine(
            points, cv2.DIST_L2, 0, 0.01, 0.01,
        ).reshape(-1)
    except cv2.error:
        return None
    direction = np.asarray([vx, vy], dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return None
    direction /= norm
    projection = (points - np.asarray([x0, y0])) @ direction
    low, high = np.percentile(projection, (10, 90))
    endpoints = [
        np.asarray([x0, y0], dtype=np.float64) + value * direction
        for value in (low, high)
    ]
    base_points = []
    for endpoint in endpoints:
        disk = np.zeros(boundary.shape, dtype=np.uint8)
        cv2.circle(
            disk,
            (int(round(endpoint[0])), int(round(endpoint[1]))),
            3,
            1,
            thickness=-1,
        )
        point = _mask_center_base(disk, depth, intrinsics, alignment)
        if point is None:
            return None
        base_points.append(np.asarray(point, dtype=np.float64))
    axis = base_points[1] - base_points[0]
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-4:
        return None
    return {
        "endpoints_uv": [
            [round(float(value), 2) for value in endpoint]
            for endpoint in endpoints
        ],
        "origin_base_m": _json_vector(base_points[0]),
        "direction_base": _json_vector(axis / axis_norm),
        "length_m": round(axis_norm, 4),
        "source": "active_stationary_boundary_ransac",
    }


def _build_deformation_events(
    node: HybridObjectNode,
    masks: Sequence[Any],
    per_frame_depth: Sequence[Any],
    intrinsics: np.ndarray,
    alignment: Any,
) -> List[Dict[str, Any]]:
    if node.shape_mode != "deformable_observed":
        return []
    states = list(node.temporal_states)
    active = [
        bool(
            state.get("motion_state") == "deforming"
            and state.get("interaction_state") == "actively_manipulated"
            and state.get("shape_evidence_eligible", True)
        )
        for state in states
    ]
    # Join tiny evidence gaps, then keep only persistent deformation events.
    for start in range(len(active)):
        if active[start]:
            continue
        left = start - 1
        right = start
        while right < len(active) and not active[right] and right - start < 2:
            right += 1
        if left >= 0 and right < len(active) and active[left] and active[right]:
            for index in range(start, right):
                active[index] = True
    runs: List[Tuple[int, int]] = []
    start = None
    for index, value in enumerate(active + [False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if index - start >= 3:
                runs.append((start, index - 1))
            start = None

    # Sparse shape evidence is normal around robot contact: the arm hides the
    # cloth exactly when contour strain is largest.  Two separated, direct
    # contact+deformation anchors still define a conservative event interval;
    # a single isolated spike remains insufficient.
    if not runs:
        active_indices = [
            index for index, value in enumerate(active) if value
        ]
        if (
            len(active_indices) >= 2
            and active_indices[-1] - active_indices[0] >= 2
        ):
            runs.append((active_indices[0], active_indices[-1]))

    events = []
    for event_index, (start_frame, end_frame) in enumerate(runs):
        source_frame = _nearest_valid_mask_frame(
            masks, max(0, start_frame - 1), max(0, start_frame - 3),
            min(end_frame, start_frame + 1),
        )
        target_frame = _nearest_valid_mask_frame(
            masks, end_frame, max(start_frame, end_frame - 1),
            min(len(masks) - 1, end_frame + 2),
        )
        if source_frame is None or target_frame is None or source_frame == target_frame:
            continue
        source_mask = np.asarray(masks[source_frame], dtype=bool)
        target_mask = np.asarray(masks[target_frame], dtype=bool)
        registered_target, target_inverse, registration = (
            _register_deformation_masks(source_mask, target_mask)
        )
        kernel = np.ones((3, 3), np.uint8)
        source_difference = source_mask & ~cv2.dilate(
            registered_target.astype(np.uint8), kernel,
        ).astype(bool)
        target_difference_registered = registered_target & ~cv2.dilate(
            source_mask.astype(np.uint8), kernel,
        ).astype(bool)
        source_region = _event_region_mask(
            source_mask,
            states[source_frame].get("eef_center_uv")
            if source_frame < len(states) else None,
            source_difference,
        )
        target_eef_registered = _transform_image_point(
            states[target_frame].get("eef_center_uv")
            if target_frame < len(states) else None,
            cv2.invertAffineTransform(target_inverse),
        )
        target_region_registered = _event_region_mask(
            registered_target,
            target_eef_registered,
            target_difference_registered,
        )
        target_region = _warp_deformation_region(
            target_region_registered, target_inverse,
        ) & target_mask
        stationary_region = source_mask & registered_target & ~cv2.dilate(
            source_region.astype(np.uint8), kernel,
        ).astype(bool)
        if min(
            int(source_region.sum()), int(target_region.sum()),
            int(stationary_region.sum()),
        ) < 20:
            continue
        source_center = _mask_center_base(
            source_region, per_frame_depth[source_frame], intrinsics, alignment,
        )
        target_center = _mask_center_base(
            target_region, per_frame_depth[target_frame], intrinsics, alignment,
        )
        stationary_center = _mask_center_base(
            stationary_region, per_frame_depth[source_frame], intrinsics, alignment,
        )
        if source_center is None or target_center is None or stationary_center is None:
            continue
        displacement = np.asarray(target_center) - np.asarray(source_center)
        confidence_values = [
            float(states[index].get("confidence", 0.0))
            for index in range(start_frame, end_frame + 1)
            if index < len(states)
        ]
        event = {
            "event_id": f"{node.label}:deformation:{event_index}",
            "instance_id": node.label,
            "event_type": "localized_deformation",
            "start_frame": int(start_frame),
            "end_frame": int(end_frame),
            "source_region": {
                "frame_idx": int(source_frame),
                "bbox_uv": _mask_bbox_payload(source_region),
                "area_px": int(source_region.sum()),
                "center_base_m": _json_vector(source_center),
            },
            "target_region": {
                "frame_idx": int(target_frame),
                "bbox_uv": _mask_bbox_payload(target_region),
                "area_px": int(target_region.sum()),
                "center_base_m": _json_vector(target_center),
            },
            "stationary_region": {
                "frame_idx": int(source_frame),
                "bbox_uv": _mask_bbox_payload(stationary_region),
                "area_px": int(stationary_region.sum()),
                "center_base_m": _json_vector(stationary_center),
            },
            "displacement_base_m": _json_vector(displacement),
            "object_frame_registration": registration,
            "confidence": round(
                float(np.median(confidence_values)) if confidence_values else 0.0,
                4,
            ),
            "uncertainty_m": round(max(
                0.02,
                float((node.frame_geometry or [])[source_frame].uncertainty_m or 0.0)
                if source_frame < len(node.frame_geometry or ()) else 0.02,
                float((node.frame_geometry or [])[target_frame].uncertainty_m or 0.0)
                if target_frame < len(node.frame_geometry or ()) else 0.02,
            ), 4),
            "evidence": [
                "camera_compensated_shape_change",
                "eef_localized_interaction",
                "robot_occlusion_excluded",
            ],
        }
        fold_axis = _fold_axis_payload(
            source_region, stationary_region,
            per_frame_depth[source_frame], intrinsics, alignment,
        )
        if fold_axis is not None:
            event["fold_axis"] = fold_axis
        events.append(event)

    # Some genuinely deformable objects (most notably a towel being lifted
    # from a stand) change over their entire support.  In that case there is
    # no honest stationary sub-region to contrast with the active region, so
    # the localized event above must abstain even though the object-level
    # deformation contract is strong.  Preserve that distinction: publish a
    # lower-confidence *whole-object* event only when two independent shape
    # signals, interaction support, metric endpoints and a measurable
    # registered silhouette change all agree.  This never invents a fold
    # axis or claims that a local patch was identified.
    if not events:
        shape_evidence = dict(node.shape_evidence or {})
        motion_evidence = dict(node.motion_evidence or {})
        positive_signals = int(shape_evidence.get("positive_signals", 0) or 0)
        required_signals = max(
            2,
            int(shape_evidence.get("required_positive_signals", 2) or 2),
        )
        high_quality_frames = int(
            shape_evidence.get("high_quality_frames", 0) or 0
        )
        whole_object_allowed = (
            positive_signals >= required_signals
            and high_quality_frames >= 5
            and motion_evidence.get("raw_deforming") is True
            and motion_evidence.get("deformation_interaction_supported") is True
        )
        active_indices = [
            index for index, value in enumerate(active) if value
        ]
        frame_geometry = list(node.frame_geometry or ())

        def usable_whole_object_frame(frame_idx: int) -> bool:
            if not 0 <= frame_idx < len(masks):
                return False
            mask = masks[frame_idx]
            if mask is None or int(np.asarray(mask, dtype=bool).sum()) < 20:
                return False
            if frame_idx < len(states) and not states[frame_idx].get(
                "shape_evidence_eligible", True,
            ):
                return False
            if frame_geometry:
                if frame_idx >= len(frame_geometry):
                    return False
                geometry = frame_geometry[frame_idx]
                if (
                    not geometry.valid
                    or geometry.center_base is None
                    or not np.isfinite(
                        np.asarray(geometry.center_base, dtype=np.float64)
                    ).all()
                ):
                    return False
                try:
                    uncertainty = float(geometry.uncertainty_m)
                except (TypeError, ValueError):
                    uncertainty = 0.032
                if math.isfinite(uncertainty) and uncertainty > 0.032:
                    return False
            return True

        candidates = [
            index for index in active_indices
            if usable_whole_object_frame(index)
        ]
        unoccluded_candidates = [
            index for index in candidates
            if index >= len(states)
            or not bool(states[index].get("robot_occluded", False))
        ]
        if (
            len(unoccluded_candidates) >= 2
            and unoccluded_candidates[-1] - unoccluded_candidates[0] >= 2
        ):
            candidates = unoccluded_candidates

        if (
            whole_object_allowed
            and len(candidates) >= 2
            and candidates[-1] - candidates[0] >= 2
        ):
            source_frame = candidates[0]
            target_frame = candidates[-1]
            source_mask = np.asarray(masks[source_frame], dtype=bool)
            target_mask = np.asarray(masks[target_frame], dtype=bool)
            registered_target, _target_inverse, registration = (
                _register_deformation_masks(source_mask, target_mask)
            )

            def mask_aspect(mask: np.ndarray) -> float:
                rows, columns = np.where(mask)
                return float(
                    (columns.max() - columns.min() + 1)
                    / max(rows.max() - rows.min() + 1, 1)
                )

            source_area = int(source_mask.sum())
            target_area = int(target_mask.sum())
            area_change_ratio = abs(target_area - source_area) / max(
                source_area, target_area, 1,
            )
            source_aspect = mask_aspect(source_mask)
            target_aspect = mask_aspect(target_mask)
            aspect_change_ratio = abs(
                target_aspect - source_aspect
            ) / max(source_aspect, target_aspect, 1e-6)
            registered_iou = float(registration.get("registered_iou", 1.0))
            measurable_shape_change = (
                area_change_ratio >= 0.08
                or aspect_change_ratio >= 0.08
                or registered_iou <= 0.92
            )

            def whole_object_center(frame_idx: int, mask: np.ndarray):
                if frame_idx < len(frame_geometry):
                    geometry = frame_geometry[frame_idx]
                    if geometry.valid and geometry.center_base is not None:
                        value = np.asarray(
                            geometry.center_base, dtype=np.float64,
                        )
                        if np.isfinite(value).all():
                            return value
                return _mask_center_base(
                    mask, per_frame_depth[frame_idx], intrinsics, alignment,
                )

            source_center = whole_object_center(source_frame, source_mask)
            target_center = whole_object_center(target_frame, target_mask)
            if (
                measurable_shape_change
                and source_center is not None
                and target_center is not None
            ):
                uncertainty_values = [0.02]
                for frame_idx in (source_frame, target_frame):
                    if frame_idx >= len(frame_geometry):
                        continue
                    try:
                        value = float(frame_geometry[frame_idx].uncertainty_m)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(value):
                        uncertainty_values.append(value)
                uncertainty = max(uncertainty_values)
                if uncertainty <= 0.032:
                    confidence_values = [
                        float(states[index].get("confidence", 0.0))
                        for index in active_indices
                        if index < len(states)
                    ]
                    events.append({
                        "event_id": f"{node.label}:deformation:0",
                        "instance_id": node.label,
                        "event_type": "whole_object_deformation",
                        "localization_scope": "whole_object",
                        "localization_status": (
                            "localized_stationary_region_unavailable"
                        ),
                        "start_frame": int(active_indices[0]),
                        "end_frame": int(active_indices[-1]),
                        "source_region": {
                            "frame_idx": int(source_frame),
                            "bbox_uv": _mask_bbox_payload(source_mask),
                            "area_px": source_area,
                            "center_base_m": _json_vector(source_center),
                        },
                        "target_region": {
                            "frame_idx": int(target_frame),
                            "bbox_uv": _mask_bbox_payload(target_mask),
                            "area_px": target_area,
                            "center_base_m": _json_vector(target_center),
                        },
                        "stationary_region": None,
                        "displacement_base_m": _json_vector(
                            np.asarray(target_center)
                            - np.asarray(source_center)
                        ),
                        "object_frame_registration": registration,
                        "shape_change": {
                            "mask_area_change_ratio": round(
                                area_change_ratio, 4,
                            ),
                            "mask_aspect_change_ratio": round(
                                aspect_change_ratio, 4,
                            ),
                            "registered_iou": round(registered_iou, 4),
                            "positive_signals": positive_signals,
                        },
                        "confidence": round(
                            0.75 * (
                                float(np.median(confidence_values))
                                if confidence_values else 0.0
                            ),
                            4,
                        ),
                        "uncertainty_m": round(uncertainty, 4),
                        "evidence": [
                            "camera_compensated_shape_change",
                            "eef_localized_interaction",
                            "robot_occlusion_excluded",
                            "whole_object_deformation_scope",
                            "localized_stationary_region_unavailable",
                        ],
                    })
    return events


def build_hybrid_scene_graph(
    *,
    labels: Sequence[str],
    requested_manipulated_object: Optional[str],
    instance_labels: Optional[Mapping[str, str]] = None,
    display_names: Optional[Mapping[str, str]] = None,
    instance_identity: Optional[Mapping[str, Mapping[str, Any]]] = None,
    per_frame_masks: Mapping[str, Sequence],
    per_frame_mask_scores: Mapping[str, Sequence[float]],
    per_frame_depth: Sequence,
    intrinsics: np.ndarray,
    alignment,
    seed_object_metrics: Mapping[str, Any],
    eef_positions: Optional[np.ndarray] = None,
    eef_quaternions: Optional[np.ndarray] = None,
    gripper_states: Optional[np.ndarray] = None,
    support_surface_name: Optional[str] = None,
    task_instruction: Optional[str] = None,
    expected_object_labels: Optional[Sequence[str]] = None,
    tracking_source: str = "unknown",
    metric_estimator: Optional[MetricEstimator] = None,
    reference_frame_indices: Optional[Sequence[int]] = None,
    dynamic_full_geometry_frame_indices: Optional[Sequence[int]] = None,
    max_full_geometry_references: Optional[int] = None,
    temporal_analysis: Optional[Any] = None,
    dataset_name: str = "unknown",
    allow_image_space_relation_fallback: bool = False,
    precomputed_frame_geometry: Optional[
        Mapping[str, Sequence[FrameGeometry]]
    ] = None,
    metric_geometry_contract: Optional[str] = None,
) -> HybridSceneGraph:
    """Build static environment nodes and time-varying XYZ edges."""
    metric_estimator = metric_estimator or MetricEstimator()
    instance_labels = instance_labels or {label: label for label in labels}
    display_names = display_names or {
        label: instance_labels.get(label, label) for label in labels
    }
    instance_identity = instance_identity or {}
    temporal_objects: Dict[str, Mapping[str, Any]] = {}
    temporal_manipulated: List[str] = []
    active_object_segments: List[Dict[str, Any]] = []
    occlusion_edges: List[Dict[str, Any]] = []
    motion_policy: Dict[str, Any] = {}
    temporal_summary: Dict[str, Any] = {}
    if temporal_analysis is not None:
        raw_objects = getattr(temporal_analysis, "objects", {})
        for instance_id, item in raw_objects.items():
            temporal_objects[str(instance_id)] = (
                item.node_fields() if hasattr(item, "node_fields") else dict(item)
            )
        temporal_manipulated = list(
            getattr(temporal_analysis, "manipulated_objects", ())
        )
        active_object_segments = list(
            getattr(temporal_analysis, "active_object_segments", ())
        )
        occlusion_edges = list(
            getattr(temporal_analysis, "occlusion_edges", ())
        )
        motion_policy = dict(getattr(temporal_analysis, "motion_policy", {}))
        if hasattr(temporal_analysis, "to_dict"):
            temporal_summary = temporal_analysis.to_dict()
    motion_policy.update({
        "maximum_metric_prediction_uncertainty_m": (
            MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        ),
        "maskless_occlusion_transition_max_frames": (
            MAX_OCCLUSION_TRANSITION_FRAMES
        ),
        "maskless_occlusion_transition_max_visible_fraction": (
            MAX_OCCLUSION_TRANSITION_VISIBLE_FRACTION
        ),
        "minimum_manipulated_direct_mask_ratio": (
            MIN_MANIPULATED_DIRECT_MASK_RATIO
        ),
        "unmatched_semantic_target_fallback_allowed": False,
        "eef_fallback_maximum_distance_m": EEF_FALLBACK_MAX_DISTANCE_M,
        "eef_fallback_minimum_selection_margin": (
            EEF_FALLBACK_MIN_SELECTION_MARGIN
        ),
    })
    formal_operated_object_limit = motion_policy.get(
        "maximum_episode_dynamic_objects"
    )
    try:
        formal_operated_object_limit = (
            int(formal_operated_object_limit)
            if formal_operated_object_limit is not None else None
        )
    except (TypeError, ValueError):
        formal_operated_object_limit = None
    instruction_multistage_allowed = bool(
        formal_operated_object_limit is None
        or formal_operated_object_limit > 1
    )
    explicit_multistage_task = bool(
        instruction_multistage_allowed
        and _task_has_explicit_multiple_actions(task_instruction)
    )
    # A propagated mask can still exist while CoTracker says the object is
    # fully hidden.  Keep that mask for visualization/identity continuity, but
    # never let predicted-only pixels create metric geometry or trusted 3-D
    # relations.  Re-identified observations remain eligible because their
    # temporal state is explicitly marked ``observed``.
    geometry_masks = {
        label: list(per_frame_masks.get(label, ())) for label in labels
    }
    geometry_scores = {
        label: list(per_frame_mask_scores.get(label, ())) for label in labels
    }
    for label, temporal_info in temporal_objects.items():
        masks = geometry_masks.get(label)
        if masks is None:
            continue
        scores = geometry_scores.setdefault(label, [])
        for frame_idx, state in enumerate(
            temporal_info.get("temporal_states", ())
        ):
            explicit_mask_source = (
                state.get("mask_source") or state.get("observation_source")
            )
            # Older temporal payloads pre-date ``mask_source``.  Preserve
            # their explicitly observed frames while still rejecting a mask
            # carried through a declared occlusion.  New payloads always use
            # the provenance allow-list below.
            legacy_observed = bool(
                explicit_mask_source is None
                and state.get("observed") is True
                and state.get("visibility_state") != "fully_occluded"
                and not state.get("robot_occluded", False)
            )
            metric_mask_source = str(explicit_mask_source or "none")
            if frame_idx >= len(masks) or metric_mask_source in {
                "sam31_observed",
                "sam_observed",
                "flow_reidentified",
                "flow_fused",
                "flow_predicted_visible",
            } or legacy_observed:
                continue
            masks[frame_idx] = None
            if frame_idx < len(scores):
                scores[frame_idx] = 0.0
    conflicts = detect_identity_conflicts(geometry_masks)
    _quarantine_transient_identity_collisions(
        conflicts,
        geometry_masks,
        geometry_scores,
        instance_identity,
    )
    n_frames = len(per_frame_depth)
    raw_geometry = {}
    for label in labels:
        identity_info = instance_identity.get(label, {})
        identity_flags = set(identity_info.get("flags", ()))
        identity_confidence = float(identity_info.get("confidence", 1.0))
        semantic_label = instance_labels.get(label, label)
        unique_instruction_reference = bool(
            _task_mentions_label(semantic_label, task_instruction)
            and sum(
                instance_labels.get(candidate, candidate) == semantic_label
                for candidate in labels
            ) == 1
            and float(identity_info.get("semantic_confidence", 0.0)) >= 0.60
        )
        geometry_blocked = (
            "persistent_robot_mask_overlap" in identity_flags
            or (
                "single_reference_identity" in identity_flags
                and identity_confidence < 0.15
                and not unique_instruction_reference
            )
        )
        if (
            precomputed_frame_geometry is not None
            and label in precomputed_frame_geometry
        ):
            supplied = list(precomputed_frame_geometry[label])
            if len(supplied) != n_frames or any(
                int(item.frame_idx) != frame_idx
                for frame_idx, item in enumerate(supplied)
            ):
                raise ValueError(
                    f"precomputed geometry for {label!r} does not match "
                    f"the {n_frames}-frame episode contract"
                )
            raw_geometry[label] = supplied
            _apply_static_geometry_episode_consensus(
                raw_geometry[label],
                temporal_objects.get(label, {}).get("temporal_states", ()),
            )
            _apply_temporal_geometry_provenance(
                raw_geometry[label], temporal_objects.get(label),
            )
            continue
        if geometry_blocked:
            raw_geometry[label] = [
                FrameGeometry(
                    frame_idx=frame_idx,
                    center_base=None,
                    extents_m=None,
                    rotation_base=None,
                    confidence=0.0,
                    valid=False,
                    source="identity_evidence_limited",
                    quality_flags=["identity_evidence_limited"],
                )
                for frame_idx in range(n_frames)
            ]
            continue
        geometry_references = list(reference_frame_indices or ())
        if (
            max_full_geometry_references is not None
            and len(geometry_references) > max_full_geometry_references
        ):
            masks = geometry_masks.get(label, [])
            scores = geometry_scores.get(label, [])
            geometry_references = sorted(
                geometry_references,
                key=lambda frame_idx: (
                    (
                        float(scores[frame_idx])
                        if frame_idx < len(scores) else 0.0
                    ),
                    (
                        int(np.asarray(masks[frame_idx]).sum())
                        if frame_idx < len(masks)
                        and masks[frame_idx] is not None else 0
                    ),
                ),
                reverse=True,
            )[:max(1, int(max_full_geometry_references))]
        raw_geometry[label] = estimate_geometry_series(
            label=label,
            semantic_label=instance_labels.get(label, label),
            masks=geometry_masks.get(label, []),
            mask_scores=geometry_scores.get(label),
            per_frame_depth=per_frame_depth,
            intrinsics=intrinsics,
            alignment=alignment,
            metric_estimator=metric_estimator,
            dynamic=False,
            seed_metrics=seed_object_metrics.get(label),
            full_geometry_frame_indices=geometry_references,
            temporal_states=temporal_objects.get(
                label, {},
            ).get("temporal_states", ()),
            aggregate=str(instance_identity.get(
                label, {},
            ).get("instance_kind", "object")) == "aggregate",
        )
        _apply_temporal_geometry_provenance(
            raw_geometry[label], temporal_objects.get(label),
        )

    requested_normalized = str(
        requested_manipulated_object or ""
    ).strip().lower()
    has_explicit_task = bool(str(task_instruction or "").strip())
    has_explicit_target = bool(requested_normalized)

    def requested_semantic_match(value: str) -> bool:
        semantic = str(value).strip().lower()
        return bool(
            requested_normalized
            and (
                semantic == requested_normalized
                or requested_normalized in semantic
                or semantic in requested_normalized
            )
        )

    expected_labels = list(dict.fromkeys(
        str(value).strip()
        for value in (expected_object_labels or ())
        if str(value).strip()
    ))
    task_words = _normalised_words(task_instruction)
    requested_words = _normalised_words(requested_manipulated_object)
    reference_task_words = _task_words_without_operated_target(
        task_instruction, requested_manipulated_object,
    )
    reference_task_instruction = " ".join(reference_task_words)
    expected_head_counts: Dict[str, int] = {}
    for label in expected_labels:
        words = _normalised_words(label)
        if words:
            expected_head_counts[words[-1]] = (
                expected_head_counts.get(words[-1], 0) + 1
            )
    required_instruction_labels = set()
    for label in expected_labels:
        words = _normalised_words(label)
        unique_head_match = bool(
            words
            and words[-1] in reference_task_words
            and expected_head_counts.get(words[-1], 0) == 1
        )
        if (
            _task_mentions_label(label, reference_task_instruction)
            or unique_head_match
        ):
            required_instruction_labels.add(label)
    if requested_words and task_words.count(requested_words[-1]) >= 2:
        # ``put a hollow cylinder through a cylinder`` mentions two objects
        # with the same head noun.  Once the operated identity consumes the
        # modified mention, the remaining expected same-head object is a
        # required reference even if its dataset label has an omitted modifier
        # such as ``tall wooden``.
        same_head_references = [
            label for label in expected_labels
            if _normalised_words(label)
            and _normalised_words(label)[-1] == requested_words[-1]
            and not requested_semantic_match(label)
        ]
        if len(same_head_references) == 1:
            required_instruction_labels.add(same_head_references[0])

    required_instruction_semantics = {
        " ".join(_normalised_words(label))
        for label in required_instruction_labels
    }

    def required_reference_match(value: str) -> bool:
        """Match one explicit, non-operated task reference exactly."""
        normalized = " ".join(_normalised_words(value))
        return bool(
            normalized
            and not requested_semantic_match(value)
            and normalized in required_instruction_semantics
        )

    def compatible_reference_duplicate(winner: str, loser: str) -> bool:
        """Whether two collided prompts can denote one task reference.

        A component prompt such as ``top drawer`` can be swallowed by a
        generic structural prompt such as ``gray drawer unit``.  The explicit
        task reference wins only when the two prompts share its physical head
        noun (or an existing semantic-alias family) and do not contradict in
        color.  This does not merge two task-mentioned objects.
        """
        if _semantic_colors_contradict(winner, loser):
            return False
        if _semantic_alias_compatible(winner, loser):
            return True
        winner_words = _normalised_words(winner)
        loser_words = set(_normalised_words(loser))
        if not winner_words:
            return False
        reference_head = winner_words[-1]
        structural_heads = set(CONTAINER_OBJECT_HINTS) | {
            "cabinet", "counter", "countertop", "shelf", "surface",
        }
        return bool(
            reference_head in structural_heads
            and reference_head in loser_words
        )

    discovered_semantics = [
        " ".join(_normalised_words(value))
        for value in instance_labels.values()
    ]
    missing_instruction_references = sorted(
        label for label in required_instruction_labels
        if not requested_semantic_match(label)
        and " ".join(_normalised_words(label)) not in discovered_semantics
    )

    unresolved_conflicted_labels = set()
    conflict_losers = set()
    formal_target_validation_for_conflicts = dict(
        motion_policy.get("manipulated_object_validation") or {}
    )
    for conflict in conflicts:
        if not conflict.get("fatal", True):
            continue
        first, second = conflict["labels"]
        first_semantic = instance_labels.get(first, first)
        second_semantic = instance_labels.get(second, second)
        first_score = float(
            instance_identity.get(first, {}).get("semantic_confidence", 0.0)
        )
        second_score = float(
            instance_identity.get(second, {}).get("semantic_confidence", 0.0)
        )
        requested_matches = [
            requested_semantic_match(first_semantic),
            requested_semantic_match(second_semantic),
        ]
        requested_winner = (
            first if requested_matches[0] else second
            if requested_matches[1] else None
        )
        formally_verified_requested_winner = bool(
            requested_winner is not None
            and formal_target_validation_for_conflicts.get("status")
            == "verified"
            and str(formal_target_validation_for_conflicts.get(
                "selected_instance_id") or ""
            ) == requested_winner
        )
        if (
            has_explicit_task
            and sum(requested_matches) == 1
            and (
                _semantic_alias_compatible(first_semantic, second_semantic)
                or formally_verified_requested_winner
            )
        ):
            winner, loser = (
                (first, second) if requested_matches[0] else (second, first)
            )
            loser_semantic = instance_labels.get(loser, loser)
            if not _task_mentions_label(loser_semantic, task_instruction):
                conflict["resolution"] = {
                    "status": (
                        "verified_requested_target_assignment"
                        if formally_verified_requested_winner
                        else "semantic_alias_to_requested_target"
                    ),
                    "winner": winner,
                    "loser": loser,
                    "explicit_target_required": True,
                }
                conflict_losers.add(loser)
                continue
        required_reference_matches = [
            required_reference_match(first_semantic),
            required_reference_match(second_semantic),
        ]
        if has_explicit_task and sum(required_reference_matches) == 1:
            winner, loser = (
                (first, second)
                if required_reference_matches[0] else (second, first)
            )
            winner_semantic = instance_labels.get(winner, winner)
            loser_semantic = instance_labels.get(loser, loser)
            exact_droid_visual_duplicate = bool(
                str(dataset_name).lower() == "droid"
                and int(conflict.get("common_frames") or 0)
                >= max(5, int(math.ceil(0.25 * n_frames)))
                and float(conflict.get("median_mask_iou") or 0.0) >= 0.93
                and float(instance_identity.get(winner, {}).get(
                    "semantic_confidence", 0.0,
                )) >= 0.50
            )
            if (
                not _task_mentions_label(loser_semantic, task_instruction)
                and (
                    compatible_reference_duplicate(
                        winner_semantic, loser_semantic,
                    )
                    or exact_droid_visual_duplicate
                )
                and float(instance_identity.get(winner, {}).get(
                    "semantic_confidence", 0.0,
                )) >= SEMANTIC_CONFLICT_MIN_WINNER_SCORE
            ):
                conflict["resolution"] = {
                    "status": (
                        "exact_mask_task_reference_assignment"
                        if exact_droid_visual_duplicate
                        and not compatible_reference_duplicate(
                            winner_semantic, loser_semantic,
                        )
                        else "explicit_task_reference_assignment"
                    ),
                    "winner": winner,
                    "loser": loser,
                    "explicit_reference_required": True,
                    "color_contradiction_advisory": bool(
                        exact_droid_visual_duplicate
                        and _semantic_colors_contradict(
                            winner_semantic, loser_semantic,
                        )
                    ),
                    "droid_exact_visual_duplicate": (
                        exact_droid_visual_duplicate
                    ),
                }
                conflict_losers.add(loser)
                continue
        if (
            first_semantic != second_semantic
            and not _semantic_colors_contradict(first_semantic, second_semantic)
            and max(first_score, second_score)
            >= SEMANTIC_CONFLICT_MIN_WINNER_SCORE
            and abs(first_score - second_score)
            >= SEMANTIC_CONFLICT_MIN_MARGIN
        ):
            winner, loser = (
                (first, second)
                if first_score > second_score else (second, first)
            )
            conflict["resolution"] = {
                "status": "semantic_score_assignment",
                "winner": winner,
                "loser": loser,
                "score_margin": round(abs(first_score - second_score), 4),
            }
            conflict_losers.add(loser)
        else:
            conflict["resolution"] = {"status": "unresolved"}
            unresolved_conflicted_labels.update((first, second))
    conflicted_labels = unresolved_conflicted_labels | conflict_losers

    # Once a duplicate track is quarantined, a collision against that loser is
    # no longer evidence of two physical objects.  Preserve the old identity
    # as audit provenance, but do not let it veto metric completion for the
    # verified winner.  Unresolved and retained collisions remain untouched.
    for temporal_info in temporal_objects.values():
        for state in temporal_info.get("temporal_states", ()):
            collision_instance = str(
                state.get("flow_collision_instance") or ""
            )
            if collision_instance not in conflict_losers:
                continue
            state["flow_collision_instance"] = None
            state["resolved_duplicate_collision_instance"] = (
                collision_instance
            )

    def requested_instance_match(instance_id: str) -> bool:
        semantic = instance_labels.get(instance_id, instance_id).lower()
        return bool(
            requested_normalized
            and (
                instance_id.lower() == requested_normalized
                or semantic == requested_normalized
                or requested_normalized in semantic
                or semantic in requested_normalized
            )
        )

    def task_mentions_unique_instance(instance_id: str) -> bool:
        semantic = instance_labels.get(instance_id, instance_id)
        if (
            explicit_multistage_task
            and droid_instruction_operates_label(semantic, task_instruction)
        ):
            return True
        if _task_mentions_label(semantic, task_instruction):
            return True
        semantic_words = _normalised_words(semantic)
        task_words_local = _normalised_words(task_instruction)
        if not semantic_words or semantic_words[-1] not in task_words_local:
            return False
        head = semantic_words[-1]
        return sum(
            bool(_normalised_words(label))
            and _normalised_words(label)[-1] == head
            for label in instance_labels.values()
        ) == 1

    def structural_manipulation_candidate(instance_id: str) -> bool:
        semantic = instance_labels.get(instance_id, instance_id).lower()
        explicitly_requested = requested_instance_match(instance_id)
        if explicitly_requested:
            return False
        named_support = bool(
            support_surface_name
            and (
                semantic == support_surface_name.lower()
                or semantic.split()[-1]
                == support_surface_name.lower().split()[-1]
            )
        )
        return named_support or any(
            hint in semantic for hint in STRUCTURAL_MANIPULATION_HINTS
        )

    structural_manipulation_excluded = sorted(
        instance_id for instance_id in raw_geometry
        if structural_manipulation_candidate(instance_id)
    )
    selection_geometry = {
        instance_id: frames
        for instance_id, frames in raw_geometry.items()
        if (
            float(instance_identity.get(
                instance_id, {},
            ).get("confidence", 1.0)) >= 0.5
            or (
                requested_instance_match(instance_id)
                and sum(item.valid for item in frames) >= 3
            )
        )
        and "persistent_robot_mask_overlap"
        not in instance_identity.get(instance_id, {}).get("flags", ())
        and instance_id not in conflicted_labels
        and not structural_manipulation_candidate(instance_id)
    }
    manipulated_object, manipulated_source, manipulated_evidence = _select_manipulated_object(
        requested_manipulated_object,
        selection_geometry,
        semantic_labels=instance_labels,
        eef_positions=eef_positions,
        gripper_states=gripper_states,
    )
    formal_target_validation = dict(
        motion_policy.get("manipulated_object_validation") or {}
    )
    formally_verified_target = str(
        formal_target_validation.get("selected_instance_id") or ""
    )
    if (
        formal_target_validation.get("status") == "verified"
        and formally_verified_target in raw_geometry
        and formally_verified_target not in conflicted_labels
        and requested_instance_match(formally_verified_target)
    ):
        # Recovery may add widely separated direct observations that reduce a
        # local flow heuristic below its mover threshold.  The formal target
        # validator has already combined semantics, contact, motion and colour
        # evidence; never discard that verified identity and later emit
        # ``manipulated_object_unknown`` merely because the secondary metric
        # selector abstained.  Geometry completeness remains independently
        # mandatory below.
        if str(manipulated_object) != formally_verified_target:
            manipulated_object = formally_verified_target
            manipulated_source = "formal_target_validation"
        manipulated_evidence = {
            **manipulated_evidence,
            "formal_target_validation": formal_target_validation,
        }
    temporal_dynamic = [
        instance_id for instance_id in temporal_manipulated
        if instance_id in raw_geometry
        and instance_id not in conflicted_labels
        and not structural_manipulation_candidate(instance_id)
    ]
    task_action_mismatch = None
    explicit_multistage_temporal: List[str] = []
    if temporal_dynamic:
        requested_temporal = next(
            (
                instance_id for instance_id in temporal_dynamic
                if requested_instance_match(instance_id)
            ),
            None,
        )
        requested_selection = bool(
            manipulated_object is not None
            and requested_instance_match(manipulated_object)
        )
        if requested_temporal is not None:
            manipulated_object = requested_temporal
            manipulated_source = "instruction+temporal_flow"
            explicit_multistage_temporal = [
                instance_id for instance_id in temporal_dynamic
                if instance_id != requested_temporal
                and task_mentions_unique_instance(instance_id)
            ] if explicit_multistage_task else []
            if explicit_multistage_temporal:
                # The primary target being dynamic must not short-circuit a
                # later explicit articulated action (for example place the
                # block, then close the drawer). Both identities have already
                # survived the temporal motion/contact selection; the formal
                # additional-object gate below still validates each one.
                manipulated_source = "instruction_multistage_temporal"
        elif requested_selection and has_explicit_target:
            explicit_multistage_temporal = [
                instance_id for instance_id in temporal_dynamic
                if task_mentions_unique_instance(instance_id)
            ] if explicit_multistage_task else []
            if explicit_multistage_temporal:
                # The requested object remains primary.  Independently moving
                # objects named by a second explicit action clause are retained
                # and validated below rather than mislabeled as mask drift.
                manipulated_source = "instruction_multistage_temporal"
            else:
                # A model-visible mover that disagrees with an explicit dataset
                # target is not silently substituted or ignored.  Keep the
                # target identity for diagnostics, but reject the episode
                # contract below.
                manipulated_source = "instruction_metric_target_mismatch"
                task_action_mismatch = {
                    "requested_target": requested_manipulated_object,
                    "requested_instance": manipulated_object,
                    "observed_temporal_candidates": list(temporal_dynamic),
                }
        elif not has_explicit_task:
            manipulated_object = temporal_dynamic[0]
            manipulated_source = "temporal_flow"
            if requested_selection:
                manipulated_evidence = {
                    **manipulated_evidence,
                    "empty_task_object_list_overridden": True,
                    "object_list_candidate": requested_manipulated_object,
                }
        elif requested_selection:
            # A unique instruction target with metric observations is stronger
            # than mask motion from another object, which is frequently caused
            # by robot occlusion or segmentation drift.  Keep other verified
            # temporal movers in the multi-object list, but never replace the
            # operated target merely because its own mask was briefly hidden.
            manipulated_source = "instruction_metric_target"
        manipulated_evidence = {
            **manipulated_evidence,
            "temporal_candidates": temporal_dynamic,
            "dataset": dataset_name,
        }
    if task_action_mismatch is not None:
        motion_policy["task_action_mismatch"] = task_action_mismatch
    if str(dataset_name or "").strip().lower() == "fractal":
        # Fractal can contain two or three operated objects, but an unrelated
        # static object crossed by the Google robot must not become a second
        # action merely because its mask boundary and a few flow points move.
        # Keep explicitly named multi-stage movers.  An unmentioned additional
        # mover must independently pass sustained flow, mask motion, contact,
        # and robot-contamination gates; very large displacement can override
        # only the contamination gate, not the other evidence channels.
        additional_motion_diagnostics = []
        retained_temporal_dynamic = []
        for instance_id in temporal_dynamic:
            if str(instance_id) == str(manipulated_object):
                retained_temporal_dynamic.append(instance_id)
                continue
            evidence = dict(
                temporal_objects.get(instance_id, {}).get(
                    "motion_evidence", {},
                )
            )
            explicitly_named_multistage = bool(
                explicit_multistage_task
                and task_mentions_unique_instance(instance_id)
            )
            sustained_frames = int(evidence.get("flow_sustained_frames", 0))
            flow_total = float(
                evidence.get("flow_total_diagonal_ratio", 0.0) or 0.0
            )
            mask_motion_frames = int(
                evidence.get("mask_motion_frames", 0)
            )
            contact_frames = int(evidence.get(
                "eef_boundary_interaction_frames",
                evidence.get("eef_interaction_frames", 0),
            ))
            robot_overlap = float(
                evidence.get("robot_overlap_max", 0.0) or 0.0
            )
            sustained_flow = bool(
                sustained_frames >= max(3, int(math.ceil(0.06 * n_frames)))
                and flow_total >= 0.025
            )
            mask_motion = mask_motion_frames >= 3
            contact = contact_frames >= 2
            robot_clean = bool(
                robot_overlap <= 0.55 or flow_total >= 0.06
            )
            independently_verified = bool(
                not evidence
                or (
                    evidence.get("raw_moving")
                    and sustained_flow
                    and mask_motion
                    and contact
                    and robot_clean
                )
            )
            retained = bool(
                explicitly_named_multistage or independently_verified
            )
            if retained:
                retained_temporal_dynamic.append(instance_id)
            additional_motion_diagnostics.append({
                "instance_id": instance_id,
                "retained": retained,
                "explicitly_named_multistage": explicitly_named_multistage,
                "independently_verified": independently_verified,
                "flow_sustained_frames": sustained_frames,
                "flow_total_diagonal_ratio": round(flow_total, 5),
                "mask_motion_frames": mask_motion_frames,
                "eef_boundary_interaction_frames": contact_frames,
                "robot_overlap_max": round(robot_overlap, 4),
            })
        manipulated_objects = list(dict.fromkeys(
            retained_temporal_dynamic
            or ([manipulated_object] if manipulated_object is not None else [])
        ))
        if (
            manipulated_object is not None
            and manipulated_object not in manipulated_objects
        ):
            manipulated_objects.insert(0, manipulated_object)
        elif manipulated_object in manipulated_objects:
            manipulated_objects.remove(manipulated_object)
            manipulated_objects.insert(0, manipulated_object)
        selected_set = set(manipulated_objects)
        active_object_segments = [
            {
                **segment,
                "passive_instance_ids": [
                    instance_id
                    for instance_id in segment.get(
                        "passive_instance_ids", (),
                    )
                    if str(instance_id) in selected_set
                ],
            }
            for segment in active_object_segments
            if (
                segment.get("primary_instance_id") is None
                or str(segment.get("primary_instance_id")) in selected_set
            )
        ]
        motion_policy["fractal_additional_motion_filter"] = {
            "enabled": True,
            "maximum_operated_objects": 3,
            "additional_candidates": additional_motion_diagnostics,
        }
    elif explicit_multistage_temporal:
        manipulated_objects = list(dict.fromkeys([
            manipulated_object,
            *explicit_multistage_temporal,
        ]))[:3]
        manipulated_objects = [
            instance_id for instance_id in manipulated_objects
            if instance_id is not None
        ]
        manipulated_set_for_segments = set(manipulated_objects)
        active_object_segments = [
            segment for segment in active_object_segments
            if str(segment.get("primary_instance_id"))
            in manipulated_set_for_segments
        ]
        motion_policy["explicit_multistage_task"] = {
            "enabled": True,
            "maximum_operated_objects": 3,
            "requested_instance": manipulated_object,
            "additional_temporal_instances": list(
                explicit_multistage_temporal,
            ),
        }
        motion_policy["maximum_episode_dynamic_objects"] = 3
    else:
        # Bridge/DROID episodes have one operated object by contract.  An
        # unrelated temporal mover is usually robot occlusion or mask drift;
        # retaining both creates a false multi-object action.  Fractal keeps
        # the explicit 2--3 object allowance above.
        manipulated_objects = (
            [manipulated_object] if manipulated_object is not None else []
        )
        active_object_segments = [
            segment for segment in active_object_segments
            if str(segment.get("primary_instance_id")) == manipulated_object
        ]
    manipulated_set = set(manipulated_objects)
    normalized_gripper_open = None
    if gripper_states is not None:
        gripper_values = np.asarray(gripper_states, dtype=np.float64).reshape(-1)
        normalized_gripper_open = (
            1.0 - gripper_values
            if str(dataset_name or "").strip().lower() == "fractal"
            else gripper_values
        )
        normalized_gripper_open = np.clip(
            normalized_gripper_open, 0.0, 1.0,
        )
    for dynamic_instance in manipulated_objects:
        semantic_label = instance_labels.get(
            dynamic_instance, dynamic_instance,
        )
        instance_kind = str(instance_identity.get(
            dynamic_instance, {},
        ).get("instance_kind", "object"))
        action_class = classify_manipulation_action(
            semantic_label,
            task_instruction,
            instance_kind=instance_kind,
        )
        if not (
            precomputed_frame_geometry is not None
            and dynamic_instance in precomputed_frame_geometry
        ):
            raw_geometry[dynamic_instance] = estimate_geometry_series(
                label=dynamic_instance,
                semantic_label=semantic_label,
                masks=geometry_masks.get(dynamic_instance, []),
                mask_scores=geometry_scores.get(dynamic_instance),
                per_frame_depth=per_frame_depth,
                intrinsics=intrinsics,
                alignment=alignment,
                metric_estimator=metric_estimator,
                dynamic=True,
                seed_metrics=seed_object_metrics.get(dynamic_instance),
                full_geometry_frame_indices=dynamic_full_geometry_frame_indices,
                base_geometry=raw_geometry[dynamic_instance],
                temporal_states=temporal_objects.get(
                    dynamic_instance, {},
                ).get("temporal_states", ()),
                aggregate=instance_kind == "aggregate",
            )
            _apply_temporal_geometry_provenance(
                raw_geometry[dynamic_instance],
                temporal_objects.get(dynamic_instance),
            )
        raw_geometry[dynamic_instance] = clean_dynamic_geometry(
            raw_geometry[dynamic_instance],
            eef_positions=eef_positions,
            eef_quaternions=eef_quaternions,
            gripper_states=gripper_states,
            gripper_open_fraction=normalized_gripper_open,
            temporal_states=temporal_objects.get(
                dynamic_instance, {},
            ).get("temporal_states", ()),
            allow_rigid_eef_prediction=(
                instance_kind != "aggregate"
                and action_class not in {"articulated", "deformable"}
            ),
            articulation_model=(
                "prismatic_drawer"
                if action_class == "articulated"
                and "drawer" in _normalised_words(semantic_label)
                and any(
                    word in {
                        "open", "opening", "close", "closing", "closed",
                        "shut", "pull", "pulling", "push", "pushing",
                        "slide", "sliding",
                    }
                    for word in _normalised_words(task_instruction)
                )
                else "stationary_control"
                if action_class == "articulated"
                and any(
                    word in {"switch", "button", "toggle"}
                    for word in _normalised_words(semantic_label)
                )
                else None
            ),
            enforce_manipulator_workspace=(
                str(dataset_name or "").strip().lower() == "droid"
            ),
            operated_semantic_label=semantic_label,
        )

    # A reviewed articulated assembly (for example a door paired with an
    # operated handle) is one moving kinematic system with the named target,
    # not an unrelated second manipulated object.  Preserve one primary
    # operated-object contract while retaining per-frame parent geometry.
    articulated_parent_set = {
        instance_id for instance_id in labels
        if instance_id not in manipulated_set
        and {
            "articulated_part_parent_semantic_routing",
            "articulated_parent_contains_operated_part",
        } & set(instance_identity.get(instance_id, {}).get("flags", ()))
    }
    for parent_instance in sorted(articulated_parent_set):
        semantic_label = instance_labels.get(parent_instance, parent_instance)
        instance_kind = str(instance_identity.get(
            parent_instance, {},
        ).get("instance_kind", "object"))
        if not (
            precomputed_frame_geometry is not None
            and parent_instance in precomputed_frame_geometry
        ):
            raw_geometry[parent_instance] = estimate_geometry_series(
                label=parent_instance,
                semantic_label=semantic_label,
                masks=geometry_masks.get(parent_instance, []),
                mask_scores=geometry_scores.get(parent_instance),
                per_frame_depth=per_frame_depth,
                intrinsics=intrinsics,
                alignment=alignment,
                metric_estimator=metric_estimator,
                dynamic=True,
                seed_metrics=seed_object_metrics.get(parent_instance),
                full_geometry_frame_indices=dynamic_full_geometry_frame_indices,
                base_geometry=raw_geometry[parent_instance],
                temporal_states=temporal_objects.get(
                    parent_instance, {},
                ).get("temporal_states", ()),
                aggregate=instance_kind == "aggregate",
            )
            _apply_temporal_geometry_provenance(
                raw_geometry[parent_instance],
                temporal_objects.get(parent_instance),
            )
        raw_geometry[parent_instance] = clean_dynamic_geometry(
            raw_geometry[parent_instance],
            # A mounted parent is not rigidly attached to the gripper.  Use
            # only its own cross-validated GT-depth trajectory.
            eef_positions=None,
            eef_quaternions=None,
            gripper_states=gripper_states,
            gripper_open_fraction=normalized_gripper_open,
            temporal_states=temporal_objects.get(
                parent_instance, {},
            ).get("temporal_states", ()),
            allow_rigid_eef_prediction=False,
            articulation_model=None,
            enforce_manipulator_workspace=False,
            operated_semantic_label=semantic_label,
        )
    if articulated_parent_set:
        motion_policy["articulated_parent_instances"] = sorted(
            articulated_parent_set
        )

    semantic_counts_all: Dict[str, int] = {}
    semantic_head_counts: Dict[str, int] = {}
    for instance_id in labels:
        semantic = instance_labels.get(instance_id, instance_id)
        semantic_counts_all[semantic] = semantic_counts_all.get(semantic, 0) + 1
        semantic_words = _normalised_words(semantic)
        if semantic_words:
            head = semantic_words[-1]
            semantic_head_counts[head] = semantic_head_counts.get(head, 0) + 1

    candidate_nodes = []
    same_label_nonoperated_candidates = set()
    for instance_id in labels:
        semantic_label = instance_labels.get(instance_id, instance_id)
        normalized_label = semantic_label.lower()
        if instance_id in manipulated_set:
            role = "manipulated_object"
        elif instance_id in articulated_parent_set:
            role = "articulated_parent"
        elif support_surface_name and (
            normalized_label == support_surface_name.lower()
            or normalized_label.split()[-1] == support_surface_name.lower().split()[-1]
        ):
            role = "support_surface"
        elif any(hint in normalized_label for hint in BACKGROUND_OBJECT_HINTS):
            role = "background_structure"
        else:
            role = "static_object"
        matching_task_instruction = (
            task_instruction
            if instance_id in manipulated_set else reference_task_instruction
        )
        matching_task_words = set(
            task_words
            if instance_id in manipulated_set else reference_task_words
        )
        mentioned_in_task = bool(
            _task_mentions_label(semantic_label, matching_task_instruction)
            and semantic_counts_all.get(semantic_label, 0) == 1
        )
        semantic_words = _normalised_words(semantic_label)
        unique_instruction_head_match = bool(
            has_explicit_task
            and semantic_words
            and semantic_words[-1] in matching_task_words
            and semantic_head_counts.get(semantic_words[-1], 0) == 1
        )
        instruction_reference_match = bool(
            mentioned_in_task or unique_instruction_head_match
        )
        same_label_nonoperated = bool(
            instance_id not in manipulated_set
            and requested_instance_match(instance_id)
        )
        if same_label_nonoperated:
            same_label_nonoperated_candidates.add(instance_id)
        relation_eligible = bool(
            (role != "background_structure" or mentioned_in_task)
            and not same_label_nonoperated
        )
        identity_info = instance_identity.get(instance_id, {})
        effective_identity_confidence = float(
            identity_info.get("confidence", 1.0)
        )
        effective_identity_flags = list(identity_info.get("flags", ()))
        independent_metric_frames = sum(
            item.valid and item.center_base is not None
            for item in raw_geometry[instance_id]
        )
        direct_metric_frames = sum(
            item.valid
            and item.center_base is not None
            and str(item.source) in {
                "per_frame_obb",
                "aggregate_component_obb",
                "droid_gt_depth_fused_fixed_views",
                "droid_gt_depth_single_fixed_view",
            }
            for item in raw_geometry[instance_id]
        )
        empty_task_operated_recovery = bool(
            not str(task_instruction or "").strip()
            and requested_instance_match(instance_id)
            and instance_id in temporal_dynamic
            and direct_metric_frames >= 3
        )
        instruction_metric_identity_recovery = bool(
            has_explicit_task
            and instruction_reference_match
            and float(identity_info.get("semantic_confidence", 0.0)) < 0.60
            and effective_identity_confidence >= 0.15
            and direct_metric_frames >= max(
                5, int(math.ceil(0.10 * n_frames)),
            )
            and independent_metric_frames == n_frames
        )
        reviewed_formal_overlap_recovery = bool(
            instance_id == formally_verified_target
            and formal_target_validation.get("status") == "verified"
            and requested_instance_match(instance_id)
            and {
                "robointer_human_reviewed_sam2_direct_mask",
                "identity_bound_robointer_box_plus_droid_gt_depth",
            }.issubset(set(effective_identity_flags))
            and direct_metric_frames >= 3
        )
        operated_overlap_recovered = bool(
            instance_id in manipulated_set
            and mentioned_in_task
            and float(identity_info.get("semantic_confidence", 0.0)) >= 0.85
            and independent_metric_frames >= max(
                3,
                (
                    3
                    if reviewed_formal_overlap_recovery
                    else int(math.ceil(0.60 * n_frames))
                ),
            )
            and instance_id not in conflicted_labels
            and "persistent_robot_mask_overlap" in effective_identity_flags
            and (
                instance_id in temporal_dynamic
                or reviewed_formal_overlap_recovery
            )
        )
        operated_identity_recovered = bool(
            instance_id in manipulated_set
            and effective_identity_confidence < 0.5
            and (
                float(identity_info.get("semantic_confidence", 0.0)) >= 0.58
                or empty_task_operated_recovery
                or instruction_metric_identity_recovery
            )
            and independent_metric_frames >= 3
            and instance_id not in conflicted_labels
            and (
                "persistent_robot_mask_overlap" not in effective_identity_flags
                or operated_overlap_recovered
            )
            and (
                mentioned_in_task
                or
                requested_instance_match(instance_id)
                or instance_id in temporal_dynamic
            )
        )
        reference_identity_recovered = bool(
            instance_id not in manipulated_set
            and instruction_reference_match
            and effective_identity_confidence < 0.5
            and (
                float(identity_info.get("semantic_confidence", 0.0)) >= 0.60
                or instruction_metric_identity_recovery
            )
            and independent_metric_frames >= 3
            and instance_id not in conflicted_labels
            and "persistent_robot_mask_overlap" not in effective_identity_flags
        )
        if operated_identity_recovered or reference_identity_recovered:
            # A unique instruction target plus metric observations and temporal
            # manipulation evidence is stronger than raw mask coverage alone.
            # Lift only to the publishable floor, never to trusted confidence.
            effective_identity_confidence = 0.55
            if operated_overlap_recovered:
                effective_identity_flags = [
                    flag for flag in effective_identity_flags
                    if flag != "persistent_robot_mask_overlap"
                ]
                effective_identity_flags.append(
                    "instruction_operated_robot_overlap_recovered"
                )
            effective_identity_flags.append(
                (
                    "instruction_metric_identity_recovered"
                    if instruction_metric_identity_recovery
                    else "instruction_temporal_identity_recovered"
                    if operated_identity_recovered
                    else "instruction_reference_identity_recovered"
                )
            )
        node = _aggregate_node(
            instance_id,
            semantic_label,
            display_names.get(instance_id, semantic_label),
            role,
            raw_geometry[instance_id],
            conflicted=instance_id in conflicted_labels,
            n_frames=n_frames,
            relation_eligible=relation_eligible,
            identity_confidence=effective_identity_confidence,
            semantic_confidence=float(
                identity_info.get("semantic_confidence", 1.0),
            ),
            identity_flags=effective_identity_flags,
            reference_frame_indices=identity_info.get(
                "reference_frame_indices", (),
            ),
            first_visible_frame=identity_info.get("first_visible_frame"),
            last_visible_frame=identity_info.get("last_visible_frame"),
            display_index=identity_info.get("display_index"),
            temporal_info=temporal_objects.get(instance_id),
            instance_kind=str(identity_info.get("instance_kind", "object")),
            aggregate_component_counts=identity_info.get(
                "aggregate_component_counts", (),
            ),
        )
        if instance_id in manipulated_set:
            node.required_for_instruction = True
            node.instruction_role = "operated"
            node.retention_reasons.append("verified_manipulated_object")
        elif instruction_reference_match:
            node.required_for_instruction = True
            node.instruction_role = "reference"
            node.relation_eligible = True
            node.retention_reasons.append(
                "task_mentioned_unique_reference"
                if mentioned_in_task else
                "task_unique_head_reference"
            )
        else:
            node.instruction_role = "context"
            node.retention_reasons.append("reliable_context_if_metric_complete")
        candidate_nodes.append(node)

    candidate_dynamic = [
        node for node in candidate_nodes if node.label in manipulated_set
    ]
    for node in candidate_nodes:
        if (
            node.label in manipulated_set
            or node.required_for_instruction
            or node.label in same_label_nonoperated_candidates
        ):
            continue
        if any(
            _node_relation_transition(dynamic, node)
            for dynamic in candidate_dynamic
        ):
            node.required_for_instruction = True
            node.instruction_role = "reference"
            node.relation_eligible = True
            node.retention_reasons = ["verified_relation_state_transition"]

    nodes: List[HybridObjectNode] = []
    discarded_instances: List[Dict[str, Any]] = []
    for node in candidate_nodes:
        if node.required_for_instruction or node.relation_ready:
            nodes.append(node)
            continue
        if node.label in same_label_nonoperated_candidates:
            reason = "same_label_nonoperated_candidate"
        elif not node.relation_eligible:
            reason = "irrelevant_background_or_structure"
        elif node.geometry_status != "valid" or node.center_base is None:
            reason = "optional_metric_geometry_unavailable"
        elif node.identity_confidence < 0.5:
            reason = "optional_identity_unreliable"
        else:
            reason = "optional_relation_unavailable"
        discarded_instances.append({
            "instance_id": node.label,
            "label": node.semantic_label or node.label,
            "role": node.role,
            "reason": reason,
        })

    node_by_label = {node.label: node for node in nodes}
    retained_node_ids = set(node_by_label)
    discarded_occlusion_edges = [
        edge for edge in occlusion_edges
        if str(edge.get("source")) not in retained_node_ids
        or str(edge.get("target")) not in retained_node_ids
    ]
    occlusion_edges = [
        edge for edge in occlusion_edges
        if str(edge.get("source")) in retained_node_ids
        and str(edge.get("target")) in retained_node_ids
    ]
    if discarded_occlusion_edges:
        motion_policy["discarded_non_graph_occlusion_edges"] = [
            {
                "source": edge.get("source"),
                "target": edge.get("target"),
                "reason": "occlusion_endpoint_not_retained",
            }
            for edge in discarded_occlusion_edges
        ]
    # Keep categorical occlusion evidence without leaving references to an
    # object that is absent from the published graph.
    for node in nodes:
        for state in node.temporal_states:
            occluders = [str(value) for value in state.get("occluded_by", ())]
            retained = [
                value for value in occluders if value in retained_node_ids
            ]
            non_graph = [
                str(value) for value in state.get("non_graph_occluders", ())
            ]
            non_graph.extend(
                value for value in occluders if value not in retained_node_ids
            )
            state["occluded_by"] = list(dict.fromkeys(retained))
            state["non_graph_occluders"] = list(dict.fromkeys(non_graph))
    quality_status = getattr(alignment, "quality_status", "unknown")
    calibration_factor = {"ok": 1.0, "weak": 0.5, "invalid": 0.2}.get(quality_status, 0.3)
    multiplicity_unverified = sorted(
        semantic
        for semantic, count in semantic_counts_all.items()
        if count > 1
    )
    relation_factor = (
        calibration_factor * 0.4
        if multiplicity_unverified else calibration_factor
    )
    static_nodes = [
        node for node in nodes
        if node.role not in {"manipulated_object", "articulated_parent"}
        and node.relation_ready
    ]
    static_edges = []
    for source, target in combinations(static_nodes, 2):
        static_edges.append({
            "source": source.label,
            "target": target.label,
            **_relation_sample(
                source, target, calibration_factor=relation_factor,
                # Semantic multiplicity is observable but not independently
                # verified without an appearance model, so keep measurements
                # while withholding trusted relation labels.
            ),
        })

    dynamic_edges = []
    dynamic_nodes = [
        node_by_label[instance_id]
        for instance_id in manipulated_objects
        if instance_id in node_by_label
    ]
    dynamic_node = node_by_label.get(manipulated_object) if manipulated_object else None
    target_validation = dict(
        motion_policy.get("manipulated_object_validation") or {}
    )
    target_validation.setdefault(
        "version", MANIPULATED_OBJECT_VALIDATION_VERSION,
    )
    target_validation["requested_label"] = requested_manipulated_object
    target_validation["selected_instance_ids"] = list(manipulated_objects)
    validation_negative_flags = list(
        target_validation.get("negative_flags") or ()
    )
    validation_selected = target_validation.get("selected_instance_id")
    if not has_explicit_task:
        validation_negative_flags.append("missing_task_instruction")
    if not has_explicit_target:
        validation_negative_flags.append("missing_interaction_target")
    if target_validation.get("status") != "verified":
        validation_negative_flags.append(
            str(target_validation.get("reason") or "target_validation_unavailable")
        )
    if (
        manipulated_object is not None
        and validation_selected is not None
        and str(validation_selected) != str(manipulated_object)
    ):
        validation_negative_flags.append("validated_target_selection_mismatch")
    additional_validation = []
    for instance_id in manipulated_objects:
        if str(instance_id) == str(manipulated_object):
            continue
        motion = dict(
            temporal_objects.get(instance_id, {}).get("motion_evidence", {})
        )
        contact = int(motion.get(
            "eef_boundary_interaction_frames",
            motion.get("eef_interaction_frames", 0),
        )) >= 2
        behaviour = bool(
            motion.get("raw_moving")
            or motion.get("raw_deforming")
            or motion.get("articulated_moving")
        )
        verified = bool(contact and behaviour)
        additional_validation.append({
            "instance_id": instance_id,
            "verified": verified,
            "positive_channels": [
                name for name, value in (
                    ("eef_boundary_contact", contact),
                    ("temporal_motion", behaviour),
                ) if value
            ],
        })
        if not verified:
            validation_negative_flags.append(
                f"additional_manipulated_object_unverified:{instance_id}"
            )
    if additional_validation:
        target_validation["additional_selected_objects"] = additional_validation
    target_validation["negative_flags"] = list(dict.fromkeys(
        validation_negative_flags
    ))
    target_validation["status"] = (
        "verified" if not target_validation["negative_flags"] else "rejected"
    )
    motion_policy["manipulated_object_validation"] = target_validation
    for current_dynamic in dynamic_nodes:
        relation_targets = [
            node for node in nodes
            if node.label != current_dynamic.label and node.relation_ready
        ]
        temporal_by_frame = {
            int(state.get("frame_idx", index)): state
            for index, state in enumerate(current_dynamic.temporal_states)
        }
        for target in relation_targets:
            target_geometry_by_frame = {
                int(item.frame_idx): item
                for item in (target.frame_geometry or ())
            } if target.role == "articulated_parent" else {}
            samples = []
            for geometry in current_dynamic.frame_geometry or []:
                sample = _relation_sample(
                    current_dynamic,
                    target,
                    source_center=geometry.center_base if geometry.valid else None,
                    source_confidence=geometry.confidence,
                    target_geometry=(
                        target_geometry_by_frame.get(int(geometry.frame_idx))
                        if target.role == "articulated_parent" else None
                    ),
                    frame_idx=geometry.frame_idx,
                    calibration_factor=relation_factor,
                )
                if not geometry.valid:
                    sample["valid"] = False
                    sample["trusted"] = False
                    sample["delta_xyz_m"] = None
                    sample["center_distance_m"] = None
                    sample["axis_relations"] = None
                    sample["inverse_axis_relations"] = None
                    sample["relations"] = []
                    sample["inverse_relations"] = []
                    sample["surface_gap_m"] = None
                    sample["abstained_axes"] = ["x", "y", "z"]
                    sample["confidence"] = 0.0
                    sample["reasons"] = sorted(set(
                        sample.get("reasons", [])
                        + ["dynamic_geometry_invalid"]
                        + geometry.quality_flags
                    ))
                sample["active_source"] = (
                    temporal_by_frame.get(geometry.frame_idx, {}).get(
                        "interaction_state"
                    ) == "actively_manipulated"
                )
                samples.append(sample)
            _apply_dynamic_container_events(samples, current_dynamic, target)
            if allow_image_space_relation_fallback:
                _apply_image_space_container_events(
                    samples, current_dynamic, target,
                )
            dynamic_edges.append({
                "source": current_dynamic.label,
                "target": target.label,
                "delta_definition": "source - target",
                "samples": samples,
                "segments": _compress_relation_segments(samples),
            })

    snapshots = {"initial": None, "final": None}
    if dynamic_node is not None:
        snapshot_targets = [
            node for node in nodes
            if node.label != dynamic_node.label and node.relation_ready
        ]
        snapshots = {
            "initial": _endpoint_snapshot(
                dynamic_node, snapshot_targets, start=True,
                calibration_factor=relation_factor,
            ),
            "final": _endpoint_snapshot(
                dynamic_node, snapshot_targets, start=False,
                calibration_factor=relation_factor,
            ),
        }

    deformation_events: List[Dict[str, Any]] = []
    deformation_required: List[str] = []
    for node in dynamic_nodes:
        if (
            node.shape_mode == "deformable_observed"
            and node.motion_evidence.get("raw_deforming") is True
        ):
            deformation_required.append(node.label)
            deformation_events.extend(_build_deformation_events(
                node,
                geometry_masks.get(node.label, ()),
                per_frame_depth,
                intrinsics,
                alignment,
            ))

    fatal_reasons: List[str] = []
    calibration_publishable, calibration_failures = (
        _calibration_publishability(alignment)
    )
    if not calibration_publishable:
        fatal_reasons.extend(calibration_failures)
    if manipulated_object is None or not manipulated_objects:
        fatal_reasons.append("manipulated_object_unknown")
    if not has_explicit_task:
        fatal_reasons.append("missing_task_instruction")
    if not has_explicit_target:
        fatal_reasons.append("missing_interaction_target")
    target_validation_verified = target_validation.get("status") == "verified"
    if not target_validation_verified:
        # Missing formal inputs already have their own fatal contract reasons.
        # Do not turn a positive temporal diagnostic such as
        # ``target_behavior_verified`` into a fabricated validation failure
        # merely because the input contract made the final status rejected.
        input_contract_flags = {
            "missing_task_instruction", "missing_interaction_target",
        }
        evidence_failure_flags = [
            str(value).strip()
            for value in target_validation.get("negative_flags") or ()
            if str(value).strip()
            and str(value).strip() not in input_contract_flags
        ]
        all_validation_flags = [
            str(value).strip()
            for value in target_validation.get("negative_flags") or ()
            if str(value).strip()
        ]
        if evidence_failure_flags or not all_validation_flags:
            failure_code = str(
                motion_policy.get("manipulated_object_recovery", {}).get(
                    "failure_code", ""
                )
            ).strip()
            validation_reason = str(
                target_validation.get("reason") or ""
            ).strip()
            if validation_reason.endswith("_verified"):
                validation_reason = "target_validation_status_inconsistent"
            failure_detail = (
                evidence_failure_flags[0]
                if evidence_failure_flags
                else failure_code
                or validation_reason
                or "target_behavior_unverified"
            )
            fatal_reasons.append(
                "manipulated_object_validation_failed:"
                + failure_detail
            )
    if task_action_mismatch is not None:
        fatal_reasons.append(
            "task_action_mismatch:requested="
            + str(task_action_mismatch["requested_target"])
            + ":observed="
            + ",".join(task_action_mismatch["observed_temporal_candidates"])
        )
    fatal_reasons.extend(
        "required_instruction_reference_missing:"
        + "_".join(_normalised_words(label))
        for label in missing_instruction_references
    )
    localized_deformation_ids = {
        str(event.get("instance_id")) for event in deformation_events
    }
    for instance_id in deformation_required:
        if instance_id not in localized_deformation_ids:
            fatal_reasons.append(
                f"deformation_region_localization_failed:{instance_id}"
            )
    for node in nodes:
        if node.required_for_instruction and not node.relation_ready:
            fatal_reasons.append(
                f"required_instance_metric_unavailable:{node.label}"
            )
    for node in dynamic_nodes:
        frames = list(node.frame_geometry or ())
        invalid_frames = [
            item.frame_idx for item in frames
            if not item.valid or item.center_base is None
            or not np.isfinite(np.asarray(item.center_base)).all()
        ]
        if len(frames) != n_frames:
            fatal_reasons.append(
                f"manipulated_geometry_frame_count:{node.label}:"
                f"{len(frames)}/{n_frames}"
            )
        if invalid_frames:
            fatal_reasons.append(
                f"manipulated_geometry_incomplete:{node.label}:"
                + ",".join(str(value) for value in invalid_frames[:12])
            )
    for edge in static_edges:
        if not edge.get("valid") or edge.get("center_distance_m") is None:
            fatal_reasons.append(
                f"static_metric_relation_incomplete:{edge.get('source')}:"
                f"{edge.get('target')}"
            )
    for edge in dynamic_edges:
        samples = list(edge.get("samples") or ())
        bad_frames = [
            int(sample.get("frame_idx", -1)) for sample in samples
            if not sample.get("valid")
            or sample.get("center_distance_m") is None
        ]
        if len(samples) != n_frames or bad_frames:
            fatal_reasons.append(
                f"dynamic_metric_relation_incomplete:{edge.get('source')}:"
                f"{edge.get('target')}"
            )

    if len(nodes) > 1:
        adjacency = {node.label: set() for node in nodes}
        for edge in [*static_edges, *dynamic_edges]:
            source, target = edge.get("source"), edge.get("target")
            if source in adjacency and target in adjacency:
                adjacency[source].add(target)
                adjacency[target].add(source)
        start = nodes[0].label
        reached = {start}
        frontier = [start]
        while frontier:
            current = frontier.pop()
            for neighbor in adjacency[current] - reached:
                reached.add(neighbor)
                frontier.append(neighbor)
        if len(reached) != len(nodes):
            fatal_reasons.append("retained_metric_graph_disconnected")

    graph_reasons = []
    if quality_status != "ok":
        graph_reasons.append(f"calibration_{quality_status}")
    if manipulated_object is None:
        graph_reasons.append("manipulated_object_unknown")
    if dynamic_node is not None and dynamic_node.observation_ratio < 0.30:
        graph_reasons.append("dynamic_object_low_coverage")
    if dynamic_node is not None and dynamic_node.interaction_evidence == "unverified":
        # This is the legacy metric-centroid displacement heuristic.  Keep it
        # as an audit/quality warning, but never let it veto the independent
        # v4 validator after camera-compensated flow/contact/shape evidence has
        # already verified the requested target.  It remains fatal when the
        # v4 evidence itself is not verified.
        if target_validation_verified:
            graph_reasons.append("legacy_metric_interaction_weak")
        else:
            graph_reasons.append("dynamic_object_interaction_unverified")
            if target_validation.get("action_class") != "articulated":
                fatal_reasons.append("dynamic_object_interaction_unverified")
    if manipulated_object in conflicted_labels:
        graph_reasons.append("dynamic_object_identity_conflict")
    elif unresolved_conflicted_labels:
        graph_reasons.append("identity_conflicts_unresolved")
    if multiplicity_unverified:
        graph_reasons.append(
            "same_label_multiplicity_unverified:"
            + ",".join(multiplicity_unverified)
        )
    if manipulated_evidence.get("ambiguous"):
        # The legacy metric-only selector cannot distinguish two same-label
        # objects with similar geometry.  Do not carry that stale ambiguity
        # into a successful graph after the independent v4 temporal validator
        # has selected one candidate.  The raw selector evidence remains in
        # metadata for auditability.
        if target_validation.get("status") != "verified":
            graph_reasons.append("manipulated_instance_ambiguous")
    limited_identity = sorted(
        node.label for node in nodes
        if node.relation_eligible
        and "single_reference_identity" in node.identity_flags
    )
    if limited_identity:
        graph_reasons.append(
            "identity_evidence_limited:" + ",".join(limited_identity)
        )
    relation_blocked = [
        node.label for node in nodes
        if (
            node.role != "manipulated_object"
            and node.relation_eligible
            and not node.relation_ready
        )
    ]
    if relation_blocked:
        graph_reasons.append(
            "static_geometry_not_relation_ready:" + ",".join(relation_blocked)
        )
    trusted = not graph_reasons
    graph_confidence = relation_factor
    if dynamic_node is not None:
        graph_confidence *= dynamic_node.confidence
    quality = {
        "trusted": bool(trusted),
        "approximate": not trusted,
        "confidence": round(float(np.clip(graph_confidence, 0.0, 1.0)), 4),
        "calibration_status": quality_status,
        "reasons": graph_reasons,
        "fatal_reasons": list(dict.fromkeys(fatal_reasons)),
    }
    return HybridSceneGraph(
        n_frames=n_frames,
        manipulated_object=manipulated_object,
        manipulated_object_source=manipulated_source,
        nodes=nodes,
        static_edges=static_edges,
        dynamic_edges=dynamic_edges,
        snapshots=snapshots,
        identity_conflicts=conflicts,
        quality=quality,
        graph_mode="metric_3d",
        manipulated_objects=manipulated_objects,
        active_object_segments=active_object_segments,
        occlusion_edges=occlusion_edges,
        motion_policy=motion_policy,
        discarded_instances=discarded_instances,
        deformation_events=deformation_events,
        manipulated_object_validation=target_validation,
        fatal_reasons=list(dict.fromkeys(fatal_reasons)),
        metadata={
            "task_instruction": task_instruction,
            "support_surface": support_surface_name,
            "tracking_source": tracking_source,
            "reference_frame_indices": [
                int(index) for index in (reference_frame_indices or ())
            ],
            "max_full_geometry_references": max_full_geometry_references,
            "manipulated_instance_evidence": manipulated_evidence,
            "dataset": dataset_name,
            "metric_geometry_contract": metric_geometry_contract,
            "precomputed_metric_geometry": bool(
                precomputed_frame_geometry is not None
            ),
            "temporal_tracking": temporal_summary,
            "manipulated_object_recovery": dict(
                motion_policy.get("manipulated_object_recovery", {})
            ),
            "aggregate_instance_ids": sorted(
                node.label for node in nodes
                if node.instance_kind == "aggregate"
            ),
            "relation_policy": "precision_first_abstain",
            "metric_only": not allow_image_space_relation_fallback,
            "image_space_relation_fallback_enabled": bool(
                allow_image_space_relation_fallback
            ),
            "semantic_multiplicity_unverified": multiplicity_unverified,
            "structural_manipulation_candidates_excluded": (
                structural_manipulation_excluded
            ),
            "retention_policy": METRIC_COMPLETE_POLICY_VERSION,
            "identity_conflict_resolution": {
                "unresolved_instances": sorted(unresolved_conflicted_labels),
                "relation_blocked_losers": sorted(conflict_losers),
            },
        },
    )
