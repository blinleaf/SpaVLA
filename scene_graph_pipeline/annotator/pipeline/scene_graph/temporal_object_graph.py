"""Flow-backed temporal object evidence and non-empty Scene Graph fallbacks.

The metric graph builder intentionally stays focused on calibrated 3-D
geometry.  This module supplies the orthogonal evidence needed for video
identity: one batched CoTracker request, camera-motion compensation,
visibility/occlusion states, conservative cross-label re-identification and a
dataset-aware sparse interaction prior.  It also owns the explicit metric
rejection record used when calibration fails.  The legacy image-space graph
builder remains available for diagnostics, but formal annotation never accepts
it as a successful graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import math
import re
from typing import Any, Dict, List, Mapping, MutableSequence, Optional, Sequence, Tuple

import cv2
import numpy as np

from annotator.utils.instruction_objects import (
    droid_instruction_has_multiple_operated_objects,
)


DEFORMABLE_HINTS = (
    "bag", "band", "cable", "cloth", "cord", "curtain", "elastic", "fabric", "garment",
    "coat", "hoodie", "jacket", "napkin", "pants", "paper", "rag", "rope",
    "shirt", "shorts", "sock", "sponge", "sweater", "towel", "tissue",
    "wrapper",
)
ARTICULATED_TARGET_HINTS = (
    "button", "cabinet", "door", "drawer", "knob", "lever", "lid",
    "faucet", "microwave", "oven", "switch", "tap",
)
ARTICULATED_ACTION_HINTS = (
    "close", "closing", "flip", "open", "press", "pull", "push", "shut",
    "switch", "toggle", "turn",
)
AGGREGATE_TARGET_HINTS = (
    "bead", "bean", "granule", "pellet", "piece", "pile",
)
AGGREGATE_ACTION_HINTS = (
    "gather", "scatter", "spread", "sweep",
)
BACKGROUND_HINTS = (
    "background", "cabinet", "counter", "countertop", "floor", "rack",
    "shelf", "sink", "table", "wall",
)
MANIPULATOR_HINTS = (
    "end effector", "end_effector", "eef", "gripper", "robot arm",
    "robot hand", "robotic arm", "robot_arm", "robot_hand",
)
REACH_ACTION_HINTS = ("reach",)
NON_OCCLUDING_SURFACE_HINTS = (
    "background", "counter", "countertop", "floor", "table", "tabletop",
    "wall",
)
# Flat, passive scene materials frequently act as a support plane in DROID.
# They are not universally non-occluding (a cloth can be the object used to
# wrap something), so they are admitted as nested supports only when the task
# does not mention them and they are not the requested manipulated object.
PASSIVE_PLANAR_SUPPORT_HINTS = (
    "cloth", "fabric", "mat", "napkin", "paper", "placemat", "sheet",
    "towel",
)
CONTAINER_HINTS = (
    "basket", "basin", "bin", "bowl", "box", "container", "cup",
    "drawer", "mug", "pan", "pot", "sink", "tray",
)
STRUCTURAL_REID_HINTS = BACKGROUND_HINTS + (
    "counter", "countertop", "desk", "door", "panel", "surface",
)
COLOR_TOKENS = {
    "black", "blue", "brown", "gray", "green", "grey", "orange",
    "pink", "purple", "red", "silver", "white", "yellow",
}
REID_FAMILIES = (
    {"block", "brick", "cube"},
    {"cloth", "fabric", "napkin", "rag", "towel"},
    {"cup", "mug"},
)


# Production completion remains metric-only.  This is a deliberately small
# relaxation from the original 3.0 cm operated-trajectory bound; calibration
# validation keeps its independent 3.0 cm limit.
MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M = 0.032
MIN_MANIPULATED_DIRECT_MASK_RATIO = 0.08
METRIC_COMPLETE_POLICY_VERSION = "metric_complete_v4_target_verified"
MANIPULATED_OBJECT_VALIDATION_VERSION = "target_evidence_v1"

# A whole-arm mask and point visibility can disagree by a few frames at
# the boundary of contact.  Maskless frames may inherit *occlusion status*
# (never a fabricated visible mask) only inside this bounded transition.
MAX_OCCLUSION_TRANSITION_FRAMES = 3
MAX_OCCLUSION_TRANSITION_VISIBLE_FRACTION = 0.35
# A carried object can disappear behind the Google Robot hand for longer than
# the three-frame visual transition above.  Such a gap is categorical
# occlusion, not a visible-mask prediction, and is admitted only when the
# interaction tracker marks every frame as active manipulation and independent
# SAM observations bracket the gap on both temporal sides.  The downstream
# metric validator still requires a complete <=3.2 cm EEF/CAD trajectory.
MAX_ACTIVE_INTERACTION_OCCLUSION_RATIO = 0.35
MAX_ACTIVE_INTERACTION_FLOW_VISIBLE_FRACTION = 0.55
MASKLESS_SOURCES = frozenset({
    "none", "flow_rejected", "flow_predicted_occluded",
})
OCCLUDED_VISIBILITY_STATES = frozenset({"fully_occluded", "out_of_view"})


def classify_manipulation_action(
    label: Optional[str],
    task_instruction: Optional[str],
    *,
    instance_kind: str = "object",
) -> str:
    """Return the deterministic evidence policy for an operated target."""
    semantic = re.sub(r"[^a-z0-9]+", " ", str(label or "").lower()).strip()
    task = re.sub(
        r"[^a-z0-9]+", " ", str(task_instruction or "").lower(),
    ).strip()
    semantic_tokens = semantic.split()
    task_tokens = task.split()

    def token_matches(tokens: Sequence[str], hints: Sequence[str]) -> bool:
        # Dataset language contains ordinary inflections (``pellets``,
        # ``pulling``, ``sweeping``). Prefix matching is deliberately confined
        # to controlled target/action vocabularies rather than arbitrary task
        # substrings.
        return any(
            token == hint or token.startswith(hint)
            for token in tokens for hint in hints
        )

    def target_token_matches(
        tokens: Sequence[str], hints: Sequence[str],
    ) -> bool:
        # Target categories need noun-level matching.  Generic prefix matching
        # makes ``green lidded bucket`` match the articulated part ``lid`` and
        # incorrectly disables rigid transport.  Retain only ordinary plural
        # morphology here; action verbs keep their inflection-aware matcher.
        return any(
            token in {hint, f"{hint}s", f"{hint}es"}
            for token in tokens for hint in hints
        )

    if str(instance_kind).lower() == "aggregate" or (
        token_matches(semantic_tokens, AGGREGATE_TARGET_HINTS)
        and token_matches(task_tokens, AGGREGATE_ACTION_HINTS)
    ):
        return "aggregate"
    # DROID uses directional ``move the faucet`` language for swivelling a
    # mounted spout.  Treat that fixture as articulated even though ``move``
    # is normally a rigid-transport verb.  The explicit fixture noun in both
    # the reviewed object label and instruction is required, and loose toy
    # faucets remain ordinary rigid objects.
    if (
        "toy" not in semantic_tokens
        and target_token_matches(semantic_tokens, ("faucet", "tap"))
        and token_matches(
            task_tokens, ("faucet", "tap", "spout", "sprayer", "handle")
        )
        and token_matches(
            task_tokens,
            ("lift", "move", "pull", "push", "rotate", "slide", "swing", "turn"),
        )
    ):
        return "articulated"
    if (
        target_token_matches(semantic_tokens, ARTICULATED_TARGET_HINTS)
        and token_matches(task_tokens, ARTICULATED_ACTION_HINTS)
    ):
        return "articulated"
    # Reaching intentionally has a different behaviour contract: the named
    # object is a static spatial goal, so requiring object motion would reject
    # the very action described by the instruction.  Scope this exception to
    # explicit manipulator language to avoid interpreting ordinary uses of
    # "reach" as robot actions.
    if (
        token_matches(task_tokens, REACH_ACTION_HINTS)
        and any(hint.replace("_", " ") in task for hint in MANIPULATOR_HINTS)
    ):
        return "reach"
    # ``paper towel`` is deformable, but a complete paper-towel/toilet-paper
    # *roll* is a rigid cylinder in DROID pick-and-place tasks.  The terminal
    # category is authoritative here; otherwise the substring ``towel``
    # disables all rigid gripper/CAD completion for these episodes.
    if semantic_tokens and semantic_tokens[-1] == "roll" and any(
        token in {"paper", "towel", "toilet"} for token in semantic_tokens
    ):
        return "free_rigid"
    if token_matches(semantic_tokens, DEFORMABLE_HINTS):
        return "deformable"
    return "free_rigid"


def minimum_manipulated_direct_observations(n_frames: int) -> int:
    """Minimum independent SAM observations for one operated track."""
    return max(
        2,
        int(math.ceil(max(int(n_frames), 0) * MIN_MANIPULATED_DIRECT_MASK_RATIO)),
    )


def summarize_mask_timeline(
    states: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Summarize publishable masks without turning occlusion into pixels.

    ``flow_predicted_occluded`` already means that a geometrically valid
    flow-warp landed on the independently tracked robot mask.  In addition,
    a low-visibility frame within the configured three-frame boundary may be
    classified as an occlusion transition.  The original visibility label is
    retained and the inference is explicit in provenance.
    """
    timeline = [dict(state) for state in states]
    source_counts: Dict[str, int] = {}
    visibility_counts: Dict[str, int] = {}
    collision_rejections = 0
    robot_occluded_frames = 0
    frame_indices: List[int] = []
    occlusion_evidence: set[int] = set()
    explicit_maskless_occluded: set[int] = set()
    cross_view_observed_maskless: set[int] = set()
    verified_recovery_occluded: set[int] = set()
    robot_occlusion_holes: set[int] = set()
    direct_robot_occlusion_evidence: set[int] = set()
    maskless: set[int] = set()

    for index, state in enumerate(timeline):
        source = str(state.get("mask_source") or "none")
        visibility = str(state.get("visibility_state") or "unknown")
        has_collision = state.get("flow_collision_instance") is not None
        source_counts[source] = source_counts.get(source, 0) + 1
        visibility_counts[visibility] = visibility_counts.get(visibility, 0) + 1
        if has_collision:
            collision_rejections += 1
        if state.get("robot_occluded") is True:
            robot_occluded_frames += 1
            if not has_collision:
                direct_robot_occlusion_evidence.add(index)
        explicitly_occluded = bool(
            source == "flow_predicted_occluded"
            or visibility in OCCLUDED_VISIBILITY_STATES
            or state.get("robot_occluded") is True
        )
        # A cross-instance collision must not seed an *inferred* occlusion
        # transition.  Independent fully-occluded/robot evidence can still
        # classify that exact frame as categorical occlusion; this is needed
        # when the operated object enters or lands on its destination.
        if explicitly_occluded and not has_collision:
            occlusion_evidence.add(index)
        if source in MASKLESS_SOURCES:
            maskless.add(index)
            if state.get("cross_view_observed") is True:
                cross_view_observed_maskless.add(index)
                state["publication_visibility_state"] = (
                    "visible_in_validated_wrist_view"
                    if "wrist" in str(
                        state.get("cross_view_observation_source") or ""
                    )
                    else "visible_in_secondary_fixed_view"
                )
            elif explicitly_occluded:
                explicit_maskless_occluded.add(index)
                state["publication_visibility_state"] = "occluded"
                if source == "flow_predicted_occluded":
                    state["occlusion_evidence_source"] = (
                        "flow_warp_robot_overlap"
                    )
            elif (
                state.get("target_recovery_occlusion_verified") is True
                and not has_collision
            ):
                # A strict named-destination recovery can bracket a period in
                # which the same object is carried behind the gripper.  This
                # is categorical occlusion provenance only: mask_source stays
                # maskless and no destination/gripper pixels are published.
                verified_recovery_occluded.add(index)
                if "occluded" not in str(
                    state.get("publication_visibility_state") or ""
                ).lower():
                    state["publication_visibility_state"] = (
                        "interaction_occluded"
                    )
        try:
            frame_indices.append(int(state.get("frame_idx")))
        except (TypeError, ValueError):
            pass

    # Whole-arm propagation can miss exactly one frame while the tracked
    # object remains behind the robot in the immediately adjacent frames.
    # Fill only that categorical one-frame hole, and only with bilateral robot
    # evidence, low surviving flow visibility, and no identity collision.  No
    # mask or image-space location is synthesized.
    for index in sorted(maskless - explicit_maskless_occluded):
        state = timeline[index]
        if (
            index - 1 not in direct_robot_occlusion_evidence
            or index + 1 not in direct_robot_occlusion_evidence
            or str(state.get("visibility_state") or "unknown")
            not in {"tracking_lost", "partially_occluded"}
            or state.get("flow_collision_instance") is not None
        ):
            continue
        try:
            visible_fraction = float(state.get("flow_visible_fraction"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(visible_fraction) or visible_fraction > 0.50:
            continue
        robot_occlusion_holes.add(index)
        state["publication_visibility_state"] = "occlusion_transition"
        state["robot_occlusion_hole_inferred"] = True
        state["robot_occlusion_hole_bracket_frames"] = [
            int(index - 1), int(index + 1),
        ]

    inferred_occluded: set[int] = set()
    if occlusion_evidence:
        for index in sorted(
            maskless - explicit_maskless_occluded - robot_occlusion_holes
        ):
            state = timeline[index]
            visibility = str(state.get("visibility_state") or "unknown")
            if visibility not in {"tracking_lost", "partially_occluded"}:
                continue
            if state.get("flow_collision_instance") is not None:
                continue
            try:
                visible_fraction = float(state.get("flow_visible_fraction"))
            except (TypeError, ValueError):
                continue
            if (
                not math.isfinite(visible_fraction)
                or visible_fraction
                > MAX_OCCLUSION_TRANSITION_VISIBLE_FRACTION
            ):
                continue
            nearest = min(abs(index - other) for other in occlusion_evidence)
            if nearest > MAX_OCCLUSION_TRANSITION_FRAMES:
                continue
            inferred_occluded.add(index)
            state["publication_visibility_state"] = "occlusion_transition"
            state["occlusion_transition_inferred"] = True
            state["occlusion_transition_distance_frames"] = int(nearest)

    # During a verified grasp the hand can hide the complete object and its
    # optical-flow points at once.  Robot-mask overlap alone then becomes zero
    # (there is no surviving object footprint to compare), which previously
    # converted a physically explained occlusion into ``tracking_lost``.  Do
    # not synthesize pixels here.  We only classify a bounded, contiguous run
    # as maskless occlusion when (1) all frames are actively manipulated,
    # (2) no identity collision occurred, (3) a publishable mask touches both
    # sides of the run, and (4) independent SAM observations exist before and
    # after it.  Metric EEF/CAD completion remains a separate mandatory gate.
    direct_indices = {
        index for index, state in enumerate(timeline)
        if str(state.get("mask_source") or "none")
        in {"sam31_observed", "sam_observed"}
    }
    publishable_indices = set(range(len(timeline))) - maskless
    active_candidates = sorted(
        # Include frames already explained by direct robot/flow occlusion in
        # the run.  They form the categorical bridge between the last visible
        # mask and the part where both object and occlusion flow points vanish.
        index for index in maskless
        if (
            str(timeline[index].get("interaction_state") or "none")
            == "actively_manipulated"
            and timeline[index].get("flow_collision_instance") is None
        )
    )
    active_runs: List[List[int]] = []
    for index in active_candidates:
        if active_runs and index == active_runs[-1][-1] + 1:
            active_runs[-1].append(index)
        else:
            active_runs.append([index])
    interaction_occluded: set[int] = set()
    maximum_active_gap = max(
        1,
        int(math.floor(
            MAX_ACTIVE_INTERACTION_OCCLUSION_RATIO * max(len(timeline), 1)
        )),
    )
    for run in active_runs:
        start, end = run[0], run[-1]
        left_boundary = start - 1
        right_boundary = end + 1
        if (
            len(run) > maximum_active_gap
            or left_boundary not in publishable_indices
            or right_boundary not in publishable_indices
            or not any(index < start for index in direct_indices)
            or not any(index > end for index in direct_indices)
        ):
            continue
        valid_flow_evidence = True
        for index in run:
            value = timeline[index].get("flow_visible_fraction")
            try:
                fraction = float(value)
            except (TypeError, ValueError):
                valid_flow_evidence = False
                break
            if (
                not math.isfinite(fraction)
                or fraction > MAX_ACTIVE_INTERACTION_FLOW_VISIBLE_FRACTION
            ):
                valid_flow_evidence = False
                break
        if not valid_flow_evidence:
            continue
        preceding_direct = max(index for index in direct_indices if index < start)
        following_direct = min(index for index in direct_indices if index > end)
        for index in run:
            state = timeline[index]
            state["publication_visibility_state"] = "interaction_occluded"
            state["interaction_occlusion_inferred"] = True
            state["interaction_occlusion_run"] = [int(start), int(end)]
            state["interaction_occlusion_mask_boundaries"] = [
                int(left_boundary), int(right_boundary),
            ]
            state["interaction_occlusion_direct_anchors"] = [
                int(preceding_direct), int(following_direct),
            ]
        interaction_occluded.update(run)

    occluded_maskless = (
        explicit_maskless_occluded
        | inferred_occluded
        | interaction_occluded
        | verified_recovery_occluded
        | robot_occlusion_holes
    )
    publishable_maskless = occluded_maskless | cross_view_observed_maskless
    frame_count = len(timeline)
    direct_observations = sum(
        source_counts.get(value, 0)
        for value in ("sam31_observed", "sam_observed")
    )
    repaired = sum(
        source_counts.get(value, 0)
        for value in (
            "flow_fused", "flow_reidentified", "flow_predicted_visible",
        )
    )
    expected_indices = (
        list(range(max(frame_indices) + 1)) if frame_indices else []
    )
    timeline_complete = bool(
        frame_indices
        and sorted(set(frame_indices)) == expected_indices
        and len(frame_indices) == len(expected_indices)
    )
    return {
        "temporal_states": timeline,
        "segmentation": {
            "timeline_complete": timeline_complete,
            "frame_count": frame_count,
            "direct_observed_frames": int(direct_observations),
            "flow_repaired_frames": int(repaired),
            "fully_occluded_frames": int(
                visibility_counts.get("fully_occluded", 0)
            ),
            "flow_occluded_frames": int(sum(
                source_counts.get(value, 0)
                for value in ("flow_predicted_occluded",)
            )),
            "temporal_occlusion_transition_frames": int(
                len(inferred_occluded)
            ),
            "interaction_occlusion_frames": int(
                len(interaction_occluded)
            ),
            "verified_recovery_occlusion_frames": int(
                len(verified_recovery_occluded)
            ),
            "robot_occlusion_hole_frames": int(
                len(robot_occlusion_holes)
            ),
            "interaction_occlusion_max_gap_ratio": (
                MAX_ACTIVE_INTERACTION_OCCLUSION_RATIO
            ),
            "interaction_occlusion_max_flow_visible_fraction": (
                MAX_ACTIVE_INTERACTION_FLOW_VISIBLE_FRACTION
            ),
            "occlusion_transition_max_gap_frames": int(
                MAX_OCCLUSION_TRANSITION_FRAMES
            ),
            "occlusion_transition_max_visible_fraction": (
                MAX_OCCLUSION_TRANSITION_VISIBLE_FRACTION
            ),
            "maskless_occluded_frames": int(len(occluded_maskless)),
            "cross_view_observed_frames": int(
                len(cross_view_observed_maskless)
            ),
            "missing_visible_frames": int(
                len(maskless - publishable_maskless)
            ),
            "robot_occluded_frames": int(robot_occluded_frames),
            "collision_rejection_frames": int(collision_rejections),
            "direct_observation_ratio": round(
                direct_observations / max(frame_count, 1), 4,
            ),
            "mask_source_counts": source_counts,
            "visibility_counts": visibility_counts,
        },
    }


@dataclass(frozen=True)
class TemporalTrackingConfig:
    """Stable defaults for one episode-level temporal analysis request."""

    max_queries: int = 384
    interaction_discovery_queries: int = 32
    interaction_discovery_frames: int = 4
    interaction_discovery_radius_diagonal: float = 0.055
    motion_hypothesis_budget: int = 3
    interior_points: int = 12
    boundary_points: int = 4
    minimum_object_points: int = 4
    background_grid: int = 8
    visible_threshold: float = 0.60
    partial_threshold: float = 0.25
    occlusion_overlap: float = 0.15
    out_of_view_fraction: float = 0.80
    motion_total_diagonal: float = 0.015
    motion_step_diagonal: float = 0.006
    motion_min_frames: int = 3
    deform_strain: float = 0.15
    deform_min_frames: int = 3
    deform_min_shape_frames: int = 5
    deform_min_interaction_frames: int = 2
    articulated_contour_change: float = 0.12
    articulated_min_contour_frames: int = 2
    eef_contact_scale_diagonal: float = 0.04
    deform_task_override: float = 0.70
    robot_mask_dilation_diagonal: float = 0.012
    robot_occlusion_overlap: float = 0.10
    robot_shape_exclusion_overlap: float = 0.15
    activity_enter: float = 0.60
    activity_exit: float = 0.45
    max_activity_gap: int = 2
    confidence_decay: float = 0.90
    flow_mask_min_points: int = 5
    # Five or six mutually consistent object points are enough to fit a robust
    # affine warp. Requiring 50% visibility dropped small objects precisely
    # while a closing gripper covered part of them (Fractal ep002 frames
    # 18--20). The residual, collision and robot-overlap gates below remain
    # mandatory, so 35% does not by itself authorize a propagated mask.
    flow_mask_min_visible_fraction: float = 0.35
    flow_mask_min_point_containment: float = 0.60
    flow_mask_min_iou: float = 0.35
    flow_mask_max_center_diagonal: float = 0.04
    flow_mask_min_area_ratio: float = 0.50
    flow_mask_max_area_ratio: float = 2.00
    flow_mask_max_fit_residual_px: float = 3.0
    static_consensus_min_frames: int = 3
    static_consensus_pair_iou: float = 0.50
    static_consensus_object_extension: float = 0.40
    static_consensus_surface_extension: float = 0.25
    static_visible_mask_iou: float = 0.50
    static_visible_containment: float = 0.70


@dataclass
class TemporalObjectEvidence:
    instance_id: str
    temporal_states: List[Dict[str, Any]] = field(default_factory=list)
    motion_state: str = "unknown"
    motion_evidence: Dict[str, Any] = field(default_factory=dict)
    motion_segments: List[Dict[str, Any]] = field(default_factory=list)
    identity_events: List[Dict[str, Any]] = field(default_factory=list)
    activity_score: float = 0.0
    selection_score: float = 0.0
    prior_override: bool = False

    def node_fields(self) -> Dict[str, Any]:
        return {
            "temporal_states": self.temporal_states,
            "motion_state": self.motion_state,
            "motion_evidence": self.motion_evidence,
            "motion_segments": self.motion_segments,
            "identity_events": self.identity_events,
        }


@dataclass
class TemporalSceneAnalysis:
    n_frames: int
    source: str
    objects: Dict[str, TemporalObjectEvidence]
    occlusion_edges: List[Dict[str, Any]] = field(default_factory=list)
    manipulated_objects: List[str] = field(default_factory=list)
    active_object_segments: List[Dict[str, Any]] = field(default_factory=list)
    motion_policy: Dict[str, Any] = field(default_factory=dict)
    identity_aliases: Dict[str, str] = field(default_factory=dict)
    query_count: int = 0
    background_point_count: int = 0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "n_frames": int(self.n_frames),
            "query_count": int(self.query_count),
            "background_point_count": int(self.background_point_count),
            "manipulated_objects": list(self.manipulated_objects),
            "active_object_segments": list(self.active_object_segments),
            "occlusion_edges": list(self.occlusion_edges),
            "motion_policy": dict(self.motion_policy),
            "identity_aliases": dict(self.identity_aliases),
            "error": self.error,
        }


def _valid_mask(mask: Any, minimum_area: int = 20) -> bool:
    return (
        mask is not None
        and np.asarray(mask).ndim >= 2
        and int(np.asarray(mask).astype(bool).sum()) >= minimum_area
    )


def _mask_bbox(mask: Any) -> Optional[np.ndarray]:
    if not _valid_mask(mask):
        return None
    rows, cols = np.where(np.asarray(mask).astype(bool))
    if not len(rows):
        return None
    return np.asarray(
        [cols.min(), rows.min(), cols.max() + 1, rows.max() + 1],
        dtype=np.float64,
    )


def _mask_center(mask: Any) -> Optional[np.ndarray]:
    if not _valid_mask(mask):
        return None
    rows, cols = np.where(np.asarray(mask).astype(bool))
    return np.asarray([float(np.median(cols)), float(np.median(rows))])


def _bbox_area(box: Optional[np.ndarray]) -> float:
    if box is None:
        return 0.0
    return float(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]))


def _bbox_intersection(first: Optional[np.ndarray], second: Optional[np.ndarray]) -> float:
    if first is None or second is None:
        return 0.0
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    return float(width * height)


def _spread_sample(coords: np.ndarray, count: int) -> np.ndarray:
    """Deterministic farthest-point sampling over ``(row, col)`` pixels."""
    coords = np.asarray(coords, dtype=np.float64)
    if count <= 0 or len(coords) == 0:
        return np.empty((0, 2), dtype=np.float64)
    if len(coords) <= count:
        return coords
    if len(coords) > 2500:
        indices = np.linspace(0, len(coords) - 1, 2500, dtype=np.int64)
        coords = coords[indices]
    center = np.median(coords, axis=0)
    first = int(np.argmax(np.sum((coords - center) ** 2, axis=1)))
    selected = [first]
    min_distance = np.sum((coords - coords[first]) ** 2, axis=1)
    for _ in range(1, min(count, len(coords))):
        index = int(np.argmax(min_distance))
        selected.append(index)
        min_distance = np.minimum(
            min_distance,
            np.sum((coords - coords[index]) ** 2, axis=1),
        )
    return coords[np.asarray(selected, dtype=np.int64)]


def _sample_mask(mask: np.ndarray, count: int, boundary_count: int) -> np.ndarray:
    mask = np.asarray(mask).astype(np.uint8)
    eroded = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    boundary = (mask.astype(bool) & ~eroded.astype(bool))
    interior_coords = np.argwhere(eroded.astype(bool))
    if len(interior_coords) < max(1, count - boundary_count):
        interior_coords = np.argwhere(mask.astype(bool))
    boundary_coords = np.argwhere(boundary)
    interior = _spread_sample(interior_coords, max(0, count - boundary_count))
    boundary_points = _spread_sample(boundary_coords, min(boundary_count, count))
    combined = np.concatenate([interior, boundary_points], axis=0)
    if len(combined) < count:
        remaining = _spread_sample(np.argwhere(mask.astype(bool)), count)
        combined = np.concatenate([combined, remaining], axis=0)
    if not len(combined):
        return np.empty((0, 2), dtype=np.float32)
    # Deduplicate while retaining deterministic order, then convert y,x -> x,y.
    unique = []
    seen = set()
    for row, col in combined:
        key = (int(round(row)), int(round(col)))
        if key in seen:
            continue
        seen.add(key)
        unique.append((float(col), float(row)))
        if len(unique) >= count:
            break
    return np.asarray(unique, dtype=np.float32)


def _best_anchor(instance: Any) -> Optional[Tuple[int, np.ndarray, float]]:
    best = None
    scores = list(getattr(instance, "scores", ()))
    references = set(int(value) for value in getattr(instance, "reference_frame_indices", ()))
    for frame_idx, mask in enumerate(getattr(instance, "masks", ())):
        if not _valid_mask(mask):
            continue
        score = float(scores[frame_idx]) if frame_idx < len(scores) else 0.0
        area = int(np.asarray(mask).astype(bool).sum())
        quality = (frame_idx in references, score, math.log1p(area), -frame_idx)
        if best is None or quality > best[0]:
            best = (quality, frame_idx, np.asarray(mask).astype(bool), score)
    if best is None:
        return None
    return int(best[1]), best[2], float(best[3])


def _flow_anchor_candidates(
    instance: Any,
    *,
    maximum: int = 2,
    sparse_coverage_threshold: float = 0.60,
) -> List[Tuple[int, np.ndarray, float]]:
    """Return temporally separated flow anchors for a sparse SAM timeline.

    Most instances already have dense direct SAM3.1 masks and keep the single
    best anchor used by the original flow path.  A small manipulated object can
    disappear behind the gripper for a long interval and then be observed
    again near the end; a CoTracker query seeded only at the first observation
    often loses every point before that later direct anchor.  For such sparse
    timelines, reuse the same fixed point budget across two temporal anchors.
    No additional model request is made because CoTracker accepts mixed-frame
    queries in one batch and tracks them bidirectionally.
    """
    primary = _best_anchor(instance)
    if primary is None or maximum <= 1:
        return [] if primary is None else [primary]
    masks = list(getattr(instance, "masks", ()))
    valid_frames = [
        frame_idx for frame_idx, mask in enumerate(masks) if _valid_mask(mask)
    ]
    if len(valid_frames) < 2:
        return [primary]
    coverage = len(valid_frames) / max(len(masks), 1)
    maximum_gap = max(
        (right - left - 1 for left, right in zip(valid_frames, valid_frames[1:])),
        default=0,
    )
    minimum_separation = max(4, int(round(0.20 * max(len(masks) - 1, 1))))
    if coverage >= sparse_coverage_threshold and maximum_gap < minimum_separation:
        return [primary]

    scores = list(getattr(instance, "scores", ()))
    primary_frame = int(primary[0])
    candidates = []
    for frame_idx in valid_frames:
        separation = abs(frame_idx - primary_frame)
        if separation < minimum_separation:
            continue
        mask = np.asarray(masks[frame_idx], dtype=bool)
        score = float(scores[frame_idx]) if frame_idx < len(scores) else 0.0
        # Temporal separation is the primary objective: the second seed must
        # survive the part of the clip where the first seed becomes invisible.
        quality = (separation, score, math.log1p(int(mask.sum())), -frame_idx)
        candidates.append((quality, frame_idx, mask, score))
    if not candidates:
        return [primary]
    secondary = max(candidates, key=lambda item: item[0])
    anchors = [
        primary,
        (int(secondary[1]), secondary[2], float(secondary[3])),
    ]
    return sorted(anchors[:maximum], key=lambda item: int(item[0]))


def _allocate_object_points(
    instances: Sequence[Any],
    anchors: Mapping[str, Tuple[int, np.ndarray, float]],
    config: TemporalTrackingConfig,
    *,
    reserved_queries: int = 0,
) -> Tuple[Dict[str, int], int]:
    usable_queries = max(0, int(config.max_queries) - max(0, int(reserved_queries)))
    available = [
        instance for instance in instances
        if str(getattr(instance, "instance_id")) in anchors
    ]
    if not available:
        return {}, min(config.background_grid ** 2, usable_queries)
    desired_background = config.background_grid ** 2
    minimum_total = len(available) * config.minimum_object_points
    background_budget = min(
        desired_background,
        max(0, usable_queries - minimum_total),
    )
    object_budget = max(0, usable_queries - background_budget)
    ordered = sorted(
        available,
        key=lambda item: (
            float(getattr(item, "identity_confidence", 0.0)),
            float(getattr(item, "semantic_confidence", 0.0)),
            anchors[str(getattr(item, "instance_id"))][2],
        ),
        reverse=True,
    )
    allocation = {str(getattr(item, "instance_id")): 0 for item in available}
    for item in ordered:
        if object_budget < config.minimum_object_points:
            break
        allocation[str(getattr(item, "instance_id"))] = config.minimum_object_points
        object_budget -= config.minimum_object_points
    desired = config.interior_points + config.boundary_points
    while object_budget > 0:
        progressed = False
        for item in ordered:
            instance_id = str(getattr(item, "instance_id"))
            if allocation[instance_id] <= 0 or allocation[instance_id] >= desired:
                continue
            allocation[instance_id] += 1
            object_budget -= 1
            progressed = True
            if object_budget <= 0:
                break
        if not progressed:
            break
    return allocation, background_budget


def _background_queries(
    instances: Sequence[Any],
    frame_idx: int,
    height: int,
    width: int,
    count: int,
    grid_size: int,
) -> np.ndarray:
    if count <= 0:
        return np.empty((0, 2), dtype=np.float32)
    occupied = np.zeros((height, width), dtype=np.uint8)
    for instance in instances:
        if _structural_surface(instance):
            continue
        masks = getattr(instance, "masks", ())
        if frame_idx < len(masks) and _valid_mask(masks[frame_idx]):
            occupied |= np.asarray(masks[frame_idx]).astype(np.uint8)
    occupied = cv2.dilate(occupied, np.ones((9, 9), np.uint8), iterations=1)
    xs = np.linspace(0.04 * width, 0.96 * width, grid_size)
    ys = np.linspace(0.04 * height, 0.96 * height, grid_size)
    preferred, fallback = [], []
    for y in ys:
        for x in xs:
            px = int(np.clip(round(x), 0, width - 1))
            py = int(np.clip(round(y), 0, height - 1))
            point = (float(px), float(py))
            (preferred if occupied[py, px] == 0 else fallback).append(point)
    points = (preferred + fallback)[:count]
    return np.asarray(points, dtype=np.float32)


def _interaction_discovery_queries(
    gripper_centers: Sequence[Optional[np.ndarray]],
    gripper_activity: np.ndarray,
    instances: Sequence[Any],
    robot_masks: Optional[Sequence[Any]],
    height: int,
    width: int,
    diagonal: float,
    config: TemporalTrackingConfig,
    count: int,
) -> np.ndarray:
    """Sample unassigned points around the active gripper in the same flow RPC."""
    if count <= 0 or not gripper_centers:
        return np.empty((0, 3), dtype=np.float32)
    activity = np.asarray(gripper_activity, dtype=np.float64).copy()
    for frame_idx in range(1, len(gripper_centers)):
        previous = gripper_centers[frame_idx - 1]
        current = gripper_centers[frame_idx]
        if previous is None or current is None:
            continue
        motion = float(np.linalg.norm(current - previous)) / max(
            0.03 * diagonal, 1.0,
        )
        activity[frame_idx - 1:frame_idx + 1] = np.maximum(
            activity[frame_idx - 1:frame_idx + 1], min(motion, 1.0),
        )
    candidates = [
        index for index in np.argsort(activity)[::-1]
        if gripper_centers[int(index)] is not None
    ]
    selected_frames = list(dict.fromkeys(
        int(index) for index in candidates
    ))[:max(1, int(config.interaction_discovery_frames))]
    if not selected_frames:
        return np.empty((0, 3), dtype=np.float32)

    radius = max(8.0, float(config.interaction_discovery_radius_diagonal) * diagonal)
    offsets = [
        (
            radius * math.cos(2.0 * math.pi * index / 8.0),
            radius * math.sin(2.0 * math.pi * index / 8.0),
        )
        for index in range(8)
    ]
    queries: List[List[float]] = []
    for frame_idx in selected_frames:
        center = np.asarray(gripper_centers[frame_idx], dtype=np.float64)
        robot = None
        if robot_masks is not None and frame_idx < len(robot_masks):
            value = robot_masks[frame_idx]
            if value is not None:
                robot = np.asarray(value, dtype=bool)
        occupied = np.zeros((height, width), dtype=bool)
        for instance in instances:
            if _structural_surface(instance):
                continue
            masks = getattr(instance, "masks", ())
            if frame_idx < len(masks) and _valid_mask(masks[frame_idx]):
                occupied |= np.asarray(masks[frame_idx], dtype=bool)
        for dx, dy in offsets:
            x = int(np.clip(round(center[0] + dx), 0, width - 1))
            y = int(np.clip(round(center[1] + dy), 0, height - 1))
            if robot is not None and robot[y, x]:
                continue
            if occupied[y, x]:
                continue
            queries.append([float(frame_idx), float(x), float(y)])
            if len(queries) >= count:
                return np.asarray(queries, dtype=np.float32)
    return np.asarray(queries, dtype=np.float32).reshape(-1, 3)


def _point_to_mask_distance(point: Sequence[float], mask: Any) -> Optional[float]:
    if point is None or not _valid_mask(mask):
        return None
    boolean = np.asarray(mask, dtype=bool)
    x = int(np.clip(round(float(point[0])), 0, boolean.shape[1] - 1))
    y = int(np.clip(round(float(point[1])), 0, boolean.shape[0] - 1))
    if boolean[y, x]:
        return 0.0
    distance = cv2.distanceTransform(
        (~boolean).astype(np.uint8), cv2.DIST_L2, 3,
    )
    return float(distance[y, x])


def _normalise_track_output(
    tracks: Any,
    visibility: Any,
    n_frames: int,
    n_queries: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if tracks is None or visibility is None:
        return None, None
    track_array = np.asarray(tracks)
    visibility_array = np.asarray(visibility)
    while track_array.ndim > 3 and track_array.shape[0] == 1:
        track_array = track_array[0]
    while visibility_array.ndim > 2 and visibility_array.shape[0] == 1:
        visibility_array = visibility_array[0]
    if track_array.shape == (n_queries, n_frames, 2):
        track_array = np.transpose(track_array, (1, 0, 2))
    if visibility_array.shape == (n_queries, n_frames):
        visibility_array = visibility_array.T
    if track_array.shape != (n_frames, n_queries, 2):
        return None, None
    if visibility_array.shape != (n_frames, n_queries):
        return None, None
    return (
        np.asarray(track_array, dtype=np.float64),
        np.asarray(visibility_array, dtype=np.float64) >= 0.5,
    )


def _estimate_background_affines(
    tracks: Optional[np.ndarray],
    visibility: Optional[np.ndarray],
    background_indices: Sequence[int],
    n_frames: int,
) -> List[np.ndarray]:
    affines = [np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])]
    if tracks is None or visibility is None or not background_indices:
        return affines * max(n_frames, 1)
    indices = np.asarray(background_indices, dtype=np.int64)
    for frame_idx in range(1, n_frames):
        valid = visibility[frame_idx - 1, indices] & visibility[frame_idx, indices]
        source = tracks[frame_idx - 1, indices[valid]]
        target = tracks[frame_idx, indices[valid]]
        affine = None
        if len(source) >= 3:
            try:
                affine, _ = cv2.estimateAffine2D(
                    source.astype(np.float32),
                    target.astype(np.float32),
                    method=cv2.RANSAC,
                    ransacReprojThreshold=2.0,
                    maxIters=500,
                    confidence=0.99,
                    refineIters=10,
                )
            except cv2.error:
                affine = None
        if affine is None or not np.isfinite(affine).all():
            displacement = (
                np.median(target - source, axis=0)
                if len(source) else np.zeros(2)
            )
            affine = np.asarray(
                [[1.0, 0.0, displacement[0]], [0.0, 1.0, displacement[1]]],
                dtype=np.float64,
            )
        linear = np.asarray(affine[:, :2], dtype=np.float64)
        determinant = float(np.linalg.det(linear))
        if not 0.50 <= abs(determinant) <= 2.0:
            displacement = np.median(target - source, axis=0) if len(source) else np.zeros(2)
            affine = np.asarray(
                [[1.0, 0.0, displacement[0]], [0.0, 1.0, displacement[1]]],
                dtype=np.float64,
            )
        affines.append(np.asarray(affine, dtype=np.float64))
    return affines


def _apply_affine(points: np.ndarray, affine: np.ndarray) -> np.ndarray:
    if not len(points):
        return points.copy()
    homogeneous = np.concatenate(
        [np.asarray(points, dtype=np.float64), np.ones((len(points), 1))], axis=1,
    )
    return homogeneous @ np.asarray(affine, dtype=np.float64).T


def _unassigned_motion_proposals(
    tracks: Optional[np.ndarray],
    visibility: Optional[np.ndarray],
    discovery_indices: Sequence[int],
    interaction_indices: Sequence[int],
    affines: Sequence[np.ndarray],
    instances: Sequence[Any],
    robot_masks: Sequence[Optional[np.ndarray]],
    width: int,
    height: int,
    diagonal: float,
    config: TemporalTrackingConfig,
) -> List[Dict[str, Any]]:
    """Turn camera-compensated background-track outliers into bounded ROIs.

    The regular object flow path can only track a semantic instance after SAM
    supplied at least one mask.  Points sampled as background are therefore a
    useful, already-paid-for discovery signal when the requested object was
    missed completely.  These proposals are diagnostics/segmentation ROIs;
    they are never published as image-space geometry.
    """
    if tracks is None or visibility is None or not discovery_indices:
        return []
    indices = np.asarray(discovery_indices, dtype=np.int64)
    interaction_set = {int(value) for value in interaction_indices}
    step_threshold = max(1.0, float(config.motion_step_diagonal) * diagonal)
    cluster_radius = max(10.0, 0.10 * diagonal)
    padding = max(12.0, 0.06 * diagonal)
    proposals: List[Dict[str, Any]] = []

    residual_history: Dict[int, List[float]] = {
        int(index): [] for index in indices
    }
    for frame_idx in range(1, min(len(tracks), len(affines))):
        valid = visibility[frame_idx - 1, indices] & visibility[frame_idx, indices]
        active_indices = indices[valid]
        if not len(active_indices):
            continue
        predicted = _apply_affine(
            tracks[frame_idx - 1, active_indices], affines[frame_idx],
        )
        values = np.linalg.norm(
            tracks[frame_idx, active_indices] - predicted, axis=1,
        )
        for index, value in zip(active_indices, values):
            residual_history[int(index)].append(float(value))
    total_threshold = max(1.0, float(config.motion_total_diagonal) * diagonal)
    globally_dynamic = {
        index for index, values in residual_history.items()
        if sum(values) >= total_threshold
        and sum(value >= 0.35 * step_threshold for value in values)
        >= int(config.motion_min_frames)
    }

    for frame_idx in range(1, min(len(tracks), len(affines))):
        valid = visibility[frame_idx - 1, indices] & visibility[frame_idx, indices]
        if not np.any(valid):
            continue
        active_indices = indices[valid]
        previous = tracks[frame_idx - 1, active_indices]
        current = tracks[frame_idx, active_indices]
        predicted = _apply_affine(previous, affines[frame_idx])
        residual = np.linalg.norm(current - predicted, axis=1)
        moving = (residual >= step_threshold) | np.asarray([
            int(index) in globally_dynamic for index in active_indices
        ], dtype=bool)
        if not np.any(moving):
            continue
        points = current[moving]
        strengths = residual[moving]
        moving_indices = active_indices[moving]

        keep = np.isfinite(points).all(axis=1)
        keep &= (
            (points[:, 0] >= 0.0) & (points[:, 0] < width)
            & (points[:, 1] >= 0.0) & (points[:, 1] < height)
        )
        if frame_idx < len(robot_masks) and robot_masks[frame_idx] is not None:
            robot = np.asarray(robot_masks[frame_idx], dtype=bool)
            px = np.clip(np.rint(points[:, 0]).astype(int), 0, width - 1)
            py = np.clip(np.rint(points[:, 1]).astype(int), 0, height - 1)
            keep &= ~robot[py, px]
        for instance in instances:
            if _structural_surface(instance):
                continue
            masks = getattr(instance, "masks", ())
            if frame_idx >= len(masks) or not _valid_mask(masks[frame_idx]):
                continue
            occupied = np.asarray(masks[frame_idx], dtype=bool)
            px = np.clip(np.rint(points[:, 0]).astype(int), 0, width - 1)
            py = np.clip(np.rint(points[:, 1]).astype(int), 0, height - 1)
            keep &= ~occupied[py, px]
        points = points[keep]
        strengths = strengths[keep]
        moving_indices = moving_indices[keep]
        if not len(points):
            continue

        # Deterministic connected components in sparse point space avoids an
        # additional clustering dependency in production workers.
        remaining = set(range(len(points)))
        clusters: List[List[int]] = []
        while remaining:
            seed = min(remaining)
            remaining.remove(seed)
            component = [seed]
            frontier = [seed]
            while frontier:
                current_idx = frontier.pop()
                neighbors = [
                    candidate for candidate in sorted(remaining)
                    if float(np.linalg.norm(
                        points[candidate] - points[current_idx]
                    )) <= cluster_radius
                ]
                for candidate in neighbors:
                    remaining.remove(candidate)
                    component.append(candidate)
                    frontier.append(candidate)
            clusters.append(component)

        frame_proposals = []
        for component in clusters:
            component_strength = strengths[component]
            if (
                len(component) < 2
                and float(np.max(component_strength)) < 2.0 * step_threshold
            ):
                continue
            component_points = points[component]
            component_indices = [
                int(moving_indices[index]) for index in component
            ]
            x1 = float(np.min(component_points[:, 0]) - padding)
            y1 = float(np.min(component_points[:, 1]) - padding)
            x2 = float(np.max(component_points[:, 0]) + padding)
            y2 = float(np.max(component_points[:, 1]) + padding)
            bbox = [
                round(float(np.clip(x1, 0, width - 1)), 2),
                round(float(np.clip(y1, 0, height - 1)), 2),
                round(float(np.clip(x2, 1, width)), 2),
                round(float(np.clip(y2, 1, height)), 2),
            ]
            center = np.median(component_points, axis=0)
            score = float(np.clip(
                np.median(component_strength) / max(0.03 * diagonal, 1.0)
                + 0.08 * min(len(component), 4),
                0.0, 1.0,
            ))
            frame_proposals.append({
                "frame_idx": int(frame_idx),
                "bbox_uv": bbox,
                "center_uv": [
                    round(float(center[0]), 2), round(float(center[1]), 2),
                ],
                "score": round(score, 4),
                "point_count": int(len(component)),
                "query_indices": component_indices,
                "source": (
                    "cotracker_eef_discovery_residual"
                    if any(index in interaction_set for index in component_indices)
                    else "cotracker_unassigned_residual"
                ),
            })
        proposals.extend(sorted(
            frame_proposals,
            key=lambda item: (-float(item["score"]), item["bbox_uv"]),
        )[:2])
    return proposals


def _link_unassigned_motion_proposals(
    proposals: Sequence[Mapping[str, Any]],
    diagonal: float,
    *,
    maximum_tracks: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Link frame-local residual ROIs into bounded episode motion hypotheses."""
    tracks: List[Dict[str, Any]] = []
    for proposal in sorted(
        (dict(value) for value in proposals),
        key=lambda value: (int(value.get("frame_idx", -1)), -float(value.get("score", 0.0))),
    ):
        frame_idx = int(proposal.get("frame_idx", -1))
        center = np.asarray(proposal.get("center_uv"), dtype=np.float64)
        query_indices = {int(value) for value in proposal.get("query_indices", ())}
        best = None
        best_score = -1.0
        for track in tracks:
            gap = frame_idx - int(track["last_frame"])
            if gap <= 0 or gap > 4:
                continue
            previous = np.asarray(track["last_center"], dtype=np.float64)
            distance = float(np.linalg.norm(center - previous)) / max(diagonal, 1.0)
            shared = bool(query_indices & set(track["query_indices"]))
            if not shared and distance > 0.18:
                continue
            association = (1.0 if shared else 0.0) + max(0.0, 1.0 - distance / 0.18)
            if association > best_score:
                best, best_score = track, association
        if best is None:
            best = {
                "items": [],
                "query_indices": set(),
                "last_frame": frame_idx,
                "last_center": center.tolist(),
            }
            tracks.append(best)
        best["items"].append(proposal)
        best["query_indices"].update(query_indices)
        best["last_frame"] = frame_idx
        best["last_center"] = center.tolist()

    ranked: List[Tuple[float, Dict[str, Any]]] = []
    for track in tracks:
        items = list(track["items"])
        scores = [float(item.get("score", 0.0)) for item in items]
        frames = sorted({int(item.get("frame_idx", -1)) for item in items})
        eef_supported = any(
            str(item.get("source")) == "cotracker_eef_discovery_residual"
            for item in items
        )
        if len(frames) < 2 and not (eef_supported and max(scores, default=0.0) >= 0.90):
            continue
        persistence = min(1.0, len(frames) / 4.0)
        score = 0.65 * float(np.median(scores)) + 0.25 * persistence + 0.10 * float(eef_supported)
        ranked.append((score, track))
    ranked.sort(key=lambda value: value[0], reverse=True)

    retained_proposals: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []
    for ordinal, (score, track) in enumerate(
        ranked[:max(1, int(maximum_tracks))], start=1,
    ):
        track_id = f"motion_hypothesis_{ordinal:02d}"
        items = list(track["items"])
        frames = sorted({int(item["frame_idx"]) for item in items})
        for item in items:
            retained_proposals.append({**item, "episode_track_id": track_id})
        summaries.append({
            "track_id": track_id,
            "start_frame": frames[0],
            "end_frame": frames[-1],
            "frame_count": len(frames),
            "score": round(float(score), 4),
            "eef_supported": any(
                str(item.get("source")) == "cotracker_eef_discovery_residual"
                for item in items
            ),
            "query_indices": sorted(int(value) for value in track["query_indices"]),
        })
    retained_proposals.sort(
        key=lambda value: (int(value.get("frame_idx", -1)), str(value.get("episode_track_id"))),
    )
    return retained_proposals, summaries


def _footprint_bbox(
    points: Optional[np.ndarray],
    anchor_box: Optional[np.ndarray],
    width: int,
    height: int,
) -> Optional[np.ndarray]:
    if points is None:
        return anchor_box.copy() if anchor_box is not None else None
    finite = np.asarray(points)[np.isfinite(points).all(axis=1)]
    if not len(finite):
        return anchor_box.copy() if anchor_box is not None else None
    center = np.median(finite, axis=0)
    if anchor_box is not None:
        box_width = max(4.0, float(anchor_box[2] - anchor_box[0]))
        box_height = max(4.0, float(anchor_box[3] - anchor_box[1]))
    else:
        spread = np.ptp(finite, axis=0) if len(finite) > 1 else np.asarray([8.0, 8.0])
        box_width, box_height = np.maximum(spread * 1.5, 8.0)
    return np.asarray(
        [
            center[0] - box_width / 2.0,
            center[1] - box_height / 2.0,
            center[0] + box_width / 2.0,
            center[1] + box_height / 2.0,
        ],
        dtype=np.float64,
    )


def _bbox_iou(first: Optional[np.ndarray], second: Optional[np.ndarray]) -> float:
    if first is None or second is None:
        return 0.0
    intersection = _bbox_intersection(first, second)
    union = _bbox_area(first) + _bbox_area(second) - intersection
    return float(intersection / union) if union > 0.0 else 0.0


def _flow_warp_mask(
    anchor_mask: np.ndarray,
    source_points: np.ndarray,
    target_points: np.ndarray,
    output_shape: Tuple[int, int],
    *,
    deformable: bool,
) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Warp one anchor mask and return its robust point-fit residual."""
    if len(source_points) < 3 or len(target_points) != len(source_points):
        return None, None
    affine = None
    inliers = None
    try:
        estimator = cv2.estimateAffine2D if deformable else cv2.estimateAffinePartial2D
        affine, inliers = estimator(
            source_points.astype(np.float32),
            target_points.astype(np.float32),
            method=cv2.RANSAC,
            ransacReprojThreshold=2.0,
            maxIters=500,
            confidence=0.99,
            refineIters=10,
        )
    except cv2.error:
        affine = None
    if affine is None or not np.isfinite(affine).all():
        return None, None
    determinant = float(np.linalg.det(np.asarray(affine)[:, :2]))
    if not 0.25 <= abs(determinant) <= 4.0:
        return None, None
    predicted = _apply_affine(source_points, affine)
    residuals = np.linalg.norm(predicted - target_points, axis=1)
    if inliers is not None and len(inliers) == len(residuals):
        selected = np.asarray(inliers).reshape(-1).astype(bool)
        if selected.any():
            residuals = residuals[selected]
    residual = float(np.median(residuals)) if len(residuals) else float("inf")
    height, width = output_shape
    warped = cv2.warpAffine(
        np.asarray(anchor_mask, dtype=np.uint8),
        np.asarray(affine, dtype=np.float64),
        (int(width), int(height)),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    if int(warped.sum()) < 20:
        return None, residual
    return warped, residual


def _center_aligned_mask_iou(first: Any, second: Any) -> float:
    """Compare two mask shapes after removing their image-plane translation."""
    first_array = np.asarray(first, dtype=bool)
    second_array = np.asarray(second, dtype=bool)
    first_center = _mask_center(first_array)
    second_center = _mask_center(second_array)
    if first_center is None or second_center is None:
        return 0.0
    affine = np.asarray([
        [1.0, 0.0, float(first_center[0] - second_center[0])],
        [0.0, 1.0, float(first_center[1] - second_center[1])],
    ], dtype=np.float32)
    aligned = cv2.warpAffine(
        second_array.astype(np.uint8),
        affine,
        (int(first_array.shape[1]), int(first_array.shape[0])),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    union = int(np.logical_or(first_array, aligned).sum())
    return (
        float(np.logical_and(first_array, aligned).sum() / union)
        if union else 0.0
    )


def _repair_bracketed_droid_target_mask_holes(
    instance: Any,
    original_masks: Sequence[Any],
    per_frame: MutableSequence[Dict[str, Any]],
    robot_masks: Sequence[Optional[np.ndarray]],
    image_shape: Tuple[int, int],
    config: TemporalTrackingConfig,
    *,
    dataset_name: Optional[str],
    requested_manipulated_object: Optional[str],
) -> int:
    """Repair only isolated, two-sided holes in the verified DROID target.

    SAM and CoTracker occasionally disagree for exactly one 5 Hz frame.  A
    blanket confidence relaxation would admit mask drift.  This rule instead
    requires a target-specific one-frame hole, nearby direct observations on
    both sides, consistent bracket shape/position, no identity collision and
    no robot-mask takeover.  A rejected direct SAM mask is restored only when
    it passes the same two-sided check; otherwise the nearer bracket mask is
    translated to the interpolated centre and remains explicitly flow-derived.
    """
    if (
        str(dataset_name or "").strip().lower() != "droid"
        or not requested_manipulated_object
        or _semantic_task_score(
            str(getattr(instance, "label", "")),
            requested_manipulated_object,
        ) < 1.0
    ):
        return 0
    masks = getattr(instance, "masks", ())
    scores = getattr(instance, "scores", ())
    if len(masks) < 3 or len(per_frame) != len(masks):
        return 0
    height, width = image_shape
    diagonal = max(float(math.hypot(width, height)), 1.0)
    deformable = any(
        hint in str(getattr(instance, "label", "")).lower()
        for hint in DEFORMABLE_HINTS
    )
    maximum_area_ratio = 2.5 if deformable else 1.8
    minimum_shape_iou = 0.20 if deformable else 0.40
    direct_indices = [
        index for index, mask in enumerate(original_masks)
        if _valid_mask(mask)
    ]
    repaired = 0
    for frame_idx in range(1, len(masks) - 1):
        if _valid_mask(masks[frame_idx]):
            continue
        left_index, right_index = frame_idx - 1, frame_idx + 1
        if not (_valid_mask(masks[left_index]) and _valid_mask(masks[right_index])):
            continue
        state = per_frame[frame_idx]
        if (
            state.get("flow_collision_instance") is not None
            or str(state.get("mask_source") or "none")
            not in {"none", "flow_rejected"}
        ):
            continue
        preceding_direct = [value for value in direct_indices if value < frame_idx]
        following_direct = [value for value in direct_indices if value > frame_idx]
        if (
            not preceding_direct or not following_direct
            or frame_idx - preceding_direct[-1] > 12
            or following_direct[0] - frame_idx > 12
        ):
            continue
        left = np.asarray(masks[left_index], dtype=bool)
        right = np.asarray(masks[right_index], dtype=bool)
        left_center, right_center = _mask_center(left), _mask_center(right)
        if left_center is None or right_center is None:
            continue
        left_area, right_area = int(left.sum()), int(right.sum())
        area_ratio = max(left_area, right_area) / max(min(left_area, right_area), 1)
        bracket_iou = _center_aligned_mask_iou(left, right)
        if (
            area_ratio > maximum_area_ratio
            or float(np.linalg.norm(left_center - right_center)) > 0.06 * diagonal
            or bracket_iou < minimum_shape_iou
        ):
            continue
        original = (
            original_masks[frame_idx]
            if frame_idx < len(original_masks) else None
        )
        target_center = 0.5 * (left_center + right_center)
        restored_direct = False
        if _valid_mask(original):
            candidate = np.asarray(original, dtype=bool)
            candidate_center = _mask_center(candidate)
            candidate_area = int(candidate.sum())
            if candidate_center is None:
                continue
            candidate_area_ratio = max(
                candidate_area, left_area, right_area,
            ) / max(min(candidate_area, left_area, right_area), 1)
            if (
                candidate_area_ratio > maximum_area_ratio
                or float(np.linalg.norm(candidate_center - target_center))
                > 0.05 * diagonal
                or max(
                    _center_aligned_mask_iou(candidate, left),
                    _center_aligned_mask_iou(candidate, right),
                ) < minimum_shape_iou
            ):
                continue
            repaired_mask = candidate.copy()
            restored_direct = True
        else:
            try:
                visible_fraction = float(state.get("flow_visible_fraction"))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(visible_fraction) or visible_fraction < 0.50:
                continue
            source_index = max(
                (left_index, right_index),
                key=lambda value: float(scores[value])
                if value < len(scores) else 0.0,
            )
            source = left if source_index == left_index else right
            source_center = left_center if source_index == left_index else right_center
            affine = np.asarray([
                [1.0, 0.0, float(target_center[0] - source_center[0])],
                [0.0, 1.0, float(target_center[1] - source_center[1])],
            ], dtype=np.float32)
            repaired_mask = cv2.warpAffine(
                source.astype(np.uint8),
                affine,
                (int(width), int(height)),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            ).astype(bool)
            if not _valid_mask(repaired_mask):
                continue
        robot = robot_masks[frame_idx] if frame_idx < len(robot_masks) else None
        if _valid_mask(robot):
            overlap = float(
                np.logical_and(repaired_mask, np.asarray(robot, dtype=bool)).sum()
                / max(int(repaired_mask.sum()), 1)
            )
            if overlap >= config.robot_shape_exclusion_overlap:
                continue
        masks[frame_idx] = repaired_mask
        state["mask_source"] = (
            "sam31_observed" if restored_direct
            else "flow_predicted_visible"
        )
        if restored_direct:
            state["flow_bracket_restored_direct_observation"] = True
        else:
            state["flow_bracketed_short_gap"] = True
        if frame_idx < len(scores):
            if restored_direct:
                scores[frame_idx] = max(float(scores[frame_idx]), 0.55)
            else:
                scores[frame_idx] = float(np.clip(
                    0.8 * min(
                        float(scores[left_index]), float(scores[right_index]),
                    ),
                    0.05, 0.65,
                ))
        state.update({
            "flow_consistent": True,
            "flow_bracket_frames": [int(left_index), int(right_index)],
            "flow_bracket_direct_anchors": [
                int(preceding_direct[-1]), int(following_direct[0]),
            ],
            "flow_bracket_shape_iou": round(bracket_iou, 4),
        })
        repaired += 1
    return repaired


def _refine_instance_masks_with_flow(
    instances: MutableSequence[Any],
    tracks: Optional[np.ndarray],
    visibility: Optional[np.ndarray],
    object_indices: Mapping[str, Sequence[int]],
    anchors: Mapping[str, Tuple[int, np.ndarray, float]],
    anchor_groups: Mapping[
        str, Sequence[Tuple[int, np.ndarray, Sequence[int]]]
    ],
    robot_masks: Sequence[Optional[np.ndarray]],
    image_shape: Tuple[int, int],
    config: TemporalTrackingConfig,
    task_instruction: Optional[str] = None,
    requested_manipulated_object: Optional[str] = None,
    dataset_name: Optional[str] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Fuse SAM observations with the already-batched CoTracker evidence.

    The function deliberately performs no model request.  It rejects semantic
    jumps, fills visible gaps with a verified anchor warp, and leaves true
    occlusions maskless so occluder depth cannot be mistaken for object depth.
    """
    height, width = image_shape
    diagonal = max(float(math.hypot(width, height)), 1.0)
    # Freeze the SAM observations before any flow fill.  A propagated mask is
    # rejected when it lands mostly on another independently observed object;
    # this is the common failure mode where a long-lived track jumps to a
    # nearby table, utensil, or same-colour distractor.
    observed_masks = {
        str(getattr(instance, "instance_id")): [
            None if not _valid_mask(mask)
            else np.asarray(mask, dtype=bool).copy()
            for mask in getattr(instance, "masks", ())
        ]
        for instance in instances
    }
    diagnostics: Dict[str, List[Dict[str, Any]]] = {}
    for instance in instances:
        instance_id = str(getattr(instance, "instance_id"))
        per_frame = []
        diagnostics[instance_id] = per_frame
        recovery_diagnostics = dict(
            getattr(instance, "recovery_diagnostics", {}) or {}
        )
        reviewed_direct_frames = {
            int(frame_index)
            for frame_index in recovery_diagnostics.get(
                "reviewed_direct_frame_indices", ()
            )
        }
        indices = np.asarray(object_indices.get(instance_id, ()), dtype=np.int64)
        anchor = anchors.get(instance_id)
        if (
            tracks is None or visibility is None or anchor is None
            or len(indices) < 3
        ):
            for frame_idx, mask in enumerate(getattr(instance, "masks", ())):
                per_frame.append({
                    "mask_source": "sam_observed" if _valid_mask(mask) else "none",
                    "flow_consistent": None,
                    "flow_visible_fraction": None,
                    "flow_fit_residual_px": None,
                    "flow_mask_iou": None,
                    "flow_point_containment": None,
                })
            continue
        primary_anchor_frame, primary_anchor_mask, _ = anchor
        groups = list(anchor_groups.get(instance_id, ()))
        if not groups:
            groups = [(
                int(primary_anchor_frame),
                np.asarray(primary_anchor_mask, dtype=bool),
                indices.tolist(),
            )]
        deformable = any(
            hint in str(getattr(instance, "label", instance_id)).lower()
            for hint in DEFORMABLE_HINTS
        )
        area_min = 0.35 if deformable else config.flow_mask_min_area_ratio
        area_max = 2.50 if deformable else config.flow_mask_max_area_ratio
        residual_limit = max(
            config.flow_mask_max_fit_residual_px, 0.01 * diagonal,
        )
        rejected = 0
        for frame_idx in range(tracks.shape[0]):
            current_mask = (
                instance.masks[frame_idx]
                if frame_idx < len(instance.masks) else None
            )
            current_boolean = (
                np.asarray(current_mask, dtype=bool)
                if _valid_mask(current_mask) else None
            )
            warp_candidates = []
            for anchor_frame, anchor_mask, group_indices in groups:
                group = np.asarray(group_indices, dtype=np.int64)
                if not len(group):
                    continue
                anchor_points = tracks[int(anchor_frame), group]
                point_valid = (
                    visibility[int(anchor_frame), group]
                    & visibility[frame_idx, group]
                    & np.isfinite(anchor_points).all(axis=1)
                    & np.isfinite(tracks[frame_idx, group]).all(axis=1)
                )
                source_points = anchor_points[point_valid]
                target_points = tracks[frame_idx, group[point_valid]]
                visible_fraction = float(np.mean(
                    visibility[frame_idx, group],
                ))
                warped, residual = _flow_warp_mask(
                    anchor_mask,
                    source_points,
                    target_points,
                    (height, width),
                    deformable=deformable,
                )
                fit_valid = bool(
                    warped is not None
                    and len(source_points) >= max(
                        3, config.flow_mask_min_points,
                    )
                    and residual is not None
                    and np.isfinite(residual)
                    and residual <= residual_limit
                )
                iou = 0.0
                containment = 0.0
                center_error = float("inf")
                area_ratio = 0.0
                if current_boolean is not None and warped is not None:
                    intersection = int(np.logical_and(
                        current_boolean, warped,
                    ).sum())
                    union = int(np.logical_or(current_boolean, warped).sum())
                    iou = float(intersection / union) if union else 0.0
                    containment = _points_inside_mask(
                        target_points, current_boolean,
                    )
                    current_center = _mask_center(current_boolean)
                    warped_center = _mask_center(warped)
                    if current_center is not None and warped_center is not None:
                        center_error = float(np.linalg.norm(
                            current_center - warped_center,
                        ) / diagonal)
                    area_ratio = float(
                        int(current_boolean.sum())
                        / max(int(warped.sum()), 1)
                    )
                consistency = bool(
                    fit_valid
                    and containment >= config.flow_mask_min_point_containment
                    and (
                        iou >= config.flow_mask_min_iou
                        or (
                            center_error
                            <= config.flow_mask_max_center_diagonal
                            and area_min <= area_ratio <= area_max
                        )
                    )
                )
                warp_candidates.append({
                    "anchor_frame": int(anchor_frame),
                    "source_points": source_points,
                    "target_points": target_points,
                    "visible_fraction": visible_fraction,
                    "warped": warped,
                    "residual": residual,
                    "fit_valid": fit_valid,
                    "iou": iou,
                    "containment": containment,
                    "center_error": center_error,
                    "area_ratio": area_ratio,
                    "consistency": consistency,
                })
            if warp_candidates:
                selected_warp = max(
                    warp_candidates,
                    key=lambda item: (
                        # A direct SAM observation is the independent identity
                        # check.  With multiple temporal anchors, first choose
                        # the warp that agrees with that observation; choosing
                        # solely by surviving point count can select the wrong
                        # side of a long occlusion and erase valid SAM masks.
                        bool(item["consistency"])
                        if current_boolean is not None else False,
                        bool(item["fit_valid"]),
                        float(item["iou"])
                        if current_boolean is not None else 0.0,
                        float(item["containment"])
                        if current_boolean is not None else 0.0,
                        len(item["source_points"]),
                        float(item["visible_fraction"]),
                        -(
                            float(item["residual"])
                            if item["residual"] is not None
                            and np.isfinite(item["residual"])
                            else float("inf")
                        ),
                        -abs(frame_idx - int(item["anchor_frame"])),
                    ),
                )
                anchor_frame = int(selected_warp["anchor_frame"])
                source_points = selected_warp["source_points"]
                target_points = selected_warp["target_points"]
                visible_fraction = float(selected_warp["visible_fraction"])
                warped = selected_warp["warped"]
                residual = selected_warp["residual"]
                fit_valid = bool(selected_warp["fit_valid"])
                iou = float(selected_warp["iou"])
                containment = float(selected_warp["containment"])
                center_error = float(selected_warp["center_error"])
                area_ratio = float(selected_warp["area_ratio"])
                consistency = bool(selected_warp["consistency"])
            else:
                anchor_frame = int(primary_anchor_frame)
                source_points = target_points = np.empty(
                    (0, 2), dtype=np.float32,
                )
                visible_fraction = 0.0
                warped = residual = None
                fit_valid = False
                iou = 0.0
                containment = 0.0
                center_error = float("inf")
                area_ratio = 0.0
                consistency = False
            collision_instance = None
            collision_overlap = 0.0
            nested_overlap_instance = None
            nested_overlap = 0.0
            if warped is not None and not _valid_mask(current_mask):
                warped_area = max(int(warped.sum()), 1)
                for other in instances:
                    other_id = str(getattr(other, "instance_id"))
                    if other_id == instance_id:
                        continue
                    other_frames = observed_masks.get(other_id, ())
                    if frame_idx >= len(other_frames):
                        continue
                    other_mask = other_frames[frame_idx]
                    if other_mask is None:
                        continue
                    intersection = int(np.logical_and(
                        warped, other_mask,
                    ).sum())
                    overlap = float(intersection / warped_area)
                    other_area = max(int(other_mask.sum()), 1)
                    other_coverage = float(intersection / other_area)
                    other_semantic = str(getattr(
                        other, "label", other_id,
                    )).lower()
                    structural_or_container = any(
                        hint in other_semantic
                        for hint in (
                            *NON_OCCLUDING_SURFACE_HINTS,
                            *CONTAINER_HINTS,
                        )
                    )
                    passive_planar_support = bool(
                        any(
                            hint in other_semantic
                            for hint in PASSIVE_PLANAR_SUPPORT_HINTS
                        )
                        and _semantic_task_score(
                            other_semantic, task_instruction,
                        ) == 0.0
                        and _semantic_task_score(
                            other_semantic,
                            requested_manipulated_object,
                        ) == 0.0
                    )
                    # Object masks legitimately sit wholly inside a much
                    # larger tray, bowl, table, or counter mask.  The old
                    # one-sided overlap test called that an identity
                    # collision and erased otherwise coherent flow frames.
                    # Exempt only geometrically nested, semantically broad
                    # masks; same-size cross-label aliases still collide.
                    expected_nested_overlap = bool(
                        (structural_or_container or passive_planar_support)
                        and other_area >= 2.0 * warped_area
                        and other_coverage <= 0.35
                    )
                    if expected_nested_overlap:
                        if overlap > nested_overlap:
                            nested_overlap = overlap
                            nested_overlap_instance = other_id
                        continue
                    if overlap > collision_overlap:
                        collision_overlap = overlap
                        collision_instance = other_id
                if collision_overlap < 0.50:
                    collision_instance = None
            source = "none"
            # A RoboInter SAM2 mask is not merely another text-grounded SAM
            # proposal: a human reviewed its identity box, and the exact
            # episode/frame target box independently confirms the selected
            # track.  Its metric-gated subset lives in ``metric_masks``;
            # CoTracker disagreement must not replace the stronger direct
            # visibility observation.  The later robot-visible-layer pass
            # still clips genuinely occluded pixels, and can make a fully
            # hidden frame maskless, so this does not manufacture visibility
            # or admit rejected depth.
            if (
                frame_idx in reviewed_direct_frames
                and _valid_mask(current_mask)
            ):
                source = "sam31_observed"
            elif _valid_mask(current_mask) and (
                frame_idx == int(anchor_frame) or not fit_valid or consistency
            ):
                source = "sam31_observed"
            elif (
                fit_valid
                and visible_fraction >= config.flow_mask_min_visible_fraction
                and collision_instance is None
            ):
                robot_overlap = 0.0
                robot_mask = robot_masks[frame_idx] if frame_idx < len(robot_masks) else None
                if robot_mask is not None and warped is not None:
                    robot_overlap = float(
                        np.logical_and(warped, robot_mask).sum()
                        / max(int(warped.sum()), 1)
                    )
                if robot_overlap < config.robot_shape_exclusion_overlap:
                    instance.masks[frame_idx] = warped
                    if frame_idx < len(instance.scores):
                        flow_confidence = max(
                            0.05, 1.0 - float(residual) / residual_limit,
                        ) * visible_fraction
                        instance.scores[frame_idx] = float(np.clip(
                            0.55 * flow_confidence, 0.05, 0.65,
                        ))
                    source = "flow_fused" if _valid_mask(current_mask) else "flow_predicted_visible"
                else:
                    instance.masks[frame_idx] = None
                    if frame_idx < len(instance.scores):
                        instance.scores[frame_idx] = 0.0
                    source = "flow_predicted_occluded"
            else:
                if _valid_mask(current_mask):
                    rejected += 1
                instance.masks[frame_idx] = None
                if frame_idx < len(instance.scores):
                    instance.scores[frame_idx] = 0.0
                source = "flow_rejected" if _valid_mask(current_mask) else "none"
            per_frame.append({
                "mask_source": source,
                "flow_anchor_frame": int(anchor_frame),
                "flow_consistent": bool(consistency) if fit_valid else None,
                "flow_visible_fraction": round(visible_fraction, 4),
                "flow_fit_residual_px": (
                    round(float(residual), 3)
                    if residual is not None and np.isfinite(residual) else None
                ),
                "flow_mask_iou": round(float(iou), 4) if fit_valid else None,
                "flow_point_containment": (
                    round(float(containment), 4) if fit_valid else None
                ),
                "flow_center_error_diagonal": (
                    round(float(center_error), 5)
                    if np.isfinite(center_error) else None
                ),
                "flow_area_ratio": round(float(area_ratio), 4) if fit_valid else None,
                "flow_collision_instance": collision_instance,
                "flow_collision_overlap": (
                    round(float(collision_overlap), 4)
                    if collision_instance is not None else None
                ),
                "flow_nested_overlap_instance": nested_overlap_instance,
                "flow_nested_overlap": (
                    round(float(nested_overlap), 4)
                    if nested_overlap_instance is not None else None
                ),
            })
        if rejected:
            flags = getattr(instance, "identity_flags", None)
            if isinstance(flags, list):
                flags.append(f"flow_rejected_sam31_frames:{rejected}")
        bracketed = _repair_bracketed_droid_target_mask_holes(
            instance,
            observed_masks.get(instance_id, ()),
            per_frame,
            robot_masks,
            image_shape,
            config,
            dataset_name=dataset_name,
            requested_manipulated_object=requested_manipulated_object,
        )
        if bracketed:
            flags = getattr(instance, "identity_flags", None)
            if isinstance(flags, list):
                flags.append(f"flow_bracketed_target_holes:{bracketed}")
    return diagnostics


def _points_inside_mask(points: np.ndarray, mask: np.ndarray) -> float:
    if not len(points):
        return 0.0
    height, width = mask.shape[:2]
    xs = np.rint(points[:, 0]).astype(np.int64)
    ys = np.rint(points[:, 1]).astype(np.int64)
    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    if not valid.any():
        return 0.0
    inside = np.zeros(len(points), dtype=bool)
    inside[valid] = np.asarray(mask).astype(bool)[ys[valid], xs[valid]]
    return float(inside.mean())


def _points_inside_mask_flags(
    points: np.ndarray,
    mask: Optional[np.ndarray],
) -> np.ndarray:
    """Return one mask-membership flag per point, including invalid points."""
    points = np.asarray(points, dtype=np.float64)
    inside = np.zeros(len(points), dtype=bool)
    if mask is None or not len(points):
        return inside
    height, width = mask.shape[:2]
    finite = np.isfinite(points).all(axis=1)
    xs = np.zeros(len(points), dtype=np.int64)
    ys = np.zeros(len(points), dtype=np.int64)
    xs[finite] = np.rint(points[finite, 0]).astype(np.int64)
    ys[finite] = np.rint(points[finite, 1]).astype(np.int64)
    valid = finite & (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    if valid.any():
        inside[valid] = np.asarray(mask, dtype=bool)[ys[valid], xs[valid]]
    return inside


def _normalise_binary_mask(
    mask: Any,
    image_shape: Tuple[int, int],
) -> Optional[np.ndarray]:
    if mask is None:
        return None
    array = np.asarray(mask)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2 or int(np.asarray(array, dtype=bool).sum()) < 20:
        return None
    array = np.asarray(array, dtype=np.uint8)
    if array.shape != image_shape:
        array = cv2.resize(
            array,
            (int(image_shape[1]), int(image_shape[0])),
            interpolation=cv2.INTER_NEAREST,
        )
    return array.astype(bool)


def _prepare_robot_masks(
    robot_masks: Optional[Sequence[Any]],
    n_frames: int,
    image_shape: Tuple[int, int],
    dilation_pixels: int,
) -> Tuple[List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
    raw_masks: List[Optional[np.ndarray]] = [None] * n_frames
    expanded_masks: List[Optional[np.ndarray]] = [None] * n_frames
    if robot_masks is None:
        return raw_masks, expanded_masks
    kernel_size = max(1, 2 * int(dilation_pixels) + 1)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    for frame_idx in range(min(n_frames, len(robot_masks))):
        raw = _normalise_binary_mask(robot_masks[frame_idx], image_shape)
        if raw is None:
            continue
        raw_masks[frame_idx] = raw
        expanded_masks[frame_idx] = cv2.dilate(
            raw.astype(np.uint8), kernel, iterations=1,
        ).astype(bool)
    return raw_masks, expanded_masks


def _robot_occlusion_profile(
    instance: Any,
    tracks: Optional[np.ndarray],
    indices: Sequence[int],
    raw_robot_masks: Sequence[Optional[np.ndarray]],
    expanded_robot_masks: Sequence[Optional[np.ndarray]],
    n_frames: int,
    config: TemporalTrackingConfig,
) -> List[Dict[str, Any]]:
    """Measure robot/object overlap without making the robot a graph node.

    SAM masks for two different entities are commonly disjoint even when one
    visibly covers the other.  Therefore the score combines direct mask
    overlap, contact with a small dilated robot mask, and the fraction of the
    object's amodal flow points that fall behind the robot.
    """
    indices = np.asarray(indices, dtype=np.int64)
    result: List[Dict[str, Any]] = []
    for frame_idx in range(n_frames):
        raw_robot = raw_robot_masks[frame_idx]
        expanded_robot = expanded_robot_masks[frame_idx]
        object_mask = (
            _normalise_binary_mask(
                instance.masks[frame_idx], raw_robot.shape,
            )
            if raw_robot is not None
            and frame_idx < len(getattr(instance, "masks", ()))
            else None
        )
        direct_overlap = 0.0
        boundary_contact = 0.0
        if object_mask is not None and raw_robot is not None:
            denominator = max(
                1, min(int(object_mask.sum()), int(raw_robot.sum())),
            )
            direct_overlap = float(
                np.logical_and(object_mask, raw_robot).sum() / denominator
            )
            boundary_contact = float(
                np.logical_and(object_mask, expanded_robot).sum() / denominator
            )
        track_overlap = 0.0
        if (
            tracks is not None
            and raw_robot is not None
            and len(indices)
            and frame_idx < len(tracks)
        ):
            points = tracks[frame_idx, indices]
            track_overlap = float(
                _points_inside_mask_flags(points, expanded_robot).mean()
            )
        overlap = max(direct_overlap, boundary_contact, track_overlap)
        robot_occluded = bool(overlap >= config.robot_occlusion_overlap)
        shape_eligible = bool(
            overlap < config.robot_shape_exclusion_overlap
        )
        result.append({
            "robot_occluded": robot_occluded,
            "shape_evidence_eligible": shape_eligible,
            "overlap": float(overlap),
            "direct_mask_overlap": float(direct_overlap),
            "dilated_mask_contact": float(boundary_contact),
            "amodal_track_overlap": float(track_overlap),
        })
    return result


def _mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=bool)
    second = np.asarray(second, dtype=bool)
    if first.shape != second.shape:
        return 0.0
    union = int(np.logical_or(first, second).sum())
    return (
        float(np.logical_and(first, second).sum() / union)
        if union else 0.0
    )


def _structural_surface(instance: Any) -> bool:
    label = re.sub(
        r"[^a-z0-9]+",
        " ",
        str(getattr(instance, "label", "")).lower(),
    ).strip()
    text = " ".join((
        str(getattr(instance, "instance_id", "")),
        label,
        str(getattr(instance, "display_name", "")),
    )).lower()
    return (
        label == "surface"
        or label.endswith(" surface")
        or any(hint in text for hint in NON_OCCLUDING_SURFACE_HINTS)
    )


def _episode_static_consensus_mask(
    instance: Any,
    candidate_frames: Sequence[int],
    image_shape: Tuple[int, int],
    config: TemporalTrackingConfig,
) -> Tuple[Optional[np.ndarray], float, Dict[str, Any]]:
    """Build a deterministic full footprint from mutually consistent frames."""
    raw_timeline = getattr(instance, "raw_masks", ())
    masks: List[np.ndarray] = []
    frames: List[int] = []
    for frame_idx in candidate_frames:
        raw = (
            raw_timeline[frame_idx]
            if frame_idx < len(raw_timeline) else None
        )
        if not _valid_mask(raw) and frame_idx < len(instance.masks):
            raw = instance.masks[frame_idx]
        mask = _normalise_binary_mask(raw, image_shape)
        if mask is not None:
            masks.append(mask)
            frames.append(int(frame_idx))
    stationary_recovered_control = bool(
        "target_recovery_sparse_articulated_control"
        in set(getattr(instance, "identity_flags", ()) or ())
        and any(
            token in {"switch", "button", "toggle"}
            for token in str(getattr(instance, "label", "")).lower().replace(
                "-", " ",
            ).split()
        )
    )
    # A tiny mounted control can expose only two mutually consistent masks out
    # of three independently accepted contact observations; the third is often
    # partially covered by a fingertip.  The three-mask identity gate remains,
    # while the fixed-camera consensus itself uses the dominant pair.
    minimum = (
        2
        if stationary_recovered_control and len(masks) >= 3
        else max(1, int(config.static_consensus_min_frames))
    )
    if len(masks) < minimum:
        return None, 0.0, {
            "candidate_frames": frames,
            "consensus_frames": [],
            "reason": "insufficient_clear_frames",
        }

    similarities = np.asarray([
        [_mask_iou(first, second) for second in masks]
        for first in masks
    ], dtype=np.float64)
    threshold = float(config.static_consensus_pair_iou)
    medoid_index = max(
        range(len(masks)),
        key=lambda index: (
            int(np.sum(similarities[index] >= threshold)),
            float(np.sum(similarities[index])),
            int(masks[index].sum()),
            -frames[index],
        ),
    )
    cluster_indices = [
        index for index in range(len(masks))
        if similarities[medoid_index, index] >= threshold
    ]
    if len(cluster_indices) < minimum:
        return None, 0.0, {
            "candidate_frames": frames,
            "consensus_frames": [frames[index] for index in cluster_indices],
            "reason": "no_dominant_iou_cluster",
        }

    stack = np.stack([masks[index] for index in cluster_indices], axis=0)
    support = stack.mean(axis=0)
    core = support >= 0.50
    extension_threshold = (
        config.static_consensus_surface_extension
        if _structural_surface(instance)
        else config.static_consensus_object_extension
    )
    proposed = support >= float(extension_threshold)
    # Retain only support components attached to the majority core. This lets
    # large tables recover a temporarily hidden strip without accepting a
    # detached SAM hallucination elsewhere in the image.
    component_count, component_labels = cv2.connectedComponents(
        proposed.astype(np.uint8), connectivity=8,
    )
    consensus = np.zeros(image_shape, dtype=bool)
    for component_id in range(1, component_count):
        component = component_labels == component_id
        if np.logical_and(component, core).any():
            consensus |= component
    if _valid_mask(consensus):
        consensus = cv2.morphologyEx(
            consensus.astype(np.uint8),
            cv2.MORPH_CLOSE,
            np.ones((3, 3), dtype=np.uint8),
        ).astype(bool)
    else:
        consensus = masks[medoid_index].copy()
    cluster_iou = similarities[
        medoid_index, np.asarray(cluster_indices, dtype=np.int64)
    ]
    confidence = float(np.clip(
        0.55 * np.median(cluster_iou)
        + 0.45 * min(1.0, len(cluster_indices) / max(minimum + 2, 1)),
        0.0,
        1.0,
    ))
    return consensus, confidence, {
        "candidate_frames": frames,
        "consensus_frames": [frames[index] for index in cluster_indices],
        "medoid_frame": int(frames[medoid_index]),
        "median_medoid_iou": round(float(np.median(cluster_iou)), 4),
        "canonical_area_px": int(consensus.sum()),
        "reason": "ok",
        "stationary_recovered_control": stationary_recovered_control,
    }


def _stabilize_static_instance_masks(
    instances: MutableSequence[Any],
    selected_dynamic: set,
    robot_profiles: Mapping[str, Sequence[Mapping[str, Any]]],
    expanded_robot_masks: Sequence[Optional[np.ndarray]],
    image_shape: Tuple[int, int],
    config: TemporalTrackingConfig,
) -> Dict[str, List[Dict[str, Any]]]:
    """Freeze non-selected objects and expose only their unoccluded pixels."""
    output: Dict[str, List[Dict[str, Any]]] = {}
    n_frames = len(expanded_robot_masks)
    for instance in instances:
        instance_id = str(getattr(instance, "instance_id"))
        stationary_recovered_control = bool(
            "target_recovery_sparse_articulated_control"
            in set(getattr(instance, "identity_flags", ()) or ())
            and any(
                token in {"switch", "button", "toggle"}
                for token in str(getattr(instance, "label", "")).lower().replace(
                    "-", " ",
                ).split()
            )
        )
        if instance_id in selected_dynamic and not stationary_recovered_control:
            continue
        text = " ".join((
            instance_id,
            str(getattr(instance, "label", "")),
            str(getattr(instance, "display_name", "")),
        )).lower()
        if any(hint in text for hint in MANIPULATOR_HINTS):
            continue
        profile = robot_profiles.get(instance_id, ())
        clear_frames = [
            frame_idx for frame_idx in range(n_frames)
            if (
                frame_idx >= len(profile)
                or (
                    not bool(profile[frame_idx].get("robot_occluded", False))
                    and bool(profile[frame_idx].get(
                        "shape_evidence_eligible", True,
                    ))
                )
            )
        ]
        minimum = max(1, int(config.static_consensus_min_frames))
        raw_timeline = getattr(instance, "raw_masks", ())
        usable_clear_count = sum(
            frame_idx < len(raw_timeline)
            and _valid_mask(raw_timeline[frame_idx])
            for frame_idx in clear_frames
        )
        candidate_selection_source = "robot_clear_frames"
        if usable_clear_count < minimum:
            # A support surface can remain behind some part of the arm for the
            # entire clip. Rank all valid observations by robot overlap and
            # let the consensus support map combine the cleanest 40%; moving
            # arm pixels are still removed from the published visible layer.
            ranked = [
                frame_idx for frame_idx in range(n_frames)
                if frame_idx < len(raw_timeline)
                and _valid_mask(raw_timeline[frame_idx])
            ]
            ranked.sort(key=lambda frame_idx: (
                float(profile[frame_idx].get("overlap", 0.0))
                if frame_idx < len(profile) else 0.0,
                -(
                    float(instance.scores[frame_idx])
                    if frame_idx < len(instance.scores) else 0.0
                ),
                frame_idx,
            ))
            fallback_count = min(
                len(ranked),
                max(minimum, int(math.ceil(0.40 * len(ranked)))),
            )
            clear_frames = sorted(ranked[:fallback_count])
            candidate_selection_source = "lowest_robot_overlap_40pct"
        canonical, confidence, consensus_meta = _episode_static_consensus_mask(
            instance, clear_frames, image_shape, config,
        )
        consensus_meta["candidate_selection_source"] = (
            candidate_selection_source
        )
        if canonical is None:
            output[instance_id] = [{
                "state_frozen": False,
                "amodal_mask_source": "unavailable",
                "visible_mask_source": "original_timeline",
                "occlusion_fraction": None,
                "consensus": consensus_meta,
            } for _ in range(n_frames)]
            flags = getattr(instance, "identity_flags", None)
            if isinstance(flags, list):
                flags.append("static_consensus_unavailable")
            continue
        instance.amodal_masks = [canonical.copy() for _ in range(n_frames)]
        instance.amodal_mask_confidence = confidence
        raw_timeline = getattr(instance, "raw_masks", ())
        per_frame = []
        canonical_area = max(int(canonical.sum()), 1)
        for frame_idx in range(n_frames):
            robot = expanded_robot_masks[frame_idx]
            visible = (
                canonical.copy()
                if robot is None else np.logical_and(canonical, ~robot)
            )
            visible_fraction = float(visible.sum() / canonical_area)
            occlusion_fraction = float(1.0 - visible_fraction)
            raw = (
                _normalise_binary_mask(raw_timeline[frame_idx], image_shape)
                if frame_idx < len(raw_timeline) else None
            )
            outside_raw = (
                None if raw is None else (
                    raw if robot is None else np.logical_and(raw, ~robot)
                )
            )
            direct_iou = (
                _mask_iou(outside_raw, visible)
                if outside_raw is not None and _valid_mask(visible) else 0.0
            )
            direct_containment = 0.0
            if outside_raw is not None and _valid_mask(visible):
                intersection = int(np.logical_and(outside_raw, visible).sum())
                direct_containment = float(
                    intersection / max(
                        min(int(outside_raw.sum()), int(visible.sum())), 1,
                    )
                )
            direct_consistent = bool(
                direct_iou >= config.static_visible_mask_iou
                or direct_containment >= config.static_visible_containment
            )
            if visible_fraction < config.partial_threshold or not _valid_mask(visible):
                instance.masks[frame_idx] = None
                if frame_idx < len(instance.scores):
                    instance.scores[frame_idx] = 0.0
            else:
                instance.masks[frame_idx] = visible
                if frame_idx < len(instance.scores) and not direct_consistent:
                    instance.scores[frame_idx] = min(
                        max(confidence * visible_fraction, 0.05), 0.75,
                    )
            per_frame.append({
                "state_frozen": True,
                "amodal_mask_source": "static_episode_consensus",
                "visible_mask_source": (
                    "sam31_observed_consistent"
                    if direct_consistent else "static_consensus_visible"
                ),
                "published_visible_mask": bool(_valid_mask(instance.masks[frame_idx])),
                "occlusion_fraction": round(occlusion_fraction, 4),
                "visible_fraction": round(visible_fraction, 4),
                "raw_visible_iou": round(float(direct_iou), 4),
                "raw_visible_containment": round(float(direct_containment), 4),
                "amodal_mask_confidence": round(float(confidence), 4),
                "consensus": consensus_meta,
            })
        output[instance_id] = per_frame
    return output


def _clip_nonstatic_visible_masks_from_robot(
    instances: MutableSequence[Any],
    static_diagnostics: Mapping[str, Sequence[Mapping[str, Any]]],
    expanded_robot_masks: Sequence[Optional[np.ndarray]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Remove robot pixels from dynamic/requested masks without freezing them."""
    output: Dict[str, List[Dict[str, Any]]] = {}
    n_frames = len(expanded_robot_masks)
    for instance in instances:
        instance_id = str(getattr(instance, "instance_id"))
        existing = static_diagnostics.get(instance_id, ())
        if any(bool(item.get("state_frozen", False)) for item in existing):
            continue
        per_frame = []
        for frame_idx in range(n_frames):
            mask = (
                instance.masks[frame_idx]
                if frame_idx < len(instance.masks) else None
            )
            robot = expanded_robot_masks[frame_idx]
            original_area = (
                int(np.asarray(mask, dtype=bool).sum())
                if mask is not None else 0
            )
            clipped_area = original_area
            if _valid_mask(mask) and robot is not None:
                clipped = np.logical_and(
                    np.asarray(mask, dtype=bool), ~robot,
                )
                clipped_area = int(clipped.sum())
                if _valid_mask(clipped):
                    instance.masks[frame_idx] = clipped
                else:
                    instance.masks[frame_idx] = None
                    clipped_area = 0
                    if frame_idx < len(instance.scores):
                        instance.scores[frame_idx] = 0.0
            fraction = (
                float(1.0 - clipped_area / max(original_area, 1))
                if original_area else None
            )
            per_frame.append({
                "state_frozen": False,
                "amodal_mask_source": "none",
                "visible_mask_source": (
                    "robot_clipped_visible"
                    if fraction is not None and fraction > 0.0
                    else None
                ),
                "published_visible_mask": bool(
                    frame_idx < len(instance.masks)
                    and _valid_mask(instance.masks[frame_idx])
                ),
                "occlusion_fraction": (
                    round(float(fraction), 4) if fraction is not None else None
                ),
            })
        output[instance_id] = per_frame
    return output


def _weak_identity(instance: Any) -> bool:
    flags = set(getattr(instance, "identity_flags", ()))
    return (
        "single_reference_identity" in flags
        or float(getattr(instance, "identity_confidence", 0.0)) < 0.60
    )


def _semantic_reid_compatible(target: Any, candidate: Any) -> bool:
    """Reject geometrically plausible aliases with incompatible semantics."""
    target_label = re.sub(
        r"[^a-z0-9]+", " ", str(getattr(target, "label", "")).lower(),
    ).strip()
    candidate_label = re.sub(
        r"[^a-z0-9]+", " ", str(getattr(candidate, "label", "")).lower(),
    ).strip()
    if not target_label or not candidate_label:
        return False
    if any(hint in target_label for hint in STRUCTURAL_REID_HINTS):
        return False
    if any(hint in candidate_label for hint in STRUCTURAL_REID_HINTS):
        return False
    target_tokens = set(target_label.split())
    candidate_tokens = set(candidate_label.split())
    target_colors = target_tokens & COLOR_TOKENS
    candidate_colors = candidate_tokens & COLOR_TOKENS
    if target_colors and candidate_colors and target_colors.isdisjoint(candidate_colors):
        return False
    for family in REID_FAMILIES:
        if target_tokens & family and candidate_tokens & family:
            return True
    # Generic detector labels can bridge to a concrete category, but a noun
    # such as "broccoli piece" is not generic merely because it contains the
    # word "piece".  Strip only colors/material/size adjectives before deciding.
    generic = {"item", "object", "piece", "thing"}
    generic_modifiers = COLOR_TOKENS | {
        "big", "clear", "large", "little", "metal", "metallic", "plastic",
        "small", "transparent", "wood", "wooden",
    }

    def generic_only(tokens: set) -> bool:
        return bool(tokens & generic) and not (
            tokens - generic - generic_modifiers
        )

    return generic_only(target_tokens) or generic_only(candidate_tokens)


def _apply_cross_label_reidentification(
    instances: MutableSequence[Any],
    tracks: Optional[np.ndarray],
    visibility: Optional[np.ndarray],
    object_indices: Mapping[str, Sequence[int]],
    anchor_boxes: Mapping[str, Optional[np.ndarray]],
    width: int,
    height: int,
) -> Tuple[Dict[str, str], Dict[str, List[Dict[str, Any]]], Dict[str, set]]:
    """Transfer weak one-frame aliases without changing the stable identity."""
    aliases: Dict[str, str] = {}
    events: Dict[str, List[Dict[str, Any]]] = {
        str(getattr(instance, "instance_id")): [] for instance in instances
    }
    reidentified_frames: Dict[str, set] = {
        str(getattr(instance, "instance_id")): set() for instance in instances
    }
    if tracks is None or visibility is None:
        return aliases, events, reidentified_frames
    n_frames = tracks.shape[0]
    transferred_by_alias: Dict[str, int] = {}
    identity_roles: Dict[str, str] = {}
    for frame_idx in range(n_frames):
        proposals = []
        for target in instances:
            target_id = str(getattr(target, "instance_id"))
            target_masks = getattr(target, "masks", ())
            if frame_idx < len(target_masks) and _valid_mask(target_masks[frame_idx]):
                continue
            if not _weak_identity(target):
                continue
            indices = np.asarray(object_indices.get(target_id, ()), dtype=np.int64)
            if not len(indices):
                continue
            point_visibility = visibility[frame_idx, indices]
            visible_points = tracks[frame_idx, indices[point_visibility]]
            if len(visible_points) < 3:
                continue
            predicted_box = _footprint_bbox(
                tracks[frame_idx, indices], anchor_boxes.get(target_id), width, height,
            )
            for candidate in instances:
                candidate_id = str(getattr(candidate, "instance_id"))
                if candidate_id == target_id or not _weak_identity(candidate):
                    continue
                if len(getattr(candidate, "reference_frame_indices", ())) > 1:
                    continue
                if str(getattr(candidate, "label", "")) == str(getattr(target, "label", "")):
                    continue
                if not _semantic_reid_compatible(target, candidate):
                    continue
                candidate_masks = getattr(candidate, "masks", ())
                if frame_idx >= len(candidate_masks) or not _valid_mask(candidate_masks[frame_idx]):
                    continue
                candidate_mask = np.asarray(candidate_masks[frame_idx]).astype(bool)
                hit_fraction = _points_inside_mask(visible_points, candidate_mask)
                candidate_box = _mask_bbox(candidate_mask)
                predicted_area = max(_bbox_area(predicted_box), 1.0)
                candidate_area = max(_bbox_area(candidate_box), 1.0)
                intersection = _bbox_intersection(predicted_box, candidate_box)
                footprint_overlap = intersection / predicted_area
                symmetric_coverage = intersection / min(
                    predicted_area, candidate_area,
                )
                area_ratio = candidate_area / predicted_area
                if (
                    hit_fraction < 0.75
                    or footprint_overlap < 0.25
                    or symmetric_coverage < 0.50
                    or not 0.25 <= area_ratio <= 3.0
                ):
                    continue
                proposals.append((
                    0.75 * hit_fraction + 0.25 * min(1.0, footprint_overlap),
                    target,
                    candidate,
                    hit_fraction,
                    footprint_overlap,
                    len(visible_points),
                ))
        used_targets, used_candidates = set(), set()
        for score, target, candidate, hit_fraction, footprint_overlap, visible_count in sorted(
            proposals, key=lambda item: item[0], reverse=True,
        ):
            target_id = str(getattr(target, "instance_id"))
            candidate_id = str(getattr(candidate, "instance_id"))
            if target_id in used_targets or candidate_id in used_candidates:
                continue
            # Identity transfer is directional for the entire episode.  Once
            # an instance has acted as an alias it cannot later become a target,
            # and a canonical target cannot later be consumed as an alias.
            if (
                identity_roles.get(target_id) == "alias"
                or identity_roles.get(candidate_id) == "target"
            ):
                continue
            target.masks[frame_idx] = np.asarray(candidate.masks[frame_idx]).astype(bool)
            target.scores[frame_idx] = float(candidate.scores[frame_idx])
            candidate.masks[frame_idx] = None
            candidate.scores[frame_idx] = 0.0
            event = {
                "type": "cross_label_flow_reidentification",
                "frame_idx": int(frame_idx),
                "alias_instance_id": candidate_id,
                "alias_label": str(getattr(candidate, "label", candidate_id)),
                "visible_points": int(visible_count),
                "point_hit_fraction": round(float(hit_fraction), 4),
                "predicted_bbox_overlap": round(float(footprint_overlap), 4),
                "confidence": round(float(score), 4),
            }
            events[target_id].append(event)
            reidentified_frames[target_id].add(frame_idx)
            transferred_by_alias[candidate_id] = transferred_by_alias.get(candidate_id, 0) + 1
            identity_roles[target_id] = "target"
            identity_roles[candidate_id] = "alias"
            used_targets.add(target_id)
            used_candidates.add(candidate_id)

    retained = []
    for candidate in instances:
        candidate_id = str(getattr(candidate, "instance_id"))
        remaining = sum(_valid_mask(mask) for mask in getattr(candidate, "masks", ()))
        transferred = transferred_by_alias.get(candidate_id, 0)
        reference_count = len(getattr(candidate, "reference_frame_indices", ()))
        if transferred and remaining == 0 and reference_count <= 1:
            target_id = next(
                (
                    target_id for target_id, target_events in events.items()
                    if any(item["alias_instance_id"] == candidate_id for item in target_events)
                ),
                None,
            )
            if target_id is not None:
                aliases[candidate_id] = target_id
                continue
        retained.append(candidate)
    instances[:] = retained
    for instance in instances:
        visible = [
            frame_idx for frame_idx, mask in enumerate(getattr(instance, "masks", ()))
            if _valid_mask(mask)
        ]
        if visible:
            instance.first_visible_frame = visible[0]
            instance.last_visible_frame = visible[-1]
        instance_id = str(getattr(instance, "instance_id"))
        if events.get(instance_id):
            flags = set(getattr(instance, "identity_flags", ()))
            flags.add("flow_reidentified")
            instance.identity_flags = sorted(flags)
    return aliases, events, reidentified_frames


def _compress_states(values: Sequence[str]) -> List[Dict[str, Any]]:
    if not values:
        return []
    segments = []
    start = 0
    current = values[0]
    for index in range(1, len(values) + 1):
        value = values[index] if index < len(values) else None
        if value == current:
            continue
        segments.append({
            "start_frame": int(start),
            "end_frame": int(index - 1),
            "state": current,
        })
        start = index
        current = value
    return segments


def _semantic_task_score(label: str, task_instruction: Optional[str]) -> float:
    if not task_instruction:
        return 0.0
    normalise = lambda value: re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()
    semantic = normalise(label)
    task = normalise(task_instruction)
    if not semantic or not task:
        return 0.0
    if semantic in task:
        return 1.0
    tokens = [token for token in semantic.split() if len(token) > 2]
    return 0.7 if tokens and any(token in task.split() for token in tokens) else 0.0


def _gripper_centers(
    eef_points_2d: Optional[np.ndarray],
    eef_masks: Optional[Sequence[Any]],
    n_frames: int,
) -> List[Optional[np.ndarray]]:
    centers: List[Optional[np.ndarray]] = [None] * n_frames
    # A hand/CAD mask is useful as a fallback, but its centroid lies between
    # the palm and fingers and is not the physical contact point.  When a
    # calibrated EEF/TCP point is supplied it must win over the mask centroid.
    if eef_masks is not None:
        for frame_idx, mask in enumerate(eef_masks[:n_frames]):
            center = _mask_center(mask)
            if center is not None:
                centers[frame_idx] = center
    if eef_points_2d is not None:
        points = np.asarray(eef_points_2d, dtype=np.float64)
        if points.ndim == 2 and points.shape[1] >= 2:
            for frame_idx in range(min(n_frames, len(points))):
                if np.isfinite(points[frame_idx, :2]).all():
                    centers[frame_idx] = points[frame_idx, :2]
    return centers


def _mask_motion_steps(
    instance: Any,
    affines: Sequence[np.ndarray],
    diagonal: float,
    n_frames: int,
) -> np.ndarray:
    centers = [
        _mask_center(instance.masks[frame_idx])
        if frame_idx < len(instance.masks) else None
        for frame_idx in range(n_frames)
    ]
    result = np.zeros(n_frames, dtype=np.float64)
    for frame_idx in range(1, n_frames):
        if centers[frame_idx - 1] is None or centers[frame_idx] is None:
            continue
        expected = _apply_affine(
            centers[frame_idx - 1][None, :], affines[frame_idx],
        )[0]
        result[frame_idx] = float(
            np.linalg.norm(centers[frame_idx] - expected) / diagonal
        )
    return result


def _mask_contour_motion_steps(
    instance: Any,
    affines: Sequence[np.ndarray],
    diagonal: float,
    n_frames: int,
    *,
    exclusion_masks: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> np.ndarray:
    """Measure camera-compensated silhouette change outside robot occlusion."""
    result = np.zeros(n_frames, dtype=np.float64)
    masks = getattr(instance, "masks", ())
    for frame_idx in range(1, n_frames):
        if (
            frame_idx >= len(masks)
            or not _valid_mask(masks[frame_idx - 1])
            or not _valid_mask(masks[frame_idx])
        ):
            continue
        previous = np.asarray(masks[frame_idx - 1], dtype=np.uint8)
        current = np.asarray(masks[frame_idx], dtype=bool).copy()
        height, width = current.shape[:2]
        warped = cv2.warpAffine(
            previous,
            np.asarray(affines[frame_idx], dtype=np.float32),
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(bool)
        if exclusion_masks is not None:
            for index in (frame_idx - 1, frame_idx):
                if index < len(exclusion_masks) and exclusion_masks[index] is not None:
                    exclusion = np.asarray(exclusion_masks[index], dtype=bool)
                    warped &= ~exclusion
                    current &= ~exclusion
        if int(warped.sum()) < 20 or int(current.sum()) < 20:
            continue
        union = int(np.logical_or(warped, current).sum())
        if not union:
            continue
        iou = float(np.logical_and(warped, current).sum() / union)
        # Normalising the centroid term by image diagonal retains hinged motion
        # even when two large silhouettes continue to overlap substantially.
        previous_center = _mask_center(warped)
        current_center = _mask_center(current)
        center_motion = (
            float(np.linalg.norm(current_center - previous_center) / diagonal)
            if previous_center is not None and current_center is not None else 0.0
        )
        result[frame_idx] = max(1.0 - iou, center_motion)
    return result


def _deformation_steps(
    tracks: Optional[np.ndarray],
    visibility: Optional[np.ndarray],
    indices: Sequence[int],
    anchor_frame: int,
    n_frames: int,
    exclusion_masks: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> np.ndarray:
    result = np.zeros(n_frames, dtype=np.float64)
    if tracks is None or visibility is None or len(indices) < 5:
        return result
    indices = np.asarray(indices, dtype=np.int64)
    anchor_points = tracks[anchor_frame, indices]
    anchor_visible = visibility[anchor_frame, indices].copy()
    if exclusion_masks is not None and anchor_frame < len(exclusion_masks):
        anchor_visible &= ~_points_inside_mask_flags(
            anchor_points, exclusion_masks[anchor_frame],
        )
    for frame_idx in range(n_frames):
        valid = anchor_visible & visibility[frame_idx, indices]
        if exclusion_masks is not None and frame_idx < len(exclusion_masks):
            valid &= ~_points_inside_mask_flags(
                tracks[frame_idx, indices], exclusion_masks[frame_idx],
            )
        if int(valid.sum()) < 5:
            continue
        base = anchor_points[valid]
        current = tracks[frame_idx, indices[valid]]
        base_dist = np.linalg.norm(base[:, None, :] - base[None, :, :], axis=2)
        current_dist = np.linalg.norm(
            current[:, None, :] - current[None, :, :], axis=2,
        )
        upper = np.triu_indices(len(base), k=1)
        base_values = base_dist[upper]
        current_values = current_dist[upper]
        usable = base_values >= 2.0
        if usable.any():
            result[frame_idx] = float(np.median(
                np.abs(current_values[usable] / base_values[usable] - 1.0)
            ))
    return result


def _mask_shape_evidence(
    instance: Any,
    n_frames: int,
    eligible_frames: Optional[Sequence[bool]] = None,
) -> Tuple[np.ndarray, float, float, int]:
    """Return per-frame and robust mask-shape evidence.

    True pixel area is used instead of bounding-box area.  Frames known to be
    robot-occluded are withheld, so an arm sweeping across a rigid surface
    cannot manufacture a deformation event.
    """
    areas = np.full(n_frames, np.nan, dtype=np.float64)
    aspects = np.full(n_frames, np.nan, dtype=np.float64)
    eligible = np.ones(n_frames, dtype=bool)
    if eligible_frames is not None:
        supplied = np.asarray(eligible_frames, dtype=bool).reshape(-1)
        eligible[:min(n_frames, len(supplied))] = supplied[:n_frames]
    for frame_idx, mask in enumerate(getattr(instance, "masks", ())[:n_frames]):
        if not eligible[frame_idx]:
            continue
        box = _mask_bbox(mask)
        if box is None:
            continue
        areas[frame_idx] = float(np.asarray(mask, dtype=bool).sum())
        aspects[frame_idx] = (
            (box[2] - box[0]) / max(box[3] - box[1], 1.0)
        )

    def robust_range(values: Sequence[float]) -> float:
        array = np.asarray(values, dtype=np.float64)
        array = array[np.isfinite(array)]
        if len(array) < 3:
            return 0.0
        median = max(float(np.median(array)), 1e-6)
        return float((np.percentile(array, 80) - np.percentile(array, 20)) / median)

    valid = np.isfinite(areas) & np.isfinite(aspects)
    steps = np.zeros(n_frames, dtype=np.float64)
    if valid.any():
        reference_area = max(float(np.median(areas[valid])), 1e-6)
        reference_aspect = max(float(np.median(aspects[valid])), 1e-6)
        steps[valid] = np.maximum(
            np.abs(areas[valid] / reference_area - 1.0),
            np.abs(aspects[valid] / reference_aspect - 1.0),
        )
    return (
        steps,
        robust_range(areas),
        robust_range(aspects),
        int(valid.sum()),
    )


def _relative_mask_shape_change(instance: Any) -> Tuple[float, float]:
    """Compatibility wrapper used by older diagnostic callers."""
    masks = getattr(instance, "masks", ())
    _, area_change, aspect_change, _ = _mask_shape_evidence(
        instance, len(masks),
    )
    return area_change, aspect_change


def _build_occlusion_edges(
    evidence: Mapping[str, TemporalObjectEvidence],
) -> List[Dict[str, Any]]:
    pair_samples: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for target_id, item in evidence.items():
        for state in item.temporal_states:
            if state.get("visibility_state") not in {
                "partially_occluded", "fully_occluded",
            }:
                continue
            evidence_by_id = {
                str(value.get("instance_id")): value
                for value in state.get("occlusion_evidence", ())
            }
            for occluder in state.get("occluded_by", ()):
                occlusion_evidence = evidence_by_id.get(str(occluder), {})
                pair_samples.setdefault((str(occluder), target_id), []).append({
                    "frame_idx": int(state["frame_idx"]),
                    "visible_fraction": state.get("visible_fraction"),
                    "visibility_state": state.get("visibility_state"),
                    "hidden_track_overlap": occlusion_evidence.get(
                        "hidden_track_overlap"
                    ),
                    "confidence": state.get("confidence", 0.0),
                    "trusted": False,
                    "reasons": [
                        "flow_visibility_loss_with_mask_overlap",
                        "depth_order_unverified",
                    ],
                })
    edges = []
    for (source, target), samples in sorted(pair_samples.items()):
        frames = sorted(int(sample["frame_idx"]) for sample in samples)
        segments = []
        if frames:
            start = previous = frames[0]
            for frame in frames[1:] + [None]:
                if frame is not None and frame == previous + 1:
                    previous = frame
                    continue
                segments.append({
                    "start_frame": int(start),
                    "end_frame": int(previous),
                    "relation": "occludes",
                    "trusted": False,
                })
                if frame is not None:
                    start = previous = frame
        edges.append({
            "source": source,
            "target": target,
            "relation": "occludes",
            "inverse_relation": "occluded_by",
            "trusted": False,
            "samples": samples,
            "segments": segments,
        })
    return edges


def _compress_activity_frames(
    primary: Sequence[Optional[str]],
    passive: Sequence[Sequence[str]],
    scores: Mapping[str, Sequence[float]],
    overrides: Mapping[str, bool],
) -> List[Dict[str, Any]]:
    segments = []
    if not primary:
        return segments
    start = 0
    signature = (primary[0], tuple(passive[0]))
    for frame_idx in range(1, len(primary) + 1):
        current = (
            (primary[frame_idx], tuple(passive[frame_idx]))
            if frame_idx < len(primary) else None
        )
        if current == signature:
            continue
        active_id, passive_ids = signature
        if active_id is not None or passive_ids:
            confidence_values = []
            if active_id is not None:
                confidence_values.extend(scores.get(active_id, ())[start:frame_idx])
            segments.append({
                "start_frame": int(start),
                "end_frame": int(frame_idx - 1),
                "primary_instance_id": active_id,
                "passive_instance_ids": list(passive_ids),
                "confidence": round(
                    float(np.median(confidence_values)) if confidence_values else 0.0,
                    4,
                ),
                "prior_override": bool(
                    (active_id is not None and overrides.get(active_id, False))
                    or any(overrides.get(value, False) for value in passive_ids)
                ),
            })
        if frame_idx < len(primary):
            start = frame_idx
            signature = current
    return segments


def build_temporal_scene_analysis(
    *,
    images: Sequence[Any],
    instances: MutableSequence[Any],
    cotracker_client: Any = None,
    dataset_name: str = "unknown",
    task_instruction: Optional[str] = None,
    requested_manipulated_object: Optional[str] = None,
    eef_points_2d: Optional[np.ndarray] = None,
    eef_masks: Optional[Sequence[Any]] = None,
    robot_occluder_masks: Optional[Sequence[Any]] = None,
    robot_occluder_source: Optional[str] = None,
    gripper_states: Optional[np.ndarray] = None,
    maximum_operated_objects: Optional[int] = None,
    preferred_manipulated_instance_ids: Optional[Sequence[str]] = None,
    config: Optional[TemporalTrackingConfig] = None,
    logger: Any = None,
) -> TemporalSceneAnalysis:
    """Analyse every object with at most one batched CoTracker request.

    ``instances`` is intentionally mutable.  A conservative flow-backed alias
    match transfers the candidate observation to the stable instance and
    removes only aliases that have no observations left.
    """
    config = config or TemporalTrackingConfig()
    frames = [np.asarray(image, dtype=np.uint8) for image in images]
    n_frames = len(frames)
    if n_frames == 0:
        return TemporalSceneAnalysis(0, "empty_video", {})
    for instance in instances:
        masks = list(getattr(instance, "masks", ()))
        raw_masks = list(getattr(instance, "raw_masks", ()))
        if len(raw_masks) != len(masks):
            instance.raw_masks = [
                None if mask is None else np.asarray(mask, dtype=bool).copy()
                for mask in masks
            ]
    height, width = frames[0].shape[:2]
    diagonal = max(float(math.hypot(width, height)), 1.0)
    gripper_centers = _gripper_centers(eef_points_2d, eef_masks, n_frames)
    gripper_activity = np.zeros(n_frames, dtype=np.float64)
    if gripper_states is not None:
        openings = np.asarray(gripper_states, dtype=np.float64).reshape(-1)
        if len(openings) >= 2:
            changes = np.abs(np.diff(openings))
            finite = changes[np.isfinite(changes)]
            normalizer = max(
                0.03,
                float(np.percentile(finite, 90)) if len(finite) else 0.03,
            )
            normalized = np.clip(changes / normalizer, 0.0, 1.0)
            usable = min(len(normalized), n_frames - 1)
            gripper_activity[:usable] = np.maximum(
                gripper_activity[:usable], normalized[:usable],
            )
            gripper_activity[1:usable + 1] = np.maximum(
                gripper_activity[1:usable + 1], normalized[:usable],
            )
    anchors = {}
    flow_anchors = {}
    anchor_boxes = {}
    for instance in instances:
        instance_id = str(getattr(instance, "instance_id"))
        anchor = _best_anchor(instance)
        if anchor is not None:
            anchors[instance_id] = anchor
            flow_anchors[instance_id] = _flow_anchor_candidates(instance)
            anchor_boxes[instance_id] = _mask_bbox(anchor[1])
    interaction_reserve = (
        min(int(config.interaction_discovery_queries), int(config.max_queries))
        if any(center is not None for center in gripper_centers) else 0
    )
    allocation, background_budget = _allocate_object_points(
        instances, anchors, config, reserved_queries=interaction_reserve,
    )
    queries, object_indices, object_anchor_groups = [], {}, {}
    for instance in instances:
        instance_id = str(getattr(instance, "instance_id"))
        count = allocation.get(instance_id, 0)
        if count <= 0 or instance_id not in anchors:
            object_indices[instance_id] = []
            object_anchor_groups[instance_id] = []
            continue
        candidates = flow_anchors.get(instance_id) or [anchors[instance_id]]
        minimum_group_points = max(3, int(config.flow_mask_min_points))
        if count < 2 * minimum_group_points:
            candidates = candidates[:1]
        group_count = len(candidates)
        group_sizes = [count // group_count] * group_count
        for group_index in range(count % group_count):
            group_sizes[group_index] += 1
        all_indices = []
        groups = []
        for (anchor_frame, anchor_mask, _), group_size in zip(
            candidates, group_sizes,
        ):
            boundary = min(
                config.boundary_points,
                max(0, group_size // 4),
            )
            points = _sample_mask(anchor_mask, group_size, boundary)
            group_indices = []
            for x, y in points:
                group_indices.append(len(queries))
                all_indices.append(len(queries))
                queries.append([float(anchor_frame), float(x), float(y)])
            groups.append((
                int(anchor_frame),
                np.asarray(anchor_mask, dtype=bool),
                group_indices,
            ))
        object_indices[instance_id] = all_indices
        object_anchor_groups[instance_id] = groups
    background_frame = n_frames // 2
    background_points = _background_queries(
        instances, background_frame, height, width,
        max(0, config.max_queries - len(queries)), config.background_grid,
    )[:background_budget]
    background_indices = []
    for x, y in background_points:
        background_indices.append(len(queries))
        queries.append([float(background_frame), float(x), float(y)])
    interaction_points = _interaction_discovery_queries(
        gripper_centers,
        gripper_activity,
        instances,
        (
            robot_occluder_masks
            if robot_occluder_masks is not None else eef_masks
        ),
        height,
        width,
        diagonal,
        config,
        min(interaction_reserve, max(0, config.max_queries - len(queries))),
    )
    interaction_indices = []
    for frame_idx, x, y in interaction_points:
        interaction_indices.append(len(queries))
        queries.append([float(frame_idx), float(x), float(y)])
    query_array = np.asarray(queries, dtype=np.float32).reshape(-1, 3)
    tracks = visibility = None
    source = "mask_only"
    error = None
    if cotracker_client is not None and len(query_array):
        for attempt in range(2):
            try:
                raw_tracks, raw_visibility = cotracker_client.track(
                    np.stack(frames, axis=0),
                    query_array,
                    backward_tracking=True,
                    grid_size=0,
                )
                tracks, visibility = _normalise_track_output(
                    raw_tracks, raw_visibility, n_frames, len(query_array),
                )
                if tracks is None:
                    raise ValueError("unexpected CoTracker output shape")
                source = "batched_cotracker"
                error = None
                break
            except Exception as exc:  # Service failures must remain non-fatal.
                error = f"{type(exc).__name__}: {exc}"
                if logger is not None:
                    logger.warning(
                        "Object CoTracker request %d/2 failed: %s",
                        attempt + 1, exc,
                    )
        if tracks is None and logger is not None:
            logger.warning(
                "Object CoTracker unavailable after one retry; "
                "using mask-only temporal fallback"
            )
    affines = _estimate_background_affines(
        tracks, visibility, background_indices, n_frames,
    )
    aliases, identity_events, reidentified_frames = _apply_cross_label_reidentification(
        instances, tracks, visibility, object_indices, anchor_boxes, width, height,
    )
    retained_ids = {str(getattr(instance, "instance_id")) for instance in instances}
    robot_mask_dilation = max(
        1, int(round(diagonal * config.robot_mask_dilation_diagonal)),
    )
    effective_robot_masks = (
        robot_occluder_masks
        if robot_occluder_masks is not None else eef_masks
    )
    effective_robot_source = str(
        robot_occluder_source
        or ("eef_fallback" if eef_masks is not None else "unavailable")
    )
    raw_robot_masks, expanded_robot_masks = _prepare_robot_masks(
        effective_robot_masks,
        n_frames,
        (height, width),
        robot_mask_dilation,
    )
    unassigned_motion_proposals = _unassigned_motion_proposals(
        tracks,
        visibility,
        [*background_indices, *interaction_indices],
        interaction_indices,
        affines,
        instances,
        expanded_robot_masks,
        width,
        height,
        diagonal,
        config,
    )
    (
        unassigned_motion_proposals,
        unassigned_motion_tracks,
    ) = _link_unassigned_motion_proposals(
        unassigned_motion_proposals,
        diagonal,
        maximum_tracks=config.motion_hypothesis_budget,
    )
    mask_refinement = _refine_instance_masks_with_flow(
        instances,
        tracks,
        visibility,
        object_indices,
        anchors,
        object_anchor_groups,
        raw_robot_masks,
        (height, width),
        config,
        task_instruction=task_instruction,
        requested_manipulated_object=requested_manipulated_object,
        dataset_name=dataset_name,
    )
    evidence: Dict[str, TemporalObjectEvidence] = {}
    per_frame_motion: Dict[str, np.ndarray] = {}
    per_frame_activity: Dict[str, np.ndarray] = {}
    robot_profiles: Dict[str, List[Dict[str, Any]]] = {}
    raw_dynamic: Dict[str, bool] = {}
    strong_override: Dict[str, bool] = {}

    for instance in instances:
        instance_id = str(getattr(instance, "instance_id"))
        label = str(getattr(instance, "label", instance_id))
        indices = np.asarray(object_indices.get(instance_id, ()), dtype=np.int64)
        anchor_frame = anchors.get(instance_id, (0, None, 0.0))[0]
        instruction_task_score = _semantic_task_score(
            label, task_instruction,
        )
        requested_task_score = _semantic_task_score(
            label, requested_manipulated_object,
        )
        task_score = max(instruction_task_score, requested_task_score)
        robot_profile = _robot_occlusion_profile(
            instance,
            tracks,
            indices,
            raw_robot_masks,
            expanded_robot_masks,
            n_frames,
            config,
        )
        robot_profiles[instance_id] = robot_profile
        shape_eligible_frames = [
            bool(item["shape_evidence_eligible"])
            for item in robot_profile
        ]
        residual_steps = np.zeros(n_frames, dtype=np.float64)
        residual_vectors = []
        visible_pair_frames = 0
        if tracks is not None and visibility is not None and len(indices):
            for frame_idx in range(1, n_frames):
                valid = (
                    visibility[frame_idx - 1, indices]
                    & visibility[frame_idx, indices]
                )
                valid &= ~_points_inside_mask_flags(
                    tracks[frame_idx - 1, indices],
                    expanded_robot_masks[frame_idx - 1],
                )
                valid &= ~_points_inside_mask_flags(
                    tracks[frame_idx, indices],
                    expanded_robot_masks[frame_idx],
                )
                if not valid.any():
                    continue
                previous = tracks[frame_idx - 1, indices[valid]]
                current = tracks[frame_idx, indices[valid]]
                expected = _apply_affine(previous, affines[frame_idx])
                residual = current - expected
                norms = np.linalg.norm(residual, axis=1) / diagonal
                residual_steps[frame_idx] = float(np.percentile(norms, 80))
                residual_vectors.append(np.median(residual, axis=0))
                visible_pair_frames += 1
        total_ratio = (
            float(np.linalg.norm(np.sum(residual_vectors, axis=0)) / diagonal)
            if residual_vectors else 0.0
        )
        sustained_steps = int(np.sum(residual_steps >= config.motion_step_diagonal))
        mask_steps = _mask_motion_steps(instance, affines, diagonal, n_frames)
        contour_steps = _mask_contour_motion_steps(
            instance,
            affines,
            diagonal,
            n_frames,
            exclusion_masks=expanded_robot_masks,
        )
        deformation_steps = _deformation_steps(
            tracks, visibility, indices, int(anchor_frame), n_frames,
            exclusion_masks=expanded_robot_masks,
        )
        (
            mask_shape_steps,
            area_change,
            aspect_change,
            shape_evidence_frames,
        ) = _mask_shape_evidence(
            instance,
            n_frames,
            eligible_frames=shape_eligible_frames,
        )
        action_class = classify_manipulation_action(
            label,
            task_instruction,
            instance_kind=str(getattr(instance, "instance_kind", "object")),
        )
        deformable = action_class == "deformable"
        flow_deform_frames = int(np.sum(
            deformation_steps >= config.deform_strain,
        ))
        mask_deform_frames = int(np.sum(
            mask_shape_steps >= config.deform_strain,
        ))
        moving = (
            total_ratio >= config.motion_total_diagonal
            or sustained_steps >= config.motion_min_frames
        )
        mask_motion_frames = int(np.sum(
            mask_steps >= config.motion_step_diagonal,
        ))
        articulated_contour_frames = int(np.sum(
            contour_steps >= config.articulated_contour_change,
        ))
        eef_proximity = np.zeros(n_frames, dtype=np.float64)
        for frame_idx in range(n_frames):
            object_mask = (
                instance.masks[frame_idx]
                if frame_idx < len(instance.masks) else None
            )
            if gripper_centers[frame_idx] is not None:
                distance_px = _point_to_mask_distance(
                    gripper_centers[frame_idx], object_mask,
                )
                if distance_px is not None:
                    eef_proximity[frame_idx] = float(np.exp(
                        -distance_px
                        / max(config.eef_contact_scale_diagonal * diagonal, 1.0)
                    ))
            if (
                eef_masks is not None
                and frame_idx < len(eef_masks)
                and _valid_mask(eef_masks[frame_idx])
                and _valid_mask(object_mask)
            ):
                eef_mask = np.asarray(eef_masks[frame_idx], dtype=bool)
                distance = cv2.distanceTransform(
                    (~eef_mask).astype(np.uint8), cv2.DIST_L2, 3,
                )[np.asarray(object_mask, dtype=bool)]
                if len(distance):
                    eef_proximity[frame_idx] = max(
                        eef_proximity[frame_idx],
                        float(np.exp(
                            -float(np.min(distance))
                            / max(
                                config.eef_contact_scale_diagonal * diagonal,
                                1.0,
                            )
                        )),
                    )
        eef_interaction_frames = int(np.sum(eef_proximity >= 0.45))
        flow_shape_signal = flow_deform_frames >= config.deform_min_frames
        area_shape_signal = area_change >= config.deform_strain
        aspect_shape_signal = aspect_change >= config.deform_strain
        deformation_signal_count = int(sum((
            flow_shape_signal,
            area_shape_signal,
            aspect_shape_signal,
        )))
        robot_evidence_available = any(
            mask is not None for mask in raw_robot_masks
        ) or any(center is not None for center in gripper_centers)
        interaction_supported = bool(
            eef_interaction_frames >= config.deform_min_interaction_frames
            or (
                eef_interaction_frames >= 1
                and task_score >= config.deform_task_override
            )
            or (not robot_evidence_available and flow_shape_signal)
        )
        deforming = bool(
            deformable
            and shape_evidence_frames >= config.deform_min_shape_frames
            and deformation_signal_count >= 2
            and interaction_supported
        )
        structural_motion_suppressed = bool(
            _structural_surface(instance)
            and requested_task_score < config.deform_task_override
        )
        articulated_moving = bool(
            action_class == "articulated"
            and articulated_contour_frames
            >= config.articulated_min_contour_frames
            and eef_interaction_frames >= config.deform_min_interaction_frames
        )
        selection_moving = bool(
            (moving or articulated_moving) and not structural_motion_suppressed
        )
        raw_dynamic[instance_id] = selection_moving or deforming
        frame_motion_components = [
            residual_steps / max(config.motion_step_diagonal, 1e-9),
            deformation_steps / max(config.deform_strain, 1e-9),
            mask_shape_steps / max(config.deform_strain, 1e-9),
        ]
        if action_class == "articulated":
            frame_motion_components.append(
                contour_steps
                / max(config.articulated_contour_change, 1e-9)
            )
        frame_motion = np.maximum.reduce(frame_motion_components)
        if structural_motion_suppressed:
            frame_motion = np.zeros_like(frame_motion)
        per_frame_motion[instance_id] = frame_motion

        activity = np.zeros(n_frames, dtype=np.float64)
        mask_component = np.clip(
            mask_steps / config.motion_step_diagonal, 0.0, 1.0,
        )
        shape_component = np.clip(
            np.maximum(deformation_steps, mask_shape_steps)
            / config.deform_strain,
            0.0,
            1.0,
        )
        for frame_idx in range(n_frames):
            flow_component = float(np.clip(frame_motion[frame_idx], 0.0, 1.0))
            geometry_component = float(max(mask_component[frame_idx], shape_component[frame_idx]))
            eef_component = float(eef_proximity[frame_idx])
            activity[frame_idx] = (
                0.35 * flow_component
                + 0.25 * geometry_component
                + 0.25 * eef_component
                + 0.05 * float(gripper_activity[frame_idx])
                + 0.10 * task_score
            )
        per_frame_activity[instance_id] = activity
        activity_score = float(np.percentile(activity, 90)) if len(activity) else 0.0
        identity_confidence = float(np.clip(
            getattr(instance, "identity_confidence", 0.0), 0.0, 1.0,
        ))
        observed_ratio = sum(
            _valid_mask(mask) for mask in getattr(instance, "masks", ())
        ) / max(n_frames, 1)
        # A single seed can produce a very coherent but semantically wrong
        # CoTracker trajectory (often the gripper or a container).  Preserve it
        # as motion evidence, but rank persistent identities first.  If no
        # better track exists, the low-support candidate can still be selected.
        identity_support = 0.20 + 0.60 * identity_confidence + 0.20 * min(
            1.0, observed_ratio / 0.30,
        )
        selection_score = activity_score * identity_support
        high_visibility_frames = 0
        if visibility is not None and len(indices):
            high_visibility_frames = int(np.sum(
                visibility[:, indices].mean(axis=1) >= config.partial_threshold
            ))
        else:
            high_visibility_frames = sum(_valid_mask(mask) for mask in instance.masks)
        flow_strength = max(
            total_ratio / max(config.motion_total_diagonal, 1e-9),
            (float(np.percentile(residual_steps, 80)) / max(config.motion_step_diagonal, 1e-9))
            if len(residual_steps) else 0.0,
        )
        mask_corroborated = bool(
            mask_motion_frames >= config.motion_min_frames
            or articulated_contour_frames
            >= config.articulated_min_contour_frames
            or deformation_signal_count >= 2
        )
        strong_override[instance_id] = bool(
            not structural_motion_suppressed
            and high_visibility_frames >= 3
            and mask_corroborated
            and (
                flow_strength >= 2.0
                or deforming
            )
        )
        robot_occlusion_frames = int(sum(
            bool(item["robot_occluded"]) for item in robot_profile
        ))
        robot_shape_excluded_frames = int(sum(
            not bool(item["shape_evidence_eligible"])
            for item in robot_profile
        ))
        robot_overlap_max = max(
            (float(item["overlap"]) for item in robot_profile),
            default=0.0,
        )
        motion_evidence = {
            "action_class": action_class,
            "flow_total_diagonal_ratio": round(total_ratio, 5),
            "flow_p80_step_diagonal_ratio": round(
                float(np.percentile(residual_steps, 80)) if len(residual_steps) else 0.0,
                5,
            ),
            "flow_sustained_frames": sustained_steps,
            "flow_visible_pair_frames": int(visible_pair_frames),
            "mask_motion_frames": int(mask_motion_frames),
            "articulated_contour_frames": int(
                articulated_contour_frames
            ),
            "articulated_contour_change_max": round(
                float(np.max(contour_steps, initial=0.0)), 4,
            ),
            "nonrigid_strain_max": round(float(np.max(deformation_steps, initial=0.0)), 4),
            "nonrigid_strain_frames": flow_deform_frames,
            "mask_nonrigid_frames": mask_deform_frames,
            "mask_area_change_ratio": round(area_change, 4),
            "mask_aspect_change_ratio": round(aspect_change, 4),
            "shape_evidence_frames": int(shape_evidence_frames),
            "deformation_positive_signals": int(deformation_signal_count),
            "deformation_required_signals": 2,
            "deformation_interaction_supported": bool(interaction_supported),
            "eef_interaction_frames": int(eef_interaction_frames),
            "eef_boundary_interaction_frames": int(
                eef_interaction_frames
            ),
            "gripper_activity_frames": int(np.sum(gripper_activity >= 0.5)),
            "robot_occlusion_frames": robot_occlusion_frames,
            "robot_shape_excluded_frames": robot_shape_excluded_frames,
            "robot_overlap_max": round(robot_overlap_max, 4),
            "robot_mask_dilation_px": int(robot_mask_dilation),
            "activity_score": round(activity_score, 4),
            "selection_score": round(selection_score, 4),
            "identity_support": round(identity_support, 4),
            "observed_mask_ratio": round(observed_ratio, 4),
            "task_prior": round(task_score, 4),
            "instruction_task_prior": round(instruction_task_score, 4),
            "requested_object_prior": round(requested_task_score, 4),
            "raw_moving": bool(moving),
            "selection_moving": bool(selection_moving),
            "articulated_moving": bool(articulated_moving),
            "raw_deforming": bool(deforming),
            "structural_motion_suppressed": bool(
                structural_motion_suppressed
            ),
            "strong_override_evidence": bool(strong_override[instance_id]),
        }
        evidence[instance_id] = TemporalObjectEvidence(
            instance_id=instance_id,
            motion_evidence=motion_evidence,
            identity_events=list(identity_events.get(instance_id, ())),
            activity_score=activity_score,
            selection_score=selection_score,
        )

    instance_by_id = {
        str(getattr(instance, "instance_id")): instance for instance in instances
    }

    def is_manipulator(instance_id: str) -> bool:
        instance = instance_by_id[instance_id]
        text = " ".join((
            instance_id,
            str(getattr(instance, "label", "")),
            str(getattr(instance, "display_name", "")),
        )).lower()
        return any(hint in text for hint in MANIPULATOR_HINTS)

    manipulator_candidates = sorted(
        instance_id for instance_id, value in raw_dynamic.items()
        if value and is_manipulator(instance_id)
    )
    dynamic_candidates = sorted(
        [
            instance_id for instance_id, value in raw_dynamic.items()
            if value and instance_id not in manipulator_candidates
        ],
        key=lambda instance_id: evidence[instance_id].selection_score,
        reverse=True,
    )
    dataset = str(dataset_name or "unknown").strip().lower()
    parsed_multi_object_task = (
        droid_instruction_has_multiple_operated_objects(task_instruction)
    )
    caller_limit = None
    if maximum_operated_objects is not None:
        caller_limit = max(1, min(3, int(maximum_operated_objects)))
    explicit_multi_object_task = bool(
        parsed_multi_object_task
        and (caller_limit is None or caller_limit > 1)
    )
    default_budget = 3 if dataset == "fractal" or explicit_multi_object_task else 1
    # Fractal commonly has several manipulated objects.  Bridge/DROID retain
    # the one-object prior unless the direct-object grammar explicitly says
    # otherwise (``two cans``, ``both doors``, or two distinct action
    # targets).  Even then, candidates still need the normal flow/contact
    # evidence and the hard episode budget remains three.
    maximum_dynamic_objects = (
        3 if dataset == "fractal" or explicit_multi_object_task else 1
    )
    if caller_limit is not None:
        maximum_dynamic_objects = min(maximum_dynamic_objects, caller_limit)
        default_budget = min(default_budget, maximum_dynamic_objects)
    # A later formal identity gate (for example RoboInter target ownership +
    # DROID GT depth) can rerun temporal analysis with the verified instance
    # reserved in the small dynamic-object budget.  The preference does not
    # create an identity: callers may supply only IDs already present in this
    # analysis, and the first pass always runs without it.  Remaining slots
    # still require the ordinary flow/contact evidence below.
    preferred = list(dict.fromkeys(
        str(instance_id)
        for instance_id in (preferred_manipulated_instance_ids or ())
        if str(instance_id) in instance_by_id
        and str(instance_id) not in manipulator_candidates
    ))[:maximum_dynamic_objects]
    remaining_dynamic = [
        instance_id for instance_id in dynamic_candidates
        if instance_id not in set(preferred)
    ]
    selected = [
        *preferred,
        *remaining_dynamic[:max(0, default_budget - len(preferred))],
    ]
    overrides = []
    suppressed = list(manipulator_candidates)
    for instance_id in remaining_dynamic[
        max(0, default_budget - len(preferred)):
    ]:
        if (
            strong_override.get(instance_id, False)
            and len(selected) < maximum_dynamic_objects
        ):
            selected.append(instance_id)
            overrides.append(instance_id)
            evidence[instance_id].prior_override = True
        else:
            suppressed.append(instance_id)
    selected_set = set(selected)

    # The metric graph may legitimately recover a unique object-list target
    # when flow motion is weak or briefly hidden. Preserve its original
    # per-frame masks here; freezing it before that recovery would erase the
    # very motion/deformation that the downstream operated-object path needs.
    requested_static_exclusions = {
        str(getattr(instance, "instance_id"))
        for instance in instances
        if requested_manipulated_object
        and _semantic_task_score(
            str(getattr(instance, "label", "")),
            requested_manipulated_object,
        ) >= config.deform_task_override
        and "target_recovery_sparse_articulated_control"
        not in set(getattr(instance, "identity_flags", ()) or ())
    }
    static_stabilization_exclusions = (
        selected_set | requested_static_exclusions
    )

    static_mask_diagnostics = _stabilize_static_instance_masks(
        instances,
        static_stabilization_exclusions,
        robot_profiles,
        expanded_robot_masks,
        (height, width),
        config,
    )
    nonstatic_clip_diagnostics = _clip_nonstatic_visible_masks_from_robot(
        instances,
        static_mask_diagnostics,
        expanded_robot_masks,
    )
    for instance_id, per_frame in nonstatic_clip_diagnostics.items():
        if not any(
            bool(item.get("state_frozen", False))
            for item in static_mask_diagnostics.get(instance_id, ())
        ):
            static_mask_diagnostics[instance_id] = per_frame

    # Build temporal visibility and amodal footprint states after alias transfer.
    low_visibility_run: Dict[str, int] = {instance_id: 0 for instance_id in retained_ids}
    for instance in instances:
        instance_id = str(getattr(instance, "instance_id"))
        item = evidence[instance_id]
        indices = np.asarray(object_indices.get(instance_id, ()), dtype=np.int64)
        anchor_box = anchor_boxes.get(instance_id)
        robot_profile = robot_profiles[instance_id]
        last_confidence = 0.0
        last_observed_frame = None
        frame_motion_states = []
        for frame_idx in range(n_frames):
            robot_state = robot_profile[frame_idx]
            static_diagnostic = (
                static_mask_diagnostics.get(instance_id, [])[frame_idx]
                if frame_idx < len(static_mask_diagnostics.get(instance_id, ()))
                else {}
            )
            state_frozen = bool(static_diagnostic.get("state_frozen", False))
            static_occlusion_fraction = static_diagnostic.get(
                "occlusion_fraction"
            )
            robot_occluded = bool(
                robot_state["robot_occluded"]
                or (
                    static_occlusion_fraction is not None
                    and float(static_occlusion_fraction) > 0.01
                )
            )
            mask_diagnostic = (
                mask_refinement.get(instance_id, [])[frame_idx]
                if frame_idx < len(mask_refinement.get(instance_id, ()))
                else {}
            )
            mask_source = str(mask_diagnostic.get("mask_source") or "none")
            visible_mask_source = str(
                static_diagnostic.get("visible_mask_source") or mask_source
            )
            observed = bool(
                frame_idx < len(instance.masks)
                and _valid_mask(instance.masks[frame_idx])
                and mask_source in {"sam31_observed", "sam_observed"}
            )
            publication_mask_source = (
                mask_source
                if observed or mask_source not in MASKLESS_SOURCES
                else visible_mask_source
                if state_frozen
                and frame_idx < len(instance.masks)
                and _valid_mask(instance.masks[frame_idx])
                else mask_source
            )
            raw_visible_fraction = 1.0 if observed and not len(indices) else 0.0
            frame_points = None
            if tracks is not None and visibility is not None and len(indices):
                raw_visible_fraction = float(visibility[frame_idx, indices].mean())
                frame_points = tracks[frame_idx, indices]
            footprint = _footprint_bbox(frame_points, anchor_box, width, height)
            if state_frozen and getattr(instance, "amodal_masks", None):
                amodal_mask = instance.amodal_masks[frame_idx]
                if _valid_mask(amodal_mask):
                    footprint = _mask_bbox(amodal_mask)
            center = (
                np.asarray([(footprint[0] + footprint[2]) / 2.0,
                            (footprint[1] + footprint[3]) / 2.0])
                if footprint is not None else _mask_center(
                    instance.masks[frame_idx] if frame_idx < len(instance.masks) else None
                )
            )
            if state_frozen and footprint is not None:
                center = np.asarray([
                    (footprint[0] + footprint[2]) / 2.0,
                    (footprint[1] + footprint[3]) / 2.0,
                ])
            in_frame_fraction = 1.0
            if frame_points is not None and len(frame_points):
                finite = np.isfinite(frame_points).all(axis=1)
                inside = finite & (
                    (frame_points[:, 0] >= 0) & (frame_points[:, 0] < width)
                    & (frame_points[:, 1] >= 0) & (frame_points[:, 1] < height)
                )
                in_frame_fraction = float(inside.mean())
            occluders = []
            # Bounding-box overlap alone made large support surfaces occlude
            # every object in every frame.  Occlusion now requires actual
            # flow visibility loss and overlap between the hidden tracked
            # points and another object's observed mask.
            if (
                footprint is not None
                and raw_visible_fraction < config.visible_threshold
                and 1.0 - in_frame_fraction < config.out_of_view_fraction
            ):
                point_visible = None
                if visibility is not None and len(indices):
                    point_visible = visibility[frame_idx, indices]
                for other in instances:
                    other_id = str(getattr(other, "instance_id"))
                    if (
                        other_id == instance_id
                        or _structural_surface(other)
                        or frame_idx >= len(other.masks)
                        or not _valid_mask(other.masks[frame_idx])
                    ):
                        continue
                    other_mask = np.asarray(
                        other.masks[frame_idx], dtype=bool,
                    )
                    if frame_points is not None and point_visible is not None:
                        hidden_points = frame_points[~point_visible]
                        overlap = _points_inside_mask(hidden_points, other_mask)
                    else:
                        footprint_area = max(_bbox_area(footprint), 1.0)
                        overlap = (
                            _bbox_intersection(
                                footprint, _mask_bbox(other_mask),
                            ) / footprint_area
                        )
                    if overlap >= config.occlusion_overlap:
                        occluders.append((
                            overlap,
                            float(getattr(other, "semantic_confidence", 0.0)),
                            other_id,
                            other_mask,
                        ))
            occluders.sort(key=lambda value: (-value[0], -value[1], value[2]))
            selected_occluders = []
            selected_masks = []
            for overlap, _, other_id, other_mask in occluders:
                if any(
                    _mask_iou(other_mask, selected) >= 0.75
                    for selected in selected_masks
                ):
                    continue
                selected_occluders.append((overlap, other_id))
                selected_masks.append(other_mask)
                if len(selected_occluders) >= 2:
                    break
            occluded_by = [value[1] for value in selected_occluders]
            occlusion_evidence = [
                {
                    "instance_id": other_id,
                    "hidden_track_overlap": round(float(overlap), 4),
                }
                for overlap, other_id in selected_occluders
            ]
            if state_frozen and static_occlusion_fraction is not None:
                raw_visible_fraction = float(
                    static_diagnostic.get("visible_fraction", 0.0)
                )
                if raw_visible_fraction < config.partial_threshold:
                    visibility_state = "fully_occluded"
                elif raw_visible_fraction < config.visible_threshold:
                    visibility_state = "partially_occluded"
                else:
                    visibility_state = (
                        "partially_occluded" if robot_occluded else "visible"
                    )
            elif 1.0 - in_frame_fraction >= config.out_of_view_fraction:
                visibility_state = "out_of_view"
                occluded_by = []
                occlusion_evidence = []
            elif raw_visible_fraction >= config.visible_threshold:
                visibility_state = (
                    "partially_occluded" if robot_occluded else "visible"
                )
            elif occluded_by and raw_visible_fraction < config.partial_threshold:
                visibility_state = "fully_occluded"
            elif occluded_by:
                visibility_state = "partially_occluded"
            elif robot_occluded and raw_visible_fraction < config.partial_threshold:
                visibility_state = "fully_occluded"
            elif robot_occluded:
                visibility_state = "partially_occluded"
            elif observed:
                visibility_state = "visible"
            else:
                low_visibility_run[instance_id] += 1
                visibility_state = "tracking_lost"
            if observed or visibility_state == "visible":
                low_visibility_run[instance_id] = 0
            effective_observed = bool(
                observed
                and visibility_state not in {"fully_occluded", "out_of_view"}
            )
            score = (
                float(instance.scores[frame_idx])
                if effective_observed and frame_idx < len(instance.scores) else 0.0
            )
            if effective_observed:
                last_confidence = max(score, raw_visible_fraction, 0.25)
                last_observed_frame = frame_idx
                confidence = last_confidence
                observation_source = (
                    "flow_reidentified"
                    if frame_idx in reidentified_frames.get(instance_id, set())
                    else mask_source
                )
                pose_source = (
                    "static_episode_consensus" if state_frozen else "observed_mask"
                )
            elif state_frozen and center is not None:
                confidence = float(static_diagnostic.get(
                    "amodal_mask_confidence", 0.0,
                )) * max(raw_visible_fraction, 0.25)
                observation_source = visible_mask_source
                pose_source = "static_episode_consensus"
            elif center is not None:
                gap = (
                    frame_idx - last_observed_frame
                    if last_observed_frame is not None else frame_idx + 1
                )
                confidence = max(0.05, last_confidence or 0.5) * config.confidence_decay ** gap
                observation_source = (
                    mask_source
                    if mask_source not in {"none", "flow_rejected"}
                    else "flow_prediction"
                )
                pose_source = "last_reliable_pose" if last_observed_frame is not None else "flow_prediction"
            else:
                confidence = 0.0
                observation_source = "none"
                pose_source = "unavailable"
            frame_dynamic_value = per_frame_motion[instance_id][frame_idx]
            if item.motion_evidence.get("structural_motion_suppressed", False):
                frame_motion_state = (
                    "unknown"
                    if visibility_state in {"tracking_lost", "out_of_view"}
                    else "static"
                )
            elif evidence[instance_id].motion_evidence["raw_deforming"] and frame_dynamic_value >= 1.0:
                frame_motion_state = "deforming"
            elif frame_dynamic_value >= 1.0:
                frame_motion_state = "moving"
            elif visibility_state in {"tracking_lost", "out_of_view"}:
                frame_motion_state = "unknown"
            else:
                frame_motion_state = "static"
            frame_motion_states.append(frame_motion_state)
            aggregate_state: Dict[str, Any] = {}
            if str(getattr(instance, "instance_kind", "object")) == "aggregate":
                direct_counts = getattr(
                    instance, "aggregate_component_counts", (),
                )
                if frame_idx < len(direct_counts) and int(direct_counts[frame_idx]) > 0:
                    component_count = int(direct_counts[frame_idx])
                elif frame_idx < len(instance.masks) and _valid_mask(
                    instance.masks[frame_idx]
                ):
                    component_count = max(1, int(cv2.connectedComponents(
                        np.asarray(instance.masks[frame_idx], dtype=np.uint8),
                        connectivity=8,
                    )[0] - 1))
                else:
                    component_count = 0
                aggregate_state["aggregate_component_count"] = component_count
            item.temporal_states.append({
                "frame_idx": int(frame_idx),
                **aggregate_state,
                "visibility_state": visibility_state,
                "observed": effective_observed,
                "observation_source": observation_source,
                # Static-consensus pixels are a real published visible mask,
                # not a maskless frame. Keep ``observed`` false so they never
                # inflate the count of independent SAM3.1 anchors.
                "mask_source": publication_mask_source,
                "visible_mask_source": visible_mask_source,
                "amodal_mask_source": static_diagnostic.get(
                    "amodal_mask_source", "none",
                ),
                "amodal_mask_confidence": static_diagnostic.get(
                    "amodal_mask_confidence", 0.0,
                ),
                "published_visible_mask": bool(
                    static_diagnostic.get(
                        "published_visible_mask",
                        frame_idx < len(instance.masks)
                        and _valid_mask(instance.masks[frame_idx]),
                    )
                ),
                "state_frozen": state_frozen,
                "occlusion_fraction": static_occlusion_fraction,
                "flow_anchor_frame": mask_diagnostic.get(
                    "flow_anchor_frame"
                ),
                "flow_consistent": mask_diagnostic.get("flow_consistent"),
                "flow_visible_fraction": mask_diagnostic.get(
                    "flow_visible_fraction"
                ),
                "flow_fit_residual_px": mask_diagnostic.get(
                    "flow_fit_residual_px"
                ),
                "flow_mask_iou": mask_diagnostic.get("flow_mask_iou"),
                "flow_point_containment": mask_diagnostic.get(
                    "flow_point_containment"
                ),
                "flow_collision_instance": mask_diagnostic.get(
                    "flow_collision_instance"
                ),
                "flow_collision_overlap": mask_diagnostic.get(
                    "flow_collision_overlap"
                ),
                "flow_nested_overlap_instance": mask_diagnostic.get(
                    "flow_nested_overlap_instance"
                ),
                "flow_nested_overlap": mask_diagnostic.get(
                    "flow_nested_overlap"
                ),
                "visible_fraction": round(float(raw_visible_fraction), 4),
                "center_uv": (
                    [round(float(center[0]), 2), round(float(center[1]), 2)]
                    if center is not None and np.isfinite(center).all() else None
                ),
                "amodal_bbox_uv": (
                    [round(float(value), 2) for value in footprint]
                    if footprint is not None and np.isfinite(footprint).all() else None
                ),
                "pose_source": pose_source,
                "eef_proximity": round(float(eef_proximity[frame_idx]), 4),
                "eef_center_uv": (
                    [
                        round(float(gripper_centers[frame_idx][0]), 2),
                        round(float(gripper_centers[frame_idx][1]), 2),
                    ]
                    if gripper_centers[frame_idx] is not None
                    and np.isfinite(gripper_centers[frame_idx]).all()
                    else None
                ),
                "motion_state": frame_motion_state,
                "interaction_state": "none",
                "occluded_by": occluded_by,
                "non_graph_occluders": (
                    ["robot_manipulator"] if robot_occluded else []
                ),
                "robot_occluded": robot_occluded,
                "robot_occlusion_overlap": round(
                    float(robot_state["overlap"]), 4,
                ),
                "shape_evidence_eligible": bool(
                    robot_state["shape_evidence_eligible"]
                ),
                "occlusion_evidence": occlusion_evidence + ([{
                    "entity_type": "robot_manipulator",
                    "graph_node": False,
                    "overlap": round(float(robot_state["overlap"]), 4),
                    "direct_mask_overlap": round(
                        float(robot_state["direct_mask_overlap"]), 4,
                    ),
                    "dilated_mask_contact": round(
                        float(robot_state["dilated_mask_contact"]), 4,
                    ),
                    "amodal_track_overlap": round(
                        float(robot_state["amodal_track_overlap"]), 4,
                    ),
                }] if robot_occluded else []),
                "confidence": round(float(np.clip(confidence, 0.0, 1.0)), 4),
            })
        item.motion_segments = _compress_states(frame_motion_states)
        if instance_id in selected_set:
            item.motion_state = (
                "deforming"
                if item.motion_evidence["raw_deforming"] else "moving"
            )
        elif raw_dynamic.get(instance_id, False):
            item.motion_state = "unknown"
            item.motion_evidence["sparsity_prior_suppressed"] = True
        else:
            visible_evidence = sum(
                state["visibility_state"] in {"visible", "partially_occluded"}
                for state in item.temporal_states
            )
            item.motion_state = "static" if visible_evidence >= 3 else "unknown"
        item.motion_evidence["selected_by_sparse_prior"] = instance_id in selected_set
        item.motion_evidence["prior_override"] = instance_id in overrides
        item.motion_evidence["manipulator_excluded"] = (
            instance_id in manipulator_candidates
        )
        instance.temporal_states = item.temporal_states
        instance.motion_state = item.motion_state
        instance.motion_evidence = item.motion_evidence
        instance.motion_segments = item.motion_segments
        instance.identity_events = item.identity_events

    # One actively manipulated object per frame; other selected movers are passive.
    primary: List[Optional[str]] = [None] * n_frames
    passive: List[List[str]] = [[] for _ in range(n_frames)]
    hysteresis = {instance_id: False for instance_id in selected}
    for frame_idx in range(n_frames):
        active_candidates = []
        moving_candidates = []
        for instance_id in selected:
            score = float(per_frame_activity[instance_id][frame_idx])
            threshold = config.activity_exit if hysteresis[instance_id] else config.activity_enter
            hysteresis[instance_id] = bool(
                score >= threshold and per_frame_motion[instance_id][frame_idx] >= 0.5
            )
            if per_frame_motion[instance_id][frame_idx] >= 1.0:
                moving_candidates.append(instance_id)
            if hysteresis[instance_id]:
                active_candidates.append(instance_id)
        if active_candidates:
            primary[frame_idx] = max(
                active_candidates,
                key=lambda value: per_frame_activity[value][frame_idx],
            )
        passive[frame_idx] = sorted(
            value for value in moving_candidates if value != primary[frame_idx]
        )
        for instance_id in selected:
            state = evidence[instance_id].temporal_states[frame_idx]
            if instance_id == primary[frame_idx]:
                state["interaction_state"] = "actively_manipulated"
            elif instance_id in passive[frame_idx]:
                state["interaction_state"] = "passively_moved"

    active_segments = _compress_activity_frames(
        primary, passive, per_frame_activity,
        {instance_id: instance_id in overrides for instance_id in selected},
    )
    occlusion_edges = _build_occlusion_edges(evidence)
    motion_policy = {
        "dataset": dataset,
        "gripper_excluded": True,
        "default_episode_dynamic_budget": int(default_budget),
        "maximum_episode_dynamic_objects": maximum_dynamic_objects,
        "maximum_episode_dynamic_objects_source": (
            "caller_contract"
            if caller_limit is not None else "dataset_and_instruction_prior"
        ),
        "default_active_objects_per_frame": 1,
        "soft_constraint": True,
        "explicit_multistage_task": {
            "enabled": bool(explicit_multi_object_task),
            "source": (
                "parsed_direct_object_plurality"
                if explicit_multi_object_task else "single_object_prior"
            ),
            "maximum_operated_objects": int(maximum_dynamic_objects),
        },
        "selected_instances": selected,
        "manipulator_excluded_instances": manipulator_candidates,
        "prior_overrides": overrides,
        "suppressed_instances": suppressed,
        "static_stabilization_exclusions": sorted(
            static_stabilization_exclusions
        ),
        "requested_target_static_exclusions": sorted(
            requested_static_exclusions
        ),
        "robot_occlusion_policy": {
            "version": "whole_arm_static_consensus_v1",
            "mask_source": effective_robot_source,
            "robot_is_graph_node": False,
            "flow_points_inside_robot_mask_excluded": True,
            "shape_frames_with_robot_overlap_excluded": True,
            "mask_dilation_px": int(robot_mask_dilation),
            "occlusion_overlap_threshold": float(
                config.robot_occlusion_overlap
            ),
            "shape_exclusion_overlap_threshold": float(
                config.robot_shape_exclusion_overlap
            ),
            "static_objects_use_episode_consensus": True,
            "static_visible_masks_clip_expanded_robot": True,
        },
        "deformation_policy": {
            "rigid_by_default": True,
            "minimum_shape_frames": int(config.deform_min_shape_frames),
            "minimum_positive_signals": 2,
            "interaction_evidence_required": True,
            "structural_surface_motion_requires_task_override": True,
        },
        "activity_weights": {
            "flow": 0.40,
            "mask_or_geometry": 0.25,
            "gripper_or_eef": 0.25,
            "task_semantics": 0.10,
        },
        "unassigned_motion_proposals": unassigned_motion_proposals,
        "unassigned_motion_tracks": unassigned_motion_tracks,
        "interaction_discovery": {
            "query_budget": int(config.interaction_discovery_queries),
            "query_count": len(interaction_indices),
            "maximum_episode_hypotheses": int(
                config.motion_hypothesis_budget
            ),
            "shares_primary_cotracker_request": True,
        },
    }
    analysis = TemporalSceneAnalysis(
        n_frames=n_frames,
        source=source,
        objects=evidence,
        occlusion_edges=occlusion_edges,
        manipulated_objects=selected,
        active_object_segments=active_segments,
        motion_policy=motion_policy,
        identity_aliases=aliases,
        query_count=len(query_array),
        background_point_count=len(background_indices),
        error=error,
    )
    if logger is not None:
        logger.info(
            "Temporal object analysis: source=%s queries=%d background=%d "
            "dynamic=%s aliases=%s",
            source, len(query_array), len(background_indices), selected, aliases,
        )
    return analysis


def _normalised_center(state: Mapping[str, Any], width: int, height: int) -> Optional[np.ndarray]:
    center = state.get("center_uv")
    if center is None or len(center) != 2:
        return None
    array = np.asarray(center, dtype=np.float64)
    if not np.isfinite(array).all():
        return None
    return np.asarray([array[0] / max(width, 1), array[1] / max(height, 1)])


def _normalised_bbox(state: Mapping[str, Any], width: int, height: int) -> Optional[np.ndarray]:
    box = state.get("amodal_bbox_uv")
    if box is None or len(box) != 4:
        return None
    array = np.asarray(box, dtype=np.float64)
    if not np.isfinite(array).all():
        return None
    return array / np.asarray([width, height, width, height], dtype=np.float64)


def _image_relation_sample(
    source_state: Mapping[str, Any],
    target_state: Mapping[str, Any],
    width: int,
    height: int,
    frame_idx: Optional[int] = None,
) -> Dict[str, Any]:
    source = _normalised_center(source_state, width, height)
    target = _normalised_center(target_state, width, height)
    if source is None or target is None:
        return {
            "frame_idx": frame_idx,
            "valid": False,
            "trusted": False,
            "delta_uv_normalized": None,
            "relations": [],
            "inverse_relations": [],
            "confidence": 0.0,
            "reasons": ["image_center_unavailable"],
        }
    delta = source - target
    relations, inverse = [], []
    if abs(delta[0]) >= 0.03:
        relation = "right_of" if delta[0] > 0 else "left_of"
        relations.append(relation)
        inverse.append("left_of" if relation == "right_of" else "right_of")
    if abs(delta[1]) >= 0.03:
        relation = "below" if delta[1] > 0 else "above"
        relations.append(relation)
        inverse.append("above" if relation == "below" else "below")
    source_box = _normalised_bbox(source_state, width, height)
    target_box = _normalised_bbox(target_state, width, height)
    overlap = _bbox_intersection(source_box, target_box)
    if overlap > 0.0:
        relations.append("overlaps")
        inverse.append("overlaps")
    distance = float(np.linalg.norm(delta))
    proximity = "near" if distance <= 0.25 else "far"
    relations.append(proximity)
    inverse.append(proximity)
    confidence = min(
        float(source_state.get("confidence", 0.0)),
        float(target_state.get("confidence", 0.0)),
    ) * 0.5
    return {
        "frame_idx": frame_idx,
        "valid": True,
        "trusted": False,
        "delta_uv_normalized": [round(float(value), 5) for value in delta],
        "center_distance_normalized": round(distance, 5),
        "relations": relations,
        "inverse_relations": inverse,
        "confidence": round(float(np.clip(confidence, 0.0, 1.0)), 4),
        "reasons": ["image_space_fallback"],
    }


def _compress_relation_samples(samples: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    segments = []
    if not samples:
        return segments
    signature = None
    start = None
    valid_samples = []
    for sample in list(samples) + [None]:
        current = (
            (
                bool(sample.get("valid")),
                tuple(sample.get("relations", ())),
            )
            if sample is not None else None
        )
        if signature is None and sample is not None:
            signature = current
            start = int(sample.get("frame_idx", 0))
            valid_samples = [sample]
            continue
        if current == signature:
            valid_samples.append(sample)
            continue
        if signature is not None and valid_samples:
            segments.append({
                "start_frame": int(start),
                "end_frame": int(valid_samples[-1].get("frame_idx", start)),
                "valid": bool(signature[0]),
                "relations": list(signature[1]),
                "trusted": False,
                "confidence": round(float(np.median([
                    float(value.get("confidence", 0.0)) for value in valid_samples
                ])), 4),
            })
        if sample is not None:
            signature = current
            start = int(sample.get("frame_idx", 0))
            valid_samples = [sample]
    return segments


def structural_fallback_scene_graph(
    *,
    n_frames: int,
    reasons: Sequence[str],
    task_instruction: Optional[str] = None,
    tracking_source: str = "unavailable",
) -> Dict[str, Any]:
    """Return an explicit, serialisable graph node instead of an empty shell."""
    root = {
        "instance_id": "scene_root",
        "label": "scene",
        "display_name": "scene",
        "node_type": "scene_root",
        "role": "scene_root",
        "geometry_status": "unavailable",
        "confidence": 0.0,
        "motion_state": "unknown",
        "temporal_states": [],
        "quality_flags": sorted(set(str(value) for value in reasons)),
    }
    return {
        "schema_version": 3,
        "success": False,
        "graph_type": "instance_spatiotemporal",
        "graph_mode": "structural_fallback",
        "coordinate_frame": "unavailable",
        "n_frames": int(n_frames),
        "manipulated_object": None,
        "manipulated_object_source": "unknown",
        "manipulated_objects": [],
        "active_object_segments": [],
        "instances": [root],
        "nodes": [root],
        "static_edges": [],
        "dynamic_edges": [],
        "occlusion_edges": [],
        "snapshots": {"initial": None, "final": None},
        "identity_conflicts": [],
        "motion_policy": {},
        "quality": {
            "trusted": False,
            "approximate": True,
            "confidence": 0.0,
            "reasons": sorted(set(str(value) for value in reasons)),
        },
        "annotation_status": {
            "success": False,
            "metric_only": True,
            "confidence": 0.0,
            "failure_stage": "scene_graph",
            "failure_code": classify_annotation_failure(reasons),
            "reasons": sorted(set(str(value) for value in reasons)),
        },
        "calibration": {
            "success": False,
            "publishable": False,
            "trusted": False,
            "status": "unavailable",
            "confidence": 0.0,
            "reasons": sorted(set(str(value) for value in reasons)),
        },
        "metadata": {
            "task_instruction": task_instruction,
            "tracking_source": tracking_source,
            "non_empty_fallback": True,
        },
    }


def classify_annotation_failure(reasons: Sequence[str]) -> str:
    """Map verbose contract reasons to one production aggregation bucket."""
    text = " ".join(str(value).lower() for value in reasons)
    ordered = (
        ("missing_task_instruction", ("missing_task_instruction",)),
        ("missing_interaction_target", ("missing_interaction_target",)),
        ("no_action", ("no_action", "did_not_move")),
        ("task_action_mismatch", ("task_action_mismatch", "target_mismatch")),
        ("manipulated_instance_ambiguous", (
            "manipulated_instance_ambiguous",
        )),
        ("target_recovery_failed", (
            "target_recovery_failed", "target_behavior_mismatch",
            "manipulated_object_validation_failed",
        )),
        ("instruction_reference_missing", (
            "required_instruction_reference_missing",
        )),
        ("aggregate_recovery_failed", ("aggregate_recovery", "aggregate_")),
        ("target_cross_label_collision", (
            "identity_conflict", "cross_label", "candidate_margin_ambiguous",
        )),
        ("target_never_detected", (
            "target_never_detected", "no_object_instances", "segmentation_unavailable",
        )),
        ("target_sparse", (
            "target_sparse", "manipulated_object_unknown", "low_coverage",
            "interaction_unverified",
        )),
        ("calibration_failed", ("calibration", "alignment")),
        ("metric_graph_incomplete", (
            "metric_", "scene_graph_contract", "manipulated_geometry_incomplete",
            "dynamic_metric_relation_incomplete", "required_instance_metric_unavailable",
            "retained_metric_graph_disconnected",
        )),
    )
    for code, markers in ordered:
        if any(marker in text for marker in markers):
            return code
    return "scene_graph_failed"


def metric_scene_graph_rejection(
    *,
    n_frames: int,
    reasons: Sequence[str],
    instances: Sequence[Any] = (),
    task_instruction: Optional[str] = None,
    tracking_source: str = "unavailable",
    failure_stage: str = "calibration",
    calibration_status: str = "unavailable",
    calibration_success: Optional[bool] = None,
    calibration_confidence: float = 0.0,
    calibration_reasons: Sequence[str] = (),
    motion_policy: Optional[Mapping[str, Any]] = None,
    recovery_diagnostics: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Return a metric-only rejection record without image-space relations.

    Formal annotation must still leave an auditable JSON when calibration or
    metric graph construction fails.  The record deliberately contains no
    pixel/normalised relation measurements and is never accepted as a
    successful Scene Graph V3 annotation.
    """
    rejection_reasons = sorted(set(str(value) for value in reasons))
    calibration_reasons = sorted(set(
        str(value) for value in calibration_reasons
    ))
    if calibration_success is None:
        calibration_success = str(calibration_status) in {"ok", "weak"}
    resolved_motion_policy = dict(motion_policy or {})
    resolved_recovery = dict(
        recovery_diagnostics
        or resolved_motion_policy.get("manipulated_object_recovery")
        or {}
    )
    if resolved_recovery:
        resolved_motion_policy["manipulated_object_recovery"] = (
            resolved_recovery
        )
    resolved_validation = dict(
        resolved_motion_policy.get("manipulated_object_validation") or {}
    )
    resolved_validation.setdefault(
        "version", MANIPULATED_OBJECT_VALIDATION_VERSION,
    )
    # Annotation success and target-validation success are independent audit
    # dimensions.  A graph rejected for calibration or incomplete metric
    # geometry must not erase an already verified target.  Callers that have
    # no validation result still receive an explicit rejected status.
    if not str(resolved_validation.get("status") or "").strip():
        resolved_validation["status"] = "rejected"
    resolved_validation.setdefault("requested_label", None)
    resolved_validation.setdefault("selected_instance_ids", [])
    resolved_motion_policy["manipulated_object_validation"] = (
        resolved_validation
    )
    failure_code = str(resolved_recovery.get("failure_code") or "").strip()
    if not failure_code:
        failure_code = classify_annotation_failure(rejection_reasons)
    nodes = []
    for ordinal, instance in enumerate(instances, start=1):
        instance_id = str(getattr(instance, "instance_id", f"object_{ordinal}"))
        label = str(getattr(instance, "label", instance_id))
        temporal_diagnostics = []
        for state in getattr(instance, "temporal_states", ()):
            temporal_diagnostics.append({
                key: state.get(key)
                for key in (
                    "frame_idx", "visibility_state", "observed",
                    "mask_source", "flow_consistent",
                    "flow_visible_fraction", "flow_collision_instance",
                    "robot_occluded", "robot_occlusion_overlap",
                    "motion_state", "interaction_state", "confidence",
                )
            })
        mask_timeline = summarize_mask_timeline(temporal_diagnostics)
        nodes.append({
            "instance_id": instance_id,
            "label": label,
            "display_name": str(getattr(instance, "display_name", label)),
            "display_index": int(
                getattr(instance, "display_index", ordinal) or ordinal
            ),
            "node_type": "object",
            "instance_kind": str(getattr(instance, "instance_kind", "object")),
            "role": "unknown",
            "geometry_status": "metric_unavailable",
            "confidence": 0.0,
            "identity_confidence": round(float(np.clip(
                getattr(instance, "identity_confidence", 0.0), 0.0, 1.0,
            )), 4),
            "semantic_confidence": round(float(np.clip(
                getattr(instance, "semantic_confidence", 0.0), 0.0, 1.0,
            )), 4),
            # Pixel coordinates remain excluded.  The categorical timeline is
            # retained so a 132k-episode rejection can be diagnosed by rule,
            # without replaying models or falling back to image-space edges.
            "temporal_states": mask_timeline["temporal_states"],
            "segmentation": mask_timeline["segmentation"],
            "quality_flags": rejection_reasons,
        })
    if not nodes:
        nodes = [{
            "instance_id": "scene_root",
            "label": "scene",
            "display_name": "scene",
            "node_type": "scene_root",
            "role": "scene_root",
            "geometry_status": "metric_unavailable",
            "confidence": 0.0,
            "temporal_states": [],
            "quality_flags": rejection_reasons,
        }]
    return {
        "schema_version": 3,
        "success": False,
        "graph_type": "instance_spatiotemporal",
        "graph_mode": "metric_3d_rejected",
        "coordinate_frame": "unavailable",
        "n_frames": int(n_frames),
        "manipulated_object": None,
        "manipulated_object_source": "unknown",
        "manipulated_objects": [],
        "manipulated_object_validation": resolved_validation,
        "active_object_segments": [],
        "motion_policy": resolved_motion_policy,
        "quality": {
            "trusted": False,
            "approximate": False,
            "confidence": 0.0,
            "reasons": rejection_reasons,
        },
        "annotation_status": {
            "success": False,
            "metric_only": True,
            "confidence": 0.0,
            "failure_stage": str(failure_stage),
            "failure_code": failure_code,
            "reasons": rejection_reasons,
        },
        "calibration": {
            "success": bool(calibration_success),
            "publishable": bool(calibration_success),
            "trusted": str(calibration_status) == "ok",
            "status": str(calibration_status),
            "confidence": round(float(np.clip(
                calibration_confidence, 0.0, 1.0,
            )), 4),
            "reasons": calibration_reasons or rejection_reasons,
        },
        "annotation_policy": {
            "version": METRIC_COMPLETE_POLICY_VERSION,
            "retained_instance_ids": [
                str(node.get("instance_id")) for node in nodes
            ],
            "discarded_instances": [],
            "successful_graph_requires_complete_metric": True,
            "successful_graph_requires_verified_target": True,
        },
        "instances": nodes,
        "nodes": nodes,
        "static_edges": [],
        "dynamic_edges": [],
        "occlusion_edges": [],
        "snapshots": {"initial": None, "final": None},
        "identity_conflicts": [],
        "metadata": {
            "task_instruction": task_instruction,
            "tracking_source": tracking_source,
            "metric_only": True,
            "rejected": True,
            "manipulated_object_recovery": resolved_recovery,
        },
    }


def build_image_space_scene_graph(
    *,
    instances: Sequence[Any],
    temporal_analysis: Optional[TemporalSceneAnalysis],
    image_shape: Tuple[int, int],
    n_frames: int,
    support_surface_name: Optional[str] = None,
    task_instruction: Optional[str] = None,
    tracking_source: str = "unknown",
    fallback_reasons: Sequence[str] = ("calibration_unavailable",),
) -> Dict[str, Any]:
    """Build a conservative but useful 2-D graph when metric 3-D is absent."""
    if not instances:
        return structural_fallback_scene_graph(
            n_frames=n_frames,
            reasons=list(fallback_reasons) + ["no_object_instances"],
            task_instruction=task_instruction,
            tracking_source=tracking_source,
        )
    height, width = image_shape
    analysis = temporal_analysis or TemporalSceneAnalysis(
        n_frames=n_frames, source="mask_only", objects={},
    )
    manipulated = [
        value for value in analysis.manipulated_objects
        if any(str(getattr(instance, "instance_id")) == value for instance in instances)
    ]
    nodes = []
    states_by_id: Dict[str, List[Dict[str, Any]]] = {}
    for ordinal, instance in enumerate(instances, start=1):
        instance_id = str(getattr(instance, "instance_id"))
        semantic = str(getattr(instance, "label", instance_id))
        temporal = analysis.objects.get(instance_id)
        states = list(
            temporal.temporal_states if temporal is not None
            else getattr(instance, "temporal_states", ())
        )
        if not states:
            for frame_idx in range(n_frames):
                mask = instance.masks[frame_idx] if frame_idx < len(instance.masks) else None
                center = _mask_center(mask)
                box = _mask_bbox(mask)
                states.append({
                    "frame_idx": frame_idx,
                    "visibility_state": "visible" if center is not None else "tracking_lost",
                    "observed": center is not None,
                    "observation_source": "sam2" if center is not None else "none",
                    "visible_fraction": 1.0 if center is not None else 0.0,
                    "center_uv": center.tolist() if center is not None else None,
                    "amodal_bbox_uv": box.tolist() if box is not None else None,
                    "pose_source": "observed_mask" if center is not None else "unavailable",
                    "motion_state": "unknown",
                    "interaction_state": "none",
                    "occluded_by": [],
                    "confidence": float(instance.scores[frame_idx]) if center is not None else 0.0,
                })
        states_by_id[instance_id] = states
        valid_centers = [
            _normalised_center(state, width, height)
            for state in states if state.get("center_uv") is not None
        ]
        valid_centers = [center for center in valid_centers if center is not None]
        center = np.median(np.stack(valid_centers), axis=0) if valid_centers else None
        normalized = semantic.lower()
        role = (
            "manipulated_object" if instance_id in manipulated
            else "support_surface" if support_surface_name and (
                normalized == support_surface_name.lower()
                or normalized.split()[-1] == support_surface_name.lower().split()[-1]
            )
            else "background_structure" if any(hint in normalized for hint in BACKGROUND_HINTS)
            else "static_object"
        )
        node = {
            "instance_id": instance_id,
            "label": semantic,
            "display_name": str(getattr(instance, "display_name", semantic)),
            "display_index": int(getattr(instance, "display_index", ordinal) or ordinal),
            "role": role,
            "geometry_status": "image_2d_only",
            "center_uv_normalized": (
                [round(float(value), 5) for value in center] if center is not None else None
            ),
            "confidence": round(float(getattr(instance, "identity_confidence", 0.0)) * 0.5, 4),
            "identity_confidence": round(float(getattr(instance, "identity_confidence", 0.0)), 4),
            "semantic_confidence": round(float(getattr(instance, "semantic_confidence", 0.0)), 4),
            "identity_flags": list(getattr(instance, "identity_flags", ())),
            "reference_frame_indices": [
                int(value) for value in getattr(instance, "reference_frame_indices", ())
            ],
            "first_visible_frame": getattr(instance, "first_visible_frame", None),
            "last_visible_frame": getattr(instance, "last_visible_frame", None),
            "temporal_states": states,
            "motion_state": (
                temporal.motion_state if temporal is not None
                else getattr(instance, "motion_state", "unknown")
            ),
            "motion_evidence": (
                temporal.motion_evidence if temporal is not None
                else getattr(instance, "motion_evidence", {})
            ),
            "motion_segments": (
                temporal.motion_segments if temporal is not None
                else getattr(instance, "motion_segments", [])
            ),
            "identity_events": (
                temporal.identity_events if temporal is not None
                else getattr(instance, "identity_events", [])
            ),
            "quality_flags": ["image_space_fallback"],
        }
        nodes.append(node)

    node_by_id = {node["instance_id"]: node for node in nodes}
    static_ids = [node["instance_id"] for node in nodes if node["instance_id"] not in manipulated]
    static_edges = []
    for source_id, target_id in combinations(static_ids, 2):
        samples = [
            _image_relation_sample(
                states_by_id[source_id][frame_idx],
                states_by_id[target_id][frame_idx],
                width, height, frame_idx,
            )
            for frame_idx in range(n_frames)
        ]
        valid = [sample for sample in samples if sample["valid"]]
        summary = valid[len(valid) // 2] if valid else samples[0]
        static_edges.append({
            "source": source_id,
            "target": target_id,
            **{key: value for key, value in summary.items() if key != "frame_idx"},
            "samples": samples,
            "segments": _compress_relation_samples(samples),
        })
    dynamic_edges = []
    for source_id in manipulated:
        for target_id in node_by_id:
            if target_id == source_id:
                continue
            samples = []
            for frame_idx in range(n_frames):
                sample = _image_relation_sample(
                    states_by_id[source_id][frame_idx],
                    states_by_id[target_id][frame_idx],
                    width, height, frame_idx,
                )
                sample["active_source"] = (
                    states_by_id[source_id][frame_idx].get("interaction_state")
                    == "actively_manipulated"
                )
                samples.append(sample)
            dynamic_edges.append({
                "source": source_id,
                "target": target_id,
                "delta_definition": "source - target in normalized image coordinates",
                "samples": samples,
                "segments": _compress_relation_samples(samples),
            })
    primary = manipulated[0] if manipulated else None
    reasons = sorted(set(list(fallback_reasons) + ["image_space_relation_fallback"]))
    payload = {
        "schema_version": 3,
        "success": False,
        "graph_type": "instance_spatiotemporal",
        "graph_mode": "image_2d",
        "coordinate_frame": "image_normalized_xy_down",
        "n_frames": int(n_frames),
        "manipulated_object": primary,
        "manipulated_object_source": "temporal_flow" if primary else "unknown",
        "manipulated_objects": manipulated,
        "active_object_segments": analysis.active_object_segments,
        "instances": nodes,
        "nodes": nodes,
        "static_edges": static_edges,
        "dynamic_edges": dynamic_edges,
        "occlusion_edges": analysis.occlusion_edges,
        "snapshots": {"initial": None, "final": None},
        "identity_conflicts": [],
        "motion_policy": analysis.motion_policy,
        "quality": {
            "trusted": False,
            "approximate": True,
            "confidence": round(float(np.median([
                node["confidence"] for node in nodes
            ])) if nodes else 0.0, 4),
            "reasons": reasons,
        },
        "annotation_status": {
            "success": False,
            "metric_only": False,
            "confidence": 0.0,
            "failure_stage": "metric_scene_graph",
            "reasons": reasons,
        },
        "calibration": {
            "success": False,
            "publishable": False,
            "trusted": False,
            "status": "unavailable",
            "confidence": 0.0,
            "reasons": reasons,
        },
        "metadata": {
            "task_instruction": task_instruction,
            "support_surface": support_surface_name,
            "tracking_source": tracking_source,
            "temporal_tracking": analysis.to_dict(),
            "relation_policy": "2d_approximate_explicit",
        },
    }
    return payload


def validate_scene_graph_v3(
    graph: Any,
    expected_frames: Optional[int] = None,
    *,
    require_metric: bool = False,
    allow_rejection: bool = False,
) -> List[str]:
    """Return invariant violations; an empty list means the graph is usable.

    ``require_metric`` enforces the production metric-only contract.  A
    pipeline may deliberately emit a structurally valid rejection record when
    calibration fails; callers that persist/resume those records should also
    set ``allow_rejection=True``.  This never turns the rejection into a
    successful annotation: its top-level ``success`` remains false and it may
    not contain relation measurements.
    """
    reasons = []
    if not isinstance(graph, Mapping):
        return ["graph_not_mapping"]
    if graph.get("schema_version") != 3:
        reasons.append("schema_version_not_3")
    if graph.get("graph_type") != "instance_spatiotemporal":
        reasons.append("graph_type_invalid")
    if expected_frames is not None and int(graph.get("n_frames", -1)) != int(expected_frames):
        reasons.append("frame_count_mismatch")
    nodes = graph.get("instances") or graph.get("nodes") or []
    if not isinstance(nodes, list) or not nodes:
        reasons.append("graph_has_no_nodes")
    physical = [
        node for node in nodes
        if isinstance(node, Mapping) and node.get("node_type") != "scene_root"
    ]
    physical_ids = {
        str(node.get("instance_id"))
        for node in physical
        if str(node.get("instance_id") or "").strip()
    }
    for edge_kind in ("static_edges", "dynamic_edges", "occlusion_edges"):
        for edge in graph.get(edge_kind) or ():
            if not isinstance(edge, Mapping):
                reasons.append(f"{edge_kind}_entry_not_mapping")
                continue
            source = str(edge.get("source") or "")
            target = str(edge.get("target") or "")
            if source not in physical_ids or target not in physical_ids:
                reasons.append(
                    f"edge_endpoint_missing:{edge_kind}:{source}:{target}"
                )
    if len(physical) >= 2 and graph.get("success") is not False:
        edge_count = sum(
            len(graph.get(key) or [])
            for key in ("static_edges", "dynamic_edges", "occlusion_edges")
        )
        if edge_count == 0:
            reasons.append("multi_object_graph_has_no_edges")
    manipulated = graph.get("manipulated_objects") or []
    motion_policy = graph.get("motion_policy") or {}
    dataset = str(motion_policy.get("dataset") or "unknown").strip().lower()
    explicit_multistage = bool(
        motion_policy.get("explicit_multistage_task", {}).get("enabled")
    )
    manipulated_budget = 3 if dataset == "fractal" or explicit_multistage else 1
    if not isinstance(manipulated, list):
        reasons.append("manipulated_objects_not_list")
    elif len(set(str(value) for value in manipulated)) > manipulated_budget:
        reasons.append("manipulated_object_budget_exceeded")
    if require_metric:
        annotation_success = graph.get("success") is True
        annotation_rejected = graph.get("success") is False
        accepted_rejection = bool(allow_rejection and annotation_rejected)
        if not annotation_success and not accepted_rejection:
            reasons.append("annotation_unsuccessful")
        policy = graph.get("annotation_policy") or {}
        if policy.get("version") != METRIC_COMPLETE_POLICY_VERSION:
            reasons.append("metric_complete_v4_policy_missing")
        expected_mode = (
            "metric_3d" if annotation_success else "metric_3d_rejected"
        )
        if graph.get("graph_mode") != expected_mode:
            reasons.append("metric_graph_required")
        annotation_status = graph.get("annotation_status") or {}
        if annotation_status.get("success") is not graph.get("success"):
            reasons.append("annotation_status_success_mismatch")
        if annotation_status.get("metric_only") is not True:
            reasons.append("metric_only_contract_missing")
        try:
            annotation_confidence = float(annotation_status.get("confidence"))
        except (TypeError, ValueError):
            annotation_confidence = float("nan")
        if (
            not math.isfinite(annotation_confidence)
            or not 0.0 <= annotation_confidence <= 1.0
        ):
            reasons.append("annotation_confidence_invalid")
        calibration = graph.get("calibration") or {}
        if not isinstance(calibration.get("success"), bool):
            reasons.append("calibration_success_missing")
        if not isinstance(calibration.get("publishable"), bool):
            reasons.append("calibration_publishable_missing")
        if not isinstance(calibration.get("trusted"), bool):
            reasons.append("calibration_trusted_missing")
        status = str(calibration.get("status"))
        expected_publishable = status in {"ok", "weak"}
        if calibration.get("success") is not expected_publishable:
            reasons.append("calibration_success_status_mismatch")
        if calibration.get("publishable") is not expected_publishable:
            reasons.append("calibration_publishable_status_mismatch")
        if calibration.get("trusted") is not (status == "ok"):
            reasons.append("calibration_trusted_status_mismatch")
        try:
            calibration_confidence = float(calibration.get("confidence"))
        except (TypeError, ValueError):
            calibration_confidence = float("nan")
        if (
            not math.isfinite(calibration_confidence)
            or not 0.0 <= calibration_confidence <= 1.0
        ):
            reasons.append("calibration_confidence_invalid")

        if annotation_success:
            if calibration.get("publishable") is not True:
                reasons.append("successful_annotation_calibration_unpublishable")
            validation = graph.get("manipulated_object_validation") or {}
            if (
                validation.get("version")
                != MANIPULATED_OBJECT_VALIDATION_VERSION
            ):
                reasons.append("manipulated_validation_version_missing")
            if validation.get("status") != "verified":
                reasons.append("manipulated_object_not_verified")
            selected_validation_ids = {
                str(value) for value in (
                    validation.get("selected_instance_ids") or ()
                )
            }
            manipulated_ids = {str(value) for value in manipulated}
            if not manipulated_ids.issubset(selected_validation_ids):
                reasons.append("manipulated_validation_selection_mismatch")
            task_instruction = str(
                (graph.get("metadata") or {}).get("task_instruction") or ""
            ).strip()
            if not task_instruction:
                reasons.append("successful_annotation_missing_task_instruction")
            retained_ids = {
                str(node.get("instance_id"))
                for node in physical if isinstance(node, Mapping)
            }
            if not manipulated_ids or not manipulated_ids.issubset(retained_ids):
                reasons.append("manipulated_instance_missing")
            for node in physical:
                if not isinstance(node, Mapping):
                    reasons.append("instance_not_mapping")
                    continue
                center = node.get("center_base")
                try:
                    center_array = np.asarray(center, dtype=np.float64).reshape(-1)
                except (TypeError, ValueError):
                    center_array = np.asarray([], dtype=np.float64)
                if (
                    center_array.size != 3
                    or not np.isfinite(center_array).all()
                    or node.get("geometry_status") != "valid"
                ):
                    reasons.append(
                        "retained_instance_metric_incomplete:"
                        + str(node.get("instance_id"))
                    )
                if str(node.get("instance_id")) in manipulated_ids:
                    segmentation = node.get("segmentation") or {}
                    formal_every_frame_masks = (
                        str(motion_policy.get("object_mask_mode"))
                        == "sam31_every_frame"
                    )
                    if (
                        formal_every_frame_masks
                        and segmentation.get("timeline_complete") is not True
                    ):
                        reasons.append(
                            "manipulated_segmentation_timeline_incomplete:"
                            + str(node.get("instance_id"))
                        )
                    try:
                        missing_visible = int(
                            segmentation.get("missing_visible_frames", -1)
                        )
                        direct_observed = int(
                            segmentation.get("direct_observed_frames", -1)
                        )
                    except (TypeError, ValueError):
                        missing_visible, direct_observed = -1, -1
                    if formal_every_frame_masks and missing_visible != 0:
                        reasons.append(
                            "manipulated_visible_mask_missing:"
                            + str(node.get("instance_id"))
                        )
                    validation_candidate = next((
                        candidate
                        for candidate in validation.get("candidates", ())
                        if str(candidate.get("instance_id"))
                        == str(node.get("instance_id"))
                    ), {})
                    sparse_articulated_control = bool(
                        validation_candidate.get("action_class")
                        == "articulated"
                        and "target_recovery_sparse_articulated_control"
                        in set(node.get("identity_flags") or ())
                    )
                    minimum_direct = (
                        3
                        if sparse_articulated_control
                        else minimum_manipulated_direct_observations(
                            int(graph.get("n_frames", 0)),
                        )
                    )
                    if formal_every_frame_masks and direct_observed < minimum_direct:
                        reasons.append(
                            "manipulated_direct_mask_anchors_insufficient:"
                            + str(node.get("instance_id"))
                        )
                    frame_geometry = node.get("frame_geometry") or []
                    if len(frame_geometry) != int(graph.get("n_frames", -1)):
                        reasons.append(
                            "manipulated_frame_geometry_count_mismatch:"
                            + str(node.get("instance_id"))
                        )
                    for item in frame_geometry:
                        item_center = item.get("center_base") if isinstance(item, Mapping) else None
                        try:
                            item_array = np.asarray(
                                item_center, dtype=np.float64,
                            ).reshape(-1)
                        except (TypeError, ValueError):
                            item_array = np.asarray([], dtype=np.float64)
                        if (
                            not isinstance(item, Mapping)
                            or item.get("valid") is not True
                            or item_array.size != 3
                            or not np.isfinite(item_array).all()
                        ):
                            reasons.append(
                                "manipulated_frame_geometry_incomplete:"
                                + str(node.get("instance_id"))
                            )
                            break
                        source = str(item.get("source") or "")
                        predicted = any(token in source for token in (
                            "prediction", "interpolation", "endpoint_hold",
                            "flow_predicted", "metric_hold",
                        ))
                        if predicted:
                            try:
                                uncertainty_p95 = float(
                                    item.get("uncertainty_p95_m")
                                )
                            except (TypeError, ValueError):
                                uncertainty_p95 = float("nan")
                            if (
                                not math.isfinite(uncertainty_p95)
                                or uncertainty_p95
                                > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
                            ):
                                reasons.append(
                                    "manipulated_prediction_uncertainty_exceeded:"
                                    + str(node.get("instance_id"))
                                )
                                break

        relation_records = list(graph.get("static_edges") or [])
        relation_records.extend(
            sample
            for edge in (graph.get("dynamic_edges") or [])
            for sample in (edge.get("samples") or [])
            if isinstance(sample, Mapping)
        )
        valid_metric_relations = 0
        for record in relation_records:
            if any(
                record.get(field) is not None
                for field in (
                    "center_distance_normalized", "delta_uv_normalized",
                )
            ) or record.get("image_space_valid"):
                reasons.append("image_space_relation_present")
                break
            event = record.get("container_event") or {}
            if event.get("coordinate_space") == "image_uv":
                reasons.append("image_space_relation_present")
                break
        for record in relation_records:
            if annotation_success and record.get("valid") is not True:
                reasons.append("retained_relation_invalid")
                continue
            if not record.get("valid"):
                continue
            try:
                distance = float(record.get("center_distance_m"))
            except (TypeError, ValueError):
                reasons.append("valid_relation_missing_metric_distance")
                continue
            if not math.isfinite(distance):
                reasons.append("valid_relation_missing_metric_distance")
                continue
            try:
                confidence = float(record.get("confidence"))
            except (TypeError, ValueError):
                confidence = float("nan")
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                reasons.append("valid_relation_confidence_invalid")
                continue
            if annotation_success:
                try:
                    delta = np.asarray(
                        record.get("delta_xyz_m"), dtype=np.float64,
                    ).reshape(-1)
                except (TypeError, ValueError):
                    delta = np.asarray([], dtype=np.float64)
                if delta.size != 3 or not np.isfinite(delta).all():
                    reasons.append("valid_relation_missing_metric_delta")
                    continue
            valid_metric_relations += 1
        if annotation_success and len(physical) >= 2 and valid_metric_relations == 0:
            reasons.append("metric_graph_has_no_valid_metric_relations")
        if annotation_success:
            n_frames = int(graph.get("n_frames", -1))
            for edge in graph.get("dynamic_edges") or []:
                samples = edge.get("samples") or []
                frame_indices = [
                    int(sample.get("frame_idx", -1))
                    for sample in samples if isinstance(sample, Mapping)
                ]
                if len(samples) != n_frames or sorted(frame_indices) != list(range(n_frames)):
                    reasons.append("dynamic_relation_frame_coverage_incomplete")
            adjacency = {
                str(node.get("instance_id")): set()
                for node in physical if isinstance(node, Mapping)
            }
            for edge in [
                *(graph.get("static_edges") or []),
                *(graph.get("dynamic_edges") or []),
            ]:
                source = str(edge.get("source"))
                target = str(edge.get("target"))
                if source in adjacency and target in adjacency:
                    adjacency[source].add(target)
                    adjacency[target].add(source)
                if edge.get("edge_kind") == "image_fallback":
                    reasons.append("image_fallback_relation_present")
            if len(adjacency) > 1:
                start = next(iter(adjacency))
                reached = {start}
                frontier = [start]
                while frontier:
                    current = frontier.pop()
                    for neighbor in adjacency[current] - reached:
                        reached.add(neighbor)
                        frontier.append(neighbor)
                if len(reached) != len(adjacency):
                    reasons.append("retained_metric_graph_disconnected")

            def contains_na(value: Any) -> bool:
                if isinstance(value, str):
                    return value.strip().lower() in {"n/a", "metric n/a"}
                if isinstance(value, Mapping):
                    return any(contains_na(item) for item in value.values())
                if isinstance(value, (list, tuple)):
                    return any(contains_na(item) for item in value)
                return False

            if contains_na(graph):
                reasons.append("successful_graph_contains_na")
        if accepted_rejection:
            if any(
                graph.get(key)
                for key in ("static_edges", "dynamic_edges", "occlusion_edges")
            ):
                reasons.append("rejected_graph_has_relations")
            rejection_reasons = annotation_status.get("reasons") or []
            if not isinstance(rejection_reasons, list) or not rejection_reasons:
                reasons.append("rejection_reasons_missing")
            if not str(annotation_status.get("failure_code") or "").strip():
                reasons.append("rejection_failure_code_missing")
    reasons = list(dict.fromkeys(reasons))
    return reasons
