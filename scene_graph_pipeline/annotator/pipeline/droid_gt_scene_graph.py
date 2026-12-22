"""Formal DROID scene-graph orchestrator using GT depth and three RGB views."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import logging
import math
import re
import time
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from annotator.configs.pipeline_config import PipelineConfig
from annotator.datasets.droid.gt_multiview import (
    annotation_to_depth_index,
    project_base_point,
)
from annotator.datasets.robointer.droid_evidence import DROIDRoboInterError
from annotator.datasets.unified_loader import EpisodeData
from annotator.pipeline.droid_gt_geometry import (
    DROIDMetricAlignment,
    build_fixed_view_instance_union,
    build_fused_frame_geometry,
    complete_droid_stationary_context_geometry,
    primary_metric_depths,
)
from annotator.pipeline.droid_target_recovery import (
    merge_sam31_metric_masks_into_reviewed_target,
    recover_droid_target_from_metric_box_prompts,
)
from annotator.pipeline.droid_wrist_geometry import (
    DROIDWristHandEye,
    WRIST_GEOMETRY_SOURCE,
    build_wrist_target_geometry,
    calibrate_droid_wrist_hand_eye,
    complete_droid_bracketed_release_transition_geometry,
    complete_droid_metric_grasp_acquisition_geometry,
    complete_droid_metric_wrist_carry_geometry,
    complete_droid_named_destination_endpoint_geometry,
    complete_droid_pregrasp_stationary_occlusion_geometry,
    complete_droid_rigid_grasp_geometry,
    merge_wrist_target_geometry,
)
from annotator.pipeline.droid_visual_preflight import (
    project_droid_franka_hand,
    resolve_droid_fixed_camera_binding,
)
from annotator.pipeline.scene_graph.hybrid_scene_graph import (
    CONTAINER_OBJECT_HINTS,
    _compress_relation_segments,
    build_hybrid_scene_graph,
)
from annotator.pipeline.scene_graph.temporal_object_graph import (
    MANIPULATED_OBJECT_VALIDATION_VERSION,
    MASKLESS_SOURCES,
    MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
    classify_manipulation_action,
    metric_scene_graph_rejection,
    summarize_mask_timeline,
    validate_scene_graph_v3,
)
from annotator.utils.instruction_objects import (
    droid_instruction_has_multiple_operated_objects,
    parse_droid_instruction,
    resolve_droid_operated_labels,
)
from annotator.utils.object_list import EpisodeObjects
from annotator.utils.segmentation_backend import segmentation_backend_provenance
from annotator.visualization.episode_objects import (
    RobotOccluderTrack,
    _missing_required_instruction_references,
    _required_reference_target_duplicate_ids,
    build_temporal_analysis_with_target_recovery,
    choose_instance_seed_frame,
    discover_and_track_instances_every_frame,
    flag_robot_overlapping_instances,
    instance_tracking_maps,
    recover_required_instruction_references,
    resolve_reference_frames,
    track_robot_occluder_masks,
)


FIXED_IMAGE_KEYS = {
    "ext1_cam": "exterior_image_1_left",
    "ext2_cam": "exterior_image_2_left",
}
WRIST_IMAGE_KEY = "wrist_image_left"
ROBOT_OCCLUDER_PROMPT = "robot arm"


def _reviewed_target_identity_for_wrist_carry(
    metric_box_recovery: Mapping[str, Any],
    reviewed_mask_fast_path: Mapping[str, Mapping[str, Any]],
    *,
    minimum_candidate_frames: int,
) -> dict[str, Any]:
    """Verify target identity without treating a reviewed mask as geometry.

    RoboInter's single human-reviewed track is already paired with an
    identity-bound target box.  Thin objects can nevertheless have no valid
    depth under that mask.  This gate retains the mask/box agreement as
    categorical identity evidence for the later fixed-contact + 8 px wrist
    reprojection model; it never admits the reviewed pixels or their depth as
    metric geometry.
    """

    report: dict[str, Any] = {
        "status": "not_verified",
        "policy": "robointer_reviewed_mask_box_identity_for_wrist_carry_v1",
        "minimum_candidate_frames": int(max(3, minimum_candidate_frames)),
        "minimum_median_box_overlap": 0.60,
        "verified_cameras": [],
        "camera_diagnostics": {},
        "mask_pixels_used_for_metric_geometry": False,
        "reviewed_mask_depth_used": False,
    }
    if (
        metric_box_recovery.get("external_box_source")
        != "identity_bound_robointer_object_box"
        or metric_box_recovery.get("external_direct_mask_source")
        != "robointer_human_reviewed_sam2_mask"
    ):
        report["reason"] = "identity_bound_reviewed_assets_missing"
        return report

    selections = metric_box_recovery.get(
        "official_track_selection_by_camera"
    ) or {}
    dense_reviewed = metric_box_recovery.get(
        "dense_reviewed_masks_by_camera"
    ) or {}
    minimum_frames = int(max(3, minimum_candidate_frames))
    verified = []
    for camera_name in ("ext1_cam", "ext2_cam"):
        fast_path = reviewed_mask_fast_path.get(camera_name) or {}
        selection = selections.get(camera_name) or {}
        selected_index = selection.get("selected_track_index")
        summaries = selection.get("track_summaries") or ()
        summary = next((
            item for item in summaries
            if int(item.get("track_index", -1)) == int(selected_index)
        ), None) if selected_index is not None else None
        try:
            candidate_frames = int((summary or {}).get(
                "candidate_frames", 0
            ))
            median_overlap = float((summary or {}).get(
                "median_box_overlap_fraction", 0.0
            ))
            median_area_ratio = float((summary or {}).get(
                "median_mask_area_ratio", 0.0
            ))
        except (TypeError, ValueError):
            candidate_frames = 0
            median_overlap = 0.0
            median_area_ratio = 0.0
        passed = bool(
            fast_path.get("eligible") is True
            and dense_reviewed.get(camera_name) is True
            and selection.get("status") == "selected"
            and selection.get("selection_reason") == "single_official_track"
            and candidate_frames >= minimum_frames
            and math.isfinite(median_overlap)
            and median_overlap >= 0.60
            and math.isfinite(median_area_ratio)
            and 1e-5 <= median_area_ratio <= 0.50
        )
        report["camera_diagnostics"][camera_name] = {
            "passed": passed,
            "fast_path_identity_bound": bool(fast_path.get("eligible")),
            "single_official_track": bool(
                selection.get("selection_reason")
                == "single_official_track"
            ),
            "candidate_frames": candidate_frames,
            "median_box_overlap_fraction": round(median_overlap, 4),
            "median_mask_area_ratio": round(median_area_ratio, 6),
        }
        if passed:
            verified.append(camera_name)
    report["verified_cameras"] = verified
    if not verified:
        report["reason"] = "reviewed_mask_box_identity_support_insufficient"
        return report
    report.update({
        "status": "verified",
        "reason": "single_reviewed_track_matches_identity_bound_target_boxes",
    })
    return report


def _apply_fixed_camera_binding(
    cameras: Mapping[str, Any],
    visual_to_calibration: Mapping[str, str],
) -> dict[str, Any]:
    """Bind each RGB stream to its matching serial/depth/calibration bundle."""

    expected = {"ext1_cam", "ext2_cam"}
    if set(visual_to_calibration) != expected or set(
        visual_to_calibration.values()
    ) != expected:
        raise ValueError("invalid DROID fixed-camera binding permutation")
    bound = {}
    for visual_name in sorted(expected):
        calibration_name = str(visual_to_calibration[visual_name])
        camera = cameras[calibration_name]
        bound[visual_name] = replace(
            camera,
            name=visual_name,
            image_key=FIXED_IMAGE_KEYS[visual_name],
        )
    return bound


def _rebind_robointer_fixed_view_evidence(
    evidence_by_source_camera: Mapping[str, Any],
    visual_to_calibration_camera: Mapping[str, str],
) -> dict[str, Any]:
    """Bind raw-camera RoboInter pixels to the converted RGB streams.

    RoboInter annotations retain DROID's original exterior camera names.
    Some converted LeRobot episodes swap the two RGB streams while keeping
    those feature names.  The visual calibration preflight already resolves
    ``visual RGB -> original calibration bundle``; pixel evidence (boxes,
    contact points, placement proposals and reviewed masks) must follow the
    same permutation.  Applying it by the converted feature name instead can
    put a perfectly valid human mask on a different physical object.
    """

    expected = {"ext1_cam", "ext2_cam"}
    if (
        set(evidence_by_source_camera) != expected
        or set(visual_to_calibration_camera) != expected
        or set(visual_to_calibration_camera.values()) != expected
    ):
        raise ValueError("invalid RoboInter fixed-view evidence binding")
    return {
        visual_name: evidence_by_source_camera[str(source_name)]
        for visual_name, source_name in visual_to_calibration_camera.items()
    }


def _semantic_match(value: str, requested: str) -> bool:
    first = " ".join(str(value).lower().split())
    second = " ".join(str(requested).lower().split())
    return bool(first and second and (
        first == second or first in second or second in first
    ))


def _reference_semantic_match(value: str, requested: str) -> bool:
    """Match a narrow set of container names used interchangeably in DROID."""

    if _semantic_match(value, requested):
        return True
    value_tokens = str(value).lower().split()
    requested_tokens = str(requested).lower().split()
    if not value_tokens or not requested_tokens:
        return False
    equivalent_heads = ({"cup", "mug"}, {"pot", "saucepan"})
    ordinary_equivalent = any(
        value_tokens[-1] in family and requested_tokens[-1] in family
        for family in equivalent_heads
    )
    # DROID instructions interchange ``dishwasher machine``, ``dishwasher
    # rack`` and ``dishrack`` for the same placement destination.  ``rack``
    # and ``machine`` are far too generic to alias globally, so require the
    # appliance root on both sides of this special case.
    appliance_words = {"dishwasher", "dishrack"}
    dishwasher_equivalent = bool(
        set(value_tokens).intersection(appliance_words)
        and set(requested_tokens).intersection(appliance_words)
        and value_tokens[-1] in {"dishwasher", "dishrack", "machine", "rack"}
        and requested_tokens[-1]
        in {"dishwasher", "dishrack", "machine", "rack"}
    )
    # One DROID instruction family calls a freestanding drying rack a
    # ``dish dryer``.  SAM text encoders recognize ``dish rack`` much more
    # reliably.  Keep this alias appliance-scoped and require the word
    # ``dish`` on both sides; a generic dryer, rack, or utensil tray must not
    # become the required destination.
    dish_dryer_equivalent = bool(
        "dish" in value_tokens
        and "dish" in requested_tokens
        and value_tokens[-1] in {"dryer", "rack"}
        and requested_tokens[-1] in {"dryer", "rack"}
    )
    if not (
        ordinary_equivalent
        or dishwasher_equivalent
        or dish_dryer_equivalent
    ):
        return False
    if (
        value_tokens[-1] in {"pot", "saucepan"}
        and requested_tokens[-1] in {"pot", "saucepan"}
    ):
        colour_words = {
            "black", "blue", "brown", "gray", "green", "grey",
            "orange", "pink", "purple", "red", "silver", "white",
            "yellow",
        }
        value_colours = set(value_tokens) & colour_words
        requested_colours = set(requested_tokens) & colour_words
        return not (
            value_colours and requested_colours
            and value_colours.isdisjoint(requested_colours)
        )
    value_modifiers = set(value_tokens[:-1])
    requested_modifiers = set(requested_tokens[:-1])
    return bool(
        not value_modifiers
        or not requested_modifiers
        or value_modifiers.intersection(requested_modifiers)
    )


def _clause_targets_requested_object(
    clause_target: str,
    requested_target: str,
) -> bool:
    """Resolve generic language nouns against the exact object-list target."""

    if _semantic_match(clause_target, requested_target):
        return True
    clause_tokens = str(clause_target).lower().replace("-", " ").split()
    requested_tokens = str(requested_target).lower().replace("-", " ").split()
    if not clause_tokens or not requested_tokens:
        return False
    # ``toy`` is a product-class suffix, not a different physical referent,
    # in common DROID phrases such as ``pineapple plush toy``.  Reviewed
    # object lists often keep the visual category as ``yellow pineapple
    # plush`` instead.  Remove only this terminal suffix before the existing
    # same-head, modifier-subset, and colour-conflict checks; a bare or
    # differently headed toy still cannot bind to an arbitrary object.
    if len(clause_tokens) >= 3 and clause_tokens[-1] == "toy":
        clause_tokens = clause_tokens[:-1]
    if len(requested_tokens) >= 3 and requested_tokens[-1] == "toy":
        requested_tokens = requested_tokens[:-1]
    # The reviewed object list often adds a visual material adjective that
    # the instruction omits (``blue cup`` -> ``blue plastic cup``).  Preserve
    # the exact object-list identity while allowing only a same-head language
    # phrase whose modifiers are a subset of that identity.  This does not
    # permit a conflicting colour or a different object category.
    clause_modifiers = {
        token for token in clause_tokens[:-1]
        if token not in {"a", "an", "the"}
    }
    requested_modifiers = {
        token for token in requested_tokens[:-1]
        if token not in {"a", "an", "the"}
    }
    colors = {
        "black", "blue", "brown", "copper", "gray", "green", "grey",
        "orange", "pink", "purple", "red", "silver", "white", "yellow",
    }
    clause_colors = clause_modifiers & colors
    requested_colors = requested_modifiers & colors
    if (
        clause_colors
        and requested_colors
        and clause_colors.isdisjoint(requested_colors)
    ):
        return False
    clause_set = set(clause_tokens)
    requested_set = set(requested_tokens)
    # A few DROID commands use product/type names while the reviewed visual
    # list uses the physical category.  Keep these aliases explicit and
    # directional so a generic cup can never become a coffee pod, and a glue
    # destination cannot become the operated glue stick by accident.
    if (
        {"k", "cup"}.issubset(clause_set)
        and {"coffee", "pod"}.issubset(requested_set)
    ):
        return True
    if "glue" in clause_set and "glue" in requested_set:
        return True
    if clause_tokens[-1] == "folk" and requested_tokens[-1] == "fork":
        return True
    if (
        clause_tokens[-1] == requested_tokens[-1]
        and clause_modifiers.issubset(requested_modifiers)
    ):
        return True
    if clause_tokens[-1] not in {"object", "objects", "item", "items", "thing"}:
        return False
    modifiers = clause_modifiers
    # Bare "object" is not enough to choose among a populated scene.  A
    # shared modifier such as "black object" -> exact object-list
    # "black cup" is a bounded, auditable resolution.
    return bool(modifiers and modifiers.intersection(requested_tokens[:-1]))


def _instruction_destination_relation(task_instruction: str) -> Optional[str]:
    """Return the explicit metric destination predicate, if one is present."""

    words = {
        word.strip(".,;:!?()[]{}\"'")
        for word in str(task_instruction).lower().split()
    }
    # Prefer containment when both occur (for example "pick the cans on the
    # right and put them inside the bin").
    if words & {"in", "into", "inside"}:
        return "in"
    if words & {"on", "onto"}:
        return "on"
    return None


def _target_scoped_destination_contract(
    requested_target: str,
    action_clauses: Sequence[Mapping[str, str]],
    *,
    allow_generic_clause_target: bool = False,
    visual_support_surface_name: Optional[str] = None,
) -> tuple[tuple[str, ...], Optional[str]]:
    """Return only destination predicates grammatically owned by a target.

    The object list is the operated-object authority, but it can name an
    instrument that is not the direct object of the language.  For example,
    in ``pour the fries into a pot`` an orange cup may be the physical object
    held by the robot; the cup itself is not asserted to be *in* the pot.
    Applying the global instruction relation to that cup would fabricate a
    metric endpoint constraint.
    """

    candidates: list[tuple[int, str, str]] = []
    for clause_index, clause in enumerate(action_clauses):
        clause_target = str(clause.get("target") or "")
        target_matches = _clause_targets_requested_object(
            clause_target, requested_target,
        )
        # DROID's reviewed object list can resolve an otherwise unambiguous
        # instruction such as "put the object inside the drawer".  Admit a
        # bare generic direct object only when the caller has independently
        # established an exact object-list interaction target.  The default
        # remains fail-closed for callers without that authority.
        generic_words = {
            word.strip(".,;:!?()[]{}\"'")
            for word in clause_target.lower().replace("-", " ").split()
            if word.strip(".,;:!?()[]{}\"'")
            not in {"a", "an", "the"}
        }
        generic_target = bool(
            generic_words
            and generic_words.issubset({
                "object", "objects", "item", "items", "thing", "things",
            })
        )
        if not target_matches and not (
            allow_generic_clause_target and generic_target
        ):
            continue
        encoded = str(clause.get("reference_relations") or "")
        for item in encoded.split("|"):
            raw_relation, separator, raw_reference = item.strip().partition(
                "="
            )
            if not separator:
                continue
            relation = " ".join(raw_relation.lower().split())
            reference = " ".join(raw_reference.lower().split())
            if relation in {"in", "inside", "into"}:
                candidates.append((clause_index, reference, "in"))
            elif relation in {"on", "onto", "on top of"}:
                candidates.append((clause_index, reference, "on"))
            elif relation == "to" and any(
                hint in reference.split()
                for hint in {
                    "counter", "countertop", "desk", "rack", "shelf",
                    "surface", "table", "tabletop", "top", "workbench",
                }
            ):
                # "Move X to the cabinet top" describes final support, while
                # generic directional phrases such as "to the right" do not.
                # Retain the language label and optionally add the reviewed
                # visual support name so differing nomenclature can meet at
                # the metric OBB check rather than through a semantic guess.
                candidates.append((clause_index, reference, "on"))
                reviewed_support = " ".join(
                    str(visual_support_surface_name or "").lower().split()
                )
                if reviewed_support and reviewed_support not in {
                    "surface", "smooth surface", "flat surface",
                }:
                    candidates.append((
                        clause_index, reviewed_support, "on",
                    ))
    if not candidates:
        return (), None
    relations = {relation for _, _, relation in candidates}
    if len(relations) != 1:
        # Ordered action clauses provide a final-state contract even when an
        # earlier intermediate placement used another predicate, e.g. "put
        # the marker on the table then put it back in the cup".  Restrict the
        # choice to the last parsed clause and still reject an internally
        # ambiguous final clause.
        final_clause = max(index for index, _, _ in candidates)
        candidates = [
            item for item in candidates if item[0] == final_clause
        ]
        relations = {relation for _, _, relation in candidates}
        if len(relations) != 1:
            return (), None
    references = tuple(dict.fromkeys(
        reference for _, reference, _ in candidates if reference
    ))
    return references, next(iter(relations))


def _target_scoped_source_contract(
    requested_target: str,
    action_clauses: Sequence[Mapping[str, str]],
) -> tuple[str, ...]:
    """Return an explicit container source grammatically owned by a target.

    Only ``from``/``out of`` are admitted.  Relations such as ``off`` or
    ``on`` can name an open support surface and do not establish that a
    maskless object is hidden by a container.  More than one source is
    ambiguous without an action segmenter, so that case deliberately returns
    no contract.
    """

    candidates: list[str] = []
    for clause in action_clauses:
        if not _clause_targets_requested_object(
            str(clause.get("target") or ""), requested_target,
        ):
            continue
        encoded = str(clause.get("reference_relations") or "")
        for item in encoded.split("|"):
            raw_relation, separator, raw_reference = item.strip().partition(
                "="
            )
            if not separator:
                continue
            relation = " ".join(raw_relation.lower().split())
            reference = " ".join(raw_reference.lower().split())
            if relation in {"from", "out of"} and reference:
                candidates.append(reference)
    references = tuple(dict.fromkeys(candidates))
    return references if len(references) == 1 else ()


def _named_destination_endpoint_consistency(
    *,
    endpoint_center: Optional[Sequence[float]],
    reference_labels: Sequence[str],
    requested_target: str,
    instances: Sequence[Any],
    frame_geometry: Mapping[str, Sequence[Any]],
    task_instruction: str,
    target_scoped_relation: Optional[str] = None,
    relation_is_target_scoped: bool = False,
    maximum_obb_gap_m: float = 0.06,
) -> dict[str, Any]:
    """Verify that a stable wrist endpoint is near its named metric destination.

    For ``on`` relations the endpoint is the *target centre*, whereas the
    destination OBB describes a support surface.  Comparing that centre
    directly with the support OBB incorrectly charges the target's own radius
    to the 3-D error budget.  When at least three direct fixed-view RGB-D
    observations provide a stable, plausibly sized target extent, use its
    bounding-sphere radius to compute an orientation-agnostic surface contact
    gap.  The actual calibration/endpoint tolerance remains unchanged.
    """

    relation = (
        target_scoped_relation
        if relation_is_target_scoped
        else _instruction_destination_relation(task_instruction)
    )
    destination_required = bool(reference_labels and relation is not None)
    report: dict[str, Any] = {
        "required": destination_required,
        "relation": relation,
        "reference_labels": list(reference_labels),
        "maximum_obb_gap_m": float(maximum_obb_gap_m),
        "status": "not_required" if not destination_required else "rejected",
        "matched_destination_instance_id": None,
        "endpoint_to_destination_obb_gap_m": None,
        "endpoint_center_to_destination_obb_gap_m": None,
        "target_support_radius_m": None,
        "support_surface_size_compensation_applied": False,
    }
    if not destination_required:
        return report
    endpoint = np.asarray(endpoint_center, dtype=np.float64).reshape(-1)
    if endpoint.shape != (3,) or not np.isfinite(endpoint).all():
        report["reason"] = "stable_endpoint_center_missing"
        return report
    direct_sources = {
        "droid_gt_depth_fused_fixed_views",
        "droid_gt_depth_single_fixed_view",
    }
    target_radii = []
    for instance in instances:
        if not _semantic_match(instance.label, requested_target):
            continue
        for item in frame_geometry.get(instance.instance_id, ()):
            if (
                not item.valid
                or item.source not in direct_sources
                or item.extents_m is None
                or not np.isfinite(item.extents_m).all()
            ):
                continue
            extents = np.asarray(item.extents_m, dtype=np.float64).reshape(-1)
            if extents.shape != (3,) or np.any(extents <= 0.0):
                continue
            target_radii.append(0.5 * float(np.linalg.norm(extents)))
    target_support_radius = None
    if len(target_radii) >= 3:
        candidate_radius = float(np.median(target_radii))
        # Larger values are normally an over-segmented mask (for example a
        # lid merged with its pot), and would make this contact test too
        # permissive.  Such targets retain the original centre-to-OBB gate.
        if 0.002 <= candidate_radius <= 0.08:
            target_support_radius = candidate_radius

    support_hints = (
        "table", "tabletop", "counter", "countertop", "desk", "stove",
        "workbench", "shelf", "rack", "board", "plate", "tray", "surface",
    )
    candidates = []
    for instance in instances:
        if _semantic_match(instance.label, requested_target):
            continue
        if not any(
            _reference_semantic_match(instance.label, reference)
            for reference in reference_labels
        ):
            continue
        valid = [
            item for item in frame_geometry.get(instance.instance_id, ())
            if item.valid
            and item.center_base is not None
            and item.extents_m is not None
            and np.isfinite(item.center_base).all()
            and np.isfinite(item.extents_m).all()
        ]
        if not valid:
            continue
        centers = np.stack([item.center_base for item in valid])
        extents = np.stack([item.extents_m for item in valid])
        center = np.median(centers, axis=0)
        extent = np.median(extents, axis=0)
        rotations = [
            item.rotation_base for item in valid
            if item.rotation_base is not None
            and np.asarray(item.rotation_base).shape == (3, 3)
            and np.isfinite(item.rotation_base).all()
        ]
        rotation = rotations[len(rotations) // 2] if rotations else np.eye(3)
        local = np.asarray(rotation).T @ (endpoint - center)
        outside = np.maximum(np.abs(local) - 0.5 * extent, 0.0)
        center_gap = float(np.linalg.norm(outside))
        support_compensation = bool(
            relation == "on"
            and target_support_radius is not None
            and any(hint in str(instance.label).lower() for hint in support_hints)
        )
        contact_gap = max(
            0.0,
            center_gap - target_support_radius,
        ) if support_compensation else center_gap
        candidates.append((
            contact_gap,
            center_gap,
            instance.instance_id,
            instance.label,
            support_compensation,
        ))
    if not candidates:
        report["reason"] = "named_destination_metric_geometry_missing"
        return report
    gap, center_gap, instance_id, label, support_compensation = min(
        candidates, key=lambda value: value[0]
    )
    report.update({
        "status": "passed" if gap <= maximum_obb_gap_m else "rejected",
        "matched_destination_instance_id": str(instance_id),
        "matched_destination_label": str(label),
        "endpoint_to_destination_obb_gap_m": round(gap, 5),
        "endpoint_center_to_destination_obb_gap_m": round(center_gap, 5),
        "target_support_radius_m": (
            round(target_support_radius, 5)
            if support_compensation and target_support_radius is not None
            else None
        ),
        "support_surface_size_compensation_applied": support_compensation,
        "reason": (
            "stable_endpoint_near_named_destination"
            if gap <= maximum_obb_gap_m
            else "stable_endpoint_not_near_named_destination"
        ),
    })
    return report


def _direct_fixed_postrelease_endpoint(
    geometry: Sequence[Any],
    *,
    release_frame: Optional[int],
    minimum_direct_frames: int = 3,
    maximum_spread_m: float = 0.032,
    maximum_tail_gap_fraction: float = 0.10,
) -> dict[str, Any]:
    """Estimate a final endpoint only from late direct fixed-view RGB-D.

    This is stronger than an EEF or wrist extrapolation: every contributing
    centre comes from a direct SAM mask sampled in calibrated GT depth.  A
    bounded tail gap is allowed for the common case where the placed object is
    subsequently hidden by the gripper or container rim.
    """

    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "late_direct_fixed_rgbd_endpoint_consensus_v1",
        "release_frame": release_frame,
        "direct_frame_indices": [],
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
        "maximum_spread_m": float(maximum_spread_m),
    }
    count = len(geometry)
    if release_frame is None or not (0 <= int(release_frame) < count):
        report["reason"] = "release_frame_missing_or_invalid"
        return report
    direct_sources = {
        "droid_gt_depth_fused_fixed_views",
        "droid_gt_depth_single_fixed_view",
    }
    direct = [
        item for item in geometry[int(release_frame):]
        if item.valid
        and item.source in direct_sources
        and item.center_base is not None
        and np.isfinite(item.center_base).all()
    ]
    if len(direct) < max(3, int(minimum_direct_frames)):
        report["reason"] = "postrelease_direct_fixed_support_insufficient"
        return report
    selected = direct[-min(5, len(direct)):]
    indices = [int(item.frame_idx) for item in selected]
    maximum_tail_gap = max(
        3, int(math.ceil(float(maximum_tail_gap_fraction) * count)),
    )
    report.update({
        "direct_frame_indices": indices,
        "maximum_tail_gap_frames": int(maximum_tail_gap),
        "tail_gap_frames": int((count - 1) - indices[-1]),
    })
    if (count - 1) - indices[-1] > maximum_tail_gap:
        report["reason"] = "postrelease_direct_endpoint_too_early"
        return report
    centers = np.stack([
        np.asarray(item.center_base, dtype=np.float64) for item in selected
    ])
    center = np.median(centers, axis=0)
    spread = float(np.percentile(
        np.linalg.norm(centers - center, axis=1), 95,
    ))
    uncertainties = []
    for item in selected:
        try:
            uncertainty = float(item.uncertainty_m)
        except (TypeError, ValueError):
            continue
        if math.isfinite(uncertainty):
            uncertainties.append(uncertainty)
    uncertainty = max(
        spread,
        float(np.median(uncertainties)) if uncertainties else 0.0,
    )
    report.update({
        "endpoint_center_base": center.tolist(),
        "endpoint_spread_p95_m": round(spread, 5),
        "endpoint_uncertainty_m": round(uncertainty, 5),
    })
    if spread > float(maximum_spread_m):
        report["reason"] = "postrelease_direct_endpoint_unstable"
        return report
    if uncertainty > float(maximum_spread_m):
        report["reason"] = "postrelease_direct_endpoint_uncertainty_high"
        return report
    report.update({
        "status": "passed",
        "reason": "stable_late_direct_fixed_rgbd_endpoint",
    })
    return report


def _complete_direct_fixed_postrelease_tail_geometry(
    geometry: Sequence[Any],
    *,
    endpoint_report: Mapping[str, Any],
    maximum_tail_frames: int = 3,
    maximum_error_m: float = MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
) -> tuple[list[Any], dict[str, Any]]:
    """Complete only a pure, short tail after a stable direct RGB-D endpoint.

    The endpoint consensus is independently computed from at least three late
    fixed-view SAM masks sampled in exact GT depth.  This helper never bridges
    an interior gap and never creates mask pixels.  It only replaces trailing
    unobserved geometry (or an older unverified endpoint hold) for at most
    three frames, which covers a final depth hole/brief gripper occlusion
    without assuming that a long post-release trajectory stayed stationary.
    """

    result = list(geometry)
    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "direct_fixed_postrelease_short_tail_v1",
        "filled_frame_indices": [],
        "direct_anchor_frame_indices": [],
        "maximum_tail_frames": int(maximum_tail_frames),
        "maximum_error_m": float(maximum_error_m),
        "mask_pixels_synthesized": False,
        "metric_geometry_inferred": False,
    }
    if endpoint_report.get("status") != "passed":
        report["reason"] = "direct_fixed_endpoint_consensus_not_passed"
        return result, report
    direct_indices = sorted(set(
        int(value) for value in endpoint_report.get(
            "direct_frame_indices", ()
        )
    ))
    report["direct_anchor_frame_indices"] = direct_indices
    if len(direct_indices) < 3 or not result:
        report["reason"] = "direct_fixed_endpoint_anchor_support_insufficient"
        return result, report
    if any(index < 0 or index >= len(result) for index in direct_indices):
        report["reason"] = "direct_fixed_endpoint_anchor_out_of_bounds"
        return result, report
    direct_sources = {
        "droid_gt_depth_fused_fixed_views",
        "droid_gt_depth_single_fixed_view",
    }
    anchors = [result[index] for index in direct_indices]
    if any(
        not item.valid
        or item.source not in direct_sources
        or item.center_base is None
        or not np.isfinite(item.center_base).all()
        for item in anchors
    ):
        report["reason"] = "direct_fixed_endpoint_anchor_contract_failed"
        return result, report
    tail_indices = list(range(direct_indices[-1] + 1, len(result)))
    if not tail_indices:
        report.update({
            "status": "validated_no_fill",
            "reason": "direct_fixed_endpoint_reaches_final_frame",
        })
        return result, report
    report["candidate_tail_frame_indices"] = tail_indices
    report_tail_limit = endpoint_report.get("maximum_tail_gap_frames")
    try:
        report_tail_limit = int(report_tail_limit)
    except (TypeError, ValueError):
        report_tail_limit = int(maximum_tail_frames)
    allowed_tail = min(int(maximum_tail_frames), report_tail_limit)
    if len(tail_indices) > max(0, allowed_tail):
        report["reason"] = "direct_fixed_endpoint_tail_too_long"
        return result, report
    allowed_tail_sources = {
        "droid_gt_depth_unobserved",
        "temporal_cv_endpoint_hold",
    }
    if any(
        item.source not in allowed_tail_sources
        or (
            item.valid
            and item.source != "temporal_cv_endpoint_hold"
        )
        for item in (result[index] for index in tail_indices)
    ):
        report["reason"] = "post_endpoint_tail_contains_other_geometry"
        return result, report
    try:
        center = np.asarray(
            endpoint_report.get("endpoint_center_base"), dtype=np.float64,
        ).reshape(-1)
        uncertainty = float(
            endpoint_report.get("endpoint_uncertainty_m")
        )
    except (TypeError, ValueError):
        center = np.asarray([], dtype=np.float64)
        uncertainty = math.inf
    if (
        center.shape != (3,)
        or not np.isfinite(center).all()
        or not math.isfinite(uncertainty)
        or uncertainty > float(maximum_error_m)
    ):
        report["reason"] = "direct_fixed_endpoint_uncertainty_high"
        return result, report
    extents_rows = [
        np.asarray(item.extents_m, dtype=np.float64)
        for item in anchors
        if item.extents_m is not None
        and np.asarray(item.extents_m).shape == (3,)
        and np.isfinite(item.extents_m).all()
    ]
    extents = (
        np.median(np.stack(extents_rows), axis=0)
        if extents_rows else None
    )
    rotation = anchors[-1].rotation_base
    if (
        rotation is None
        or np.asarray(rotation).shape != (3, 3)
        or not np.isfinite(rotation).all()
    ):
        rotation = None
    confidence = float(np.clip(
        0.55 * np.median([item.confidence for item in anchors]),
        0.10,
        0.70,
    ))
    for index in tail_indices:
        previous = result[index]
        result[index] = replace(
            previous,
            center_base=center.copy(),
            extents_m=None if extents is None else extents.copy(),
            rotation_base=(
                None if rotation is None else np.asarray(rotation).copy()
            ),
            confidence=confidence,
            valid=True,
            source="droid_direct_fixed_postrelease_tail_hold",
            quality_flags=sorted(set([
                *(previous.quality_flags or ()),
                "stable_late_direct_fixed_rgbd_endpoint",
                "bounded_postrelease_short_tail",
                "mask_pixels_not_synthesized",
            ])),
            uncertainty_m=uncertainty,
        )
    report.update({
        "status": "passed",
        "reason": "direct_fixed_postrelease_short_tail_completed",
        "filled_frame_indices": tail_indices,
        "metric_geometry_inferred": True,
        "endpoint_center_base": center.tolist(),
        "validation_uncertainty_m": round(uncertainty, 5),
    })
    return result, report


def _mark_direct_fixed_postrelease_tail_visibility(
    temporal_analysis: Any,
    *,
    manipulated_instance_id: Optional[str],
    completion_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Publish categorical visibility for maskless frames in a verified tail."""

    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "direct_fixed_postrelease_short_tail_visibility_v1",
        "frame_indices": [],
        "visible_mask_frame_indices": [],
        "rejected_frame_indices": [],
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
    }
    if completion_report.get("status") not in {
        "passed", "validated_no_fill",
    }:
        report["reason"] = "direct_fixed_tail_completion_not_passed"
        return report
    evidence = getattr(temporal_analysis, "objects", {}).get(
        str(manipulated_instance_id or "")
    )
    if evidence is None:
        report["reason"] = "target_temporal_evidence_missing"
        return report
    filled = sorted(set(
        int(value) for value in completion_report.get(
            "filled_frame_indices", ()
        )
    ))
    if not filled:
        report.update({
            "status": "validated_no_fill",
            "reason": "no_completed_tail_frames",
        })
        return report
    anchors = list(completion_report.get(
        "direct_anchor_frame_indices", ()
    ))
    marked, visible, rejected = [], [], []
    for frame_index in filled:
        if not (0 <= frame_index < len(evidence.temporal_states)):
            rejected.append(frame_index)
            continue
        state = evidence.temporal_states[frame_index]
        source = str(state.get("mask_source") or "none")
        if source not in MASKLESS_SOURCES or state.get(
            "cross_view_observed"
        ) is True:
            visible.append(frame_index)
            continue
        if (
            state.get("flow_collision_instance") is not None
            or str(state.get("visibility_state") or "unknown")
            not in {"tracking_lost", "partially_occluded", "unknown"}
        ):
            rejected.append(frame_index)
            continue
        state.update({
            "publication_visibility_state": (
                "stable_postrelease_endpoint_occluded"
            ),
            "target_recovery_occlusion_verified": True,
            "target_recovery_occlusion_reason": (
                "stable_late_direct_fixed_rgbd_short_tail"
            ),
            "target_recovery_occlusion_direct_anchors": anchors,
        })
        marked.append(frame_index)
    report.update({
        "status": "verified" if not rejected else "rejected",
        "reason": (
            "direct_fixed_tail_visibility_verified"
            if not rejected else "tail_visibility_contract_failed"
        ),
        "frame_indices": marked,
        "visible_mask_frame_indices": visible,
        "rejected_frame_indices": rejected,
    })
    if not rejected:
        evidence.motion_evidence[
            "direct_fixed_postrelease_tail_frames"
        ] = filled
        temporal_analysis.motion_policy[
            "direct_fixed_postrelease_tail_visibility"
        ] = dict(report)
    return report


def _named_source_grasp_consistency(
    *,
    grasp_center: Optional[Sequence[float]],
    grasp_frame: Optional[int],
    reference_labels: Sequence[str],
    requested_target: str,
    instances: Sequence[Any],
    frame_geometry: Mapping[str, Sequence[Any]],
    minimum_direct_frames: int = 3,
    maximum_obb_gap_m: float = 0.032,
) -> dict[str, Any]:
    """Verify a predicted pre-grasp centre against one named source OBB.

    The target centre is supplied by the independently validated rigid-grasp
    model.  Source geometry must come from direct fixed-view SAM masks and GT
    depth before grasp.  This function only validates a categorical source
    occlusion hypothesis; it never creates pixels or metric geometry.
    """

    required = bool(reference_labels)
    report: dict[str, Any] = {
        "required": required,
        "relation": "from" if required else None,
        "reference_labels": list(reference_labels),
        "minimum_direct_frames": int(minimum_direct_frames),
        "maximum_obb_gap_m": float(maximum_obb_gap_m),
        "status": "not_required" if not required else "rejected",
        "matched_source_instance_id": None,
        "grasp_center_to_source_obb_gap_median_m": None,
        "grasp_center_to_source_obb_gap_p90_m": None,
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
    }
    if not required:
        return report
    center = np.asarray(grasp_center, dtype=np.float64).reshape(-1)
    if center.shape != (3,) or not np.isfinite(center).all():
        report["reason"] = "validated_grasp_center_missing"
        return report
    if grasp_frame is None or int(grasp_frame) <= 0:
        report["reason"] = "pregrasp_interval_missing"
        return report

    direct_sources = {
        "droid_gt_depth_fused_fixed_views",
        "droid_gt_depth_single_fixed_view",
    }
    candidates: list[dict[str, Any]] = []
    for instance in instances:
        if _semantic_match(instance.label, requested_target):
            continue
        if not any(
            _reference_semantic_match(instance.label, reference)
            for reference in reference_labels
        ):
            continue
        if not any(
            hint in str(instance.label).lower()
            for hint in CONTAINER_OBJECT_HINTS
        ):
            continue
        valid = [
            item for item in frame_geometry.get(instance.instance_id, ())
            if int(item.frame_idx) < int(grasp_frame)
            and item.valid
            and item.source in direct_sources
            and item.center_base is not None
            and item.extents_m is not None
            and np.isfinite(item.center_base).all()
            and np.isfinite(item.extents_m).all()
        ]
        if len(valid) < max(3, int(minimum_direct_frames)):
            continue
        gaps = []
        for item in valid:
            rotation = (
                np.asarray(item.rotation_base, dtype=np.float64)
                if item.rotation_base is not None
                and np.asarray(item.rotation_base).shape == (3, 3)
                and np.isfinite(item.rotation_base).all()
                else np.eye(3, dtype=np.float64)
            )
            local = rotation.T @ (
                center - np.asarray(item.center_base, dtype=np.float64)
            )
            outside = np.maximum(
                np.abs(local)
                - 0.5 * np.asarray(item.extents_m, dtype=np.float64),
                0.0,
            )
            gaps.append(float(np.linalg.norm(outside)))
        candidates.append({
            "instance_id": str(instance.instance_id),
            "label": str(instance.label),
            "direct_frame_indices": [int(item.frame_idx) for item in valid],
            "gap_median_m": float(np.median(gaps)),
            "gap_p90_m": float(np.percentile(gaps, 90)),
        })
    report["candidate_sources"] = [{
        **item,
        "gap_median_m": round(float(item["gap_median_m"]), 5),
        "gap_p90_m": round(float(item["gap_p90_m"]), 5),
    } for item in candidates]
    if not candidates:
        report["reason"] = "named_source_direct_metric_geometry_missing"
        return report
    if len(candidates) != 1:
        report["reason"] = "named_source_metric_identity_ambiguous"
        return report
    selected = candidates[0]
    gap_median = float(selected["gap_median_m"])
    gap_p90 = float(selected["gap_p90_m"])
    passed = gap_p90 <= float(maximum_obb_gap_m)
    report.update({
        "status": "passed" if passed else "rejected",
        "matched_source_instance_id": selected["instance_id"],
        "matched_source_label": selected["label"],
        "direct_source_frame_indices": selected["direct_frame_indices"],
        "grasp_center_to_source_obb_gap_median_m": round(gap_median, 5),
        "grasp_center_to_source_obb_gap_p90_m": round(gap_p90, 5),
        "reason": (
            "validated_grasp_center_near_named_source_container"
            if passed else
            "validated_grasp_center_not_near_named_source_container"
        ),
    })
    return report


def _mark_metric_grasp_acquisition_occlusion(
    temporal_analysis: Any,
    *,
    manipulated_instance_id: Optional[str],
    merged_geometry: Sequence[Any],
    metric_target_validation: Mapping[str, Any],
    acquisition_report: Mapping[str, Any],
    source_report: Mapping[str, Any],
    grasp_frame: Optional[int],
    release_frame: Optional[int],
) -> dict[str, Any]:
    """Classify maskless rigid-pick phases backed by complete metric evidence.

    Two cases are admitted: a pre-grasp target explicitly named as coming
    from a metric-verified container, and frames whose 3-D centres were filled
    by the independently endpoint-validated object-to-EEF transport model.
    The rule changes visibility metadata only.  It neither creates a mask nor
    alters ``merged_geometry``.
    """

    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "droid_metric_grasp_acquisition_occlusion_v1",
        "manipulated_instance_id": manipulated_instance_id,
        "pregrasp_named_source_occlusion_frame_indices": [],
        "held_interaction_occlusion_frame_indices": [],
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
        "maximum_metric_uncertainty_m": (
            MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        ),
    }
    if metric_target_validation.get("status") != "verified":
        report["reason"] = "metric_grasp_target_not_verified"
        return report
    if (
        acquisition_report.get("status") != "passed"
        or acquisition_report.get("complete_metric_timeline") is not True
    ):
        report["reason"] = "metric_grasp_acquisition_not_passed"
        return report
    if not manipulated_instance_id:
        report["reason"] = "manipulated_instance_not_resolved"
        return report
    evidence = getattr(temporal_analysis, "objects", {}).get(
        manipulated_instance_id
    )
    if evidence is None or len(evidence.temporal_states) != len(merged_geometry):
        report["reason"] = "target_temporal_or_geometry_timeline_missing"
        return report
    if grasp_frame is None or release_frame is None:
        report["reason"] = "complete_grasp_release_interval_missing"
        return report
    grasp, release = int(grasp_frame), int(release_frame)
    if not (0 < grasp < release <= len(merged_geometry)):
        report["reason"] = "complete_grasp_release_interval_invalid"
        return report
    try:
        uncertainty = float(
            acquisition_report.get("validation_uncertainty_p95_m")
        )
    except (TypeError, ValueError):
        uncertainty = math.inf
    if (
        not math.isfinite(uncertainty)
        or uncertainty > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
    ):
        report["reason"] = "metric_grasp_acquisition_uncertainty_high"
        return report
    held_anchors = sorted(set(int(value) for value in (
        acquisition_report.get("held_fixed_wrist_anchor_indices") or ()
    )))
    endpoint_anchors = sorted(set(int(value) for value in (
        acquisition_report.get("postrelease_fixed_anchor_indices") or ()
    )))
    if len(held_anchors) < 1 or len(endpoint_anchors) < 3:
        report["reason"] = "metric_phase_anchor_support_insufficient"
        return report

    def unresolved_maskless(frame_index: int) -> bool:
        state = evidence.temporal_states[frame_index]
        publication = str(
            state.get("publication_visibility_state") or ""
        ).lower()
        return bool(
            str(state.get("mask_source") or "none") in MASKLESS_SOURCES
            and state.get("cross_view_observed") is not True
            and state.get("flow_collision_instance") is None
            and state.get("target_recovery_occlusion_verified") is not True
            and "occluded" not in publication
            and str(state.get("visibility_state") or "unknown")
            in {"tracking_lost", "partially_occluded", "unknown"}
        )

    def verified_geometry(frame_index: int, source: str) -> bool:
        item = merged_geometry[frame_index]
        if (
            not item.valid
            or item.source != source
            or item.center_base is None
            or not np.isfinite(item.center_base).all()
        ):
            return False
        value = item.uncertainty_m
        try:
            value = float(value)
        except (TypeError, ValueError):
            return False
        return bool(
            math.isfinite(value)
            and value <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        )

    held_frames = []
    anchors = [*held_anchors, *endpoint_anchors]
    for frame_index in range(grasp, release):
        if (
            not unresolved_maskless(frame_index)
            or not verified_geometry(
                frame_index,
                "droid_metric_grasp_acquisition_eef_prediction",
            )
        ):
            continue
        evidence.temporal_states[frame_index].update({
            "publication_visibility_state": "interaction_occluded",
            "target_recovery_occlusion_verified": True,
            "target_recovery_occlusion_reason": (
                "validated_rigid_closed_gripper_metric_transport"
            ),
            "target_recovery_occlusion_direct_anchors": anchors,
            "metric_grasp_acquisition_uncertainty_p95_m": round(
                uncertainty, 5
            ),
        })
        held_frames.append(frame_index)

    pregrasp_frames = []
    source_id = str(source_report.get("matched_source_instance_id") or "")
    source_label = str(source_report.get("matched_source_label") or "")
    source_verified = bool(
        source_report.get("status") == "passed"
        and source_id
        and any(hint in source_label.lower() for hint in CONTAINER_OBJECT_HINTS)
    )
    source_anchors = sorted(set(int(value) for value in (
        source_report.get("direct_source_frame_indices") or ()
    )))
    if source_verified and len(source_anchors) >= 3:
        for frame_index in range(0, grasp):
            if (
                not unresolved_maskless(frame_index)
                or not verified_geometry(
                    frame_index,
                    "droid_metric_grasp_acquisition_pregrasp_hold",
                )
            ):
                continue
            state = evidence.temporal_states[frame_index]
            state.update({
                "publication_visibility_state": (
                    "inside_named_source_occluded"
                ),
                "target_recovery_occlusion_verified": True,
                "target_recovery_occlusion_reason": (
                    "explicit_from_relation_plus_named_source_metric_obb"
                ),
                "target_recovery_occlusion_direct_anchors": source_anchors,
                "named_source_metric_verified": True,
                "named_source_instance_id": source_id,
                "occluded_by": list(dict.fromkeys([
                    *[str(value) for value in state.get("occluded_by", ())],
                    source_id,
                ])),
            })
            pregrasp_frames.append(frame_index)

    marked = [*pregrasp_frames, *held_frames]
    if not marked:
        report["reason"] = "no_eligible_metric_acquisition_maskless_frames"
        return report
    evidence.motion_evidence.update({
        "metric_grasp_pregrasp_named_source_occlusion_frames": (
            pregrasp_frames
        ),
        "metric_grasp_held_occlusion_frames": held_frames,
    })
    policy_record = {
        **report,
        "status": "verified",
        "reason": "metric_grasp_acquisition_visibility_completed",
        "pregrasp_named_source_occlusion_frame_indices": pregrasp_frames,
        "held_interaction_occlusion_frame_indices": held_frames,
        "held_fixed_wrist_anchor_indices": held_anchors,
        "postrelease_fixed_anchor_indices": endpoint_anchors,
        "named_source_instance_id": source_id or None,
        "validation_uncertainty_p95_m": round(uncertainty, 5),
        "evidence": [
            "exact_object_list_target_identity",
            "direct_fixed_wrist_rgbd_held_anchor",
            "eef_rigid_transport",
            "stable_direct_fixed_rgbd_postrelease_endpoint",
            *(
                [
                    "explicit_target_scoped_from_relation",
                    "named_source_direct_gt_depth_obb_proximity",
                ]
                if pregrasp_frames else []
            ),
        ],
    }
    temporal_analysis.motion_policy[
        "metric_grasp_acquisition_occlusion"
    ] = policy_record
    return policy_record


def _unsafe_post_release_endpoint_holds(
    payload: Mapping[str, Any],
    *,
    manipulated_instance_id: Optional[str],
    release_frame: Optional[int],
    endpoint_verified: bool,
    manipulation_action_class: Optional[str] = None,
    manipulated_label: Optional[str] = None,
) -> list[int]:
    """Find extrapolated post-release target frames lacking endpoint evidence.

    An articulated part remains attached to its parent after release, so its
    last measured pose is not the unsupported transport extrapolation guarded
    here.  It still has to pass the normal metric completeness and uncertainty
    checks elsewhere in the graph validator.
    """

    articulated_label = any(
        hint in str(manipulated_label or "").lower().split()
        for hint in {
            "button", "cabinet", "door", "drawer", "handle", "knob",
            "latch", "lever", "lid", "panel", "switch", "tap",
        }
    )
    if (
        release_frame is None
        or endpoint_verified
        or (
            manipulation_action_class == "articulated"
            and articulated_label
        )
    ):
        return []
    target = next((
        node for node in payload.get("nodes", ())
        if str(node.get("instance_id")) == str(manipulated_instance_id)
        or (
            node.get("role") == "manipulated_object"
            and manipulated_instance_id is None
        )
    ), None)
    if target is None:
        return []
    return [
        int(item.get("frame_idx", index))
        for index, item in enumerate(target.get("frame_geometry", ()))
        if int(item.get("frame_idx", index)) >= int(release_frame)
        and str(item.get("source")) == "temporal_cv_endpoint_hold"
    ]


def _mark_named_destination_occlusion(
    temporal_analysis: Any,
    *,
    manipulated_instance_id: Optional[str],
    wrist_merge: Mapping[str, Any],
    destination_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Classify a maskless tail after a validated wrist/container endpoint.

    This publishes categorical occlusion only.  It never creates a mask; 3-D
    geometry remains independently supplied by direct wrist RGB-D observations
    followed by the stable endpoint model.
    """

    report = {
        "status": "not_applied",
        "frame_indices": [],
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
    }
    if (
        not manipulated_instance_id
        or wrist_merge.get("endpoint_verified") is not True
        or destination_report.get("status") != "passed"
        or destination_report.get("relation") != "in"
        or not any(
            hint in str(
                destination_report.get("matched_destination_label") or ""
            ).lower()
            for hint in CONTAINER_OBJECT_HINTS
        )
    ):
        return report
    evidence = getattr(temporal_analysis, "objects", {}).get(
        manipulated_instance_id
    )
    if evidence is None:
        report["reason"] = "target_temporal_evidence_missing"
        return report
    endpoint_frames = sorted(set(
        int(value) for value in wrist_merge.get(
            "post_release_wrist_frame_indices", ()
        )
    ))
    if len(endpoint_frames) < 3:
        report["reason"] = "stable_endpoint_support_insufficient"
        return report
    release_frame = wrist_merge.get("release_frame")
    start_frame = endpoint_frames[0]
    if (
        release_frame is not None
        and 0 <= endpoint_frames[0] - int(release_frame) <= 1
    ):
        # The release frame immediately adjoining three direct, stable wrist
        # endpoint observations is the one-frame transition into the container.
        start_frame = int(release_frame)
    destination_id = str(
        destination_report.get("matched_destination_instance_id") or ""
    )
    marked = []
    for frame_index, state in enumerate(evidence.temporal_states):
        source = str(state.get("mask_source") or "none")
        if (
            frame_index < start_frame
            or source not in MASKLESS_SOURCES
            or state.get("flow_collision_instance") is not None
            or state.get("cross_view_observed") is True
        ):
            continue
        occluded_by = list(dict.fromkeys([
            *[str(value) for value in state.get("occluded_by", ())],
            destination_id,
        ]))
        state.update({
            "publication_visibility_state": "inside_named_destination_occluded",
            "target_recovery_occlusion_verified": True,
            "target_recovery_occlusion_reason": (
                "validated_wrist_rgbd_endpoint_near_named_destination"
            ),
            "target_recovery_occlusion_direct_anchors": endpoint_frames,
            "named_destination_metric_verified": True,
            "named_destination_instance_id": destination_id,
            "occluded_by": occluded_by,
        })
        marked.append(frame_index)
    if not marked:
        report["reason"] = "no_post_endpoint_maskless_frames"
        return report
    evidence.motion_evidence["named_destination_occlusion_frames"] = marked
    evidence.motion_evidence["named_destination_instance_id"] = destination_id
    temporal_analysis.motion_policy["named_destination_occlusion"] = {
        "status": "verified",
        "manipulated_instance_id": str(manipulated_instance_id),
        "destination_instance_id": destination_id,
        "frame_indices": marked,
        "evidence": [
            "direct_wrist_sam31_masks",
            "exact_same_frame_wrist_gt_depth",
            "same_target_fixed_wrist_rgbd_cross_view_validated",
            "stable_post_release_metric_endpoint",
            "named_destination_metric_obb_proximity",
        ],
        "mask_pixels_synthesized": False,
    }
    return {
        **report,
        "status": "verified",
        "frame_indices": marked,
        "destination_instance_id": destination_id,
        "direct_endpoint_frame_indices": endpoint_frames,
    }


def _apply_validated_named_destination_relation(
    payload: dict[str, Any],
    *,
    manipulated_instance_id: Optional[str],
    wrist_merge: Mapping[str, Any],
    destination_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Publish containment backed by metric endpoint and occlusion evidence.

    An open container's visible depth generally describes its rim or outer
    shell, so a center-in-OBB test alone is not a valid containment test.  This
    DROID-only rule requires independent evidence already audited by the
    wrist lane.  The original route uses at least three stable post-release
    wrist RGB-D observations plus container occlusion.  Thin targets may have
    unreliable stereo depth after grasp, so a second, stricter composite route
    accepts three direct post-release wrist sightings only when a stationary
    fixed-RGB-D contact anchor, held-mask 8 px reprojection, complete rigid
    carry, and the named metric endpoint have all passed.  Neither route
    fabricates mask pixels or 3-D geometry.
    """

    report: dict[str, Any] = {
        "status": "not_applied",
        "source_instance_id": manipulated_instance_id,
        "destination_instance_id": destination_report.get(
            "matched_destination_instance_id"
        ),
        "frame_indices": [],
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
    }
    destination_label = str(
        destination_report.get("matched_destination_label") or ""
    ).lower()
    named_occlusion = wrist_merge.get("named_destination_occlusion") or {}
    metric_direct_frames = sorted(set(
        int(value) for value in wrist_merge.get(
            "post_release_wrist_frame_indices", ()
        )
    ))
    release_value = wrist_merge.get("release_frame")
    try:
        release_index = int(release_value)
    except (TypeError, ValueError):
        release_index = -1
    direct_visibility = wrist_merge.get("direct_wrist_visibility") or {}
    visual_direct_frames = sorted(set(
        int(value) for value in direct_visibility.get(
            "direct_wrist_frame_indices", ()
        )
        if int(value) >= release_index >= 0
    ))
    carry = wrist_merge.get("metric_wrist_carry_completion") or {}
    contact = carry.get("pregrasp_contact_model") or {}
    endpoint = wrist_merge.get("metric_named_destination_endpoint") or {}
    held_wrist_anchors = sorted(set(
        int(value) for value in carry.get("held_wrist_inlier_indices", ())
    ))
    try:
        carry_uncertainty = float(carry.get("validation_uncertainty_p95_m"))
    except (TypeError, ValueError):
        carry_uncertainty = math.inf
    try:
        reprojection_p90 = float(
            contact.get("wrist_mask_reprojection_error_p90_px")
        )
    except (TypeError, ValueError):
        reprojection_p90 = math.inf
    legacy_endpoint_evidence = bool(
        named_occlusion.get("status") == "verified"
        and len(metric_direct_frames) >= 3
    )
    contact_anchored_endpoint_evidence = bool(
        carry.get("status") == "passed"
        and carry.get("complete_held_metric_timeline") is True
        and carry.get("geometry_anchor_mode")
        == "pregrasp_fixed_rgbd_contact_plus_wrist_mask_reprojection"
        and contact.get("status") == "passed"
        and math.isfinite(reprojection_p90)
        and reprojection_p90 <= 8.0
        and len(held_wrist_anchors) >= 4
        and max(held_wrist_anchors, default=0)
        - min(held_wrist_anchors, default=0) >= 3
        and math.isfinite(carry_uncertainty)
        and carry_uncertainty
        <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        and endpoint.get("status") in {"passed", "validated_no_fill"}
        and endpoint.get("complete_postrelease_metric_timeline") is True
        and str(endpoint.get("destination_instance_id") or "")
        == str(destination_report.get("matched_destination_instance_id") or "")
        and direct_visibility.get("status") == "verified"
        and str(direct_visibility.get("manipulated_instance_id") or "")
        == str(manipulated_instance_id)
        and len(visual_direct_frames) >= 3
        and max(visual_direct_frames, default=0)
        - min(visual_direct_frames, default=0) >= 2
    )
    if (
        not manipulated_instance_id
        or wrist_merge.get("endpoint_verified") is not True
        or destination_report.get("status") != "passed"
        or destination_report.get("relation") != "in"
        or not any(hint in destination_label for hint in CONTAINER_OBJECT_HINTS)
        or not (
            legacy_endpoint_evidence
            or contact_anchored_endpoint_evidence
        )
    ):
        report["reason"] = "validated_container_evidence_incomplete"
        return report
    evidence_mode = (
        "three_frame_direct_wrist_endpoint_plus_container_occlusion"
        if legacy_endpoint_evidence else
        "fixed_contact_8px_carry_plus_three_frame_wrist_visibility"
    )
    direct_frames = (
        metric_direct_frames
        if legacy_endpoint_evidence else visual_direct_frames
    )
    destination_id = str(
        destination_report.get("matched_destination_instance_id") or ""
    )
    release_frame = wrist_merge.get("release_frame")
    if release_frame is None:
        report["reason"] = "release_frame_missing"
        return report
    start_frame = int(release_frame)
    evidence_frames = set(int(value) for value in (
        named_occlusion.get("frame_indices") or ()
    )) | set(direct_frames)
    edge = next((
        candidate for candidate in payload.get("dynamic_edges", ())
        if str(candidate.get("source")) == str(manipulated_instance_id)
        and str(candidate.get("target")) == destination_id
    ), None)
    if edge is None:
        report["reason"] = "named_destination_dynamic_edge_missing"
        return report
    event_payload = {
        "state": "in",
        "coordinate_space": "robot_base",
        "evidence_status": "verified",
        "inference": evidence_mode,
        "endpoint_to_container_obb_gap_m": destination_report.get(
            "endpoint_to_destination_obb_gap_m"
        ),
        "maximum_endpoint_to_container_obb_gap_m": destination_report.get(
            "maximum_obb_gap_m"
        ),
        "direct_endpoint_frame_indices": direct_frames,
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
        "container_boundary_approximate": True,
    }
    marked = []
    for sample in edge.get("samples", ()):
        frame_idx = int(sample.get("frame_idx", -1))
        if (
            frame_idx < start_frame
            or frame_idx not in evidence_frames
            or sample.get("valid") is not True
        ):
            continue
        sample["relations"] = list(dict.fromkeys([
            *(sample.get("relations") or ()), "in",
        ]))
        sample["inverse_relations"] = list(dict.fromkeys([
            *(sample.get("inverse_relations") or ()), "contains",
        ]))
        sample["container_event"] = dict(event_payload)
        marked.append(frame_idx)
    if not marked:
        report["reason"] = "no_valid_metric_destination_samples"
        return report
    edge["segments"] = _compress_relation_segments(edge.get("samples", ()))
    final_snapshot = (payload.get("snapshots") or {}).get("final") or {}
    snapshot_marked = False
    if int(final_snapshot.get("frame_idx", -1)) in marked:
        snapshot_edge = next((
            candidate for candidate in final_snapshot.get("edges", ())
            if str(candidate.get("source")) == str(manipulated_instance_id)
            and str(candidate.get("target")) == destination_id
        ), None)
        if snapshot_edge is not None and snapshot_edge.get("valid") is True:
            snapshot_edge["relations"] = list(dict.fromkeys([
                *(snapshot_edge.get("relations") or ()), "in",
            ]))
            snapshot_edge["inverse_relations"] = list(dict.fromkeys([
                *(snapshot_edge.get("inverse_relations") or ()), "contains",
            ]))
            snapshot_edge["container_event"] = dict(event_payload)
            snapshot_marked = True
    report.update({
        "status": "verified",
        "evidence_mode": evidence_mode,
        "frame_indices": marked,
        "direct_endpoint_frame_indices": direct_frames,
        "release_frame": start_frame,
        "endpoint_to_container_obb_gap_m": destination_report.get(
            "endpoint_to_destination_obb_gap_m"
        ),
        "final_snapshot_marked": snapshot_marked,
        "evidence": (
            [
                "same_target_fixed_wrist_rgbd_cross_view_validated",
                "direct_post_release_wrist_rgbd",
                "stable_metric_endpoint",
                "named_container_metric_obb_proximity",
                "post_release_container_occlusion",
            ]
            if legacy_endpoint_evidence else
            [
                "stationary_pregrasp_fixed_rgbd_contact_anchor",
                "held_wrist_sam_mask_8px_reprojection",
                "complete_metric_rigid_carry",
                "three_direct_post_release_wrist_sightings",
                "named_container_metric_obb_proximity",
            ]
        ),
    })
    return report


def _mark_validated_wrist_observation_and_carry_gaps(
    temporal_analysis: Any,
    *,
    manipulated_instance_id: Optional[str],
    merged_geometry: Sequence[Any],
    wrist_geometry: Sequence[Any],
    grasp_frame: Optional[int],
    release_frame: Optional[int],
    cross_view_verified: bool,
    validated_wrist_frame_indices: Sequence[int] = (),
) -> dict[str, Any]:
    """Expose direct wrist sightings and bounded closed-gripper occlusions.

    Exact wrist RGB-D frames are cross-view *observations*, not primary-view
    masks.  A maskless held-object gap is categorical occlusion only when it is
    fully inside the selected closure interval and bracketed by metric geometry
    with a direct validated wrist observation on the right boundary.
    """

    report: dict[str, Any] = {
        "status": "not_applied",
        "direct_wrist_observed_frame_indices": [],
        "closed_gripper_occlusion_frame_indices": [],
        "mask_pixels_synthesized": False,
    }
    if not cross_view_verified:
        report["reason"] = "same_target_cross_view_geometry_not_verified"
        return report
    if manipulated_instance_id is None:
        return report
    evidence = getattr(temporal_analysis, "objects", {}).get(
        manipulated_instance_id
    )
    if evidence is None or len(merged_geometry) != len(evidence.temporal_states):
        report["reason"] = "target_temporal_or_geometry_timeline_missing"
        return report
    validated_frames = {
        int(value) for value in validated_wrist_frame_indices
    }
    direct_wrist = {
        int(item.frame_idx) for item in wrist_geometry
        if item.valid
        and item.source == WRIST_GEOMETRY_SOURCE
        and int(item.frame_idx) in validated_frames
    }
    observed = []
    for frame_index in sorted(direct_wrist):
        state = evidence.temporal_states[frame_index]
        if (
            str(state.get("mask_source") or "none") in MASKLESS_SOURCES
        ):
            state.update({
                "cross_view_observed": True,
                "cross_view_observation_source": (
                    "validated_wrist_sam31_plus_same_frame_gt_depth"
                ),
                "cross_view_metric_geometry": True,
                "publication_visibility_state": "visible_in_validated_wrist_view",
            })
            if state.get("flow_collision_instance") is not None:
                # The colliding primary-flow mask remains rejected.  A direct
                # wrist SAM mask whose RGB-D phase has independently passed
                # fixed/wrist metric validation is a different observation,
                # so it can still establish categorical visibility.
                state[
                    "primary_flow_collision_bypassed_by_validated_wrist_rgbd"
                ] = True
            observed.append(frame_index)

    carry = []
    if grasp_frame is not None and release_frame is not None:
        grasp, release = int(grasp_frame), int(release_frame)
        valid_metric = {
            int(item.frame_idx) for item in merged_geometry if item.valid
        }
        invalid_candidates = [
            frame_index for frame_index in range(
                max(0, grasp), min(len(merged_geometry), release)
            )
            if frame_index not in valid_metric
            and str(
                evidence.temporal_states[frame_index].get("mask_source") or "none"
            ) in MASKLESS_SOURCES
            and evidence.temporal_states[frame_index].get(
                "flow_collision_instance"
            ) is None
        ]
        runs: list[list[int]] = []
        for frame_index in invalid_candidates:
            if runs and frame_index == runs[-1][-1] + 1:
                runs[-1].append(frame_index)
            else:
                runs.append([frame_index])
        for run in runs:
            left, right = run[0] - 1, run[-1] + 1
            if (
                left not in valid_metric
                or right not in valid_metric
                or right not in direct_wrist
                or len(run) > max(3, int(math.ceil(0.20 * len(merged_geometry))))
            ):
                continue
            for frame_index in run:
                state = evidence.temporal_states[frame_index]
                state.update({
                    "publication_visibility_state": "interaction_occluded",
                    "target_recovery_occlusion_verified": True,
                    "target_recovery_occlusion_reason": (
                        "closed_gripper_between_metric_fixed_and_wrist_anchors"
                    ),
                    "target_recovery_occlusion_direct_anchors": [left, right],
                })
            carry.extend(run)
    if observed or carry:
        evidence.motion_evidence.update({
            "validated_wrist_observed_frames": observed,
            "validated_closed_gripper_occlusion_frames": carry,
        })
        report.update({
            "status": "verified",
            "direct_wrist_observed_frame_indices": observed,
            "closed_gripper_occlusion_frame_indices": carry,
        })
    return report


def _instance_coverage(instance, n_frames: int) -> float:
    return float(sum(
        mask is not None and int(np.asarray(mask, dtype=bool).sum()) >= 20
        for mask in instance.masks[:n_frames]
    ) / max(n_frames, 1))


def _sample_direct_frames(
    n_frames: int,
    reference_frames: Sequence[int],
    maximum_frames: int,
) -> tuple[int, ...]:
    """Return deterministic static-context anchors spanning the whole clip."""

    if n_frames <= 0:
        return ()
    budget = min(n_frames, max(3, int(maximum_frames)))
    references = [
        int(value) for value in reference_frames
        if 0 <= int(value) < n_frames
    ]
    uniform = np.linspace(0, n_frames - 1, budget).round().astype(int).tolist()
    # Preserve the object-list frames first: those are the exact source frames
    # used to author the visual object contract.  Fill the remaining budget
    # with uniform temporal coverage, then sort for frame-major batching.
    selected = list(dict.fromkeys([*references, *uniform]))
    if len(selected) > budget:
        required = list(dict.fromkeys(references))[:budget]
        remaining = [value for value in uniform if value not in required]
        selected = [*required, *remaining[:max(0, budget - len(required))]]
    return tuple(sorted(selected))


def _direct_target_frames(
    instances: Sequence,
    requested_target: str,
    n_frames: int,
) -> tuple[int, ...]:
    """Collect only direct auxiliary SAM observations for one target."""

    return tuple(sorted({
        frame_idx
        for instance in instances
        if _semantic_match(instance.label, requested_target)
        for frame_idx, mask in enumerate(
            (instance.raw_masks or instance.masks)[:n_frames]
        )
        if mask is not None and int(np.asarray(mask, dtype=bool).sum()) >= 20
    }))


def _augment_temporal_wrist_visibility(
    temporal_analysis: Any,
    *,
    manipulated_instance_id: Optional[str],
    wrist_instances: Sequence[Any],
    requested_target: str,
    n_frames: int,
) -> dict[str, Any]:
    """Complete categorical visibility from direct same-frame wrist masks.

    The wrist camera moves, so an uncalibrated wrist observation cannot supply
    a robot-base point or a fixed-view pixel.  It can still prove that the
    canonical operated object exists at the exact annotation frame.  This
    helper therefore changes only cross-view visibility metadata; the direct
    wrist pixels remain in the view-qualified NPZ lane and no primary-view
    mask or metric geometry is synthesized.

    Same-label distractors are handled fail-closed.  One persistent wrist
    track must have enough direct SAM3.1 anchors and must dominate any second
    same-label track before its frames are admitted.
    """

    minimum_direct = max(2, int(math.ceil(max(n_frames, 1) * 0.05)))
    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "direct_same_frame_wrist_sam31_categorical_visibility_v1",
        "requested_target": str(requested_target),
        "manipulated_instance_id": manipulated_instance_id,
        "minimum_direct_frames": minimum_direct,
        "selected_wrist_instance_id": None,
        "direct_wrist_frame_indices": [],
        "primary_mask_gap_frame_indices": [],
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
        "requires_wrist_hand_eye": False,
    }
    if not manipulated_instance_id:
        report["reason"] = "manipulated_instance_not_resolved"
        return report
    evidence = getattr(temporal_analysis, "objects", {}).get(
        manipulated_instance_id
    )
    if evidence is None or len(evidence.temporal_states) != n_frames:
        report["reason"] = "target_temporal_timeline_missing"
        return report

    candidates = []
    for instance in wrist_instances:
        if not _semantic_match(instance.label, requested_target):
            continue
        masks = (instance.raw_masks or instance.masks)[:n_frames]
        direct = {
            frame_index: (
                float(instance.scores[frame_index])
                if frame_index < len(instance.scores) else 0.0
            )
            for frame_index, mask in enumerate(masks)
            if mask is not None
            and int(np.asarray(mask, dtype=bool).sum()) >= 20
        }
        if direct:
            candidates.append((
                len(direct),
                float(getattr(instance, "identity_confidence", 0.0)),
                float(getattr(instance, "semantic_confidence", 0.0)),
                str(instance.instance_id),
                direct,
            ))
    candidates.sort(key=lambda value: (-value[0], -value[1], -value[2], value[3]))
    report["candidate_tracks"] = [
        {
            "instance_id": item[3],
            "direct_frames": int(item[0]),
            "identity_confidence": round(float(item[1]), 4),
            "semantic_confidence": round(float(item[2]), 4),
        }
        for item in candidates
    ]
    if not candidates:
        report["reason"] = "wrist_target_direct_track_missing"
        return report
    winner = candidates[0]
    if winner[0] < minimum_direct:
        report["reason"] = "wrist_target_direct_support_insufficient"
        return report
    if len(candidates) > 1:
        runner_up = candidates[1]
        minimum_margin = max(2, int(math.ceil(max(n_frames, 1) * 0.03)))
        count_margin = int(winner[0] - runner_up[0])
        report["same_label_direct_frame_margin"] = count_margin
        report["minimum_same_label_direct_frame_margin"] = minimum_margin
        if count_margin < minimum_margin and winner[0] < 2 * runner_up[0]:
            report["reason"] = "wrist_target_same_label_track_ambiguous"
            return report

    selected_id = winner[3]
    direct_scores = winner[4]
    completed = []
    for frame_index, score in sorted(direct_scores.items()):
        state = evidence.temporal_states[frame_index]
        if (
            str(state.get("mask_source") or "none") not in MASKLESS_SOURCES
            or state.get("flow_collision_instance") is not None
        ):
            continue
        state.update({
            "cross_view_observed": True,
            "cross_view_observation_source": (
                "direct_wrist_sam31_exact_annotation_frame"
            ),
            "cross_view_observation_confidence": round(float(score), 4),
            "cross_view_metric_geometry": False,
            "wrist_direct_mask_instance_id": selected_id,
            "publication_visibility_state": "visible_in_wrist_view",
        })
        completed.append(frame_index)

    report.update({
        "status": "verified",
        "reason": "direct_same_frame_wrist_target_track",
        "selected_wrist_instance_id": selected_id,
        "direct_wrist_frame_indices": sorted(direct_scores),
        "primary_mask_gap_frame_indices": completed,
        "primary_mask_gaps_completed": len(completed),
    })
    temporal_analysis.motion_policy[
        "wrist_direct_visibility_completion"
    ] = report
    return report


def _apply_direct_wrist_bracketed_carry_visibility(
    payload: dict[str, Any],
    *,
    manipulated_instance_id: Optional[str],
    wrist_visibility: Mapping[str, Any],
    grasp_frame: Optional[int],
    release_frame: Optional[int],
) -> dict[str, Any]:
    """Classify short maskless carry gaps after final metric validation.

    This DROID-only rule runs on the completed graph payload because the
    generic metric builder can legitimately fill a GT-depth gap after the
    temporal analysis has been assembled.  A gap is accepted only when it is
    inside the selected closed-gripper interval, is bracketed on both sides
    by direct masks from one unambiguous wrist SAM3.1 track, and every frame
    already has finite robot-base geometry at or below the production 3.2 cm
    uncertainty ceiling.

    The rule changes categorical visibility provenance only.  It never writes
    a primary-view mask, never projects wrist pixels into a fixed camera, and
    never creates or changes metric geometry.
    """

    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "direct_wrist_bracketed_closed_gripper_carry_v1",
        "manipulated_instance_id": manipulated_instance_id,
        "selected_wrist_instance_id": wrist_visibility.get(
            "selected_wrist_instance_id"
        ),
        "closed_gripper_occlusion_frame_indices": [],
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
        "maximum_metric_uncertainty_m": (
            MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        ),
    }
    if not manipulated_instance_id:
        report["reason"] = "manipulated_instance_not_resolved"
        return report
    if wrist_visibility.get("status") != "verified":
        report["reason"] = "direct_wrist_target_track_not_verified"
        return report
    if grasp_frame is None or release_frame is None:
        report["reason"] = "closed_gripper_interval_missing"
        return report

    n_frames = int(payload.get("n_frames") or 0)
    grasp, release = int(grasp_frame), int(release_frame)
    if n_frames <= 0 or not (0 <= grasp < release <= n_frames):
        report["reason"] = "closed_gripper_interval_invalid"
        return report
    direct_wrist = sorted(set(
        int(value)
        for value in wrist_visibility.get("direct_wrist_frame_indices", ())
        if 0 <= int(value) < n_frames
    ))
    if len(direct_wrist) < 2:
        report["reason"] = "direct_wrist_bracketing_support_insufficient"
        return report

    node = next((
        item for item in payload.get("instances", ())
        if str(item.get("instance_id")) == str(manipulated_instance_id)
    ), None)
    if node is None:
        report["reason"] = "manipulated_payload_node_missing"
        return report
    temporal_states = list(node.get("temporal_states") or ())
    frame_geometry = list(node.get("frame_geometry") or ())
    if len(temporal_states) != n_frames or len(frame_geometry) != n_frames:
        report["reason"] = "target_timeline_or_geometry_count_mismatch"
        return report

    initial = summarize_mask_timeline(temporal_states)
    normalized_states = initial["temporal_states"]

    def still_unresolved(frame_index: int) -> bool:
        state = normalized_states[frame_index]
        source = str(state.get("mask_source") or "none")
        publication = str(
            state.get("publication_visibility_state") or ""
        ).lower()
        return bool(
            source in MASKLESS_SOURCES
            and state.get("cross_view_observed") is not True
            and state.get("target_recovery_occlusion_verified") is not True
            and "occluded" not in publication
            and not publication.startswith("visible_in_")
        )

    candidates = [
        frame_index
        for frame_index in range(grasp, release)
        if still_unresolved(frame_index)
        and normalized_states[frame_index].get(
            "flow_collision_instance"
        ) is None
    ]
    runs: list[list[int]] = []
    for frame_index in candidates:
        if runs and frame_index == runs[-1][-1] + 1:
            runs[-1].append(frame_index)
        else:
            runs.append([frame_index])

    maximum_gap = max(3, int(math.ceil(0.20 * n_frames)))
    accepted_runs = []
    rejected_runs = []
    for run in runs:
        left_candidates = [value for value in direct_wrist if value < run[0]]
        right_candidates = [value for value in direct_wrist if value > run[-1]]
        if not left_candidates or not right_candidates:
            rejected_runs.append({
                "frames": run,
                "reason": "direct_wrist_bilateral_anchors_missing",
            })
            continue
        left, right = max(left_candidates), min(right_candidates)
        if (
            len(run) > maximum_gap
            or right - left - 1 > maximum_gap
            or left < grasp - 1
            or right > release
        ):
            rejected_runs.append({
                "frames": run,
                "anchors": [left, right],
                "reason": "direct_wrist_anchor_span_too_large",
            })
            continue

        metric_valid = True
        for frame_index in run:
            item = frame_geometry[frame_index]
            center = item.get("center_base") if isinstance(item, Mapping) else None
            source = str(
                item.get("source") if isinstance(item, Mapping) else ""
            ).lower()
            try:
                center_array = np.asarray(center, dtype=np.float64).reshape(-1)
                uncertainty = item.get("uncertainty_p95_m")
                if uncertainty is None:
                    uncertainty = item.get("uncertainty_m")
                uncertainty_value = (
                    0.0 if uncertainty is None else float(uncertainty)
                )
            except (TypeError, ValueError):
                metric_valid = False
                break
            if (
                item.get("valid") is not True
                or center_array.size != 3
                or not np.isfinite(center_array).all()
                or not math.isfinite(uncertainty_value)
                or uncertainty_value
                > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
                or not source
                or source in {"missing", "none", "invalid"}
                or "image_2d" in source
            ):
                metric_valid = False
                break
        if not metric_valid:
            rejected_runs.append({
                "frames": run,
                "anchors": [left, right],
                "reason": "complete_bounded_metric_geometry_missing",
            })
            continue

        for frame_index in run:
            temporal_states[frame_index].update({
                "publication_visibility_state": "interaction_occluded",
                "target_recovery_occlusion_verified": True,
                "target_recovery_occlusion_reason": (
                    "closed_gripper_direct_wrist_bracketed_metric_carry"
                ),
                "target_recovery_occlusion_direct_anchors": [left, right],
                "target_recovery_wrist_instance_id": wrist_visibility.get(
                    "selected_wrist_instance_id"
                ),
            })
        accepted_runs.append({"frames": run, "anchors": [left, right]})

    final = summarize_mask_timeline(temporal_states)
    node["temporal_states"] = final["temporal_states"]
    node["segmentation"] = final["segmentation"]
    # ``nodes`` is a compatibility alias and is currently the same list as
    # ``instances``.  Keep this explicit for deserialized/copying callers.
    for alias in payload.get("nodes", ()):
        if (
            alias is not node
            and str(alias.get("instance_id")) == str(manipulated_instance_id)
        ):
            alias["temporal_states"] = final["temporal_states"]
            alias["segmentation"] = final["segmentation"]

    marked = [value for run in accepted_runs for value in run["frames"]]
    report.update({
        "status": "verified" if marked else "not_applied",
        "reason": (
            "bounded_closed_gripper_carry_visibility_verified"
            if marked else "no_eligible_unresolved_closed_gripper_gap"
        ),
        "grasp_frame": grasp,
        "release_frame": release,
        "direct_wrist_frame_indices": direct_wrist,
        "maximum_gap_frames": maximum_gap,
        "accepted_runs": accepted_runs,
        "rejected_runs": rejected_runs,
        "closed_gripper_occlusion_frame_indices": marked,
        "missing_visible_frames_before": int(
            initial["segmentation"]["missing_visible_frames"]
        ),
        "missing_visible_frames_after": int(
            final["segmentation"]["missing_visible_frames"]
        ),
    })
    payload.setdefault("motion_policy", {})[
        "direct_wrist_bracketed_carry_visibility"
    ] = report
    return report


def _apply_pregrasp_stationary_occlusion_visibility(
    payload: dict[str, Any],
    *,
    manipulated_instance_id: Optional[str],
    completion_report: Mapping[str, Any],
    grasp_frame: Optional[int],
) -> dict[str, Any]:
    """Expose metric-held pre-grasp frames as categorical occlusion.

    ``complete_droid_pregrasp_stationary_occlusion_geometry`` never creates a
    mask.  Once that strict RGB-D stationary gate has filled a frame, the
    generic graph validator must nevertheless be told that a maskless frame
    is intentionally represented as occluded rather than silently missing.
    This adapter changes only temporal visibility provenance and recomputes
    the mask summary; the mask and metric geometry arrays are untouched.
    """

    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "droid_pregrasp_stationary_metric_occlusion_visibility_v1",
        "manipulated_instance_id": manipulated_instance_id,
        "grasp_frame": grasp_frame,
        "stationary_metric_occlusion_frame_indices": [],
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
        "maximum_metric_uncertainty_m": (
            MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        ),
    }
    if not manipulated_instance_id:
        report["reason"] = "manipulated_instance_not_resolved"
        return report
    if completion_report.get("status") != "passed":
        report["reason"] = "stationary_metric_completion_not_passed"
        return report
    if grasp_frame is None:
        report["reason"] = "grasp_frame_missing"
        return report

    n_frames = int(payload.get("n_frames") or 0)
    grasp = int(grasp_frame)
    if n_frames <= 0 or not (0 < grasp <= n_frames):
        report["reason"] = "grasp_frame_invalid"
        return report
    completed_frames = sorted(set(
        int(value)
        for value in completion_report.get("filled_frame_indices", ())
        if 0 <= int(value) < grasp
    ))
    if not completed_frames:
        report["reason"] = "stationary_metric_completion_empty"
        return report

    node = next((
        item for item in payload.get("instances", ())
        if str(item.get("instance_id")) == str(manipulated_instance_id)
    ), None)
    if node is None:
        report["reason"] = "manipulated_payload_node_missing"
        return report
    temporal_states = list(node.get("temporal_states") or ())
    frame_geometry = list(node.get("frame_geometry") or ())
    if len(temporal_states) != n_frames or len(frame_geometry) != n_frames:
        report["reason"] = "target_timeline_or_geometry_count_mismatch"
        return report

    initial = summarize_mask_timeline(temporal_states)
    accepted: list[int] = []
    already_visible: list[int] = []
    rejected: list[dict[str, Any]] = []
    required_flags = {
        "pregrasp_robot_occlusion_metric_hold",
        "mask_pixels_not_synthesized",
    }
    consensus_flags = {
        "bilateral_direct_fixed_rgbd_stationary_consensus",
        "global_direct_fixed_rgbd_stationary_consensus",
    }
    for frame_index in completed_frames:
        geometry = frame_geometry[frame_index]
        state = temporal_states[frame_index]
        flags = set(
            geometry.get("quality_flags") or ()
            if isinstance(geometry, Mapping) else ()
        )
        try:
            uncertainty = geometry.get("uncertainty_p95_m")
            if uncertainty is None:
                uncertainty = geometry.get("uncertainty_m")
            uncertainty_value = float(uncertainty)
        except (AttributeError, TypeError, ValueError):
            uncertainty_value = float("nan")
        if (
            not isinstance(geometry, Mapping)
            or geometry.get("valid") is not True
            or str(geometry.get("source") or "")
            != "droid_pregrasp_stationary_metric_hold"
            or not required_flags.issubset(flags)
            or not flags.intersection(consensus_flags)
            or not math.isfinite(uncertainty_value)
            or uncertainty_value
            > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
        ):
            rejected.append({
                "frame_idx": frame_index,
                "reason": "stationary_metric_geometry_provenance_invalid",
            })
            continue
        if str(state.get("mask_source") or "none") not in MASKLESS_SOURCES:
            already_visible.append(frame_index)
            continue
        if state.get("flow_collision_instance") is not None:
            rejected.append({
                "frame_idx": frame_index,
                "reason": "cross_instance_flow_collision",
            })
            continue
        state.update({
            "publication_visibility_state": "stationary_metric_occluded",
            "target_recovery_occlusion_verified": True,
            "target_recovery_occlusion_reason": (
                "pregrasp_direct_fixed_rgbd_stationary_consensus"
            ),
            "stationary_metric_occlusion_verified": True,
            "stationary_metric_geometry_source": (
                "droid_pregrasp_stationary_metric_hold"
            ),
        })
        accepted.append(frame_index)

    final = summarize_mask_timeline(temporal_states)
    node["temporal_states"] = final["temporal_states"]
    node["segmentation"] = final["segmentation"]
    node["segmentation"]["stationary_metric_occlusion_frames"] = len(
        accepted
    )
    for alias in payload.get("nodes", ()):
        if (
            alias is not node
            and str(alias.get("instance_id")) == str(manipulated_instance_id)
        ):
            alias["temporal_states"] = final["temporal_states"]
            alias["segmentation"] = node["segmentation"]

    report.update({
        "status": "verified" if accepted else "validated_no_fill",
        "reason": (
            "stationary_metric_maskless_occlusion_published"
            if accepted else "completed_metric_frames_already_visible"
            if already_visible and not rejected else
            "no_frame_passed_visibility_provenance_gate"
        ),
        "stationary_metric_occlusion_frame_indices": accepted,
        "completed_frames_already_visible": already_visible,
        "rejected_frames": rejected,
        "missing_visible_frames_before": int(
            initial["segmentation"]["missing_visible_frames"]
        ),
        "missing_visible_frames_after": int(
            final["segmentation"]["missing_visible_frames"]
        ),
    })
    payload.setdefault("motion_policy", {})[
        "pregrasp_stationary_occlusion_visibility"
    ] = report
    return report


def _subsample_observed_frames(
    frame_indices: Sequence[int], maximum_frames: int,
) -> tuple[int, ...]:
    values = tuple(sorted(set(int(value) for value in frame_indices)))
    budget = min(len(values), max(0, int(maximum_frames)))
    if budget == 0:
        return ()
    positions = np.linspace(0, len(values) - 1, budget).round().astype(int)
    return tuple(values[int(position)] for position in positions)


def _augment_temporal_multiview_visibility(
    temporal_analysis,
    instance_union,
    *,
    secondary_camera_name: str,
    n_frames: int,
) -> dict[str, Any]:
    """Mark primary-mask gaps that have a direct second fixed-view mask.

    This is categorical visibility provenance only.  It neither projects a
    secondary mask into the primary image nor fabricates pixels.  Metric
    geometry is independently built from that secondary mask and its own GT
    depth/extrinsic below.
    """

    diagnostics: dict[str, Any] = {
        "policy": "direct_secondary_fixed_view_observation_only",
        "secondary_camera": str(secondary_camera_name),
        "instances": {},
    }
    for instance_id, sources in instance_union.sources.items():
        evidence = getattr(temporal_analysis, "objects", {}).get(instance_id)
        secondary = sources.get(secondary_camera_name)
        if evidence is None or secondary is None:
            continue
        secondary_masks = secondary.raw_masks or secondary.masks
        states_by_frame = {
            int(state.get("frame_idx", index)): state
            for index, state in enumerate(evidence.temporal_states)
        }
        direct_frames = []
        primary_gap_frames = []
        for frame_idx, mask in enumerate(secondary_masks[:n_frames]):
            if mask is None or int(np.asarray(mask, dtype=bool).sum()) < 20:
                continue
            direct_frames.append(frame_idx)
            state = states_by_frame.get(frame_idx)
            if state is None:
                continue
            state["secondary_fixed_view_direct_observed"] = True
            state["secondary_fixed_view_camera"] = str(
                secondary_camera_name
            )
            if str(state.get("mask_source") or "none") in {
                "none", "flow_rejected", "flow_predicted_occluded",
            }:
                state["cross_view_observed"] = True
                state["publication_visibility_state"] = (
                    "visible_in_secondary_fixed_view"
                )
                state["cross_view_observation_source"] = "sam31_observed"
                primary_gap_frames.append(frame_idx)
        diagnostics["instances"][instance_id] = {
            "secondary_direct_frames": len(direct_frames),
            "primary_mask_gaps_completed": len(primary_gap_frames),
            "primary_mask_gap_frame_indices": primary_gap_frames,
        }
    temporal_analysis.motion_policy[
        "fixed_multiview_visibility_completion"
    ] = diagnostics
    return diagnostics


def _select_primary_camera(
    instances_by_camera: Mapping[str, Sequence],
    requested_target: str,
    n_frames: int,
    *,
    target_anchor_schedules: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> str:
    def quality(camera_name: str):
        instances = instances_by_camera[camera_name]
        target = [
            instance for instance in instances
            if _semantic_match(instance.label, requested_target)
        ]
        reviewed_target = [
            instance for instance in target
            if {
                "robointer_human_reviewed_sam2_direct_mask",
                "reviewed_mask_intersected_with_droid_gt_depth",
            }.issubset(set(getattr(instance, "identity_flags", ())))
        ]
        reviewed_target_coverage = max(
            (
                _instance_coverage(instance, n_frames)
                for instance in reviewed_target
            ),
            default=0.0,
        )
        target_coverage = max(
            (_instance_coverage(instance, n_frames) for instance in target),
            default=0.0,
        )
        total_direct = sum(
            _instance_coverage(instance, n_frames) for instance in instances
        )
        schedule = (target_anchor_schedules or {}).get(camera_name) or {}
        raw_anchor_points = schedule.get("points_2d")
        anchor_points = np.asarray(
            () if raw_anchor_points is None else raw_anchor_points,
            dtype=np.float64,
        )
        anchor_frames = tuple(
            int(value) for value in schedule.get("priority_frames") or ()
        )
        margins = []
        for frame_idx in anchor_frames:
            if (
                anchor_points.ndim != 2
                or anchor_points.shape[1] < 2
                or not 0 <= frame_idx < len(anchor_points)
            ):
                continue
            x, y = anchor_points[frame_idx, :2]
            if np.isfinite([x, y]).all() and 0 <= x < 320 and 0 <= y < 180:
                margins.append(min(x, 319.0 - x, y, 179.0 - y) / 180.0)
        anchor_margin = float(np.median(margins)) if margins else -1.0
        anchor_visibility = len(margins) / max(len(anchor_frames), 1)
        # A RoboInter track has already been joined to this exact source
        # episode/view and intersected with the calibrated fixed-view GT
        # depth.  Prefer that identity over a higher-coverage generic text
        # proposal; otherwise a stationary same-class distractor can select
        # the wrong primary view and discard the reviewed target as a
        # secondary-only instance.  Geometry completeness is still checked
        # downstream, so this only fixes evidence ordering.
        # ext1 is the deterministic tie-breaker only.
        return (
            bool(reviewed_target),
            reviewed_target_coverage,
            target_coverage,
            anchor_visibility if target_coverage == 0.0 else 0.0,
            anchor_margin if target_coverage == 0.0 else 0.0,
            total_direct,
            camera_name == "ext1_cam",
        )

    return max(instances_by_camera, key=quality)


def _droid_target_anchor_schedule(
    tcp_points_2d: Sequence[Any],
    gripper_open_fractions: Sequence[float],
    *,
    auxiliary_target_visible_frames: Sequence[int] = (),
    robointer_target_contact_frames: Sequence[int] = (),
    robointer_target_primitive_segments: Sequence[Mapping[str, Any]] = (),
    maximum_priority_frames: int = 6,
) -> dict[str, Any]:
    """Keep grasp/release locations fixed outside the held interval.

    DROID's exterior cameras are fixed.  A target is normally at the closing
    location before grasp, follows the TCP while held, and remains near the
    opening location after release.  The returned points only schedule a
    high-resolution SAM3.1 crop; they never become a mask or metric object
    position themselves.
    """

    points = np.asarray(tcp_points_2d, dtype=np.float64)
    opening = np.asarray(gripper_open_fractions, dtype=np.float64).reshape(-1)
    count = len(opening)
    empty = {
        "points_2d": points.copy(),
        "priority_frames": (),
        "grasp_frame": None,
        "release_frame": None,
        "status": "no_stable_closure_interval",
    }
    if points.shape != (count, 2) or count < 3 or not np.isfinite(opening).all():
        return empty
    lower = float(np.percentile(opening, 10.0))
    upper = float(np.percentile(opening, 90.0))
    observed_lower = float(np.min(opening))
    if upper - observed_lower < 0.08:
        return empty
    # A short genuine closure can occupy less than 10% of a long episode, so
    # use the observed low endpoint to seed deep closures.  The minimum run
    # length below prevents a one-frame sensor impulse from becoming a grasp.
    threshold = 0.5 * (observed_lower + upper)

    def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
        result: list[tuple[int, int]] = []
        start = None
        for index, value in enumerate([*mask.tolist(), False]):
            if value and start is None:
                start = index
            elif not value and start is not None:
                if index - start >= 2:
                    result.append((start, index))
                start = None
        return result

    # The midpoint threshold finds an unobstructed close.  A large object can
    # stop the Franka fingers much earlier, leaving a long, shallower plateau
    # (for example a cup at closed_fraction~=0.19).  Recover only disjoint
    # sustained plateaus; transition shoulders around an already detected
    # full closure are not allowed to expand its endpoints.
    runs = contiguous_runs(opening <= threshold)
    shallow_drop = max(0.08, min(0.16, 0.12 * (upper - lower)))
    shallow_threshold = upper - shallow_drop
    shallow_minimum_frames = max(3, int(math.ceil(0.01 * count)))
    for candidate in contiguous_runs(opening <= shallow_threshold):
        if candidate[1] - candidate[0] < shallow_minimum_frames:
            continue
        if any(
            candidate[0] < stop and start < candidate[1]
            for start, stop in runs
        ):
            continue
        runs.append(candidate)
    runs.sort()
    if not runs:
        return empty
    auxiliary_frames = tuple(sorted(set(
        int(value) for value in auxiliary_target_visible_frames
        if 0 <= int(value) < count
    )))
    formal_contact_frames = tuple(sorted(set(
        int(value) for value in robointer_target_contact_frames
        if 0 <= int(value) < count
    )))
    formal_primitive_frames: set[int] = set()
    formal_primitive_segments: list[dict[str, Any]] = []
    for raw_segment in robointer_target_primitive_segments:
        try:
            start_index = max(
                0, int(raw_segment["annotation_start_frame"])
            )
            end_index = min(
                count - 1,
                int(raw_segment["annotation_end_frame_inclusive"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
        if start_index > end_index:
            continue
        formal_primitive_frames.update(range(start_index, end_index + 1))
        formal_primitive_segments.append({
            "annotation_start_frame": start_index,
            "annotation_end_frame_inclusive": end_index,
            "subtask": str(raw_segment.get("subtask") or ""),
            "primitive_skill": str(
                raw_segment.get("primitive_skill") or ""
            ),
        })

    def auxiliary_support(pair: tuple[int, int]) -> int:
        """Count wrist target sightings local to one closure interval."""

        start_index, stop_index = pair
        margin = max(2, int(round(0.03 * count)))
        return sum(
            start_index - margin <= frame_idx < stop_index + margin
            for frame_idx in auxiliary_frames
        )

    run_support = {pair: auxiliary_support(pair) for pair in runs}
    # RoboInter contact frames are bound to the exact original trajectory and
    # target-owning subtask before being passed here.  They therefore provide
    # stronger interval identity than a moving wrist-view text detection, but
    # do not replace the measured gripper closure boundaries.
    contact_margin = max(2, int(round(0.02 * count)))
    formal_support = {
        pair: sum(
            pair[0] - contact_margin <= frame_idx < pair[1] + contact_margin
            for frame_idx in formal_contact_frames
        )
        for pair in runs
    }
    ranked_formal_support = sorted(formal_support.values(), reverse=True)
    formal_support_margin = (
        ranked_formal_support[0] - ranked_formal_support[1]
        if len(ranked_formal_support) > 1 else ranked_formal_support[0]
        if ranked_formal_support else 0
    )
    has_formal_discriminator = bool(
        formal_contact_frames
        and max(formal_support.values(), default=0) >= 1
        and (
            len(runs) == 1
            or formal_support_margin >= 1
        )
    )
    primitive_support = {
        pair: sum(
            frame_index in formal_primitive_frames
            for frame_index in range(pair[0], pair[1])
        )
        for pair in runs
    }
    ranked_primitive_support = sorted(
        primitive_support.values(), reverse=True
    )
    primitive_support_margin = (
        ranked_primitive_support[0] - ranked_primitive_support[1]
        if len(ranked_primitive_support) > 1
        else ranked_primitive_support[0]
        if ranked_primitive_support else 0
    )
    has_primitive_discriminator = bool(
        not has_formal_discriminator
        and formal_primitive_frames
        and max(primitive_support.values(), default=0) >= 2
        and (
            len(runs) == 1
            or primitive_support_margin >= 2
        )
    )
    ranked_auxiliary_support = sorted(run_support.values(), reverse=True)
    auxiliary_support_margin = (
        ranked_auxiliary_support[0] - ranked_auxiliary_support[1]
        if len(ranked_auxiliary_support) > 1 else 0
    )
    has_auxiliary_discriminator = bool(
        len(runs) > 1
        and max(run_support.values(), default=0) >= 2
        and auxiliary_support_margin >= 2
    )
    # A contact annotation identifies where the target was touched, but a
    # three/four-frame closure at that contact can be a failed grasp followed
    # by an immediate re-grasp.  Do not let that short event suppress a later
    # sustained target transport when two independent, target-scoped signals
    # agree on the later interval: the RoboInter primitive segment and direct
    # wrist-view target visibility.  The deliberately large margins keep this
    # from turning generic longer-interval preference into an identity rule.
    failed_grasp_recovery_pair: Optional[tuple[int, int]] = None
    failed_grasp_contact_pair: Optional[tuple[int, int]] = None
    if has_formal_discriminator and len(runs) > 1:
        contact_pair = max(
            runs,
            key=lambda pair: (
                formal_support[pair],
                primitive_support[pair],
                run_support[pair],
                pair[1] - pair[0],
                -pair[0],
            ),
        )
        contact_length = contact_pair[1] - contact_pair[0]
        maximum_failed_grasp_frames = max(4, int(math.ceil(0.04 * count)))
        recovery_candidates = [
            pair for pair in runs
            if pair != contact_pair
            and contact_length <= maximum_failed_grasp_frames
            and pair[1] - pair[0] >= max(6, 2 * contact_length)
            and primitive_support[pair]
            >= max(6, primitive_support[contact_pair] + 6)
            and run_support[pair]
            >= max(4, run_support[contact_pair] + 4)
        ]
        if recovery_candidates:
            failed_grasp_contact_pair = contact_pair
            failed_grasp_recovery_pair = max(
                recovery_candidates,
                key=lambda pair: (
                    primitive_support[pair],
                    run_support[pair],
                    pair[1] - pair[0],
                    -pair[0],
                ),
            )
    # A DROID episode may contain several gripper closures (for example open
    # a bin lid, then pick the object).  Direct target sightings in the moving
    # wrist view are semantic/timing evidence and select the matching interval;
    # they never supply metric geometry.  With no discriminative wrist evidence
    # preserve the deterministic longest-complete-interval fallback.
    grasp_frame, release_frame = max(
        runs,
        key=lambda pair: (
            int(pair == failed_grasp_recovery_pair),
            formal_support[pair] if has_formal_discriminator else 0,
            (
                primitive_support[pair]
                if has_primitive_discriminator else 0
            ),
            (
                run_support[pair]
                if not has_formal_discriminator
                and not has_primitive_discriminator
                and has_auxiliary_discriminator else 0
            ),
            int(pair[0] > 0 and pair[1] < count),
            pair[1] - pair[0],
            -pair[0],
        ),
    )
    scheduled = points.copy()
    if np.isfinite(points[grasp_frame]).all():
        scheduled[:grasp_frame] = points[grasp_frame]
    priority_frames: tuple[int, ...] = ()
    if release_frame < count:
        release_anchor_frame = max(grasp_frame, release_frame - 1)
        if np.isfinite(points[release_anchor_frame]).all():
            scheduled[release_frame:] = points[release_anchor_frame]
            budget = min(
                max(1, int(maximum_priority_frames)),
                count - release_frame,
            )
            priority_frames = tuple(dict.fromkeys(
                int(round(value)) for value in np.linspace(
                    release_frame, count - 1, budget,
                )
            ))
    return {
        "points_2d": scheduled,
        "priority_frames": priority_frames,
        "grasp_frame": int(grasp_frame),
        "release_frame": (
            int(release_frame) if release_frame < count else None
        ),
        "status": (
            "grasp_release_anchor_available"
            if release_frame < count else "grasp_anchor_available"
        ),
        "opening_percentile_10": round(lower, 4),
        "opening_percentile_90": round(upper, 4),
        "closed_threshold": round(threshold, 4),
        "blocked_grasp_continuation_threshold": round(
            shallow_threshold, 4
        ),
        "blocked_grasp_minimum_frames": int(shallow_minimum_frames),
        "closure_intervals": [
            {
                "grasp_frame": int(start_index),
                "release_frame": (
                    int(stop_index) if stop_index < count else None
                ),
                "auxiliary_target_visible_frames": int(run_support[pair]),
                "robointer_target_contact_frames": int(
                    formal_support[pair]
                ),
                "robointer_target_primitive_frames": int(
                    primitive_support[pair]
                ),
                "selected": pair == (grasp_frame, release_frame),
            }
            for pair in runs
            for start_index, stop_index in [pair]
        ],
        "interval_selection_source": (
            "robointer_failed_grasp_then_target_transport"
            if failed_grasp_recovery_pair is not None else
            "robointer_target_contact_timing"
            if has_formal_discriminator else
            "robointer_target_primitive_segment_timing"
            if has_primitive_discriminator else
            "wrist_target_semantic_timing"
            if has_auxiliary_discriminator
            else "longest_complete_closure_interval"
        ),
        "robointer_target_contact_frames": list(formal_contact_frames),
        "robointer_target_primitive_segments": formal_primitive_segments,
        "robointer_contact_timing_support_margin": int(
            formal_support_margin
        ),
        "robointer_primitive_timing_support_margin": int(
            primitive_support_margin
        ),
        "wrist_target_timing_support_margin": int(
            auxiliary_support_margin
        ),
        "failed_grasp_recovery": (
            {
                "short_contact_interval": list(failed_grasp_contact_pair),
                "selected_transport_interval": list(
                    failed_grasp_recovery_pair
                ),
                "evidence": [
                    "short_contact_closure",
                    "sustained_robointer_target_primitive",
                    "sustained_direct_wrist_target_visibility",
                ],
                "maximum_failed_grasp_frames": int(
                    max(4, int(math.ceil(0.04 * count)))
                ),
            }
            if failed_grasp_recovery_pair is not None
            and failed_grasp_contact_pair is not None
            else None
        ),
        "role": "sam31_fixed_camera_crop_schedule_only",
        "metric_geometry_source": False,
    }


def _apply_wrist_metric_target_anchors(
    schedule: Mapping[str, Any],
    wrist_geometry: Sequence[Any],
    camera: Any,
    *,
    preferred_frames: Sequence[int] = (),
    maximum_priority_frames: int = 6,
) -> dict[str, Any]:
    """Use validated wrist 3-D only to schedule fixed-view SAM crops.

    No mask or object position is copied into the fixed image.  Each accepted
    wrist GT-depth center is projected with that fixed camera's independently
    screened calibration and merely replaces the crop center for the same
    frame.  The fixed-view SAM3.1 result must still provide the actual mask.
    """

    result = dict(schedule)
    points = np.asarray(schedule.get("points_2d"), dtype=np.float64).copy()
    if points.ndim != 2 or points.shape[1:] != (2,):
        result.update({
            "wrist_metric_anchor_status": "not_applied",
            "wrist_metric_anchor_reason": "base_anchor_timeline_invalid",
            "wrist_metric_anchor_frames": [],
        })
        return result
    projected: dict[int, list[float]] = {}
    for frame_index, geometry in enumerate(wrist_geometry[:len(points)]):
        if (
            not bool(getattr(geometry, "valid", False))
            or getattr(geometry, "center_base", None) is None
            or str(getattr(geometry, "source", "")) != WRIST_GEOMETRY_SOURCE
        ):
            continue
        center = np.asarray(geometry.center_base, dtype=np.float64)
        if center.shape != (3,) or not np.isfinite(center).all():
            continue
        pixel, depth, finite = project_base_point(
            center, camera.K, camera.cam_to_base,
        )
        if not (
            finite and depth > 0.05
            and 0 <= pixel[0] < 320 and 0 <= pixel[1] < 180
        ):
            continue
        points[frame_index] = pixel
        projected[frame_index] = [
            round(float(pixel[0]), 3), round(float(pixel[1]), 3),
        ]
    preferred = [
        int(value) for value in preferred_frames if int(value) in projected
    ]
    remaining = [value for value in sorted(projected) if value not in preferred]
    budget = min(
        len(projected), max(0, int(maximum_priority_frames)),
    )
    if len(preferred) > budget:
        selected = list(_subsample_observed_frames(preferred, budget))
    else:
        selected = list(preferred)
        selected.extend(_subsample_observed_frames(
            remaining, budget - len(selected),
        ))
    result.update({
        "points_2d": points,
        "priority_frames": tuple(sorted(set(selected))),
        "wrist_metric_anchor_status": (
            "applied" if selected else "not_applied"
        ),
        "wrist_metric_anchor_reason": (
            "validated_wrist_gt_depth_center_projected_to_fixed_crop"
            if selected else "no_projectable_wrist_metric_center"
        ),
        "wrist_metric_anchor_frames": sorted(projected),
        "wrist_metric_priority_frames": sorted(set(selected)),
        "wrist_metric_projected_pixels": {
            str(key): value for key, value in projected.items()
        },
        "role": "sam31_fixed_camera_crop_schedule_only",
        "metric_geometry_source": False,
        "mask_synthesized": False,
    })
    return result


def _support_surface(prompts: Sequence[str]) -> Optional[str]:
    hints = {"table", "counter", "countertop", "surface", "floor", "shelf"}
    return next((
        prompt for prompt in prompts
        if set(str(prompt).lower().split()) & hints
    ), None)


def _normalised_words(value: str) -> tuple[str, ...]:
    return tuple(
        word for word in str(value).lower().replace("-", " ").split()
        if word
    )


def _droid_prompt_plan(
    parsed,
    manifest: Mapping[str, Any],
    requested_target: str,
    external_prompts: Sequence[str],
    canonical_objects: Sequence[str] = (),
    requested_targets: Sequence[str] = (),
) -> tuple[list[str], list[str], dict[str, str]]:
    """Build visual prompts while preserving canonical instruction labels.

    Official DROID provides up to three descriptions of the same episode.
    Longer reference phrases are often materially better visual prompts
    (``plastic bag`` versus ``bag``), but alternate target nouns such as
    ``item`` or ``block`` must never replace the authoritative operated
    target.  The graph contract therefore keeps ``parsed.objects`` canonical
    and records any reference-only visual alias explicitly.
    """

    canonical_source = canonical_objects or parsed.objects
    canonical = list(dict.fromkeys(
        str(value).strip().lower()
        for value in canonical_source
        if str(value).strip()
    ))
    aliases: dict[str, str] = {}
    alternatives: list[str] = []
    operated = tuple(dict.fromkeys([
        requested_target,
        *(str(value).strip().lower() for value in requested_targets),
    ]))
    for instruction in manifest.get("instructions") or ():
        alternate = parse_droid_instruction(str(instruction))
        alternatives.extend(
            str(value).strip().lower()
            for value in alternate.references
            if str(value).strip()
        )
    for label in canonical:
        if any(_semantic_match(label, target) for target in operated):
            continue
        words = _normalised_words(label)
        if not words:
            continue
        # The reviewed list and command use the corpus-specific term
        # ``dish dryer``.  Query its ordinary visual name while retaining the
        # exact list label as the graph/reference contract.
        if len(words) >= 2 and words[-2:] == ("dish", "dryer"):
            aliases[label] = " ".join((*words[:-1], "rack"))
            continue
        compatible = [
            value for value in alternatives
            if _normalised_words(value)
            and _normalised_words(value)[-1] == words[-1]
            and set(words).issubset(set(_normalised_words(value)))
        ]
        if compatible:
            best = max(
                compatible,
                key=lambda value: (len(_normalised_words(value)), len(value)),
            )
            if best != label:
                aliases[label] = best

    contract_labels = list(dict.fromkeys([
        requested_target,
        *(str(value).strip().lower() for value in external_prompts),
        *canonical,
    ]))
    prompts = list(dict.fromkeys(
        aliases.get(label, label)
        for label in contract_labels
        if label
    ))
    return prompts, contract_labels, aliases


def _canonicalize_prompt_alias_instances(
    instances: Sequence[Any],
    prompt_aliases: Mapping[str, str],
) -> list[dict[str, str]]:
    """Restore detector-only aliases to reviewed object-list identities."""

    inverse = {
        " ".join(str(visual).lower().split()): str(canonical).strip().lower()
        for canonical, visual in prompt_aliases.items()
        if str(canonical).strip() and str(visual).strip()
    }
    rewrites: list[dict[str, str]] = []
    for instance in instances:
        old_label = " ".join(str(instance.label).lower().split())
        canonical = inverse.get(old_label)
        if canonical is None:
            continue
        old_id = str(instance.instance_id)
        suffix_match = re.search(r"(_\d+)$", old_id)
        suffix = suffix_match.group(1) if suffix_match else ""
        canonical_slug = re.sub(r"[^a-z0-9]+", "_", canonical).strip("_")
        new_id = f"{canonical_slug}{suffix}"
        instance.label = canonical
        instance.instance_id = new_id
        display_suffix = f" #{int(suffix[1:])}" if suffix else ""
        instance.display_name = f"{canonical}{display_suffix}"
        instance.identity_flags = sorted(set([
            *list(instance.identity_flags),
            "detector_prompt_alias_canonicalized",
        ]))
        rewrites.append({
            "old_label": old_label,
            "canonical_label": canonical,
            "old_instance_id": old_id,
            "canonical_instance_id": new_id,
        })
    ids = [str(instance.instance_id) for instance in instances]
    if len(ids) != len(set(ids)):
        raise ValueError("prompt alias canonicalization produced duplicate ids")
    return rewrites


def _droid_operated_target_contract(
    info: EpisodeObjects,
    instruction: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return authoritative visual targets and language-only candidates.

    The current DROID object-list schema exposes exactly one visually audited
    ``interaction_object``.  Plural instruction parsing is useful provenance,
    but cannot make another listed object an operated target without a future
    explicit multi-target visual field.
    """

    target = str(info.interaction_object or "").strip().lower()
    formal = (target,) if target else ()
    candidates = resolve_droid_operated_labels(
        instruction,
        info.graph_objects,
        target,
    )
    return formal, candidates


def _object_list_payload(info: Optional[EpisodeObjects]) -> dict[str, Any]:
    """Serialize the authoritative visual contract without its free-form CoT."""

    if info is None:
        return {"status": "missing"}
    return {
        "status": "available",
        "episode_index": int(info.episode),
        "source_episode_index": info.source_episode_index,
        "objects": list(info.graph_objects),
        "interaction_object": info.interaction_object,
        "interaction_object_matched": info.interaction_object_matched,
        "support_surface_name": info.support_surface_name,
        "surface_description": info.surface_description,
        "task_instruction": info.task_instruction,
        "reference_frame_indices": list(info.frame_indices),
        "prompt_version": info.prompt_version,
        "downsample_contract": dict(info.downsample_contract),
    }


def _source_frame_mapping_payload(
    episode: EpisodeData,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Serialize the exact subset -> original 15 Hz identity mapping."""

    contract = dict(manifest.get("downsample_contract") or {})
    source_indices = [
        int((frame.metadata or {}).get("source_frame_index", -1))
        for frame in episode.frames
    ]
    source_episode_indices = [
        int((frame.metadata or {}).get("source_episode_index", -1))
        for frame in episode.frames
    ]
    expected_source_episode = manifest.get("source_episode_index")
    try:
        stride = int(contract["source_frame_stride"])
        phase = int(contract["source_frame_phase"])
        exact = bool(
            expected_source_episode is not None
            and all(
                value == int(expected_source_episode)
                for value in source_episode_indices
            )
            and source_indices == [
                phase + stride * index
                for index in range(len(episode.frames))
            ]
        )
    except (KeyError, TypeError, ValueError):
        exact = False
    return {
        **contract,
        "mapping_policy": "explicit_subset_row_to_original_15fps_row",
        "mapping_validated": exact,
        "subset_episode_index": int(episode.episode_idx),
        "source_episode_index": expected_source_episode,
        "source_episode_id": manifest.get("episode_id"),
        "annotation_frame_indices": list(range(len(episode.frames))),
        "source_frame_indices": source_indices,
    }


def _validate_object_list_contract(
    episode: EpisodeData,
    manifest: Mapping[str, Any],
    info: Optional[EpisodeObjects],
) -> list[str]:
    """Fail closed if contiguous subset IDs lose their 15 Hz identity."""

    if info is None:
        return ["missing_droid_object_list_entry"]
    failures: list[str] = []
    if int(info.episode) != int(episode.episode_idx):
        failures.append("droid_object_list_episode_index_mismatch")
    manifest_source = manifest.get("source_episode_index")
    if (
        manifest_source is None
        or info.source_episode_index is None
        or int(manifest_source) != int(info.source_episode_index)
    ):
        failures.append("droid_object_list_source_episode_mismatch")
    if not str(info.task_instruction or "").strip():
        failures.append("droid_object_list_missing_instruction")
    elif " ".join(str(info.task_instruction).lower().split()) != " ".join(
        str(episode.instruction).lower().split()
    ):
        failures.append("droid_object_list_instruction_mismatch")
    target = str(info.interaction_object or "").strip().lower()
    objects = [
        str(value).strip().lower() for value in info.graph_objects
        if str(value).strip()
    ]
    if not target:
        failures.append("droid_object_list_missing_interaction_object")
    elif not any(_semantic_match(value, target) for value in objects):
        failures.append("droid_object_list_target_not_in_objects")
    if not objects:
        failures.append("droid_object_list_empty_objects")
    if not info.frame_indices or any(
        int(value) < 0 or int(value) >= len(episode.frames)
        for value in info.frame_indices
    ):
        failures.append("droid_object_list_invalid_reference_frames")
    object_mapping = info.downsample_contract
    manifest_mapping = manifest.get("downsample_contract") or {}
    for key in ("source_frame_stride", "source_frame_phase", "annotation_fps"):
        if str(object_mapping.get(key)) != str(manifest_mapping.get(key)):
            failures.append(f"droid_object_list_{key}_mismatch")
    expected_length = manifest.get("annotation_num_frames")
    if expected_length is None or int(expected_length) != len(episode.frames):
        failures.append("droid_manifest_annotation_length_mismatch")
    try:
        stride = int(manifest_mapping["source_frame_stride"])
        phase = int(manifest_mapping["source_frame_phase"])
        source_episode = int(manifest_source)
    except (KeyError, TypeError, ValueError):
        failures.append("droid_manifest_source_frame_mapping_invalid")
    else:
        for expected_frame, frame in enumerate(episode.frames):
            metadata = frame.metadata or {}
            if int(frame.frame_idx) != expected_frame:
                failures.append("droid_frame_index_noncontiguous")
                break
            try:
                row_source_episode = int(metadata["source_episode_index"])
                row_source_frame = int(metadata["source_frame_index"])
            except (KeyError, TypeError, ValueError):
                failures.append("droid_frame_source_mapping_missing")
                break
            if row_source_episode != source_episode:
                failures.append("droid_frame_source_episode_mismatch")
                break
            if row_source_frame != phase + stride * expected_frame:
                failures.append("droid_frame_source_index_mismatch")
                break
    return list(dict.fromkeys(failures))


def _scene_graph_exception_reasons(exc: Exception) -> list[str]:
    """Retain schema violations in a formal rejected artifact.

    A generic ``ValueError`` label is not actionable when thousands of shards
    are being audited.  Contract violations are bounded identifiers produced
    by our validator, so preserve each identifier while keeping unexpected
    exception messages out of production JSON.
    """
    message = str(exc)
    prefix = "scene_graph_contract:"
    if isinstance(exc, ValueError) and message.startswith(prefix):
        violations = [
            value.strip()
            for value in message[len(prefix):].split(",")
            if value.strip()
        ]
        if violations:
            return [f"{prefix}{value}" for value in violations]
    return [f"scene_graph_v3_failed:{type(exc).__name__}"]


def _pack_instances(
    instances: Sequence,
    *,
    n_frames: int,
    height: int,
    width: int,
) -> dict[str, np.ndarray]:
    labels = np.asarray([instance.instance_id for instance in instances], dtype=str)
    semantic_labels = np.asarray([instance.label for instance in instances], dtype=str)
    masks = np.zeros((len(instances), n_frames, height, width), dtype=bool)
    valid = np.zeros((len(instances), n_frames), dtype=bool)
    scores = np.zeros((len(instances), n_frames), dtype=np.float32)
    for instance_index, instance in enumerate(instances):
        for frame_index in range(n_frames):
            mask = (
                instance.masks[frame_index]
                if frame_index < len(instance.masks) else None
            )
            if mask is not None:
                array = np.asarray(mask, dtype=bool)
                if array.shape == (height, width) and array.any():
                    masks[instance_index, frame_index] = array
                    valid[instance_index, frame_index] = True
            if frame_index < len(instance.scores):
                scores[instance_index, frame_index] = float(
                    instance.scores[frame_index]
                )
    return {
        "labels": labels,
        "semantic_labels": semantic_labels,
        "masks": masks,
        "valid": valid,
        "scores": scores,
    }


def _production_filtering(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Keep production eligibility identical to the final graph outcome."""

    graph_success = payload.get("success") is True
    result: dict[str, Any] = {
        "eligible": graph_success,
        "calibration_eligible": True,
        "offline_candidate_manifest": "passed",
        "runtime_gt_geometry_preflight": "passed",
        "visual_absolute_calibration_preflight": "passed",
        "model_inference_started": True,
    }
    if not graph_success:
        fatal = list(
            (payload.get("quality") or {}).get("fatal_reasons") or ()
        )
        result.update({
            "rejection_stage": "metric_scene_graph_quality",
            "rejection_reasons": fatal or ["scene_graph_v3_unsuccessful"],
        })
    return result


def _promote_droid_metric_grasp_target(
    temporal_analysis: Any,
    *,
    manipulated_instance_id: Optional[str],
    requested_target: str,
    authoritative_target_identity: bool,
    metric_box_recovery: Mapping[str, Any],
    acquisition_report: Mapping[str, Any],
    grasp_frame: Optional[int],
    release_frame: Optional[int],
    minimum_transport_m: float = 0.025,
) -> dict[str, Any]:
    """Replace a visual-motion veto with independently validated metric motion."""

    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "droid_metric_grasp_phase_target_validation_v1",
        "manipulated_instance_id": manipulated_instance_id,
        "requested_target": requested_target,
        "minimum_transport_m": float(minimum_transport_m),
    }
    if not authoritative_target_identity:
        report["reason"] = "object_list_target_identity_not_exact"
        return report
    if not manipulated_instance_id:
        report["reason"] = "target_instance_unresolved"
        return report
    if metric_box_recovery.get("status") != "passed":
        report["reason"] = "metric_box_target_recovery_not_passed"
        return report
    if (
        acquisition_report.get("status") != "passed"
        or acquisition_report.get("complete_metric_timeline") is not True
    ):
        report["reason"] = "metric_grasp_acquisition_not_passed"
        return report
    try:
        transport = float(acquisition_report.get("transport_displacement_m"))
    except (TypeError, ValueError):
        transport = 0.0
    if not math.isfinite(transport) or transport < float(minimum_transport_m):
        report["reason"] = "metric_transport_displacement_insufficient"
        return report
    validation = temporal_analysis.motion_policy.get(
        "manipulated_object_validation"
    )
    if not isinstance(validation, dict):
        report["reason"] = "target_validation_record_missing"
        return report
    candidates = [
        candidate for candidate in validation.get("candidates", ())
        if str(candidate.get("instance_id")) == str(manipulated_instance_id)
        and _semantic_match(candidate.get("label", ""), requested_target)
    ]
    if len(candidates) != 1:
        report["reason"] = "unique_semantic_target_candidate_missing"
        return report
    candidate = candidates[0]
    negative = {
        str(value) for value in candidate.get("negative_flags", ())
        if str(value)
    } | {
        str(value) for value in validation.get("negative_flags", ())
        if str(value)
    }
    if not negative or not negative <= {"target_behavior_mismatch"}:
        report.update({
            "reason": "non_motion_target_validation_failure_present",
            "negative_flags": sorted(negative),
        })
        return report
    held = list(acquisition_report.get(
        "held_fixed_wrist_anchor_indices", ()
    ))
    endpoint = list(acquisition_report.get(
        "postrelease_fixed_anchor_indices", ()
    ))
    if len(held) < 1 or len(endpoint) < 3:
        report["reason"] = "metric_phase_anchor_support_insufficient"
        return report

    reason = "droid_metric_grasp_phase_target_verified"
    channels = list(dict.fromkeys([
        *(candidate.get("positive_channels") or ()),
        "fixed_wrist_rgbd_held_anchor",
        "eef_rigid_transport",
        "fixed_rgbd_postrelease_endpoint",
    ]))
    candidate.update({
        "status": "verified",
        "negative_flags": [],
        "positive_channels": channels,
        "metric_transport_displacement_m": round(transport, 5),
        "metric_grasp_phase_validation": reason,
    })
    validation.update({
        "status": "verified",
        "reason": reason,
        "selected_instance_id": str(manipulated_instance_id),
        "selected_instance_ids": [str(manipulated_instance_id)],
        "negative_flags": [],
        "metric_grasp_phase_evidence": {
            "held_fixed_wrist_anchor_indices": held,
            "postrelease_fixed_anchor_indices": endpoint,
            "transport_displacement_m": round(transport, 5),
            "validation_uncertainty_p95_m": acquisition_report.get(
                "validation_uncertainty_p95_m"
            ),
        },
    })
    temporal_analysis.manipulated_objects = [str(manipulated_instance_id)]
    temporal_analysis.motion_policy["selected_instances"] = [
        str(manipulated_instance_id)
    ]
    recovery = temporal_analysis.motion_policy.get(
        "manipulated_object_recovery"
    )
    if isinstance(recovery, dict):
        recovery.update({
            "accepted": True,
            "reason": reason,
            "failure_code": None,
            "post_validation": dict(validation),
            "metric_grasp_phase_validation": dict(
                validation["metric_grasp_phase_evidence"]
            ),
        })
        recovery["rejection_reasons"] = []
    if grasp_frame is not None and release_frame is not None:
        segment = {
            "start_frame": int(grasp_frame),
            "end_frame": max(int(grasp_frame), int(release_frame) - 1),
            "primary_instance_id": str(manipulated_instance_id),
            "passive_instance_ids": [],
            "confidence": round(float(np.clip(
                1.0 - float(acquisition_report.get(
                    "validation_uncertainty_p95_m", 0.032
                )) / 0.10,
                0.55,
                0.95,
            )), 4),
            "prior_override": False,
            "source": reason,
        }
        temporal_analysis.active_object_segments = [segment]
        evidence = temporal_analysis.objects.get(str(manipulated_instance_id))
        if evidence is not None:
            evidence.motion_state = "moving"
            evidence.motion_evidence.update({
                "metric_grasp_phase_verified": True,
                "metric_transport_displacement_m": round(transport, 5),
                "metric_grasp_phase_source": reason,
            })
            for frame_index, state in enumerate(evidence.temporal_states):
                if int(grasp_frame) <= frame_index < int(release_frame):
                    state["interaction_state"] = "actively_manipulated"
    report.update({
        "status": "verified",
        "reason": reason,
        "transport_displacement_m": round(transport, 5),
        "held_fixed_wrist_anchor_indices": held,
        "postrelease_fixed_anchor_indices": endpoint,
    })
    return report


def _promote_droid_metric_articulated_control_target(
    temporal_analysis: Any,
    *,
    manipulated_instance_id: Optional[str],
    requested_target: str,
    task_instruction: str,
    authoritative_target_identity: bool,
    expected_object_labels: Sequence[str],
    instances: Sequence[Any],
    metric_box_recovery: Mapping[str, Any],
    wrist_merge: Mapping[str, Any],
    grasp_frame: Optional[int],
    release_frame: Optional[int],
    minimum_overlap_frames: int = 5,
    maximum_cross_view_p90_m: float = 0.032,
) -> dict[str, Any]:
    """Validate a mounted switch/button without demanding translation.

    A switch changes state while its housing remains stationary, so generic
    translation and contour-motion tests are not reliable evidence.  This
    DROID-only override requires the exact human object-list target, a unique
    control category, direct fixed-view SAM masks recovered from metric box
    prompts, and repeated same-target fixed/wrist GT-RGB-D agreement during
    the gripper interaction interval.  It does not infer a binary on/off state
    and does not synthesize masks or geometry.
    """

    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "droid_metric_stationary_articulated_control_v1",
        "manipulated_instance_id": manipulated_instance_id,
        "requested_target": requested_target,
        "minimum_overlap_frames": int(minimum_overlap_frames),
        "maximum_cross_view_p90_m": float(maximum_cross_view_p90_m),
        "mask_pixels_synthesized": False,
        "metric_geometry_synthesized": False,
        "articulated_state_value_inferred": False,
    }
    if not authoritative_target_identity:
        report["reason"] = "object_list_target_identity_not_exact"
        return report
    if not manipulated_instance_id:
        report["reason"] = "target_instance_unresolved"
        return report
    target_words = " ".join(str(requested_target).lower().split()).replace(
        "-", " "
    ).split()
    task_words = set(
        " ".join(str(task_instruction).lower().split()).replace(
            "-", " "
        ).split()
    )
    if not target_words or target_words[-1] not in {
        "button", "switch", "toggle",
    }:
        report["reason"] = "target_is_not_supported_mounted_control"
        return report
    target_head = target_words[-1]
    if target_head not in task_words:
        report["reason"] = "instruction_does_not_operate_control_category"
        return report
    same_head = [
        str(label) for label in expected_object_labels
        if str(label).lower().replace("-", " ").split()
        and str(label).lower().replace("-", " ").split()[-1] == target_head
    ]
    if len(same_head) != 1:
        report.update({
            "reason": "mounted_control_category_not_unique",
            "same_head_labels": same_head,
        })
        return report
    if metric_box_recovery.get("status") != "passed":
        report["reason"] = "metric_box_target_recovery_not_passed"
        return report
    accepted = sorted(set(int(value) for value in (
        metric_box_recovery.get("accepted_frame_indices") or ()
    )))
    try:
        minimum_direct = max(
            3, int(metric_box_recovery.get("minimum_direct_frames") or 3),
        )
    except (TypeError, ValueError):
        minimum_direct = 3
    if len(accepted) < minimum_direct:
        report["reason"] = "metric_box_direct_support_insufficient"
        return report
    cross_view = wrist_merge.get("cross_view_validation") or {}
    held_phase = (cross_view.get("phase_validation") or {}).get("held") or {}
    try:
        overlap = int(cross_view.get("overlap_frames") or 0)
        p90 = float(cross_view.get("center_error_p90_m"))
        held_overlap = int(held_phase.get("overlap_frames") or 0)
        held_p90 = float(held_phase.get("center_error_p90_m"))
    except (TypeError, ValueError):
        overlap, held_overlap = 0, 0
        p90, held_p90 = math.inf, math.inf
    if (
        cross_view.get("status") != "passed"
        or overlap < max(3, int(minimum_overlap_frames))
        or not math.isfinite(p90)
        or p90 > float(maximum_cross_view_p90_m)
    ):
        report.update({
            "reason": "fixed_wrist_target_metric_consistency_insufficient",
            "cross_view_overlap_frames": overlap,
            "cross_view_center_error_p90_m": (
                round(p90, 5) if math.isfinite(p90) else None
            ),
        })
        return report
    if grasp_frame is None or release_frame is None:
        report["reason"] = "control_interaction_interval_missing"
        return report
    grasp, release = int(grasp_frame), int(release_frame)
    held_direct = [value for value in accepted if grasp <= value < release]
    if (
        held_phase.get("status") != "passed"
        or held_overlap < 3
        or not math.isfinite(held_p90)
        or held_p90 > float(maximum_cross_view_p90_m)
        or len(held_direct) < 2
    ):
        report.update({
            "reason": "held_phase_metric_control_evidence_insufficient",
            "held_cross_view_overlap_frames": held_overlap,
            "held_cross_view_center_error_p90_m": (
                round(held_p90, 5) if math.isfinite(held_p90) else None
            ),
            "held_direct_fixed_frame_indices": held_direct,
        })
        return report

    validation = temporal_analysis.motion_policy.get(
        "manipulated_object_validation"
    )
    if not isinstance(validation, dict):
        report["reason"] = "target_validation_record_missing"
        return report
    candidates = [
        candidate for candidate in validation.get("candidates", ())
        if str(candidate.get("instance_id")) == str(manipulated_instance_id)
        and _semantic_match(candidate.get("label", ""), requested_target)
        and candidate.get("action_class") == "articulated"
    ]
    if len(candidates) != 1:
        report["reason"] = "unique_articulated_target_candidate_missing"
        return report
    candidate = candidates[0]
    negative = {
        str(value) for value in candidate.get("negative_flags", ())
        if str(value)
    } | {
        str(value) for value in validation.get("negative_flags", ())
        if str(value)
    }
    if not negative or not negative <= {"target_behavior_mismatch"}:
        report.update({
            "reason": "non_behavior_target_validation_failure_present",
            "negative_flags": sorted(negative),
        })
        return report

    reason = "droid_metric_stationary_articulated_control_verified"
    channels = list(dict.fromkeys([
        *(candidate.get("positive_channels") or ()),
        "authoritative_object_list_target",
        "metric_box_direct_sam_masks",
        "fixed_wrist_rgbd_target_consistency",
        "held_phase_target_observation",
        "stationary_articulated_control",
    ]))
    candidate.update({
        "status": "verified",
        "negative_flags": [],
        "positive_channels": channels,
        "stationary_articulated_control_validation": reason,
    })
    evidence_record = {
        "accepted_fixed_frame_indices": accepted,
        "held_direct_fixed_frame_indices": held_direct,
        "cross_view_overlap_frames": overlap,
        "cross_view_center_error_p90_m": round(p90, 5),
        "held_cross_view_overlap_frames": held_overlap,
        "held_cross_view_center_error_p90_m": round(held_p90, 5),
        "articulated_state_value_inferred": False,
    }
    validation.update({
        "status": "verified",
        "reason": reason,
        "selected_instance_id": str(manipulated_instance_id),
        "selected_instance_ids": [str(manipulated_instance_id)],
        "negative_flags": [],
        "stationary_articulated_control_evidence": evidence_record,
    })
    temporal_analysis.manipulated_objects = [str(manipulated_instance_id)]
    temporal_analysis.motion_policy["selected_instances"] = [
        str(manipulated_instance_id)
    ]
    recovery = temporal_analysis.motion_policy.get(
        "manipulated_object_recovery"
    )
    if isinstance(recovery, dict):
        recovery.update({
            "accepted": True,
            "reason": reason,
            "failure_code": None,
            "rejection_reasons": [],
            "post_validation": dict(validation),
            "stationary_articulated_control_validation": evidence_record,
        })
    segment = {
        "start_frame": grasp,
        "end_frame": max(grasp, release - 1),
        "primary_instance_id": str(manipulated_instance_id),
        "passive_instance_ids": [],
        "confidence": round(float(np.clip(1.0 - p90 / 0.10, 0.55, 0.95)), 4),
        "prior_override": False,
        "source": reason,
    }
    temporal_analysis.active_object_segments = [segment]
    evidence = temporal_analysis.objects.get(str(manipulated_instance_id))
    if evidence is not None:
        evidence.motion_state = "static"
        evidence.motion_evidence.update({
            "stationary_articulated_control_verified": True,
            "stationary_articulated_control_source": reason,
            **evidence_record,
        })
        for frame_index, state in enumerate(evidence.temporal_states):
            if grasp <= frame_index < release:
                state["interaction_state"] = "actively_manipulated"
                state["articulated_state_change_without_translation"] = True
    for instance in instances:
        if str(instance.instance_id) != str(manipulated_instance_id):
            continue
        instance.identity_flags = list(dict.fromkeys([
            *(instance.identity_flags or ()),
            "target_recovery_sparse_articulated_control",
            "droid_metric_stationary_articulated_control",
        ]))
        instance.recovery_diagnostics.update({
            "accepted": True,
            "source": reason,
            "sparse_articulated_control_direct_override": True,
            "metric_validation": evidence_record,
        })
    report.update({
        "status": "verified",
        "reason": reason,
        **evidence_record,
    })
    return report


def _promote_droid_metric_wrist_destination_target(
    temporal_analysis: Any,
    *,
    manipulated_instance_id: Optional[str],
    requested_target: str,
    authoritative_target_identity: bool,
    wrist_carry_report: Mapping[str, Any],
    destination_report: Mapping[str, Any],
    endpoint_report: Mapping[str, Any],
    grasp_frame: Optional[int],
    release_frame: Optional[int],
    minimum_transport_m: float = 0.025,
) -> dict[str, Any]:
    """Validate a rigid placement from wrist carry plus named endpoint."""

    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "droid_metric_wrist_carry_named_destination_target_v1",
        "manipulated_instance_id": manipulated_instance_id,
        "requested_target": requested_target,
        "minimum_transport_m": float(minimum_transport_m),
        "mask_pixels_synthesized": False,
    }
    if not authoritative_target_identity:
        report["reason"] = "object_list_target_identity_not_exact"
        return report
    if not manipulated_instance_id:
        report["reason"] = "target_instance_unresolved"
        return report
    if (
        wrist_carry_report.get("status") != "passed"
        or wrist_carry_report.get("complete_held_metric_timeline") is not True
    ):
        report["reason"] = "metric_wrist_carry_not_passed"
        return report
    if (
        destination_report.get("status") != "passed"
        or destination_report.get("relation") != "in"
        or endpoint_report.get("status") not in {"passed", "validated_no_fill"}
        or endpoint_report.get("complete_postrelease_metric_timeline") is not True
    ):
        report["reason"] = "named_destination_metric_endpoint_not_passed"
        return report
    try:
        transport = float(wrist_carry_report.get("transport_displacement_m"))
    except (TypeError, ValueError):
        transport = 0.0
    if not math.isfinite(transport) or transport < float(minimum_transport_m):
        report["reason"] = "metric_transport_displacement_insufficient"
        return report
    validation = temporal_analysis.motion_policy.get(
        "manipulated_object_validation"
    )
    if not isinstance(validation, dict):
        report["reason"] = "target_validation_record_missing"
        return report
    candidates = [
        candidate for candidate in validation.get("candidates", ())
        if str(candidate.get("instance_id")) == str(manipulated_instance_id)
        and _semantic_match(candidate.get("label", ""), requested_target)
        and candidate.get("action_class") == "free_rigid"
    ]
    if len(candidates) != 1:
        report["reason"] = "unique_free_rigid_target_candidate_missing"
        return report
    candidate = candidates[0]
    negative = {
        str(value) for value in candidate.get("negative_flags", ())
        if str(value)
    } | {
        str(value) for value in validation.get("negative_flags", ())
        if str(value)
    }
    if not negative or not negative <= {"target_behavior_mismatch"}:
        report.update({
            "reason": "non_motion_target_validation_failure_present",
            "negative_flags": sorted(negative),
        })
        return report
    wrist_anchors = list(wrist_carry_report.get(
        "held_wrist_inlier_indices", ()
    ))
    if (
        len(wrist_anchors) < 4
        or max(wrist_anchors, default=0) - min(wrist_anchors, default=0) < 3
    ):
        report["reason"] = "held_wrist_metric_anchor_support_insufficient"
        return report

    reason = "droid_metric_wrist_carry_named_destination_verified"
    channels = list(dict.fromkeys([
        *(candidate.get("positive_channels") or ()),
        "pregrasp_fixed_wrist_rgbd_identity",
        "held_wrist_rgbd_rigid_carry",
        "eef_rigid_transport",
        "named_destination_gt_depth_obb",
    ]))
    candidate.update({
        "status": "verified",
        "negative_flags": [],
        "positive_channels": channels,
        "metric_transport_displacement_m": round(transport, 5),
        "metric_wrist_destination_validation": reason,
    })
    evidence_record = {
        "held_wrist_inlier_indices": wrist_anchors,
        "transport_displacement_m": round(transport, 5),
        "validation_uncertainty_p95_m": wrist_carry_report.get(
            "validation_uncertainty_p95_m"
        ),
        "destination_instance_id": destination_report.get(
            "matched_destination_instance_id"
        ),
        "endpoint_to_destination_obb_gap_m": destination_report.get(
            "endpoint_to_destination_obb_gap_m"
        ),
    }
    validation.update({
        "status": "verified",
        "reason": reason,
        "selected_instance_id": str(manipulated_instance_id),
        "selected_instance_ids": [str(manipulated_instance_id)],
        "negative_flags": [],
        "metric_wrist_destination_evidence": evidence_record,
    })
    temporal_analysis.manipulated_objects = [str(manipulated_instance_id)]
    temporal_analysis.motion_policy["selected_instances"] = [
        str(manipulated_instance_id)
    ]
    recovery = temporal_analysis.motion_policy.get(
        "manipulated_object_recovery"
    )
    if isinstance(recovery, dict):
        recovery.update({
            "accepted": True,
            "reason": reason,
            "failure_code": None,
            "rejection_reasons": [],
            "post_validation": dict(validation),
            "metric_wrist_destination_validation": evidence_record,
        })
    if grasp_frame is not None and release_frame is not None:
        grasp, release = int(grasp_frame), int(release_frame)
        temporal_analysis.active_object_segments = [{
            "start_frame": grasp,
            "end_frame": max(grasp, release - 1),
            "primary_instance_id": str(manipulated_instance_id),
            "passive_instance_ids": [],
            "confidence": round(float(np.clip(
                1.0 - float(wrist_carry_report.get(
                    "validation_uncertainty_p95_m", 0.032
                )) / 0.10,
                0.55,
                0.95,
            )), 4),
            "prior_override": False,
            "source": reason,
        }]
        evidence = temporal_analysis.objects.get(str(manipulated_instance_id))
        if evidence is not None:
            evidence.motion_state = "moving"
            evidence.motion_evidence.update({
                "metric_wrist_destination_verified": True,
                **evidence_record,
            })
            for frame_index, state in enumerate(evidence.temporal_states):
                if grasp <= frame_index < release:
                    state["interaction_state"] = "actively_manipulated"
    report.update({"status": "verified", "reason": reason, **evidence_record})
    return report


class DROIDGTSceneGraphPipeline:
    """Build one metric scene graph without DA3 or a fake wrist extrinsic."""

    def __init__(
        self,
        config: PipelineConfig,
        segmentation_client,
        *,
        cotracker_client=None,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.segmentation_client = segmentation_client
        self.cotracker_client = cotracker_client
        self.logger = logger or logging.getLogger(__name__)

    def _recovery_options(self) -> dict[str, Any]:
        detection = self.config.detection
        return {
            "enabled": bool(detection.target_recovery_enabled),
            "aggregate_enabled": bool(
                detection.target_recovery_aggregate_enabled
            ),
            "max_frames": int(detection.target_recovery_max_frames),
            "max_seconds": float(detection.target_recovery_max_seconds),
            "box_threshold": float(
                detection.target_recovery_box_threshold
            ),
            "text_threshold": float(
                detection.target_recovery_text_threshold
            ),
            "minimum_direct_ratio": float(
                detection.target_recovery_min_direct_ratio
            ),
            "minimum_track_score": float(
                detection.target_recovery_min_track_score
            ),
            "minimum_margin": float(detection.target_recovery_min_margin),
            "batch_items": int(detection.sam31_batch_items),
        }

    def _rejected_output(
        self,
        episode: EpisodeData,
        reasons: Sequence[str],
        *,
        stage: str,
        prompts: Sequence[str] = (),
        target: Optional[str] = None,
        preflight: Optional[Mapping[str, Any]] = None,
        performance: Optional[Mapping[str, Any]] = None,
        instances: Sequence = (),
        motion_policy: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        manifest = episode.metadata.get("droid_manifest", {})
        rejected_before_model = stage in {
            "runtime_gt_geometry_preflight",
            "metric_input_contract",
            "input_contract",
            "rgb_contract",
            "object_list_contract",
        }
        if stage == "visual_absolute_calibration_preflight":
            visual_report = dict(
                (preflight or {}).get("visual_absolute_calibration") or {}
            )
            rejected_before_model = not bool(
                visual_report.get("model_inference_started", True)
            )
        resolved_motion_policy = dict(motion_policy or {})
        validation = dict(
            resolved_motion_policy.get("manipulated_object_validation") or {}
        )
        if not str(validation.get("status") or "").strip():
            validation = {
                "version": MANIPULATED_OBJECT_VALIDATION_VERSION,
                "status": "rejected",
                "requested_label": target,
                "selected_instance_ids": [],
                "reason": (
                    reasons[0] if reasons else "droid_pipeline_rejected"
                ),
                "negative_flags": list(reasons),
                "candidates": [],
            }
        recovery_diagnostics = dict(
            resolved_motion_policy.get("manipulated_object_recovery") or {}
        )
        recovery_diagnostics["failure_code"] = (
            reasons[0] if reasons else None
        )
        graph = metric_scene_graph_rejection(
            n_frames=len(episode.frames),
            reasons=list(reasons),
            instances=list(instances),
            task_instruction=episode.instruction,
            tracking_source="droid_gt_multiview",
            failure_stage=stage,
            calibration_status=(
                "ok" if preflight and preflight.get("status") == "passed"
                else "invalid"
            ),
            motion_policy={
                **resolved_motion_policy,
                "dataset": "droid",
                "manipulated_object_validation": validation,
            },
            recovery_diagnostics=recovery_diagnostics,
        )
        return {
            "success": False,
            "dataset": "droid",
            "episode_idx": episode.episode_idx,
            "episode_id": manifest.get("episode_id"),
            "source_episode_idx": manifest.get("source_episode_index"),
            "episode_path": manifest.get("episode_path"),
            "instruction": episode.instruction,
            "instruction_source": episode.metadata.get(
                "instruction_source", "verified_droid_manifest"
            ),
            "n_frames": len(episode.frames),
            "text_prompts": list(prompts),
            "interaction_target": target,
            "object_list_contract": _object_list_payload(
                episode.metadata.get("droid_object_list")
            ),
            "metric_geometry_provider": "droid_gt_depth_multiview",
            "object_mask_mode": "sam31_every_frame",
            "source_frame_mapping": _source_frame_mapping_payload(
                episode, manifest,
            ),
            "preflight": dict(preflight or {}),
            "filtering": {
                "eligible": False,
                "rejection_stage": stage,
                "rejection_reasons": list(reasons),
                "model_inference_started": not rejected_before_model,
            },
            "scene_graph_v3": graph,
            "performance": {
                **dict(performance or {}),
                "preflight_rejected_before_gpu": rejected_before_model,
                "da3_calls": 0,
            },
            "timestamp": datetime.now().isoformat(),
        }

    def annotate(
        self,
        episode: EpisodeData,
        *,
        text_prompts: Optional[Sequence[str]] = None,
        gpu_phase_complete_callback: Optional[Callable[[], None]] = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        stage_started = started
        stage_seconds: dict[str, float] = {}
        gpu_completed_at: Optional[float] = None

        def finish(name: str) -> None:
            nonlocal stage_started
            now = time.perf_counter()
            stage_seconds[name] = round(now - stage_started, 4)
            stage_started = now

        def notify_gpu_complete() -> None:
            nonlocal gpu_completed_at
            if gpu_completed_at is not None:
                return
            gpu_completed_at = time.perf_counter()
            if gpu_phase_complete_callback is not None:
                try:
                    gpu_phase_complete_callback()
                except Exception:
                    # This callback only releases a runner scheduling lease.
                    # A failed notification must never corrupt an otherwise
                    # valid annotation artifact.
                    self.logger.exception(
                        "DROID GPU phase completion callback failed"
                    )

        preflight = dict(episode.metadata.get("droid_preflight") or {})
        manifest = dict(episode.metadata.get("droid_manifest") or {})
        object_info = episode.metadata.get("droid_object_list")
        cameras = episode.metadata.get("droid_fixed_cameras") or {}
        wrist_camera = episode.metadata.get("droid_wrist_camera")
        n_frames = len(episode.frames)
        if (
            preflight.get("status") != "passed"
            or set(cameras) != {"ext1_cam", "ext2_cam"}
        ):
            notify_gpu_complete()
            return self._rejected_output(
                episode,
                preflight.get("rejection_reasons")
                or ["droid_gt_preflight_not_passed"],
                stage="runtime_gt_geometry_preflight",
                preflight=preflight,
            )

        object_contract_failures = _validate_object_list_contract(
            episode, manifest, object_info
        )
        if object_contract_failures:
            notify_gpu_complete()
            return self._rejected_output(
                episode,
                object_contract_failures,
                stage="object_list_contract",
                preflight=preflight,
            )

        # Robot state and both fixed-camera metric assets are formal inputs,
        # not optional hints. Validate them before the first SAM/CoTracker
        # request so a malformed converted episode consumes no GPU time.
        eef_positions = episode.get_eef_trajectory()
        eef_quaternions = episode.get_eef_quaternions()
        gripper_states = episode.get_gripper_open_fractions()
        metric_contract_failures = []
        if n_frames < 1:
            metric_contract_failures.append("empty_episode")
        if eef_positions is None or eef_positions.shape != (n_frames, 3):
            metric_contract_failures.append("invalid_eef_position_timeline")
        if eef_quaternions is None or eef_quaternions.shape != (n_frames, 4):
            metric_contract_failures.append("invalid_eef_orientation_timeline")
        if gripper_states is None or gripper_states.shape != (n_frames,):
            metric_contract_failures.append("invalid_gripper_state_timeline")
        for camera_name, camera in cameras.items():
            if np.asarray(camera.K).shape != (3, 3):
                metric_contract_failures.append(
                    f"{camera_name}:invalid_intrinsic_matrix"
                )
            if np.asarray(camera.cam_to_base).shape != (4, 4):
                metric_contract_failures.append(
                    f"{camera_name}:invalid_cam_to_base_transform"
                )
            maximum_depth_index = annotation_to_depth_index(
                max(n_frames - 1, 0),
                stride=camera.source_frame_stride,
                phase=camera.source_frame_phase,
            )
            if len(camera.depth_mm) <= maximum_depth_index:
                metric_contract_failures.append(
                    f"{camera_name}:depth_too_short_for_source_frame_alignment"
                )
        if metric_contract_failures:
            notify_gpu_complete()
            return self._rejected_output(
                episode,
                metric_contract_failures,
                stage="metric_input_contract",
                preflight=preflight,
            )

        parsed = parse_droid_instruction(episode.instruction)
        # The visual object list was produced from both fixed views and is the
        # authoritative operated-object contract. Language parsing supplies
        # actions/references and prompt aliases only; it must not override the
        # visually verified target.
        requested_target = str(object_info.interaction_object).strip().lower()
        if not episode.instruction.strip():
            notify_gpu_complete()
            return self._rejected_output(
                episode, ["missing_task_instruction"],
                stage="input_contract", preflight=preflight,
            )
        if parsed.status == "no_action":
            notify_gpu_complete()
            return self._rejected_output(
                episode, ["no_action_instruction"],
                stage="input_contract", preflight=preflight,
            )
        if not requested_target:
            notify_gpu_complete()
            return self._rejected_output(
                episode, ["droid_instruction_object_parse_failed"],
                stage="input_contract", preflight=preflight,
            )
        (
            requested_targets,
            instruction_operated_candidates,
        ) = _droid_operated_target_contract(
            object_info, episode.instruction,
        )
        # The delivered DROID object list is a visual audit, not merely a noun
        # inventory: ``interaction_object`` names the object that actually
        # changed in the recorded trajectory.  A plural language command can
        # describe an intended multi-step task even when the demonstration
        # only manipulates one object (for example “two cans” while the visual
        # audit sees only the copper can move).  Keep language-derived labels
        # as diagnostics, but never upgrade them to operated targets without
        # an explicit visual-list field.  Otherwise a stationary same-category
        # object is queried every frame and can collide with the true target.
        prompts, contract_labels, prompt_aliases = _droid_prompt_plan(
            parsed,
            manifest,
            requested_target,
            text_prompts or (),
            object_info.graph_objects,
            requested_targets,
        )
        if not prompts:
            notify_gpu_complete()
            return self._rejected_output(
                episode, ["droid_instruction_object_parse_failed"],
                stage="input_contract", preflight=preflight,
            )
        robointer_evidence = episode.metadata.get("droid_robointer")
        if robointer_evidence is None:
            notify_gpu_complete()
            return self._rejected_output(
                episode, ["robointer_formal_input_missing"],
                stage="robointer_formal_input_preflight",
                prompts=prompts, target=requested_target, preflight=preflight,
            )
        try:
            downsample = manifest.get("downsample_contract") or {}
            source_stride = int(downsample["source_frame_stride"])
            source_phase = int(downsample["source_frame_phase"])
            robointer_contact_frames = (
                robointer_evidence.target_grasp_contact_frames_5hz(
                    requested_target,
                    task_instruction=episode.instruction,
                    frame_count=n_frames,
                    source_stride=source_stride,
                    source_phase=source_phase,
                )
            )
            robointer_target_primitive_segments = (
                robointer_evidence.target_primitive_segments_5hz(
                    requested_target,
                    task_instruction=episode.instruction,
                    frame_count=n_frames,
                    source_stride=source_stride,
                    source_phase=source_phase,
                )
            )
            robointer_target_boxes = robointer_evidence.target_boxes_5hz(
                requested_target,
                task_instruction=episode.instruction,
                frame_count=n_frames,
                source_stride=source_stride,
                source_phase=source_phase,
            )
            robointer_contact_points = (
                robointer_evidence.target_contact_points_5hz(
                    requested_target,
                    task_instruction=episode.instruction,
                    frame_count=n_frames,
                    source_stride=source_stride,
                    source_phase=source_phase,
                )
            )
            robointer_reference_placement_proposals = {
                label: robointer_evidence.target_destination_proposals_5hz(
                    requested_target,
                    label,
                    task_instruction=episode.instruction,
                    frame_count=n_frames,
                    source_stride=source_stride,
                    source_phase=source_phase,
                )
                for label in contract_labels
                if not _semantic_match(label, requested_target)
            }
            preflight["robointer_formal_input"] = (
                robointer_evidence.provenance(
                    target=requested_target,
                    task_instruction=episode.instruction,
                    frame_count=n_frames,
                    source_stride=source_stride,
                    source_phase=source_phase,
                )
            )
            preflight["robointer_formal_input"]["target_evidence"][
                "destination_placement_proposal_frames_by_label_camera"
            ] = {
                label: {
                    camera_name: len(frames)
                    for camera_name, frames in by_camera.items()
                    if frames
                }
                for label, by_camera in (
                    robointer_reference_placement_proposals.items()
                )
                if any(by_camera.values())
            }
            contact_alignment = robointer_evidence.eef_contact_alignment(
                requested_target,
                eef_positions,
                eef_quaternions,
                task_instruction=episode.instruction,
                source_stride=source_stride,
                source_phase=source_phase,
            )
            preflight["robointer_formal_input"][
                "eef_contact_alignment"
            ] = contact_alignment
            if contact_alignment.get("status") == "rejected":
                raise DROIDRoboInterError(
                    "RoboInter contact state does not align with DROID EEF"
                )
        except (DROIDRoboInterError, KeyError, TypeError, ValueError) as exc:
            notify_gpu_complete()
            return self._rejected_output(
                episode,
                [f"robointer_formal_input_invalid:{type(exc).__name__}"],
                stage="robointer_formal_input_preflight",
                prompts=prompts,
                target=requested_target,
                preflight={
                    **preflight,
                    "robointer_formal_input_error": str(exc),
                },
            )

        robointer_visual_to_source_camera = {
            "ext1_cam": "ext1_cam", "ext2_cam": "ext2_cam",
        }

        def load_robointer_segmentation_masks(
            camera_name: str,
            frame_indices: Sequence[int],
        ) -> tuple[Any, dict[str, Any]]:
            source_camera_name = robointer_visual_to_source_camera[
                camera_name
            ]
            observations, source_report = (
                robointer_evidence.segmentation_masks_5hz(
                    source_camera_name,
                    frame_indices,
                    frame_count=n_frames,
                    source_stride=source_stride,
                    source_phase=source_phase,
                )
            )

            def rebound_observations():
                for observation in observations:
                    yield {
                        **observation,
                        "camera": camera_name,
                        "source_robointer_camera": source_camera_name,
                    }

            return rebound_observations(), {
                **source_report,
                "camera": camera_name,
                "visual_camera": camera_name,
                "source_robointer_camera": source_camera_name,
                "camera_binding_applied": bool(
                    source_camera_name != camera_name
                ),
            }

        finish("input_contract")

        images_by_camera = {
            camera_name: episode.get_image_sequence(image_key)
            for camera_name, image_key in FIXED_IMAGE_KEYS.items()
        }
        wrist_images = episode.get_image_sequence(WRIST_IMAGE_KEY)
        if any(len(images) != n_frames for images in [
            *images_by_camera.values(), wrist_images,
        ]):
            notify_gpu_complete()
            return self._rejected_output(
                episode, ["droid_rgb_frame_count_mismatch"],
                stage="rgb_contract", prompts=prompts,
                target=requested_target, preflight=preflight,
            )
        expected_shape = (180, 320)
        invalid_rgb_shapes = sorted({
            f"{camera_name}:{np.asarray(image).shape[:2]}"
            for camera_name, images in {
                **images_by_camera,
                "wrist_cam": wrist_images,
            }.items()
            for image in images
            if tuple(np.asarray(image).shape[:2]) != expected_shape
        })
        if invalid_rgb_shapes:
            notify_gpu_complete()
            return self._rejected_output(
                episode,
                ["droid_rgb_resolution_mismatch", *invalid_rgb_shapes],
                stage="rgb_contract",
                prompts=prompts,
                target=requested_target,
                preflight=preflight,
            )

        # The offline full-trajectory gripper-vs-GT-depth manifest first
        # establishes cohort eligibility.  Production additionally resolves
        # the two converted RGB streams to their internally consistent
        # serial/K/extrinsic/depth bundles with a bounded 8 px SAM/CAD audit;
        # converted ext1/ext2 ordering is not stable across recordings.
        if not bool(
            self.config.dataset.droid_visual_calibration_preflight
        ):
            measured = manifest.get("extrinsic_validation") or {}
            measured_cameras = measured.get("cameras") or {}
            measured_passed = bool(
                measured.get("method")
                == "dual_fixed_view_gripper_depth_alignment"
                and all(
                    bool((measured_cameras.get(name) or {}).get("passed"))
                    for name in ("ext1_cam", "ext2_cam")
                )
            )
            visual_calibration = {
                "status": "passed" if measured_passed else "rejected",
                "publishable": measured_passed,
                "stage": "visual_absolute_calibration_preflight",
                "model_inference_started": False,
                "source": "offline_dual_view_gripper_depth_manifest",
                "rejection_reasons": (
                    []
                    if measured_passed
                    else ["dual_view_gripper_depth_validation_missing"]
                ),
                "extrinsic_validation": measured,
            }
        else:
            try:
                visual_calibration = resolve_droid_fixed_camera_binding(
                    segmentation_client=self.segmentation_client,
                    images_by_camera=images_by_camera,
                    cameras=cameras,
                    eef_positions_base=eef_positions,
                    eef_quaternions_wxyz=eef_quaternions,
                    reference_count=int(
                        self.config.dataset
                        .droid_visual_preflight_reference_frames
                    ),
                    maximum_distance_px=float(
                        self.config.dataset
                        .droid_visual_preflight_distance_px
                    ),
                    minimum_observable_frames=int(
                        self.config.dataset
                        .droid_visual_preflight_min_observable_frames
                    ),
                    minimum_support_ratio=float(
                        self.config.dataset
                        .droid_visual_preflight_min_support_ratio
                    ),
                    batch_items=int(
                        self.config.detection.sam31_batch_items
                    ),
                    logger=self.logger,
                )
                visual_calibration["extrinsic_validation"] = (
                    manifest.get("extrinsic_validation") or {}
                )
                binding = visual_calibration.get(
                    "visual_to_calibration_camera"
                )
                if (
                    visual_calibration.get("status") == "passed"
                    and isinstance(binding, Mapping)
                ):
                    cameras = _apply_fixed_camera_binding(cameras, binding)
            except Exception as exc:
                self.logger.exception(
                    "DROID absolute visual calibration/camera binding failed"
                )
                visual_calibration = {
                    "status": "rejected",
                    "publishable": False,
                    "stage": (
                        "visual_absolute_calibration_and_camera_binding"
                    ),
                    "model_inference_started": True,
                    "rejection_reasons": [
                        "visual_camera_binding_preflight_error:"
                        f"{type(exc).__name__}"
                    ],
                    "error": str(exc),
                }
        preflight["visual_absolute_calibration"] = visual_calibration
        finish("visual_absolute_calibration_preflight")
        if visual_calibration.get("status") != "passed":
            reasons = list(
                visual_calibration.get("rejection_reasons")
                or ["eef_robot_visual_alignment_unverifiable"]
            )
            preflight.update({
                "status": "rejected",
                "publishable": False,
                "rejection_reasons": list(dict.fromkeys([
                    *preflight.get("rejection_reasons", ()),
                    *reasons,
                ])),
            })
            notify_gpu_complete()
            return self._rejected_output(
                episode,
                reasons,
                stage="visual_absolute_calibration_preflight",
                prompts=prompts,
                target=requested_target,
                preflight=preflight,
                performance={"stage_seconds": stage_seconds},
            )

        # RoboInter's view keys name the original/raw DROID cameras, whereas
        # ``images_by_camera`` uses the potentially swapped converted feature
        # order. Reuse the already verified visual->calibration permutation
        # for every pixel-space annotation before any target query.
        raw_visual_binding = visual_calibration.get(
            "visual_to_calibration_camera"
        )
        if raw_visual_binding is None:
            raw_visual_binding = {
                "ext1_cam": "ext1_cam", "ext2_cam": "ext2_cam",
            }
        robointer_visual_to_source_camera = {
            str(key): str(value)
            for key, value in raw_visual_binding.items()
        }
        try:
            robointer_contact_frames = _rebind_robointer_fixed_view_evidence(
                robointer_contact_frames,
                robointer_visual_to_source_camera,
            )
            robointer_target_primitive_segments = (
                _rebind_robointer_fixed_view_evidence(
                    robointer_target_primitive_segments,
                    robointer_visual_to_source_camera,
                )
            )
            robointer_target_boxes = _rebind_robointer_fixed_view_evidence(
                robointer_target_boxes,
                robointer_visual_to_source_camera,
            )
            robointer_contact_points = (
                _rebind_robointer_fixed_view_evidence(
                    robointer_contact_points,
                    robointer_visual_to_source_camera,
                )
            )
            robointer_reference_placement_proposals = {
                label: _rebind_robointer_fixed_view_evidence(
                    by_camera,
                    robointer_visual_to_source_camera,
                )
                for label, by_camera in (
                    robointer_reference_placement_proposals.items()
                )
            }
        except (KeyError, TypeError, ValueError) as exc:
            notify_gpu_complete()
            return self._rejected_output(
                episode,
                ["robointer_visual_camera_binding_invalid"],
                stage="robointer_formal_input_preflight",
                prompts=prompts,
                target=requested_target,
                preflight={
                    **preflight,
                    "robointer_visual_camera_binding_error": str(exc),
                },
                performance={"stage_seconds": stage_seconds},
            )
        bound_target_evidence = preflight[
            "robointer_formal_input"
        ]["target_evidence"]
        bound_target_evidence.update({
            "visual_to_robointer_source_camera": dict(
                robointer_visual_to_source_camera
            ),
            "pixel_evidence_camera_binding": (
                "verified_visual_to_calibration_bundle_permutation"
            ),
            "bound_box_frame_count_by_visual_camera": {
                camera_name: len(frames)
                for camera_name, frames in robointer_target_boxes.items()
            },
            "bound_destination_placement_proposal_frames_by_label_camera": {
                label: {
                    camera_name: len(frames)
                    for camera_name, frames in by_camera.items()
                    if frames
                }
                for label, by_camera in (
                    robointer_reference_placement_proposals.items()
                )
                if any(by_camera.values())
            },
        })

        references = resolve_reference_frames(
            n_frames, object_info.frame_indices
        )
        static_context_frames = _sample_direct_frames(
            n_frames,
            references,
            int(self.config.detection.droid_static_context_direct_frames),
        )
        fixed_query_frames = {
            prompt: (
                tuple(range(n_frames))
                if any(
                    _semantic_match(prompt, target)
                    for target in requested_targets
                )
                else static_context_frames
            )
            for prompt in prompts
        }
        direct_robot_fast_path_enabled = bool(
            self.config.detection.robot_occluder_tracking_enabled
            and self.config.detection.droid_robot_occluder_direct_fast_path_enabled
        )
        fixed_segmentation_prompts = tuple(dict.fromkeys((
            *prompts,
            *(
                (ROBOT_OCCLUDER_PROMPT,)
                if direct_robot_fast_path_enabled else ()
            ),
        )))
        if direct_robot_fast_path_enabled:
            # This extra prompt is deliberately grouped with each frame's
            # object prompts.  SAM3.1 therefore reuses the already-computed
            # image embedding instead of launching a second video encoder.
            fixed_query_frames[ROBOT_OCCLUDER_PROMPT] = tuple(range(n_frames))
        reviewed_mask_fast_path: dict[str, dict[str, Any]] = {}
        reviewed_fast_path_enabled = bool(
            self.config.detection.droid_reviewed_mask_fast_path_enabled
        )
        minimum_reviewed_frames = max(3, int(math.ceil(0.05 * n_frames)))
        for camera_name in ("ext1_cam", "ext2_cam"):
            if reviewed_fast_path_enabled:
                try:
                    _empty_stream, asset_report = (
                        load_robointer_segmentation_masks(camera_name, ())
                    )
                except (
                    DROIDRoboInterError, KeyError, TypeError, ValueError,
                ) as exc:
                    asset_report = {
                        "status": "rejected",
                        "reason": "reviewed_mask_header_invalid",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
            else:
                asset_report = {
                    "status": "disabled",
                    "reason": "reviewed_mask_fast_path_disabled",
                }
            box_frames = len(robointer_target_boxes.get(camera_name, {}))
            single_reviewed_track_available = bool(
                reviewed_fast_path_enabled
                and asset_report.get("status") == "available"
                and int(asset_report.get("track_count", 0)) == 1
            )
            exact_object_list_target = bool(
                str(object_info.interaction_object_matched).lower()
                == "exact"
            )
            eligible = bool(
                single_reviewed_track_available
                and box_frames >= minimum_reviewed_frames
            )
            boxless_single_track_candidate = bool(
                single_reviewed_track_available
                and box_frames == 0
                and exact_object_list_target
            )
            reviewed_mask_fast_path[camera_name] = {
                "eligible": eligible,
                "reason": (
                    "single_human_reviewed_track_with_target_boxes"
                    if eligible else
                    "single_human_reviewed_track_requires_identity_gate"
                    if boxless_single_track_candidate else
                    "reviewed_mask_fast_path_disabled"
                    if not reviewed_fast_path_enabled else
                    "reviewed_target_identity_not_uniquely_preverified"
                ),
                "single_reviewed_track_available": (
                    single_reviewed_track_available
                ),
                "boxless_single_track_candidate": (
                    boxless_single_track_candidate
                ),
                "exact_object_list_target": exact_object_list_target,
                "minimum_target_box_frames": minimum_reviewed_frames,
                "target_box_frames": box_frames,
                "asset": asset_report,
                "fixed_target_sam31_deferred": eligible,
            }
        preflight["robointer_reviewed_mask_fast_path"] = (
            reviewed_mask_fast_path
        )
        instances_by_camera = {}
        direct_robot_instances_by_camera = {}
        tracking_sources = {}
        prompt_alias_instance_rewrites = {}
        try:
            for camera_name in ("ext1_cam", "ext2_cam"):
                camera_query_frames = dict(fixed_query_frames)
                if reviewed_mask_fast_path[camera_name]["eligible"]:
                    for prompt in prompts:
                        if _semantic_match(prompt, requested_target):
                            camera_query_frames[prompt] = ()
                instances, source = discover_and_track_instances_every_frame(
                    self.logger,
                    self.segmentation_client,
                    images_by_camera[camera_name],
                    fixed_segmentation_prompts,
                    references,
                    requested_label=requested_target,
                    task_instruction=episode.instruction,
                    batch_items=int(self.config.detection.sam31_batch_items),
                    retry_excluded_labels=(ROBOT_OCCLUDER_PROMPT,),
                    query_frame_indices_by_label=camera_query_frames,
                )
                direct_robot_instances_by_camera[camera_name] = [
                    instance for instance in instances
                    if str(instance.label).strip().lower()
                    == ROBOT_OCCLUDER_PROMPT
                ]
                instances = [
                    instance for instance in instances
                    if str(instance.label).strip().lower()
                    != ROBOT_OCCLUDER_PROMPT
                ]
                prompt_alias_instance_rewrites[camera_name] = (
                    _canonicalize_prompt_alias_instances(
                        instances, prompt_aliases,
                    )
                )
                instances_by_camera[camera_name] = instances
                tracking_sources[camera_name] = source
            finish("sam31_two_fixed_views")

            # Wrist RGB is direct semantic/visibility evidence only. It is not
            # fed into base-frame geometry or motion magnitude because the
            # camera itself moves with the end effector.
            wrist_instances, wrist_source = (
                discover_and_track_instances_every_frame(
                    self.logger,
                    self.segmentation_client,
                    wrist_images,
                    requested_targets,
                    references,
                    requested_label=requested_target,
                    task_instruction=episode.instruction,
                    batch_items=int(self.config.detection.sam31_batch_items),
                    retry_excluded_labels=(),
                )
            )
            finish("sam31_wrist_auxiliary")
        except Exception as exc:
            notify_gpu_complete()
            self.logger.exception("DROID SAM3.1 multi-view segmentation failed")
            return self._rejected_output(
                episode,
                [f"multiview_segmentation_failed:{type(exc).__name__}"],
                stage="object_segmentation",
                prompts=prompts,
                target=requested_target,
                preflight=preflight,
                performance={"stage_seconds": stage_seconds},
            )

        # Project the same authoritative robot state into both fixed cameras
        # before choosing a primary view.  When neither full-frame text pass
        # sees a tiny target, prefer the view in which its grasp/release anchor
        # is observable with the largest image-border margin.
        franka_projections = {
            camera_name: project_droid_franka_hand(
                eef_positions,
                eef_quaternions,
                gripper_states,
                cameras[camera_name],
            )
            for camera_name in ("ext1_cam", "ext2_cam")
        }
        wrist_target_frames = _direct_target_frames(
            wrist_instances, requested_target, n_frames,
        )
        wrist_recovery_frames = _subsample_observed_frames(
            wrist_target_frames,
            int(self.config.detection.droid_wrist_recovery_keyframes),
        )

        # Raw DROID metadata restores the constant wrist-to-EEF mount that the
        # RLDS/LeRobot conversion dropped.  Validate it before fixed-view
        # recovery so direct wrist target geometry can point SAM3.1 at the
        # actual object rather than at a generic EEF crop.  Historical inputs
        # without the sidecar retain the held-out feature-fit fallback.
        try:
            wrist_hand_eye = calibrate_droid_wrist_hand_eye(
                wrist_images=wrist_images,
                fixed_images_by_camera=images_by_camera,
                wrist_camera=wrist_camera,
                fixed_cameras=cameras,
                eef_positions_base=eef_positions,
                eef_quaternions_wxyz=eef_quaternions,
                maximum_reprojection_error_px=float(
                    self.config.dataset.droid_visual_preflight_distance_px
                ),
            )
        except Exception as exc:
            self.logger.exception("DROID wrist hand-eye calibration failed")
            wrist_hand_eye = DROIDWristHandEye(
                status="rejected",
                eef_from_wrist=None,
                diagnostics={
                    "status": "rejected",
                    "publishable": False,
                    "metric_geometry_enabled": False,
                    "rejection_reasons": [
                        f"wrist_hand_eye_exception:{type(exc).__name__}"
                    ],
                    "error": str(exc),
                },
            )
        finish("wrist_hand_eye_calibration")
        wrist_target_geometry, wrist_geometry_diagnostics = (
            build_wrist_target_geometry(
                wrist_instances=wrist_instances,
                requested_target=requested_target,
                wrist_camera=wrist_camera,
                hand_eye=wrist_hand_eye,
                eef_positions_base=eef_positions,
                eef_quaternions_wxyz=eef_quaternions,
                n_frames=n_frames,
            )
        )

        target_anchor_schedules = {}
        for camera_name, projection in franka_projections.items():
            base_schedule = _droid_target_anchor_schedule(
                projection.tcp_points_2d,
                gripper_states,
                auxiliary_target_visible_frames=wrist_target_frames,
                robointer_target_contact_frames=(
                    robointer_contact_frames.get(camera_name, ())
                ),
                robointer_target_primitive_segments=(
                    robointer_target_primitive_segments.get(
                        camera_name, ()
                    )
                ),
                maximum_priority_frames=int(
                    self.config.detection.droid_release_anchor_keyframes
                ),
            )
            target_anchor_schedules[camera_name] = (
                _apply_wrist_metric_target_anchors(
                    base_schedule,
                    wrist_target_geometry,
                    cameras[camera_name],
                    preferred_frames=wrist_recovery_frames,
                    maximum_priority_frames=max(
                        int(self.config.detection.droid_release_anchor_keyframes),
                        int(self.config.detection.droid_wrist_recovery_keyframes),
                    ),
                )
            )
        # Tiny operated objects (marker, switch, elastic band, ...) can be
        # absent from every text-prompt result even though their metric contact
        # region is well constrained.  Use that region only as a SAM3.1 box
        # prompt, then admit returned pixels solely when the two fixed GT-depth
        # back-projections agree (and, when available, agree with direct wrist
        # target RGB-D as a third view).  This happens before temporal target
        # validation so the recovered *direct* masks are judged by the same
        # identity/motion contract as ordinary detections.
        try:
            instances_by_camera, metric_box_target_recovery = (
                recover_droid_target_from_metric_box_prompts(
                    segmentation_client=self.segmentation_client,
                    images_by_camera=images_by_camera,
                    cameras=cameras,
                    target_anchor_schedules=target_anchor_schedules,
                    wrist_geometry=wrist_target_geometry,
                    eef_positions_base=eef_positions,
                    eef_quaternions_wxyz=eef_quaternions,
                    hand_masks_by_camera={
                        name: projection.hand_masks
                        for name, projection in franka_projections.items()
                    },
                    instances_by_camera=instances_by_camera,
                    requested_target=requested_target,
                    expected_object_labels=contract_labels,
                    task_instruction=episode.instruction,
                    external_box_prompts_by_camera=robointer_target_boxes,
                    external_contact_points_by_camera=(
                        robointer_contact_points
                    ),
                    external_mask_loader=(
                        load_robointer_segmentation_masks
                    ),
                    dense_external_box_prompts=(
                        classify_manipulation_action(
                            requested_target, episode.instruction,
                        ) in {"deformable", "articulated"}
                    ),
                    dense_reviewed_masks_by_camera={
                        camera_name: bool(details.get("eligible"))
                        for camera_name, details in (
                            reviewed_mask_fast_path.items()
                        )
                    },
                    single_reviewed_track_candidates_by_camera={
                        camera_name: bool(details.get(
                            "boxless_single_track_candidate"
                        ))
                        for camera_name, details in (
                            reviewed_mask_fast_path.items()
                        )
                    },
                )
            )
        except Exception as exc:
            self.logger.exception(
                "DROID metric-box target recovery degraded safely"
            )
            metric_box_target_recovery = {
                "status": "not_applied",
                "policy": "droid_metric_cross_view_direct_mask_recovery_v2",
                "requested_target": requested_target,
                "reason": "metric_box_target_recovery_exception",
                "error": f"{type(exc).__name__}: {exc}",
                "box_is_visual_prompt_not_mask": True,
                "mask_pixels_synthesized": False,
                "metric_geometry_synthesized": False,
            }
        if metric_box_target_recovery.get("status") == "passed":
            reviewed_sources = any(
                "robointer_human_reviewed_sam2_mask" in sources
                for sources in (
                    metric_box_target_recovery.get(
                        "accepted_segmentation_sources_by_camera"
                    ) or {}
                ).values()
            )
            for camera_name in ("ext1_cam", "ext2_cam"):
                tracking_sources[camera_name] = (
                    f"{tracking_sources[camera_name]}+"
                    + (
                        "robointer_reviewed_mask_metric_gate"
                        if reviewed_sources else
                        "metric_cross_view_box_prompt"
                    )
                )
        reviewed_visibility_cameras = set(
            (metric_box_target_recovery.get(
                "reviewed_visibility_frame_indices_by_camera"
            ) or {}).keys()
        )
        for camera_name in reviewed_visibility_cameras:
            tracking_sources[camera_name] = (
                f"{tracking_sources[camera_name]}+"
                "robointer_reviewed_mask_visibility"
            )
        metric_eligible_cameras = set(
            metric_box_target_recovery.get("eligible_fixed_cameras") or ()
        )
        reviewed_fallback_cameras = {
            camera_name
            for camera_name in reviewed_visibility_cameras
            if camera_name not in metric_eligible_cameras
            and bool((reviewed_mask_fast_path.get(camera_name) or {}).get(
                "eligible"
            ))
        }
        legacy_fallback_cameras = {
            camera_name
            for camera_name, fast_path in reviewed_mask_fast_path.items()
            if fast_path.get("eligible")
            and camera_name not in reviewed_visibility_cameras
            and metric_box_target_recovery.get("status") != "passed"
        }
        fallback_cameras = sorted(
            reviewed_fallback_cameras | legacy_fallback_cameras
        )
        if fallback_cameras:
            # Keep reviewed pixels as identity/visibility only.  A fresh
            # SAM3.1 text query may still supply a usable metric footprint,
            # but it is admitted only after persistent same-frame alignment
            # to that reviewed identity.  GT depth and cross-view consistency
            # remain downstream requirements.
            fallback_rows = {}
            for camera_name in fallback_cameras:
                fallback_instances, fallback_source = (
                    discover_and_track_instances_every_frame(
                        self.logger,
                        self.segmentation_client,
                        images_by_camera[camera_name],
                        (requested_target,),
                        references,
                        requested_label=requested_target,
                        task_instruction=episode.instruction,
                        batch_items=int(
                            self.config.detection.sam31_batch_items
                        ),
                        retry_excluded_labels=(),
                    )
                )
                if camera_name in reviewed_visibility_cameras:
                    merge_report = (
                        merge_sam31_metric_masks_into_reviewed_target(
                            instances_by_camera[camera_name],
                            fallback_instances,
                            requested_target,
                            n_frames=n_frames,
                        )
                    )
                    merged = merge_report.get("status") == "merged"
                    tracking_sources[camera_name] = (
                        f"{tracking_sources[camera_name]}+"
                        + (
                            "reviewed_identity_sam31_metric_candidate"
                            if merged else
                            "reviewed_identity_sam31_metric_rejected"
                        )
                    )
                    fallback_rows[camera_name] = {
                        "restored": merged,
                        "generic_instance_retained": False,
                        "instance_count": len(fallback_instances),
                        "source": fallback_source,
                        "alignment": merge_report,
                    }
                else:
                    instances_by_camera[camera_name].extend(
                        fallback_instances
                    )
                    tracking_sources[camera_name] = (
                        f"{tracking_sources[camera_name]}+"
                        f"reviewed_mask_fallback:{fallback_source}"
                    )
                    fallback_rows[camera_name] = {
                        "restored": True,
                        "generic_instance_retained": True,
                        "instance_count": len(fallback_instances),
                        "source": fallback_source,
                    }
            metric_box_target_recovery[
                "deferred_sam31_fallback_by_camera"
            ] = fallback_rows
        preflight["metric_box_target_recovery"] = metric_box_target_recovery
        finish("metric_box_target_recovery")
        primary_name = _select_primary_camera(
            instances_by_camera,
            requested_target,
            n_frames,
            target_anchor_schedules=target_anchor_schedules,
        )
        secondary_name = (
            "ext2_cam" if primary_name == "ext1_cam" else "ext1_cam"
        )
        target_attempts: dict[str, dict[str, Any]] = {}

        def analyse_fixed_view(camera_name: str) -> dict[str, Any]:
            """Run target validation in one calibrated fixed RGB view."""

            view_images = images_by_camera[camera_name]
            view_instances = list(instances_by_camera[camera_name])
            projection = franka_projections[camera_name]
            anchor_schedule = target_anchor_schedules[camera_name]
            try:
                view_robot_track = track_robot_occluder_masks(
                    self.logger,
                    self.segmentation_client,
                    view_images,
                    dataset_name="droid",
                    eef_masks=projection.hand_masks,
                    direct_instances=direct_robot_instances_by_camera.get(
                        camera_name, ()
                    ),
                    initial_reference_count=int(
                        self.config.detection.robot_occluder_initial_references
                    ),
                    maximum_reference_count=int(
                        self.config.detection.robot_occluder_max_references
                    ),
                    minimum_coverage=float(
                        self.config.detection.robot_occluder_min_coverage
                    ),
                )
            except Exception as exc:
                self.logger.warning(
                    "DROID %s robot-occluder tracking degraded: %s",
                    camera_name,
                    exc,
                )
                view_robot_track = RobotOccluderTrack(
                    masks=[None] * n_frames,
                    scores=[0.0] * n_frames,
                    source="unavailable",
                    degraded=True,
                    diagnostics={"error": f"{type(exc).__name__}: {exc}"},
                )
            flag_robot_overlapping_instances(
                view_instances, view_robot_track.masks,
            )
            finish(f"robot_occluder_tracking_{camera_name}")
            view_temporal, view_recovery = (
                build_temporal_analysis_with_target_recovery(
                    images=view_images,
                    instances=view_instances,
                    segmentation_client=self.segmentation_client,
                    cotracker_client=self.cotracker_client,
                    dataset_name="droid",
                    task_instruction=episode.instruction,
                    requested_manipulated_object=requested_target,
                    expected_object_labels=contract_labels,
                    # Pixel-space interaction uses the Franka hand TCP rather
                    # than the recorded flange origin.  The metric EEF state
                    # below remains unchanged.
                    eef_points_2d=projection.tcp_points_2d,
                    eef_masks=projection.hand_masks,
                    robot_occluder_masks=view_robot_track.masks,
                    robot_occluder_source=view_robot_track.source,
                    gripper_states=gripper_states,
                    # The visually audited object-list target remains the
                    # authoritative primary identity.  Only an explicit
                    # multi-action instruction may widen the discovery budget;
                    # every extra mover still needs independent flow/contact
                    # and metric evidence before publication.
                    maximum_operated_objects=(
                        3
                        if droid_instruction_has_multiple_operated_objects(
                            episode.instruction
                        )
                        else 1
                    ),
                    authoritative_target_identity=bool(
                        str(object_info.interaction_object_matched).lower()
                        == "exact"
                    ),
                    auxiliary_target_visible_frames=wrist_recovery_frames,
                    persistent_target_points_2d=(
                        anchor_schedule.get("points_2d")
                    ),
                    persistent_target_anchor_frames=(
                        anchor_schedule.get("priority_frames")
                    ),
                    target_grasp_frame=anchor_schedule.get("grasp_frame"),
                    target_release_frame=anchor_schedule.get("release_frame"),
                    projected_grasp_center_uv=(
                        projection.tcp_points_2d[
                            int(anchor_schedule["grasp_frame"])
                        ]
                        if anchor_schedule.get("grasp_frame") is not None
                        and 0 <= int(anchor_schedule["grasp_frame"])
                        < len(projection.tcp_points_2d)
                        else None
                    ),
                    projected_release_center_uv=(
                        projection.tcp_points_2d[
                            int(anchor_schedule["release_frame"])
                        ]
                        if anchor_schedule.get("release_frame") is not None
                        and 0 <= int(anchor_schedule["release_frame"])
                        < len(projection.tcp_points_2d)
                        else None
                    ),
                    reference_placement_proposals_by_label={
                        label: by_camera.get(camera_name, {})
                        for label, by_camera in (
                            robointer_reference_placement_proposals.items()
                        )
                        if by_camera.get(camera_name)
                    },
                    logger=self.logger,
                    recovery_options=self._recovery_options(),
                )
            )
            finish(f"temporal_target_validation_{camera_name}")
            instances_by_camera[camera_name] = view_instances
            validation = dict(
                view_temporal.motion_policy.get(
                    "manipulated_object_validation"
                ) or {}
            )
            return {
                "camera_name": camera_name,
                "images": view_images,
                "instances": view_instances,
                "projection": projection,
                "anchor_schedule": anchor_schedule,
                "robot_track": view_robot_track,
                "temporal_analysis": view_temporal,
                "recovery": view_recovery,
                "validation": validation,
            }

        def attempt_quality(attempt: Mapping[str, Any]) -> tuple[int, int, int]:
            validation = attempt.get("validation") or {}
            recovery = attempt.get("recovery") or {}
            return (
                int(validation.get("status") == "verified"),
                int(recovery.get("direct_frames_after") or 0),
                int(recovery.get("interaction_frames") or 0),
            )

        primary_instances = list(instances_by_camera[primary_name])
        try:
            initial_name = primary_name
            initial_attempt = analyse_fixed_view(initial_name)
            target_attempts[initial_name] = initial_attempt
            if initial_attempt["validation"].get("status") != "verified":
                alternate_attempt = analyse_fixed_view(secondary_name)
                target_attempts[secondary_name] = alternate_attempt
                selected_attempt = max(
                    target_attempts.values(), key=attempt_quality,
                )
                primary_name = str(selected_attempt["camera_name"])
                secondary_name = (
                    "ext2_cam" if primary_name == "ext1_cam" else "ext1_cam"
                )
                if primary_name != initial_name:
                    self.logger.info(
                        "DROID target-validation view fallback selected %s "
                        "over %s: %s > %s",
                        primary_name,
                        initial_name,
                        attempt_quality(selected_attempt),
                        attempt_quality(initial_attempt),
                    )
            else:
                selected_attempt = initial_attempt

            primary_images = selected_attempt["images"]
            primary_instances = selected_attempt["instances"]
            franka_projection = selected_attempt["projection"]
            target_anchor_schedule = selected_attempt["anchor_schedule"]
            robot_track = selected_attempt["robot_track"]
            temporal_analysis = selected_attempt["temporal_analysis"]
            recovery_diagnostics = selected_attempt["recovery"]
            eef_points_2d = franka_projection.tcp_points_2d
            eef_visible = franka_projection.visible
            target_wrist_coverage = max((
                _instance_coverage(instance, n_frames)
                for instance in wrist_instances
                if _semantic_match(instance.label, requested_target)
            ), default=0.0)
            temporal_analysis.motion_policy.update({
                "dataset": "droid",
                "object_mask_mode": "sam31_every_frame",
                "metric_geometry_provider": "droid_gt_depth_multiview",
                "primary_fixed_camera": primary_name,
                "secondary_fixed_camera": secondary_name,
                "fixed_view_target_validation_attempts": {
                    name: {
                        "validation_status": attempt["validation"].get(
                            "status"
                        ),
                        "validation_reason": attempt["validation"].get(
                            "reason"
                        ),
                        "recovery_accepted": bool(
                            attempt["recovery"].get("accepted", False)
                        ),
                        "direct_frames_after": int(
                            attempt["recovery"].get("direct_frames_after") or 0
                        ),
                        "interaction_frames": int(
                            attempt["recovery"].get("interaction_frames") or 0
                        ),
                    }
                    for name, attempt in target_attempts.items()
                },
                "wrist_auxiliary": {
                    "role": "moving_rgb_auxiliary",
                    "metric_geometry_enabled": False,
                    "static_cam_to_base_forbidden": True,
                    "tracking_source": wrist_source,
                    "requested_target_direct_coverage": round(
                        target_wrist_coverage, 4
                    ),
                    "direct_visible_frame_indices": list(
                        wrist_target_frames
                    ),
                    "fixed_view_recovery_keyframe_indices": list(
                        wrist_recovery_frames
                    ),
                    "used_for": [
                        "semantic_visibility_audit",
                        "fixed_view_recovery_keyframe_schedule",
                    ],
                    "not_used_for": [
                        "base_frame_geometry", "metric_motion_magnitude",
                    ],
                },
                "direct_mask_schedule": {
                    "operated_target": "sam31_every_5hz_frame",
                    "static_context": "sam31_keyframes_plus_temporal_consistency",
                    "static_context_frame_indices": list(
                        static_context_frames
                    ),
                    "static_context_direct_frame_budget": int(
                        self.config.detection.droid_static_context_direct_frames
                    ),
                },
                "fixed_camera_target_anchor": {
                    key: value
                    for key, value in target_anchor_schedule.items()
                    if key != "points_2d"
                },
                "pixel_interaction_point": {
                    "source": "official_franka_hand_tcp_projection",
                    "flange_to_tcp_m": float(
                        franka_projection.provenance["flange_to_tcp_m"]
                    ),
                    "metric_eef_trajectory_modified": False,
                },
                "droid_instruction_parse": {
                    "status": parsed.status,
                    "primary_target": parsed.primary_target,
                    "operated_targets": list(parsed.operated_targets),
                    "resolved_operated_labels": list(requested_targets),
                    "instruction_operated_candidates": list(
                        instruction_operated_candidates
                    ),
                    "operated_label_authority": (
                        "droid_object_list.interaction_object"
                    ),
                    "ignored_unverified_instruction_targets": [
                        label for label in instruction_operated_candidates
                        if label not in requested_targets
                    ],
                    "references": list(parsed.references),
                    "action_clauses": list(parsed.action_clauses),
                    "contract_labels": list(contract_labels),
                    "visual_prompt_aliases": dict(prompt_aliases),
                    "canonicalized_prompt_alias_instances_by_camera": dict(
                        prompt_alias_instance_rewrites
                    ),
                },
                "droid_object_list_contract": _object_list_payload(object_info),
                "metric_box_target_recovery": metric_box_target_recovery,
            })
        except Exception as exc:
            self.logger.exception("DROID temporal target validation failed")
            notify_gpu_complete()
            return self._rejected_output(
                episode,
                [f"temporal_target_validation_failed:{type(exc).__name__}"],
                stage="temporal_object_tracking",
                prompts=prompts,
                target=requested_target,
                preflight=preflight,
                performance={"stage_seconds": stage_seconds},
                instances=primary_instances,
            )

        # Associate fixed views in base coordinates and fuse their direct GT
        # point clouds before inserting any independently validated wrist RGB-D
        # observations into otherwise missing target frames.
        try:
            instance_union = build_fixed_view_instance_union(
                primary_instances,
                instances_by_camera[secondary_name],
                primary_camera=cameras[primary_name],
                secondary_camera=cameras[secondary_name],
                n_frames=n_frames,
            )
        except Exception:
            notify_gpu_complete()
            raise
        # A sparse context query can return the already-verified operated part
        # for a required assembly reference (for example, ``silver toaster``
        # -> its lever).  The collision may emerge only after the two fixed
        # views are associated, so audit the canonical union once, quarantine
        # the duplicate in both views, and re-query the required parent.  A
        # valid parent may contain the part, but must be >2.25x larger with IoU
        # <=0.45; near-identical masks remain rejected by the recovery helper.
        post_union_reference_recovery: dict[str, Any] = {
            "status": "not_applied",
            "duplicate_instance_ids": [],
            "duplicate_labels": [],
            "missing_labels_before": [],
            "missing_labels_after": [],
            "views": {},
        }
        duplicate_reference_ids = _required_reference_target_duplicate_ids(
            contract_labels,
            instance_union.instances,
            requested_target,
            episode.instruction,
        )
        missing_reference_labels = _missing_required_instruction_references(
            contract_labels,
            instance_union.instances,
            requested_target,
            episode.instruction,
        )
        post_union_reference_recovery["missing_labels_before"] = list(
            missing_reference_labels
        )
        target_validation_status = str(
            temporal_analysis.motion_policy.get(
                "manipulated_object_validation", {}
            ).get("status", "")
        )
        prior_reference_diagnostics = temporal_analysis.motion_policy.get(
            "manipulated_object_recovery", {}
        ).get("instruction_reference_recovery", {})
        primary_reference_attempted = bool(
            isinstance(prior_reference_diagnostics, Mapping)
            and prior_reference_diagnostics.get("attempted")
        )
        recover_missing_in_other_view = bool(
            missing_reference_labels
            and target_validation_status == "verified"
        )
        if duplicate_reference_ids or recover_missing_in_other_view:
            duplicate_labels = sorted({
                str(instance.label)
                for instance in instance_union.instances
                if str(instance.instance_id) in set(duplicate_reference_ids)
            })
            duplicate_normalized = {
                value.casefold() for value in duplicate_labels
            }
            post_union_reference_recovery.update({
                "status": "attempted",
                "duplicate_instance_ids": duplicate_reference_ids,
                "duplicate_labels": duplicate_labels,
                "policy": (
                    "canonical_fixed_union_task_reference_requery_with_"
                    "independent_gt_view_support"
                ),
                "target_validation_status": target_validation_status,
                "primary_reference_attempted": primary_reference_attempted,
            })
            try:
                recovery_options = self._recovery_options()
                instances_by_camera[primary_name] = list(primary_instances)
                # The primary view has already run the regular task-reference
                # recovery.  For an ordinary missing reference, query only the
                # other fixed view: this closes a real viewpoint blind spot
                # without doubling the common-case SAM workload.  A target-
                # duplicate parent remains the exceptional case where both
                # views must discard the contaminated identity and re-query.
                recovery_views = (
                    ("ext1_cam", "ext2_cam")
                    if duplicate_reference_ids or not primary_reference_attempted
                    else (secondary_name,)
                )
                recovery_expected_labels = (
                    contract_labels
                    if duplicate_reference_ids
                    else tuple(missing_reference_labels)
                )
                post_union_reference_recovery["queried_views"] = list(
                    recovery_views
                )
                for camera_name in recovery_views:
                    without_duplicates = [
                        instance
                        for instance in instances_by_camera[camera_name]
                        if str(instance.label).casefold()
                        not in duplicate_normalized
                    ]
                    recovered, diagnostics, changed = (
                        recover_required_instruction_references(
                            self.logger,
                            self.segmentation_client,
                            images_by_camera[camera_name],
                            without_duplicates,
                            recovery_expected_labels,
                            requested_target,
                            episode.instruction,
                            robot_masks=franka_projections[
                                camera_name
                            ].hand_masks,
                            projected_grasp_center_uv=(
                                franka_projections[camera_name].tcp_points_2d[
                                    int(target_anchor_schedules[camera_name][
                                        "grasp_frame"
                                    ])
                                ]
                                if target_anchor_schedules[camera_name].get(
                                    "grasp_frame"
                                ) is not None
                                and 0 <= int(
                                    target_anchor_schedules[camera_name][
                                        "grasp_frame"
                                    ]
                                ) < len(franka_projections[
                                    camera_name
                                ].tcp_points_2d)
                                else None
                            ),
                            projected_release_center_uv=(
                                franka_projections[camera_name].tcp_points_2d[
                                    int(target_anchor_schedules[camera_name][
                                        "release_frame"
                                    ])
                                ]
                                if target_anchor_schedules[camera_name].get(
                                    "release_frame"
                                ) is not None
                                and 0 <= int(
                                    target_anchor_schedules[camera_name][
                                        "release_frame"
                                    ]
                                ) < len(franka_projections[
                                    camera_name
                                ].tcp_points_2d)
                                else None
                            ),
                            placement_proposal_boxes_by_label={
                                label: by_camera.get(camera_name, {})
                                for label, by_camera in (
                                    robointer_reference_placement_proposals.items()
                                )
                                if by_camera.get(camera_name)
                            },
                            enabled=bool(recovery_options["enabled"]),
                            max_frames=int(recovery_options["max_frames"]),
                            box_threshold=float(
                                recovery_options["box_threshold"]
                            ),
                            text_threshold=float(
                                recovery_options["text_threshold"]
                            ),
                            batch_items=int(recovery_options["batch_items"]),
                        )
                    )
                    instances_by_camera[camera_name] = recovered
                    post_union_reference_recovery["views"][camera_name] = {
                        **diagnostics,
                        "forced_duplicate_labels_removed": duplicate_labels,
                        "changed": bool(changed),
                    }
                primary_instances = list(
                    instances_by_camera[primary_name]
                )
                instance_union = build_fixed_view_instance_union(
                    primary_instances,
                    instances_by_camera[secondary_name],
                    primary_camera=cameras[primary_name],
                    secondary_camera=cameras[secondary_name],
                    n_frames=n_frames,
                )
                post_union_reference_recovery["missing_labels_after"] = (
                    _missing_required_instruction_references(
                        contract_labels,
                        instance_union.instances,
                        requested_target,
                        episode.instruction,
                    )
                )
                post_union_reference_recovery["status"] = "completed"
            except Exception as exc:
                self.logger.exception(
                    "DROID post-union reference recovery degraded safely"
                )
                post_union_reference_recovery.update({
                    "status": "rejected",
                    "error": f"{type(exc).__name__}: {exc}",
                })
        elif missing_reference_labels:
            post_union_reference_recovery.update({
                "status": "not_applied",
                "reason": "operated_target_not_verified",
                "target_validation_status": target_validation_status,
                "missing_labels_after": list(missing_reference_labels),
            })
        temporal_analysis.motion_policy[
            "post_union_instruction_reference_recovery"
        ] = post_union_reference_recovery
        finish("post_union_instruction_reference_recovery")
        notify_gpu_complete()
        _augment_temporal_multiview_visibility(
            temporal_analysis,
            instance_union,
            secondary_camera_name=secondary_name,
            n_frames=n_frames,
        )
        geometry = build_fused_frame_geometry(
            instance_union,
            cameras=cameras,
            n_frames=n_frames,
        )
        selected_instance_ids = list(
            temporal_analysis.motion_policy.get(
                "manipulated_object_validation", {}
            ).get("selected_instance_ids") or ()
        )
        manipulated_instance_id = next((
            instance_id for instance_id in selected_instance_ids
            if instance_id in geometry.frame_geometry
        ), None)
        if manipulated_instance_id is None:
            manipulated_instance_id = next((
                instance.instance_id for instance in instance_union.instances
                if _semantic_match(instance.label, requested_target)
                and instance.instance_id in geometry.frame_geometry
            ), None)
        # Primary-view temporal analysis cannot provide ``state_frozen`` for
        # an object seen only by the other fixed camera.  Complete such DROID
        # context only from a strict, globally distributed direct RGB-D
        # consensus.  Explicitly operated and articulated identities remain
        # excluded from this stationary domain rule.
        operated_instance_ids = set(str(value) for value in [
            *selected_instance_ids,
            *getattr(temporal_analysis, "manipulated_objects", ()),
            manipulated_instance_id,
        ] if value is not None)
        stationary_context_reports: dict[str, Any] = {}
        for instance in instance_union.instances:
            instance_id = str(instance.instance_id)
            identity_flags = set(instance.identity_flags or ())
            temporal_evidence = getattr(
                temporal_analysis, "objects", {}
            ).get(instance_id)
            if (
                instance_id in operated_instance_ids
                or any("articulated" in str(flag) for flag in identity_flags)
            ):
                stationary_context_reports[instance_id] = {
                    "status": "not_applicable",
                    "reason": (
                        "operated_object"
                        if instance_id in operated_instance_ids
                        else "articulated_identity"
                    ),
                    "mask_pixels_synthesized": False,
                    "metric_geometry_inferred": False,
                }
                continue
            robot_occluded_direct_frames = [
                int(state.get("frame_idx", frame_idx))
                for frame_idx, state in enumerate(
                    getattr(temporal_evidence, "temporal_states", ()) or ()
                )
                if bool(state.get("robot_occluded", False))
            ]
            completed, context_report = (
                complete_droid_stationary_context_geometry(
                    geometry.frame_geometry[instance_id],
                    motion_state=getattr(
                        temporal_evidence, "motion_state", "unknown"
                    ),
                    excluded_direct_frame_indices=(
                        robot_occluded_direct_frames
                    ),
                )
            )
            geometry.frame_geometry[instance_id] = completed
            stationary_context_reports[instance_id] = context_report
            diagnostic = geometry.per_instance_diagnostics.setdefault(
                instance_id, {}
            )
            diagnostic["stationary_context_completion"] = context_report
            diagnostic["valid_frames"] = sum(
                item.valid for item in completed
            )
            diagnostic["droid_static_context_consensus_frames"] = sum(
                item.source == "droid_static_context_metric_consensus"
                for item in completed
            )
        preflight["stationary_context_geometry"] = {
            "policy": "strict_nonoperated_direct_rgbd_consensus",
            "instances": stationary_context_reports,
            "mask_pixels_synthesized": False,
        }
        temporal_analysis.motion_policy["stationary_context_geometry"] = (
            preflight["stationary_context_geometry"]
        )
        wrist_direct_visibility = _augment_temporal_wrist_visibility(
            temporal_analysis,
            manipulated_instance_id=manipulated_instance_id,
            wrist_instances=wrist_instances,
            requested_target=requested_target,
            n_frames=n_frames,
        )
        reviewed_wrist_carry_identity = (
            _reviewed_target_identity_for_wrist_carry(
                metric_box_target_recovery,
                reviewed_mask_fast_path,
                minimum_candidate_frames=minimum_reviewed_frames,
            )
        )
        wrist_merge_diagnostics: dict[str, Any] = {
            "policy": "not_applied",
            "endpoint_verified": False,
            "reason": "manipulated_instance_not_resolved",
        }
        destination_report: dict[str, Any] = {
            "status": "not_required",
            "relation": None,
        }
        if manipulated_instance_id is not None:
            merged, wrist_merge_diagnostics = merge_wrist_target_geometry(
                geometry.frame_geometry[manipulated_instance_id],
                wrist_target_geometry,
                grasp_frame=target_anchor_schedule.get("grasp_frame"),
                release_frame=target_anchor_schedule.get("release_frame"),
            )
            rigid_grasp_report: dict[str, Any] = {
                "status": "not_applicable",
                "reason": "operated_target_not_free_rigid",
            }
            pregrasp_stationary_report: dict[str, Any] = {
                "status": "not_applicable",
                "reason": "operated_target_not_free_rigid",
            }
            metric_acquisition_report: dict[str, Any] = {
                "status": "not_applicable",
                "reason": "operated_target_not_free_rigid",
            }
            metric_wrist_carry_report: dict[str, Any] = {
                "status": "not_applicable",
                "reason": "operated_target_not_free_rigid",
            }
            if classify_manipulation_action(
                requested_target, episode.instruction,
            ) == "free_rigid":
                merged, pregrasp_stationary_report = (
                    complete_droid_pregrasp_stationary_occlusion_geometry(
                        merged,
                        grasp_frame=target_anchor_schedule.get(
                            "grasp_frame"
                        ),
                    )
                )
                merged, rigid_grasp_report = (
                    complete_droid_rigid_grasp_geometry(
                        merged,
                        eef_positions_base=eef_positions,
                        eef_quaternions_wxyz=eef_quaternions,
                        grasp_frame=target_anchor_schedule.get("grasp_frame"),
                        release_frame=target_anchor_schedule.get(
                            "release_frame"
                        ),
                    )
                )
                if metric_box_target_recovery.get("status") == "passed":
                    merged, metric_acquisition_report = (
                        complete_droid_metric_grasp_acquisition_geometry(
                            merged,
                            wrist_target_geometry,
                            eef_positions_base=eef_positions,
                            eef_quaternions_wxyz=eef_quaternions,
                            grasp_frame=target_anchor_schedule.get(
                                "grasp_frame"
                            ),
                            release_frame=target_anchor_schedule.get(
                                "release_frame"
                            ),
                            validated_fixed_frame_indices=(
                                metric_box_target_recovery.get(
                                    "accepted_frame_indices", ()
                                )
                            ),
                        )
                    )
                merged, metric_wrist_carry_report = (
                    complete_droid_metric_wrist_carry_geometry(
                        merged,
                        wrist_target_geometry,
                        eef_positions_base=eef_positions,
                        eef_quaternions_wxyz=eef_quaternions,
                        grasp_frame=target_anchor_schedule.get(
                            "grasp_frame"
                        ),
                        release_frame=target_anchor_schedule.get(
                            "release_frame"
                        ),
                        cross_view_validation=wrist_merge_diagnostics.get(
                            "cross_view_validation", {}
                        ),
                        wrist_mask_boxes_xyxy=wrist_geometry_diagnostics.get(
                            "direct_mask_boxes_xyxy", {}
                        ),
                        wrist_intrinsics=(
                            wrist_camera.K if wrist_camera is not None else None
                        ),
                        eef_from_wrist=wrist_hand_eye.eef_from_wrist,
                        # Some valid DROID actions (for example pouring) end
                        # while the rigid object is still held.  The carry
                        # validator may complete that closed interval, but it
                        # must not invent a release or placement endpoint.
                        allow_open_ended_hold=bool(
                            target_anchor_schedule.get("grasp_frame")
                            is not None
                            and target_anchor_schedule.get("release_frame")
                            is None
                        ),
                        allow_model_only_mask_reprojection_identity=bool(
                            str(object_info.interaction_object_matched).lower()
                            == "exact"
                            and wrist_direct_visibility.get("status")
                            == "verified"
                            and len(wrist_direct_visibility.get(
                                "candidate_tracks", ()
                            )) == 1
                            and int((wrist_direct_visibility.get(
                                "candidate_tracks", [{}]
                            )[0]).get("direct_frames") or 0)
                            >= int(wrist_direct_visibility.get(
                                "minimum_direct_frames", 3
                            ))
                            and float((wrist_direct_visibility.get(
                                "candidate_tracks", [{}]
                            )[0]).get("semantic_confidence") or 0.0) >= 0.75
                            and all(
                                int((metric_box_target_recovery.get(
                                    "direct_frames_before", {}
                                ) or {}).get(camera, 0)) >= 4
                                for camera in ("ext1_cam", "ext2_cam")
                            )
                            and (
                                temporal_analysis.motion_policy.get(
                                    "manipulated_object_validation", {}
                                ).get("status") == "verified"
                            )
                        ),
                        allow_authoritative_mask_reprojection_identity=bool(
                            str(
                                object_info.interaction_object_matched
                            ).lower() == "exact"
                            and wrist_direct_visibility.get("status")
                            == "verified"
                            and (
                                reviewed_wrist_carry_identity.get("status")
                                == "verified"
                                or any(
                                    "robointer_human_reviewed_sam2_mask"
                                    in sources
                                    for sources in (
                                        metric_box_target_recovery.get(
                                            "accepted_segmentation_sources_by_camera"
                                        ) or {}
                                    ).values()
                                )
                            )
                        ),
                    )
                )
                if metric_wrist_carry_report.get("status") == "passed":
                    # The carry model independently verifies these direct
                    # wrist masks via fixed RGB-D identity plus the unchanged
                    # 8 px CAD reprojection gate.  Their validity does not
                    # depend on observing a later placement endpoint.
                    validated_wrist_frames = set(
                        wrist_merge_diagnostics.get(
                            "validated_wrist_frame_indices", ()
                        )
                    )
                    validated_wrist_frames.update(
                        metric_wrist_carry_report.get(
                            "held_wrist_inlier_indices", ()
                        )
                    )
                    wrist_merge_diagnostics[
                        "validated_wrist_frame_indices"
                    ] = sorted(int(value) for value in validated_wrist_frames)
            selected_release = target_anchor_schedule.get("release_frame")
            later_grasps = sorted(
                int(item["grasp_frame"])
                for item in target_anchor_schedule.get(
                    "closure_intervals", ()
                )
                if selected_release is not None
                and item.get("grasp_frame") is not None
                and int(item["grasp_frame"]) > int(selected_release)
            )
            merged, release_transition_report = (
                complete_droid_bracketed_release_transition_geometry(
                    merged,
                    release_frame=selected_release,
                    next_grasp_frame=(later_grasps[0] if later_grasps else None),
                )
            )
            wrist_merge_diagnostics["rigid_grasp_completion"] = (
                rigid_grasp_report
            )
            wrist_merge_diagnostics[
                "pregrasp_stationary_occlusion_completion"
            ] = pregrasp_stationary_report
            wrist_merge_diagnostics["metric_grasp_acquisition_completion"] = (
                metric_acquisition_report
            )
            wrist_merge_diagnostics["metric_wrist_carry_completion"] = (
                metric_wrist_carry_report
            )
            wrist_merge_diagnostics[
                "reviewed_target_identity_for_wrist_carry"
            ] = reviewed_wrist_carry_identity
            wrist_merge_diagnostics[
                "metric_release_transition_completion"
            ] = release_transition_report
            geometry.frame_geometry[manipulated_instance_id] = merged
            metric_grasp_target_validation = _promote_droid_metric_grasp_target(
                temporal_analysis,
                manipulated_instance_id=manipulated_instance_id,
                requested_target=requested_target,
                authoritative_target_identity=bool(
                    str(object_info.interaction_object_matched).lower()
                    == "exact"
                ),
                metric_box_recovery=metric_box_target_recovery,
                acquisition_report=metric_acquisition_report,
                grasp_frame=target_anchor_schedule.get("grasp_frame"),
                release_frame=target_anchor_schedule.get("release_frame"),
            )
            wrist_merge_diagnostics["metric_grasp_target_validation"] = (
                metric_grasp_target_validation
            )
            metric_articulated_target_validation = (
                _promote_droid_metric_articulated_control_target(
                    temporal_analysis,
                    manipulated_instance_id=manipulated_instance_id,
                    requested_target=requested_target,
                    task_instruction=episode.instruction,
                    authoritative_target_identity=bool(
                        str(object_info.interaction_object_matched).lower()
                        == "exact"
                    ),
                    expected_object_labels=contract_labels,
                    instances=instance_union.instances,
                    metric_box_recovery=metric_box_target_recovery,
                    wrist_merge=wrist_merge_diagnostics,
                    grasp_frame=target_anchor_schedule.get("grasp_frame"),
                    release_frame=target_anchor_schedule.get("release_frame"),
                )
            )
            wrist_merge_diagnostics[
                "metric_articulated_target_validation"
            ] = metric_articulated_target_validation
            if (
                metric_grasp_target_validation.get("status") == "verified"
                or metric_articulated_target_validation.get("status")
                == "verified"
            ):
                recovery_diagnostics.update(dict(
                    temporal_analysis.motion_policy.get(
                        "manipulated_object_recovery", {}
                    )
                ))
            source_references = _target_scoped_source_contract(
                requested_target,
                parsed.action_clauses,
            )
            source_report = _named_source_grasp_consistency(
                grasp_center=metric_acquisition_report.get(
                    "grasp_center_base"
                ),
                grasp_frame=target_anchor_schedule.get("grasp_frame"),
                reference_labels=source_references,
                requested_target=requested_target,
                instances=instance_union.instances,
                frame_geometry=geometry.frame_geometry,
            )
            wrist_merge_diagnostics["named_source_consistency"] = (
                source_report
            )
            acquisition_occlusion = (
                _mark_metric_grasp_acquisition_occlusion(
                    temporal_analysis,
                    manipulated_instance_id=manipulated_instance_id,
                    merged_geometry=merged,
                    metric_target_validation=metric_grasp_target_validation,
                    acquisition_report=metric_acquisition_report,
                    source_report=source_report,
                    grasp_frame=target_anchor_schedule.get("grasp_frame"),
                    release_frame=target_anchor_schedule.get("release_frame"),
                )
            )
            wrist_merge_diagnostics[
                "metric_grasp_acquisition_occlusion"
            ] = acquisition_occlusion
            destination_references, destination_relation = (
                _target_scoped_destination_contract(
                    requested_target,
                    parsed.action_clauses,
                    allow_generic_clause_target=bool(
                        str(object_info.interaction_object_matched).lower()
                        == "exact"
                    ),
                    visual_support_surface_name=(
                        object_info.support_surface_name
                    ),
                )
            )
            destination_endpoint_center = wrist_merge_diagnostics.get(
                "endpoint_center_base"
            )
            destination_maximum_gap_m = 0.06
            endpoint_completion_center = None
            endpoint_completion_uncertainty = None
            endpoint_prediction_source = None
            direct_fixed_endpoint_report = (
                _direct_fixed_postrelease_endpoint(
                    merged,
                    release_frame=target_anchor_schedule.get(
                        "release_frame"
                    ),
                )
            )
            wrist_merge_diagnostics[
                "direct_fixed_postrelease_endpoint"
            ] = direct_fixed_endpoint_report
            if direct_fixed_endpoint_report.get("status") == "passed":
                destination_endpoint_center = direct_fixed_endpoint_report.get(
                    "endpoint_center_base"
                )
                endpoint_completion_center = destination_endpoint_center
                endpoint_completion_uncertainty = (
                    direct_fixed_endpoint_report.get(
                        "endpoint_uncertainty_m"
                    )
                )
                endpoint_prediction_source = (
                    "direct_fixed_gt_depth_postrelease_consensus"
                )
                destination_maximum_gap_m = (
                    MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
                )
                merged, direct_fixed_tail_report = (
                    _complete_direct_fixed_postrelease_tail_geometry(
                        merged,
                        endpoint_report=direct_fixed_endpoint_report,
                    )
                )
                direct_fixed_tail_visibility = (
                    _mark_direct_fixed_postrelease_tail_visibility(
                        temporal_analysis,
                        manipulated_instance_id=manipulated_instance_id,
                        completion_report=direct_fixed_tail_report,
                    )
                )
                wrist_merge_diagnostics.update({
                    "direct_fixed_postrelease_tail": (
                        direct_fixed_tail_report
                    ),
                    "direct_fixed_postrelease_tail_visibility": (
                        direct_fixed_tail_visibility
                    ),
                    "endpoint_verified": bool(
                        direct_fixed_tail_report.get("status")
                        in {"passed", "validated_no_fill"}
                        and direct_fixed_tail_visibility.get("status")
                        in {"verified", "validated_no_fill"}
                    ),
                    "endpoint_validation_mode": (
                        "stable_late_direct_fixed_rgbd_short_tail"
                    ),
                })
            elif metric_wrist_carry_report.get("status") == "passed":
                destination_endpoint_center = metric_wrist_carry_report.get(
                    "release_center_base"
                )
                endpoint_completion_center = destination_endpoint_center
                endpoint_completion_uncertainty = (
                    metric_wrist_carry_report.get(
                        "validation_uncertainty_p95_m"
                    )
                )
                endpoint_prediction_source = (
                    "validated_metric_wrist_rigid_carry"
                )
                # A model-predicted release endpoint receives the same 3.2 cm
                # bound as the wrist carry fit; the more permissive open-rim
                # destination diagnostic is reserved for direct endpoints.
                destination_maximum_gap_m = (
                    MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
                )
            elif (
                rigid_grasp_report.get("status")
                in {"passed", "validated_no_fill"}
                and rigid_grasp_report.get(
                    "release_prediction_within_metric_gate"
                ) is True
            ):
                # Fixed-view RGB-D anchors may robustly determine a constant
                # object-to-gripper transform even when their internal gap is
                # too one-sided to fill.  Use its release prediction only as a
                # proposal for an independent named-destination OBB check.
                destination_endpoint_center = rigid_grasp_report.get(
                    "release_center_base"
                )
                endpoint_completion_center = destination_endpoint_center
                endpoint_completion_uncertainty = rigid_grasp_report.get(
                    "release_prediction_uncertainty_m"
                )
                endpoint_prediction_source = (
                    "fixed_rgbd_leave_one_out_rigid_grasp"
                )
                destination_maximum_gap_m = (
                    MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
                )
            destination_report = _named_destination_endpoint_consistency(
                endpoint_center=destination_endpoint_center,
                reference_labels=destination_references,
                requested_target=requested_target,
                instances=instance_union.instances,
                frame_geometry=geometry.frame_geometry,
                task_instruction=episode.instruction,
                target_scoped_relation=destination_relation,
                relation_is_target_scoped=True,
                maximum_obb_gap_m=destination_maximum_gap_m,
            )
            wrist_merge_diagnostics["named_destination_consistency"] = (
                destination_report
            )
            merged, named_destination_endpoint_report = (
                complete_droid_named_destination_endpoint_geometry(
                    merged,
                    release_frame=target_anchor_schedule.get("release_frame"),
                    release_center_base=endpoint_completion_center,
                    validation_uncertainty_m=(
                        endpoint_completion_uncertainty
                    ),
                    destination_report=destination_report,
                )
            )
            named_destination_endpoint_report[
                "release_prediction_source"
            ] = endpoint_prediction_source
            wrist_merge_diagnostics[
                "metric_named_destination_endpoint"
            ] = named_destination_endpoint_report
            if named_destination_endpoint_report.get("status") in {
                "passed", "validated_no_fill",
            }:
                wrist_merge_diagnostics.update({
                    "endpoint_verified": True,
                    "endpoint_center_base": endpoint_completion_center,
                    "endpoint_validation_mode": (
                        f"{endpoint_prediction_source}+named_destination_obb"
                    ),
                })
                validated_wrist_frames = set(
                    wrist_merge_diagnostics.get(
                        "validated_wrist_frame_indices", ()
                ))
                validated_wrist_frames.update(
                    metric_wrist_carry_report.get(
                        "held_wrist_inlier_indices", ()
                    )
                )
                wrist_merge_diagnostics[
                    "validated_wrist_frame_indices"
                ] = sorted(int(value) for value in validated_wrist_frames)
            geometry.frame_geometry[manipulated_instance_id] = merged
            metric_wrist_destination_validation = (
                _promote_droid_metric_wrist_destination_target(
                    temporal_analysis,
                    manipulated_instance_id=manipulated_instance_id,
                    requested_target=requested_target,
                    authoritative_target_identity=bool(
                        str(object_info.interaction_object_matched).lower()
                        == "exact"
                    ),
                    wrist_carry_report=metric_wrist_carry_report,
                    destination_report=destination_report,
                    endpoint_report=named_destination_endpoint_report,
                    grasp_frame=target_anchor_schedule.get("grasp_frame"),
                    release_frame=target_anchor_schedule.get("release_frame"),
                )
            )
            wrist_merge_diagnostics[
                "metric_wrist_destination_target_validation"
            ] = metric_wrist_destination_validation
            if metric_wrist_destination_validation.get("status") == "verified":
                recovery_diagnostics.update(dict(
                    temporal_analysis.motion_policy.get(
                        "manipulated_object_recovery", {}
                    )
                ))
            wrist_merge_diagnostics["endpoint_verified"] = bool(
                wrist_merge_diagnostics.get("endpoint_verified")
                and destination_report.get("status") in {
                    "passed", "not_required",
                }
            )
            wrist_visibility = _mark_validated_wrist_observation_and_carry_gaps(
                temporal_analysis,
                manipulated_instance_id=manipulated_instance_id,
                merged_geometry=merged,
                wrist_geometry=wrist_target_geometry,
                grasp_frame=target_anchor_schedule.get("grasp_frame"),
                release_frame=(
                    n_frames
                    if metric_wrist_carry_report.get("open_ended_hold") is True
                    and metric_wrist_carry_report.get("status") == "passed"
                    else target_anchor_schedule.get("release_frame")
                ),
                cross_view_verified=bool(
                    wrist_merge_diagnostics.get(
                        "validated_wrist_frame_indices"
                    )
                ),
                validated_wrist_frame_indices=wrist_merge_diagnostics.get(
                    "validated_wrist_frame_indices", ()
                ),
            )
            wrist_merge_diagnostics["temporal_visibility"] = wrist_visibility
            wrist_merge_diagnostics["direct_wrist_visibility"] = dict(
                wrist_direct_visibility
            )
            named_occlusion = _mark_named_destination_occlusion(
                temporal_analysis,
                manipulated_instance_id=manipulated_instance_id,
                wrist_merge=wrist_merge_diagnostics,
                destination_report=destination_report,
            )
            wrist_merge_diagnostics["named_destination_occlusion"] = (
                named_occlusion
            )
            geometry.per_instance_diagnostics.setdefault(
                manipulated_instance_id, {}
            )["validated_wrist_geometry"] = {
                **wrist_geometry_diagnostics,
                "merge": wrist_merge_diagnostics,
            }
        wrist_cross_view_verified = bool(
            wrist_merge_diagnostics.get("validated_wrist_frame_indices")
        )
        wrist_metric_enabled = bool(
            wrist_hand_eye.publishable
            and wrist_geometry_diagnostics.get("valid_frames", 0) > 0
            and wrist_cross_view_verified
        )
        temporal_analysis.motion_policy["wrist_auxiliary"].update({
            "direct_visibility_completion_status": (
                wrist_direct_visibility.get("status")
            ),
            "direct_visibility_completed_primary_gaps": int(
                wrist_direct_visibility.get("primary_mask_gaps_completed", 0)
            ),
            "metric_geometry_enabled": wrist_metric_enabled,
            "same_target_cross_view_verified": wrist_cross_view_verified,
            "metric_inserted_frames": int(
                wrist_merge_diagnostics.get("inserted_frames") or 0
            ),
            "hand_eye_status": wrist_hand_eye.status,
            "metric_valid_frame_indices": list(
                wrist_geometry_diagnostics.get("valid_frame_indices") or ()
            ),
            "metric_endpoint_verified": bool(
                wrist_merge_diagnostics.get("endpoint_verified")
            ),
            "static_cam_to_base_forbidden": True,
            "used_for": [
                "semantic_visibility_audit",
                "fixed_view_recovery_keyframe_schedule",
                *(
                    ["validated_dynamic_base_frame_geometry"]
                    if wrist_metric_enabled else []
                ),
            ],
            "not_used_for": (
                [] if wrist_metric_enabled
                else ["base_frame_geometry", "metric_motion_magnitude"]
            ),
        })
        # Persist optional-lane evidence in preflight as well as successful
        # graph provenance so formal rejection artifacts remain diagnosable.
        preflight["wrist_hand_eye"] = wrist_hand_eye.diagnostics
        preflight["wrist_direct_visibility"] = wrist_direct_visibility
        preflight["wrist_metric_geometry"] = wrist_geometry_diagnostics
        preflight["wrist_metric_merge"] = wrist_merge_diagnostics
        finish("fixed_view_association_and_gt_fusion")

        seed_idx = choose_instance_seed_frame(
            instance_union.instances, references, n_frames
        )
        (
            _seed_objects,
            per_frame_masks,
            per_frame_scores,
            instance_labels,
            display_names,
        ) = instance_tracking_maps(instance_union.instances, seed_idx)
        identity = {
            instance.instance_id: {
                "confidence": instance.identity_confidence,
                "semantic_confidence": instance.semantic_confidence,
                "flags": list(instance.identity_flags),
                "reference_frame_indices": list(
                    instance.reference_frame_indices
                ),
                "first_visible_frame": instance.first_visible_frame,
                "last_visible_frame": instance.last_visible_frame,
                "display_index": instance.display_index,
                "instance_kind": instance.instance_kind,
                "aggregate_component_counts": list(
                    instance.aggregate_component_counts
                ),
                "recovery_diagnostics": dict(
                    instance.recovery_diagnostics
                ),
            }
            for instance in instance_union.instances
        }
        primary_camera = cameras[primary_name]
        per_frame_depth = primary_metric_depths(primary_camera, n_frames)
        alignment = DROIDMetricAlignment.from_camera(
            primary_camera,
            preflight=preflight,
            minimum_external_iou=float(
                manifest.get("min_gt_iou_quality") or 0.0
            ),
        )
        try:
            graph = build_hybrid_scene_graph(
                labels=[
                    instance.instance_id for instance in instance_union.instances
                ],
                requested_manipulated_object=requested_target,
                instance_labels=instance_labels,
                display_names=display_names,
                instance_identity=identity,
                per_frame_masks=per_frame_masks,
                per_frame_mask_scores=per_frame_scores,
                per_frame_depth=per_frame_depth,
                intrinsics=primary_camera.K,
                alignment=alignment,
                seed_object_metrics={},
                eef_positions=eef_positions,
                eef_quaternions=eef_quaternions,
                gripper_states=gripper_states,
                support_surface_name=(
                    object_info.support_surface_name
                    or _support_surface(prompts)
                ),
                task_instruction=episode.instruction,
                expected_object_labels=contract_labels,
                tracking_source=(
                    f"sam31_every_frame:{primary_name}+{secondary_name}"
                ),
                reference_frame_indices=references,
                dynamic_full_geometry_frame_indices=(),
                max_full_geometry_references=None,
                temporal_analysis=temporal_analysis,
                dataset_name="droid",
                allow_image_space_relation_fallback=False,
                precomputed_frame_geometry=geometry.frame_geometry,
                metric_geometry_contract=(
                    "two_fixed_external_gt_depth_cam_to_base;"
                    "moving_wrist_rgbd_only_after_episode_hand_eye_and_"
                    "same_target_fixed_wrist_rgbd_cross_view_validation"
                ),
            )
            payload = graph.to_dict()
            carry_visibility = _apply_direct_wrist_bracketed_carry_visibility(
                payload,
                manipulated_instance_id=manipulated_instance_id,
                wrist_visibility=wrist_direct_visibility,
                grasp_frame=target_anchor_schedule.get("grasp_frame"),
                release_frame=target_anchor_schedule.get("release_frame"),
            )
            wrist_merge_diagnostics[
                "direct_wrist_bracketed_carry_visibility"
            ] = carry_visibility
            preflight[
                "direct_wrist_bracketed_carry_visibility"
            ] = carry_visibility
            stationary_visibility = (
                _apply_pregrasp_stationary_occlusion_visibility(
                    payload,
                    manipulated_instance_id=manipulated_instance_id,
                    completion_report=wrist_merge_diagnostics.get(
                        "pregrasp_stationary_occlusion_completion"
                    ) or {},
                    grasp_frame=target_anchor_schedule.get("grasp_frame"),
                )
            )
            wrist_merge_diagnostics[
                "pregrasp_stationary_occlusion_visibility"
            ] = stationary_visibility
            preflight[
                "pregrasp_stationary_occlusion_visibility"
            ] = stationary_visibility
            destination_relation = _apply_validated_named_destination_relation(
                payload,
                manipulated_instance_id=manipulated_instance_id,
                wrist_merge=wrist_merge_diagnostics,
                destination_report=destination_report,
            )
            wrist_merge_diagnostics["named_destination_relation"] = (
                destination_relation
            )
            violations = validate_scene_graph_v3(
                payload,
                expected_frames=n_frames,
                require_metric=True,
                allow_rejection=True,
            )
            unsafe_endpoint_frames = _unsafe_post_release_endpoint_holds(
                payload,
                manipulated_instance_id=manipulated_instance_id,
                release_frame=target_anchor_schedule.get("release_frame"),
                endpoint_verified=bool(
                    wrist_merge_diagnostics.get("endpoint_verified")
                ),
                manipulation_action_class=classify_manipulation_action(
                    requested_target, episode.instruction,
                ),
                manipulated_label=requested_target,
            )
            if unsafe_endpoint_frames:
                violations.append(
                    "droid_post_release_endpoint_unobserved"
                )
                wrist_merge_diagnostics[
                    "unsafe_endpoint_hold_frame_indices"
                ] = unsafe_endpoint_frames
            if violations:
                raise ValueError(
                    "scene_graph_contract:" + ",".join(violations)
                )
        except Exception as exc:
            self.logger.exception("DROID metric scene graph construction failed")
            finish("scene_graph_v3")
            return self._rejected_output(
                episode,
                _scene_graph_exception_reasons(exc),
                stage="metric_scene_graph",
                prompts=prompts,
                target=requested_target,
                preflight=preflight,
                instances=instance_union.instances,
                motion_policy=temporal_analysis.motion_policy,
                performance={
                    "stage_seconds": stage_seconds,
                    "gpu_phase_seconds": round(
                        (gpu_completed_at or time.perf_counter()) - started, 4
                    ),
                    "cpu_tail_seconds": round(
                        time.perf_counter()
                        - (gpu_completed_at or time.perf_counter()), 4
                    ),
                    "total_seconds": round(time.perf_counter() - started, 4),
                },
            )
        finish("scene_graph_v3")

        payload.setdefault("annotation_policy", {}).update({
            "object_mask_mode": "sam31_every_frame",
            "metric_geometry_provider": "droid_gt_depth_multiview",
            "wrist_metric_geometry_enabled": wrist_metric_enabled,
            "operated_target_direct_mask_sources": (
                metric_box_target_recovery.get(
                    "accepted_segmentation_sources_by_camera", {}
                )
            ),
            "reviewed_target_masks_are_geometry": False,
            "reviewed_target_masks_require_gt_depth_metric_gates": True,
        })
        payload.setdefault("calibration", {}).update({
            "source": "official_droid_fixed_camera_depth_verified",
            "minimum_external_gt_iou": manifest.get("min_gt_iou_quality"),
            "dual_view_gripper_depth_validation": manifest.get(
                "extrinsic_validation"
            ),
            "runtime_preflight_passed": True,
            "wrist_hand_eye": wrist_hand_eye.diagnostics,
        })
        payload["provenance"] = {
            "metric_geometry_provider": "droid_gt_depth_multiview",
            "primary_camera": primary_name,
            "secondary_camera": secondary_name,
            "camera_roles": manifest.get("camera_roles"),
            "fixed_camera_serials": {
                name: cameras[name].serial for name in cameras
            },
            "fixed_view_association": geometry.association,
            "metric_geometry_diagnostics": geometry.per_instance_diagnostics,
            "wrist_hand_eye": wrist_hand_eye.diagnostics,
            "wrist_metric_geometry": wrist_geometry_diagnostics,
            "wrist_metric_merge": wrist_merge_diagnostics,
            "wrist_auxiliary": temporal_analysis.motion_policy.get(
                "wrist_auxiliary"
            ),
            "preflight": preflight,
            "robot_occluder": {
                "source": robot_track.source,
                "coverage": round(float(robot_track.coverage), 4),
                "degraded": bool(robot_track.degraded),
                "diagnostics": dict(robot_track.diagnostics),
            },
            "segmentation_backend": segmentation_backend_provenance(
                self.segmentation_client
            ),
            "tracking_sources": {
                **tracking_sources,
                "wrist_cam": wrist_source,
            },
            "target_recovery": recovery_diagnostics,
            "metric_box_target_recovery": metric_box_target_recovery,
            "eef_projection": {
                "source": (
                    "authoritative_base_state_plus_franka_cad_to_fixed_camera"
                ),
                "visible_frames": int(eef_visible.sum()),
                "total_frames": n_frames,
                "cad": dict(franka_projection.provenance),
                "absolute_calibration_preflight": visual_calibration,
            },
            "fixed_camera_target_anchor": {
                key: value
                for key, value in target_anchor_schedule.items()
                if key != "points_2d"
            },
            "instruction_prompt_aliases": dict(prompt_aliases),
            "object_list_contract": _object_list_payload(object_info),
        }

        graph_success = payload.get("success") is True
        cache = None
        if graph_success:
            height, width = np.asarray(primary_images[0]).shape[:2]
            primary_cache = _pack_instances(
                instance_union.instances,
                n_frames=n_frames,
                height=height,
                width=width,
            )
            cache = dict(primary_cache)
            cache["primary_camera"] = np.asarray(primary_name)
            for camera_name, instances in [
                ("ext1_cam", instances_by_camera["ext1_cam"]),
                ("ext2_cam", instances_by_camera["ext2_cam"]),
                ("wrist_cam", wrist_instances),
            ]:
                packed = _pack_instances(
                    instances,
                    n_frames=n_frames,
                    height=height,
                    width=width,
                )
                for key, value in packed.items():
                    cache[f"{camera_name}_{key}"] = value

        canonical_gripper = episode.get_canonical_gripper_state()
        output = {
            "success": graph_success,
            "dataset": "droid",
            "episode_idx": episode.episode_idx,
            "episode_id": manifest.get("episode_id"),
            "source_episode_idx": manifest.get("source_episode_index"),
            "episode_path": manifest.get("episode_path"),
            "instruction": episode.instruction,
            "instruction_source": episode.metadata.get(
                "instruction_source", "verified_droid_manifest"
            ),
            "instruction_parse": {
                "status": parsed.status,
                "primary_target": parsed.primary_target,
                "operated_targets": list(parsed.operated_targets),
                "references": list(parsed.references),
                "objects": list(parsed.objects),
                "action_clauses": list(parsed.action_clauses),
                "resolved_operated_labels": list(requested_targets),
                "instruction_operated_candidates": list(
                    instruction_operated_candidates
                ),
                "operated_label_authority": (
                    "droid_object_list.interaction_object"
                ),
            },
            "interaction_target": requested_target,
            "object_list_contract": _object_list_payload(object_info),
            "n_frames": n_frames,
            "camera": FIXED_IMAGE_KEYS[primary_name],
            "camera_roles": manifest.get("camera_roles"),
            "text_prompts": prompts,
            "instruction_contract_labels": contract_labels,
            "instruction_prompt_aliases": prompt_aliases,
            "object_mask_mode": "sam31_every_frame",
            "metric_geometry_provider": "droid_gt_depth_multiview",
            "source_frame_mapping": _source_frame_mapping_payload(
                episode, manifest,
            ),
            "filtering": _production_filtering(payload),
            "preflight": preflight,
            "alignment_3d": {
                "R_cb": alignment.R_cb.tolist(),
                "t_cb": alignment.t_cb.tolist(),
                "scale": 1.0,
                "quality_status": "ok",
                "calibration_contract": alignment.calibration_contract,
                "quality_report": alignment.quality_report,
            },
            "robot_state": (
                {
                    **canonical_gripper.provenance(),
                    "raw_gripper_state": canonical_gripper.raw.tolist(),
                    "open_fraction": canonical_gripper.open_fraction.tolist(),
                    "closed_fraction": canonical_gripper.closed_fraction.tolist(),
                }
                if canonical_gripper is not None else None
            ),
            "objects": {},
            "scene_graph": None,
            "scene_graph_v3": payload,
            "static_3d": None,
            "dynamic_3d": None,
            "interaction_3d": None,
            "performance": {
                "stage_seconds": stage_seconds,
                "gpu_phase_seconds": round(
                    (gpu_completed_at or time.perf_counter()) - started, 4
                ),
                "cpu_tail_seconds": round(
                    time.perf_counter()
                    - (gpu_completed_at or time.perf_counter()), 4
                ),
                "total_seconds": round(time.perf_counter() - started, 4),
                "da3_calls": 0,
            },
            "timestamp": datetime.now().isoformat(),
        }
        if cache is not None:
            output["_mask_cache_payload"] = cache
        return output
