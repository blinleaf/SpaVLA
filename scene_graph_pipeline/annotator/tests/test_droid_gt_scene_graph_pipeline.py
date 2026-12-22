from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
from PIL import Image

from annotator.configs.pipeline_config import get_default_config
from annotator.datasets.droid.gt_loader import (
    DROIDFixedCamera,
    DROIDPreflightRejected,
)
from annotator.datasets.robointer.droid_evidence import (
    RoboInterDROIDEpisodeEvidence,
)
from annotator.datasets.unified_loader import EpisodeData, FrameData
from annotator.pipeline import annotate_episode as annotate_module
from annotator.pipeline.droid_gt_scene_graph import (
    _apply_wrist_metric_target_anchors,
    _apply_validated_named_destination_relation,
    DROIDGTSceneGraphPipeline,
    _canonicalize_prompt_alias_instances,
    _droid_operated_target_contract,
    _droid_prompt_plan,
    _droid_target_anchor_schedule,
    _direct_fixed_postrelease_endpoint,
    _complete_direct_fixed_postrelease_tail_geometry,
    _mark_direct_fixed_postrelease_tail_visibility,
    _apply_direct_wrist_bracketed_carry_visibility,
    _apply_pregrasp_stationary_occlusion_visibility,
    _augment_temporal_wrist_visibility,
    _mark_named_destination_occlusion,
    _mark_metric_grasp_acquisition_occlusion,
    _mark_validated_wrist_observation_and_carry_gaps,
    _named_destination_endpoint_consistency,
    _named_source_grasp_consistency,
    _production_filtering,
    _promote_droid_metric_articulated_control_target,
    _promote_droid_metric_wrist_destination_target,
    _rebind_robointer_fixed_view_evidence,
    _reviewed_target_identity_for_wrist_carry,
    _reference_semantic_match,
    _scene_graph_exception_reasons,
    _select_primary_camera,
    _target_scoped_destination_contract,
    _target_scoped_source_contract,
    _unsafe_post_release_endpoint_holds,
)
from annotator.pipeline.scene_graph.hybrid_scene_graph import FrameGeometry
from annotator.utils.instruction_objects import parse_droid_instruction
from annotator.utils.object_list import EpisodeObjects
from annotator.visualization.episode_objects import (
    RobotOccluderTrack,
    TrackedObjectInstance,
)


def test_robointer_pixel_evidence_follows_verified_camera_swap():
    ext1 = {3: [10.0, 20.0, 30.0, 40.0]}
    ext2 = {4: [50.0, 60.0, 70.0, 80.0]}

    bound = _rebind_robointer_fixed_view_evidence(
        {"ext1_cam": ext1, "ext2_cam": ext2},
        {"ext1_cam": "ext2_cam", "ext2_cam": "ext1_cam"},
    )

    assert bound == {"ext1_cam": ext2, "ext2_cam": ext1}
    assert bound["ext1_cam"] is ext2
    assert bound["ext2_cam"] is ext1


def test_robointer_pixel_evidence_rejects_non_bijection():
    with np.testing.assert_raises(ValueError):
        _rebind_robointer_fixed_view_evidence(
            {"ext1_cam": {}, "ext2_cam": {}},
            {"ext1_cam": "ext1_cam", "ext2_cam": "ext1_cam"},
        )


def test_reviewed_mask_box_identity_is_separate_from_metric_depth():
    report = _reviewed_target_identity_for_wrist_carry(
        {
            "external_box_source": "identity_bound_robointer_object_box",
            "external_direct_mask_source": (
                "robointer_human_reviewed_sam2_mask"
            ),
            "dense_reviewed_masks_by_camera": {
                "ext1_cam": True, "ext2_cam": True,
            },
            "official_track_selection_by_camera": {
                "ext1_cam": {
                    "status": "selected",
                    "selected_track_index": 0,
                    "selection_reason": "single_official_track",
                    "track_summaries": [{
                        "track_index": 0,
                        "candidate_frames": 36,
                        "median_box_overlap_fraction": 0.91,
                        "median_mask_area_ratio": 0.002,
                    }],
                },
            },
            # Depth can be absent for a thin target.  It deliberately does not
            # participate in this categorical identity gate.
            "accepted_frame_indices": [],
            "candidate_rejection_counts": {
                "fixed_gt_depth_backprojection_invalid": 36,
            },
        },
        {
            "ext1_cam": {"eligible": True},
            "ext2_cam": {"eligible": False},
        },
        minimum_candidate_frames=3,
    )

    assert report["status"] == "verified"
    assert report["verified_cameras"] == ["ext1_cam"]
    assert report["reviewed_mask_depth_used"] is False
    assert report["mask_pixels_used_for_metric_geometry"] is False


def test_reviewed_mask_box_identity_rejects_weak_or_ambiguous_tracks():
    base = {
        "external_box_source": "identity_bound_robointer_object_box",
        "external_direct_mask_source": "robointer_human_reviewed_sam2_mask",
        "dense_reviewed_masks_by_camera": {"ext1_cam": True},
        "official_track_selection_by_camera": {
            "ext1_cam": {
                "status": "selected",
                "selected_track_index": 0,
                "selection_reason": "single_official_track",
                "track_summaries": [{
                    "track_index": 0,
                    "candidate_frames": 12,
                    "median_box_overlap_fraction": 0.25,
                    "median_mask_area_ratio": 0.002,
                }],
            },
        },
    }
    weak = _reviewed_target_identity_for_wrist_carry(
        base, {"ext1_cam": {"eligible": True}},
        minimum_candidate_frames=3,
    )
    assert weak["status"] == "not_verified"

    ambiguous = {
        **base,
        "official_track_selection_by_camera": {
            "ext1_cam": {
                **base["official_track_selection_by_camera"]["ext1_cam"],
                "selection_reason": "multiple_official_tracks_ambiguous",
                "official_track_count": 2,
            },
        },
    }
    rejected = _reviewed_target_identity_for_wrist_carry(
        ambiguous, {"ext1_cam": {"eligible": True}},
        minimum_candidate_frames=3,
    )
    assert rejected["status"] == "not_verified"


def test_primary_camera_prefers_identity_bound_reviewed_metric_target():
    def target(instance_id, frames, *, reviewed=False):
        masks = [None] * 20
        for frame_index in frames:
            mask = np.zeros((32, 32), dtype=bool)
            mask[8:16, 8:16] = True
            masks[frame_index] = mask
        return TrackedObjectInstance(
            instance_id,
            "small spice jar",
            instance_id,
            masks=list(masks),
            raw_masks=list(masks),
            scores=[0.9 if mask is not None else 0.0 for mask in masks],
            identity_flags=(
                [
                    "robointer_human_reviewed_sam2_direct_mask",
                    "reviewed_mask_intersected_with_droid_gt_depth",
                ]
                if reviewed else []
            ),
        )

    selected = _select_primary_camera(
        {
            "ext1_cam": [target("reviewed", range(4), reviewed=True)],
            "ext2_cam": [target("generic", range(18))],
        },
        "small spice jar",
        20,
    )

    assert selected == "ext1_cam"


def test_scene_graph_contract_failures_remain_actionable():
    assert _scene_graph_exception_reasons(ValueError(
        "scene_graph_contract:missing_metric_geometry,invalid_edge"
    )) == [
        "scene_graph_contract:missing_metric_geometry",
        "scene_graph_contract:invalid_edge",
    ]
    assert _scene_graph_exception_reasons(RuntimeError("secret details")) == [
        "scene_graph_v3_failed:RuntimeError"
    ]


def test_rejected_output_preserves_prior_target_and_recovery_diagnostics():
    episode = EpisodeData(
        episode_idx=7,
        dataset_name="droid",
        instruction="Put the marker in the pot",
        frames=[FrameData(frame_idx=0, timestamp=0.0)],
        metadata={"droid_manifest": {}},
    )
    prior_validation = {
        "version": "target_evidence_v1",
        "status": "verified",
        "requested_label": "black marker",
        "selected_instance_id": "black_marker_01",
        "selected_instance_ids": ["black_marker_01"],
        "negative_flags": [],
    }
    result = DROIDGTSceneGraphPipeline(
        get_default_config("droid"), segmentation_client=object(),
    )._rejected_output(
        episode,
        ["scene_graph_contract:droid_post_release_endpoint_unobserved"],
        stage="metric_scene_graph",
        target="black marker",
        motion_policy={
            "manipulated_object_validation": prior_validation,
            "manipulated_object_recovery": {
                "attempted": True,
                "instruction_reference_recovery": {
                    "missing_labels_before": ["silver pot"],
                },
            },
        },
    )

    graph = result["scene_graph_v3"]
    assert graph["manipulated_object_validation"]["status"] == "verified"
    recovery = graph["motion_policy"]["manipulated_object_recovery"]
    assert recovery["attempted"] is True
    assert recovery["instruction_reference_recovery"][
        "missing_labels_before"
    ] == ["silver pot"]
    assert recovery["failure_code"] == (
        "scene_graph_contract:droid_post_release_endpoint_unobserved"
    )


def test_droid_object_list_target_remains_authoritative_for_plural_command():
    info = EpisodeObjects(
        episode=23,
        objects=["copper can", "silver can", "white bin"],
        interaction_object="copper can",
    )

    formal, language_candidates = _droid_operated_target_contract(
        info,
        "Pick up the two cans and put them inside the bin one by one",
    )

    assert formal == ("copper can",)
    assert language_candidates == ("copper can", "silver can")


def test_destination_relation_is_scoped_to_the_operated_physical_target():
    parsed = parse_droid_instruction(
        "Pick up the fries and put them in the orange cup, then pour them "
        "into a pot"
    )

    # The cup is the physical tool named by the object list.  The language
    # says that the fries, not the cup, go into either container.
    assert _target_scoped_destination_contract(
        "orange plastic cup", parsed.action_clauses,
    ) == ((), None)
    assert _target_scoped_destination_contract(
        "yellow fries", parsed.action_clauses,
    ) == (("orange cup", "pot"), "in")

    visually_specific = parse_droid_instruction(
        "Pick up the blue cup and put it in the dishwasher machine"
    )
    assert _target_scoped_destination_contract(
        "blue plastic cup", visually_specific.action_clauses,
    ) == (("dishwasher machine",), "in")
    assert _target_scoped_destination_contract(
        "red plastic cup", visually_specific.action_clauses,
    ) == ((), None)

    product_alias = parse_droid_instruction(
        "Put the k-cup into the small black pot"
    )
    assert _target_scoped_destination_contract(
        "white coffee pod", product_alias.action_clauses,
    ) == (("small black pot",), "in")

    material_alias = parse_droid_instruction(
        "Pick up the paper glue and put it in the yellow cup"
    )
    assert _target_scoped_destination_contract(
        "green glue stick", material_alias.action_clauses,
    ) == (("yellow cup",), "in")

    typo_alias = parse_droid_instruction(
        "Pick up the folk and put it on the dish dryer"
    )
    assert _target_scoped_destination_contract(
        "metal fork", typo_alias.action_clauses,
    ) == (("dish dryer",), "on")


def test_exact_object_list_target_resolves_bare_object_destination():
    parsed = parse_droid_instruction("Put the object inside the drawer")

    assert _target_scoped_destination_contract(
        "blue foam block", parsed.action_clauses,
    ) == ((), None)
    assert _target_scoped_destination_contract(
        "blue foam block",
        parsed.action_clauses,
        allow_generic_clause_target=True,
    ) == (("drawer",), "in")


def test_to_named_support_is_on_but_directional_to_is_not_destination():
    support = parse_droid_instruction(
        "Move the red spatula to the cabinet top"
    )
    assert _target_scoped_destination_contract(
        "red spatula",
        support.action_clauses,
        visual_support_surface_name="dark wooden desk",
    ) == (("cabinet top", "dark wooden desk"), "on")

    directional = parse_droid_instruction("Move the red spatula to the right")
    assert _target_scoped_destination_contract(
        "red spatula",
        directional.action_clauses,
        visual_support_surface_name="dark wooden desk",
    ) == ((), None)


def test_dishwasher_destination_alias_is_appliance_scoped():
    assert _reference_semantic_match(
        "dishwasher rack", "dishwasher machine",
    )
    assert _reference_semantic_match("dishrack", "dishwasher")
    assert not _reference_semantic_match("storage rack", "coffee machine")
    assert not _reference_semantic_match("rack", "machine")


def test_dish_dryer_visual_alias_is_narrow_and_keeps_canonical_contract():
    assert _reference_semantic_match("gray dish rack", "gray dish dryer")
    assert not _reference_semantic_match("storage rack", "dish dryer")
    assert not _reference_semantic_match("gray utensil tray", "dish dryer")

    parsed = parse_droid_instruction(
        "Pick up the folk and put it on the dish dryer"
    )
    prompts, contract, aliases = _droid_prompt_plan(
        parsed,
        {"instructions": [
            "Pick up the folk and put it on the dish dryer",
            "Put a spoon in the dish tray",
            "Move one fork to the plate rack",
        ]},
        "metal fork",
        (),
        ("metal fork", "gray dish dryer", "gray utensil tray"),
        ("metal fork",),
    )

    assert aliases == {"gray dish dryer": "gray dish rack"}
    assert "gray dish rack" in prompts
    assert "gray dish dryer" in contract
    assert "gray utensil tray" in prompts

    instance = SimpleNamespace(
        label="gray dish rack",
        instance_id="gray_dish_rack_01",
        display_name="gray dish rack #1",
        identity_flags=[],
    )
    report = _canonicalize_prompt_alias_instances([instance], aliases)
    assert instance.label == "gray dish dryer"
    assert instance.instance_id == "gray_dish_dryer_01"
    assert instance.display_name == "gray dish dryer #1"
    assert report == [{
        "old_label": "gray dish rack",
        "canonical_label": "gray dish dryer",
        "old_instance_id": "gray_dish_rack_01",
        "canonical_instance_id": "gray_dish_dryer_01",
    }]


def test_pot_saucepan_destination_alias_rejects_colour_conflict():
    assert _reference_semantic_match("metal saucepan", "small black pot")
    assert _reference_semantic_match("black saucepan", "black pot")
    assert not _reference_semantic_match("red saucepan", "blue pot")


def test_source_container_relation_is_target_scoped_and_unambiguous():
    parsed = parse_droid_instruction("Remove the marker from the mug")

    assert _target_scoped_source_contract(
        "red white marker", parsed.action_clauses,
    ) == ("mug",)
    assert _target_scoped_source_contract(
        "black mug", parsed.action_clauses,
    ) == ()

    generic = parse_droid_instruction("Remove the black object from the box")
    assert _target_scoped_source_contract(
        "black cup", generic.action_clauses,
    ) == ("box",)
    assert _target_scoped_source_contract(
        "white cup", generic.action_clauses,
    ) == ()


def test_multistage_destination_uses_the_last_explicit_action_clause():
    parsed = parse_droid_instruction(
        "Take the marker out of the cup, put it on the table then put it "
        "back in the cup"
    )

    assert _target_scoped_destination_contract(
        "blue marker", parsed.action_clauses,
    ) == (("cup",), "in")


def test_destination_contract_matches_optional_toy_suffix_to_reviewed_target():
    parsed = parse_droid_instruction(
        "Open the drawer, put the pineapple plush toy in the drawer then "
        "close the drawer"
    )

    assert _target_scoped_destination_contract(
        "yellow pineapple plush", parsed.action_clauses,
    ) == (("drawer",), "in")


def test_direct_fixed_postrelease_endpoint_requires_stable_late_gt_depth():
    geometry = []
    for index in range(12):
        direct = index in {6, 8, 9, 10}
        geometry.append(FrameGeometry(
            frame_idx=index,
            center_base=(
                np.array([0.4, -0.1, 0.2 + 0.001 * (index % 2)])
                if direct else None
            ),
            extents_m=np.full(3, 0.04) if direct else None,
            rotation_base=np.eye(3) if direct else None,
            confidence=0.9 if direct else 0.0,
            valid=direct,
            source=(
                "droid_gt_depth_single_fixed_view" if direct else "invalid"
            ),
            uncertainty_m=0.025 if direct else None,
        ))

    report = _direct_fixed_postrelease_endpoint(
        geometry, release_frame=5,
    )

    assert report["status"] == "passed"
    assert report["direct_frame_indices"] == [6, 8, 9, 10]
    assert report["tail_gap_frames"] == 1
    assert report["endpoint_uncertainty_m"] == 0.025


def test_direct_fixed_postrelease_endpoint_completes_only_short_pure_tail():
    geometry = []
    for index in range(8):
        direct = index in {4, 5, 6}
        geometry.append(FrameGeometry(
            frame_idx=index,
            center_base=np.array([0.4, -0.1, 0.2]) if direct else None,
            extents_m=np.full(3, 0.04) if direct else None,
            rotation_base=np.eye(3) if direct else None,
            confidence=0.9 if direct else 0.0,
            valid=direct,
            source=(
                "droid_gt_depth_single_fixed_view"
                if direct else "droid_gt_depth_unobserved"
            ),
            uncertainty_m=0.02 if direct else None,
        ))
    endpoint = _direct_fixed_postrelease_endpoint(
        geometry, release_frame=4,
    )

    completed, report = _complete_direct_fixed_postrelease_tail_geometry(
        geometry, endpoint_report=endpoint,
    )

    assert report["status"] == "passed"
    assert report["filled_frame_indices"] == [7]
    assert completed[7].valid is True
    assert completed[7].source == "droid_direct_fixed_postrelease_tail_hold"
    assert completed[7].uncertainty_m == 0.02
    assert geometry[7].valid is False

    long_geometry = [*geometry, geometry[7], geometry[7], geometry[7]]
    unchanged, rejected = _complete_direct_fixed_postrelease_tail_geometry(
        long_geometry, endpoint_report=endpoint,
    )
    assert rejected["status"] == "not_applied"
    assert rejected["reason"] == "direct_fixed_endpoint_tail_too_long"
    assert not any(item.valid for item in unchanged[7:])


def test_direct_fixed_postrelease_tail_marks_only_safe_maskless_visibility():
    evidence = SimpleNamespace(
        temporal_states=[
            {"frame_idx": index, "mask_source": "sam31_observed"}
            for index in range(7)
        ] + [{
            "frame_idx": 7,
            "mask_source": "none",
            "visibility_state": "tracking_lost",
            "flow_collision_instance": None,
        }],
        motion_evidence={},
    )
    temporal = SimpleNamespace(
        objects={"lid_01": evidence}, motion_policy={},
    )
    completion = {
        "status": "passed",
        "filled_frame_indices": [7],
        "direct_anchor_frame_indices": [4, 5, 6],
    }

    report = _mark_direct_fixed_postrelease_tail_visibility(
        temporal,
        manipulated_instance_id="lid_01",
        completion_report=completion,
    )

    assert report["status"] == "verified"
    assert report["frame_indices"] == [7]
    assert evidence.temporal_states[7][
        "publication_visibility_state"
    ] == "stable_postrelease_endpoint_occluded"
    assert evidence.temporal_states[7][
        "target_recovery_occlusion_verified"
    ] is True
    assert evidence.temporal_states[7]["mask_source"] == "none"


def test_named_source_grasp_requires_direct_pregrasp_metric_obb_support():
    source = SimpleNamespace(instance_id="mug_01", label="black mug")
    geometry = {
        "mug_01": [
            FrameGeometry(
                frame_idx=index,
                center_base=np.zeros(3),
                extents_m=np.full(3, 0.10),
                rotation_base=np.eye(3),
                confidence=0.9,
                valid=True,
                source="droid_gt_depth_fused_fixed_views",
                uncertainty_m=0.01,
            )
            for index in range(4)
        ],
    }

    report = _named_source_grasp_consistency(
        grasp_center=[0.04, 0.0, 0.0],
        grasp_frame=4,
        reference_labels=("cup",),
        requested_target="red white marker",
        instances=[source],
        frame_geometry=geometry,
    )

    assert report["status"] == "passed"
    assert report["matched_source_instance_id"] == "mug_01"
    assert report["grasp_center_to_source_obb_gap_p90_m"] == 0.0


def test_metric_grasp_completion_marks_visibility_without_creating_masks():
    states = [{
        "frame_idx": index,
        "mask_source": "none" if index < 6 else "sam31_observed",
        "visibility_state": (
            "partially_occluded" if index < 6 else "visible"
        ),
        "flow_collision_instance": None,
        "interaction_state": (
            "actively_manipulated" if 3 <= index < 6 else "none"
        ),
        "occluded_by": [],
    } for index in range(9)]
    evidence = SimpleNamespace(temporal_states=states, motion_evidence={})
    temporal = SimpleNamespace(
        objects={"marker_01": evidence}, motion_policy={},
    )
    geometry = []
    for index in range(9):
        source = (
            "droid_metric_grasp_acquisition_pregrasp_hold"
            if index < 3 else
            "droid_metric_grasp_acquisition_eef_prediction"
            if index < 6 else
            "droid_gt_depth_fused_fixed_views"
        )
        geometry.append(FrameGeometry(
            frame_idx=index,
            center_base=np.array([0.4, -0.1, 0.2]),
            extents_m=np.full(3, 0.03),
            rotation_base=None,
            confidence=0.7,
            valid=True,
            source=source,
            uncertainty_m=0.02,
        ))

    report = _mark_metric_grasp_acquisition_occlusion(
        temporal,
        manipulated_instance_id="marker_01",
        merged_geometry=geometry,
        metric_target_validation={"status": "verified"},
        acquisition_report={
            "status": "passed",
            "complete_metric_timeline": True,
            "validation_uncertainty_p95_m": 0.02,
            "held_fixed_wrist_anchor_indices": [5],
            "postrelease_fixed_anchor_indices": [6, 7, 8],
        },
        source_report={
            "status": "passed",
            "matched_source_instance_id": "mug_01",
            "matched_source_label": "black mug",
            "direct_source_frame_indices": [0, 1, 2],
        },
        grasp_frame=3,
        release_frame=6,
    )

    assert report["status"] == "verified"
    assert report["pregrasp_named_source_occlusion_frame_indices"] == [0, 1, 2]
    assert report["held_interaction_occlusion_frame_indices"] == [3, 4, 5]
    assert states[0]["publication_visibility_state"] == (
        "inside_named_source_occluded"
    )
    assert states[4]["publication_visibility_state"] == "interaction_occluded"
    assert states[0]["mask_source"] == "none"
    assert geometry[4].source == (
        "droid_metric_grasp_acquisition_eef_prediction"
    )


def test_metric_multiview_promotes_stationary_articulated_control():
    candidate = {
        "instance_id": "orange_power_switch_01",
        "label": "orange power switch",
        "action_class": "articulated",
        "positive_channels": ["articulated_contour_motion"],
        "negative_flags": ["target_behavior_mismatch"],
    }
    evidence = SimpleNamespace(
        temporal_states=[{} for _ in range(12)],
        motion_evidence={},
        motion_state="unknown",
    )
    temporal = SimpleNamespace(
        objects={"orange_power_switch_01": evidence},
        manipulated_objects=[],
        active_object_segments=[],
        motion_policy={
            "manipulated_object_validation": {
                "status": "rejected",
                "candidates": [candidate],
                "negative_flags": ["target_behavior_mismatch"],
            },
            "manipulated_object_recovery": {},
        },
    )
    instance = SimpleNamespace(
        instance_id="orange_power_switch_01",
        identity_flags=[],
        recovery_diagnostics={},
    )

    report = _promote_droid_metric_articulated_control_target(
        temporal,
        manipulated_instance_id="orange_power_switch_01",
        requested_target="orange power switch",
        task_instruction="Switch off the extension cord",
        authoritative_target_identity=True,
        expected_object_labels=["orange power switch", "white power strip"],
        instances=[instance],
        metric_box_recovery={
            "status": "passed",
            "minimum_direct_frames": 4,
            "accepted_frame_indices": [0, 3, 5, 7, 10],
        },
        wrist_merge={
            "cross_view_validation": {
                "status": "passed",
                "overlap_frames": 8,
                "center_error_p90_m": 0.014,
                "phase_validation": {
                    "held": {
                        "status": "passed",
                        "overlap_frames": 5,
                        "center_error_p90_m": 0.015,
                    },
                },
            },
        },
        grasp_frame=4,
        release_frame=9,
    )

    assert report["status"] == "verified"
    assert temporal.motion_policy[
        "manipulated_object_validation"
    ]["status"] == "verified"
    assert temporal.manipulated_objects == ["orange_power_switch_01"]
    assert "target_recovery_sparse_articulated_control" in (
        instance.identity_flags
    )
    assert evidence.motion_state == "static"
    assert report["articulated_state_value_inferred"] is False


def test_metric_wrist_carry_and_named_destination_promote_rigid_target():
    candidate = {
        "instance_id": "marker_01",
        "label": "white marker",
        "action_class": "free_rigid",
        "positive_channels": ["camera_compensated_flow"],
        "negative_flags": ["target_behavior_mismatch"],
    }
    evidence = SimpleNamespace(
        temporal_states=[{} for _ in range(12)],
        motion_evidence={},
        motion_state="unknown",
    )
    temporal = SimpleNamespace(
        objects={"marker_01": evidence},
        manipulated_objects=[],
        active_object_segments=[],
        motion_policy={
            "manipulated_object_validation": {
                "status": "rejected",
                "candidates": [candidate],
                "negative_flags": ["target_behavior_mismatch"],
            },
            "manipulated_object_recovery": {},
        },
    )

    report = _promote_droid_metric_wrist_destination_target(
        temporal,
        manipulated_instance_id="marker_01",
        requested_target="white marker",
        authoritative_target_identity=True,
        wrist_carry_report={
            "status": "passed",
            "complete_held_metric_timeline": True,
            "held_wrist_inlier_indices": [3, 4, 5, 6, 7],
            "transport_displacement_m": 0.12,
            "validation_uncertainty_p95_m": 0.018,
        },
        destination_report={
            "status": "passed",
            "relation": "in",
            "matched_destination_instance_id": "pot_01",
            "endpoint_to_destination_obb_gap_m": 0.01,
        },
        endpoint_report={
            "status": "validated_no_fill",
            "complete_postrelease_metric_timeline": True,
        },
        grasp_frame=3,
        release_frame=9,
    )

    assert report["status"] == "verified"
    assert temporal.manipulated_objects == ["marker_01"]
    assert temporal.motion_policy[
        "manipulated_object_validation"
    ]["status"] == "verified"
    assert evidence.motion_state == "moving"


def test_on_destination_uses_small_target_surface_gap_without_relaxing_budget():
    instances = [
        SimpleNamespace(instance_id="toy_01", label="white toy"),
        SimpleNamespace(instance_id="counter_01", label="wooden countertop"),
    ]
    target_geometry = [
        FrameGeometry(
            frame_idx=index,
            center_base=np.array([0.0, 0.0, 0.05]),
            extents_m=np.array([0.04, 0.03, 0.02]),
            rotation_base=np.eye(3),
            confidence=0.9,
            valid=True,
            source="droid_gt_depth_single_fixed_view",
        )
        for index in range(3)
    ]
    counter_geometry = [
        FrameGeometry(
            frame_idx=index,
            center_base=np.zeros(3),
            extents_m=np.array([1.0, 1.0, 0.004]),
            rotation_base=np.eye(3),
            confidence=0.9,
            valid=True,
            source="droid_gt_depth_single_fixed_view",
        )
        for index in range(3)
    ]

    report = _named_destination_endpoint_consistency(
        endpoint_center=[0.0, 0.0, 0.05],
        reference_labels=["countertop"],
        requested_target="white toy",
        instances=instances,
        frame_geometry={
            "toy_01": target_geometry,
            "counter_01": counter_geometry,
        },
        task_instruction="put the toy on the countertop",
        target_scoped_relation="on",
        relation_is_target_scoped=True,
        maximum_obb_gap_m=0.032,
    )

    assert report["status"] == "passed"
    assert report["maximum_obb_gap_m"] == 0.032
    assert report["endpoint_center_to_destination_obb_gap_m"] == 0.048
    assert report["endpoint_to_destination_obb_gap_m"] < 0.032
    assert report["support_surface_size_compensation_applied"] is True


def test_on_destination_rejects_implausibly_large_target_mask_compensation():
    instances = [
        SimpleNamespace(instance_id="lid_01", label="metal pot lid"),
        SimpleNamespace(instance_id="stove_01", label="electric stovetop"),
    ]
    target_geometry = [
        FrameGeometry(
            frame_idx=index,
            center_base=np.array([0.0, 0.0, 0.12]),
            extents_m=np.array([0.22, 0.13, 0.10]),
            rotation_base=np.eye(3),
            confidence=0.9,
            valid=True,
            source="droid_gt_depth_single_fixed_view",
        )
        for index in range(3)
    ]
    stove_geometry = [
        FrameGeometry(
            frame_idx=index,
            center_base=np.zeros(3),
            extents_m=np.array([0.6, 0.6, 0.004]),
            rotation_base=np.eye(3),
            confidence=0.9,
            valid=True,
            source="droid_gt_depth_single_fixed_view",
        )
        for index in range(3)
    ]

    report = _named_destination_endpoint_consistency(
        endpoint_center=[0.0, 0.0, 0.12],
        reference_labels=["stove"],
        requested_target="metal pot lid",
        instances=instances,
        frame_geometry={"lid_01": target_geometry, "stove_01": stove_geometry},
        task_instruction="put the lid on the stove",
        target_scoped_relation="on",
        relation_is_target_scoped=True,
        maximum_obb_gap_m=0.032,
    )

    assert report["status"] == "rejected"
    assert report["endpoint_to_destination_obb_gap_m"] == 0.118
    assert report["support_surface_size_compensation_applied"] is False


def _camera(name: str) -> DROIDFixedCamera:
    return DROIDFixedCamera(
        name=name,
        image_key=name,
        serial=f"serial-{name}",
        K=np.array([
            [120.0, 0.0, 160.0],
            [0.0, 120.0, 90.0],
            [0.0, 0.0, 1.0],
        ]),
        cam_to_base=np.eye(4),
        depth_mm=np.full((4, 180, 320), 1000, dtype=np.uint16),
        timestamps_ns=np.arange(4, dtype=np.int64),
        extrinsic_quality=0.9,
        source_frame_stride=3,
        source_frame_phase=0,
    )


def _robointer_evidence() -> RoboInterDROIDEpisodeEvidence:
    """Minimal identity-bound formal input for non-RoboInter pipeline tests."""

    quality = {"contact_frame": None, "object_box": None}
    record = {
        "episode_index": 4,
        "source_episode_index": 1234,
        "source_path": "lab/success/demo",
        "join_method": "synthetic_unit_test_exact_identity",
        "source_revision": {"revision": "synthetic"},
        "views": {
            camera_name: {
                "view": view_name,
                "robointer_key": f"1234_{view_name}",
                "quality": dict(quality),
            }
            for camera_name, view_name in {
                "ext1_cam": "exterior_image_1_left",
                "ext2_cam": "exterior_image_2_left",
            }.items()
        },
    }
    # The formal source is 15 Hz and this synthetic episode has two 5 Hz
    # frames, so preserve its complete six-frame source timeline.
    raw = {
        frame_index: {
            "substask": "",
            "primitive_skill": "",
            "contact_frame": None,
            "object_box": None,
        }
        for frame_index in range(6)
    }
    return RoboInterDROIDEpisodeEvidence(
        record,
        {"ext1_cam": dict(raw), "ext2_cam": dict(raw)},
    )


def _episode(*, with_state: bool = True) -> EpisodeData:
    frames = []
    for frame_index in range(2):
        image = Image.fromarray(np.zeros((180, 320, 3), dtype=np.uint8))
        frames.append(FrameData(
            frame_idx=frame_index,
            timestamp=frame_index / 5.0,
            images={
                "exterior_image_1_left": image.copy(),
                "exterior_image_2_left": image.copy(),
                "wrist_image_left": image.copy(),
            },
            eef_position=(
                np.array([0.0, 0.0, 1.0]) if with_state else None
            ),
            eef_quaternion=(
                np.array([1.0, 0.0, 0.0, 0.0]) if with_state else None
            ),
            gripper_state=0.5 if with_state else None,
            metadata={
                "source_episode_index": 1234,
                "source_frame_index": 3 * frame_index,
            },
        ))
    return EpisodeData(
        episode_idx=4,
        dataset_name="droid",
        instruction="Put the blue triangle into the bag",
        frames=frames,
        camera_names=[
            "exterior_image_1_left",
            "exterior_image_2_left",
            "wrist_image_left",
        ],
        has_calibration=True,
        metadata={
            "instruction_source": "verified_droid_manifest",
            "droid_preflight": {
                "status": "passed",
                "quality_warnings": [],
            },
            "droid_manifest": {
                "episode_id": "episode-id",
                "episode_path": "lab/success/demo",
                "source_episode_index": 1234,
                "annotation_num_frames": 2,
                "downsample_contract": {
                    "source_frame_stride": 3,
                    "source_frame_phase": 0,
                    "annotation_fps": 5.0,
                },
                "instructions": [
                    "Put the blue triangle into the bag",
                    "Put the blue item in plastic bag",
                ],
                "min_gt_iou_quality": 0.8,
                "extrinsic_validation": {
                    "method": "dual_fixed_view_gripper_depth_alignment",
                    "cameras": {
                        "ext1_cam": {"passed": True},
                        "ext2_cam": {"passed": True},
                    },
                },
                "camera_roles": {
                    "ext1_cam": "fixed_metric_anchor",
                    "ext2_cam": "fixed_metric_anchor",
                    "wrist_cam": "moving_rgb_auxiliary",
                },
            },
            "droid_fixed_cameras": {
                "ext1_cam": _camera("ext1_cam"),
                "ext2_cam": _camera("ext2_cam"),
            },
            "droid_robointer": _robointer_evidence(),
            "droid_object_list": EpisodeObjects(
                episode=4,
                objects=["blue triangle", "bag", "white table"],
                support_surface_name="white table",
                surface_description="smooth white table",
                interaction_object="blue triangle",
                task_instruction="Put the blue triangle into the bag",
                frame_indices=[0, 1],
                interaction_object_matched="exact",
                source_episode_index=1234,
                prompt_version="v3.3",
                downsample_contract={
                    "source_frame_stride": 3,
                    "source_frame_phase": 0,
                    "annotation_fps": 5.0,
                },
            ),
        },
    )


def _instance(instance_id: str, label: str) -> TrackedObjectInstance:
    mask = np.zeros((180, 320), dtype=bool)
    mask[76:106, 142:178] = True
    return TrackedObjectInstance(
        instance_id=instance_id,
        label=label,
        display_name=label,
        masks=[mask.copy(), mask.copy()],
        scores=[0.95, 0.95],
        raw_masks=[mask.copy(), mask.copy()],
        reference_frame_indices=(0, 1),
        first_visible_frame=0,
        last_visible_frame=1,
        identity_confidence=0.95,
        semantic_confidence=0.95,
    )


def test_droid_orchestrator_uses_two_fixed_gt_views_and_auxiliary_wrist(
    monkeypatch,
):
    import annotator.pipeline.droid_gt_scene_graph as module

    call_index = 0
    segmentation_calls = []

    def fake_discover(_logger, _client, images, prompts, _references, **kwargs):
        nonlocal call_index
        call_index += 1
        segmentation_calls.append({
            "frames": len(images),
            "prompts": list(prompts),
            "requested": kwargs["requested_label"],
            "query_frame_indices_by_label": kwargs.get(
                "query_frame_indices_by_label"
            ),
        })
        instance_id = (
            "blue_triangle_01" if call_index == 1
            else f"blue_triangle_view_{call_index}"
        )
        instances = [_instance(instance_id, "blue triangle")]
        if call_index <= 2:
            instances.append(_instance(
                f"robot_arm_view_{call_index}", "robot arm",
            ))
        return instances, "sam31_every_frame"

    temporal = SimpleNamespace(
        objects={},
        manipulated_objects=["blue_triangle_01"],
        active_object_segments=[],
        occlusion_edges=[],
        motion_policy={
            "manipulated_object_validation": {
                "status": "verified",
                "requested_label": "blue triangle",
                "selected_instance_id": "blue_triangle_01",
                "selected_instance_ids": ["blue_triangle_01"],
            },
        },
    )
    captured = {}
    captured_temporal = {}
    robot_tracking_calls = []

    class FakeGraph:
        def to_dict(self):
            return {
                "success": True,
                "annotation_policy": {},
                "calibration": {},
            }

    def fake_build_graph(**kwargs):
        captured.update(kwargs)
        return FakeGraph()

    monkeypatch.setattr(
        module, "discover_and_track_instances_every_frame", fake_discover
    )
    monkeypatch.setattr(
        module,
        "resolve_droid_fixed_camera_binding",
        lambda **_kwargs: {
            "status": "passed",
            "publishable": True,
            "visual_to_calibration_camera": {
                "ext1_cam": "ext1_cam", "ext2_cam": "ext2_cam",
            },
            "rejection_reasons": [],
        },
    )
    def fake_robot_tracking(*_args, **kwargs):
        robot_tracking_calls.append(kwargs)
        return RobotOccluderTrack(
            masks=[None, None],
            scores=[0.0, 0.0],
            source="synthetic",
            coverage=0.0,
        )

    monkeypatch.setattr(
        module, "track_robot_occluder_masks", fake_robot_tracking,
    )
    monkeypatch.setattr(module, "flag_robot_overlapping_instances", lambda *_: None)
    def fake_temporal(**kwargs):
        captured_temporal.update(kwargs)
        return temporal, {"status": "not_needed"}

    monkeypatch.setattr(
        module, "build_temporal_analysis_with_target_recovery", fake_temporal,
    )
    monkeypatch.setattr(module, "build_hybrid_scene_graph", fake_build_graph)
    monkeypatch.setattr(module, "validate_scene_graph_v3", lambda *_a, **_k: [])
    monkeypatch.setattr(
        module,
        "segmentation_backend_provenance",
        lambda _client: {"formal_object_masks": {"backend": "sam3.1"}},
    )

    callbacks = []
    result = DROIDGTSceneGraphPipeline(
        get_default_config("droid"),
        segmentation_client=object(),
        cotracker_client=object(),
    ).annotate(
        _episode(),
        gpu_phase_complete_callback=lambda: callbacks.append(True),
    )

    assert result["success"] is True
    assert result["metric_geometry_provider"] == "droid_gt_depth_multiview"
    assert result["filtering"] == {
        "eligible": True,
        "calibration_eligible": True,
        "offline_candidate_manifest": "passed",
        "runtime_gt_geometry_preflight": "passed",
        "visual_absolute_calibration_preflight": "passed",
        "model_inference_started": True,
    }
    assert result["performance"]["da3_calls"] == 0
    assert callbacks == [True]
    assert len(segmentation_calls) == 3
    assert all(call["requested"] == "blue triangle" for call in segmentation_calls)
    assert segmentation_calls[0]["prompts"] == [
        "blue triangle", "plastic bag", "white table", "robot arm",
    ]
    assert segmentation_calls[1]["prompts"] == [
        "blue triangle", "plastic bag", "white table", "robot arm",
    ]
    assert segmentation_calls[2]["prompts"] == ["blue triangle"]
    assert segmentation_calls[0]["query_frame_indices_by_label"] == {
        "blue triangle": (0, 1),
        "plastic bag": (0, 1),
        "white table": (0, 1),
        "robot arm": (0, 1),
    }
    assert len(robot_tracking_calls) == 1
    assert [
        instance.label
        for instance in robot_tracking_calls[0]["direct_instances"]
    ] == ["robot arm"]
    assert captured_temporal["auxiliary_target_visible_frames"] == (0, 1)
    assert captured_temporal["maximum_operated_objects"] == 1
    assert captured_temporal["authoritative_target_identity"] is True
    assert len(captured_temporal["persistent_target_points_2d"]) == 2
    assert captured["expected_object_labels"] == [
        "blue triangle", "bag", "white table",
    ]
    assert captured["support_surface_name"] == "white table"
    assert captured["allow_image_space_relation_fallback"] is False
    assert (
        "moving_wrist_rgbd_only_after_episode_hand_eye_and_"
        "same_target_fixed_wrist_rgbd_cross_view_validation"
    ) in captured[
        "metric_geometry_contract"
    ]
    assert set(captured["precomputed_frame_geometry"]) == {"blue_triangle_01"}
    assert all(
        frame.source == "droid_gt_depth_fused_fixed_views"
        for frame in captured["precomputed_frame_geometry"]["blue_triangle_01"]
    )
    assert result["scene_graph_v3"]["provenance"]["wrist_auxiliary"][
        "metric_geometry_enabled"
    ] is False
    assert result["instruction_prompt_aliases"] == {"bag": "plastic bag"}
    assert result["object_list_contract"]["source_episode_index"] == 1234


def test_droid_rejects_post_release_endpoint_hold_without_verified_endpoint():
    payload = {
        "nodes": [{
            "instance_id": "cup_01",
            "role": "manipulated_object",
            "frame_geometry": [
                {"frame_idx": 0, "source": "droid_gt_depth_single_fixed_view"},
                {"frame_idx": 1, "source": "temporal_cv_endpoint_hold"},
                {"frame_idx": 2, "source": "temporal_cv_endpoint_hold"},
            ],
        }],
    }

    assert _unsafe_post_release_endpoint_holds(
        payload,
        manipulated_instance_id="cup_01",
        release_frame=1,
        endpoint_verified=False,
    ) == [1, 2]
    assert _unsafe_post_release_endpoint_holds(
        payload,
        manipulated_instance_id="cup_01",
        release_frame=1,
        endpoint_verified=True,
    ) == []
    assert _unsafe_post_release_endpoint_holds(
        payload,
        manipulated_instance_id="cup_01",
        release_frame=1,
        endpoint_verified=False,
        manipulation_action_class="articulated",
        manipulated_label="white carton box",
    ) == [1, 2]
    assert _unsafe_post_release_endpoint_holds(
        payload,
        manipulated_instance_id="cup_01",
        release_frame=1,
        endpoint_verified=False,
        manipulation_action_class="articulated",
        manipulated_label="right cabinet door",
    ) == []


def test_validated_wrist_destination_marks_maskless_tail_without_pixels():
    evidence = SimpleNamespace(
        temporal_states=[
            {"frame_idx": 0, "mask_source": "sam31_observed"},
            {"frame_idx": 1, "mask_source": "none", "occluded_by": []},
            {"frame_idx": 2, "mask_source": "flow_rejected", "occluded_by": []},
        ],
        motion_evidence={},
    )
    temporal = SimpleNamespace(
        objects={"cup_01": evidence}, motion_policy={},
    )

    report = _mark_named_destination_occlusion(
        temporal,
        manipulated_instance_id="cup_01",
        wrist_merge={
            "endpoint_verified": True,
            "post_release_wrist_frame_indices": [1, 2, 3],
        },
        destination_report={
            "status": "passed",
            "relation": "in",
            "matched_destination_instance_id": "bin_01",
            "matched_destination_label": "white bin",
        },
    )

    assert report["status"] == "verified"
    assert report["frame_indices"] == [1, 2]
    assert report["mask_pixels_synthesized"] is False
    assert evidence.temporal_states[1]["named_destination_instance_id"] == "bin_01"
    assert evidence.temporal_states[1]["mask_source"] == "none"


def test_validated_wrist_destination_adds_metric_container_relation():
    samples = [{
        "frame_idx": index,
        "valid": True,
        "trusted": False,
        "delta_xyz_m": [0.0, 0.0, 0.02],
        "center_distance_m": 0.02,
        "axis_relations": {"z": "aligned_z"},
        "relations": [],
        "inverse_relations": [],
        "confidence": 0.4,
    } for index in range(5)]
    payload = {
        "dynamic_edges": [{
            "source": "cup_01",
            "target": "bin_01",
            "samples": samples,
            "segments": [],
        }],
        "snapshots": {"final": {
            "frame_idx": 4,
            "edges": [{
                "source": "cup_01",
                "target": "bin_01",
                "valid": True,
                "relations": [],
                "inverse_relations": [],
            }],
        }},
    }

    report = _apply_validated_named_destination_relation(
        payload,
        manipulated_instance_id="cup_01",
        wrist_merge={
            "endpoint_verified": True,
            "release_frame": 2,
            "post_release_wrist_frame_indices": [2, 3, 4],
            "named_destination_occlusion": {
                "status": "verified",
                "frame_indices": [2, 3, 4],
            },
        },
        destination_report={
            "status": "passed",
            "relation": "in",
            "matched_destination_instance_id": "bin_01",
            "matched_destination_label": "white bin",
            "endpoint_to_destination_obb_gap_m": 0.025,
            "maximum_obb_gap_m": 0.06,
        },
    )

    assert report["status"] == "verified"
    assert report["frame_indices"] == [2, 3, 4]
    assert payload["dynamic_edges"][0]["samples"][2]["relations"] == ["in"]
    assert payload["dynamic_edges"][0]["samples"][2][
        "container_event"
    ]["coordinate_space"] == "robot_base"
    assert payload["dynamic_edges"][0]["segments"][-1]["relations"] == ["in"]
    assert payload["snapshots"]["final"]["edges"][0]["relations"] == ["in"]
    assert report["final_snapshot_marked"] is True


def test_contact_anchored_carry_uses_three_frame_visual_destination_event():
    samples = [{
        "frame_idx": index,
        "valid": True,
        "trusted": False,
        "delta_xyz_m": [0.0, 0.0, 0.02],
        "center_distance_m": 0.02,
        "axis_relations": {"z": "aligned_z"},
        "relations": [],
        "inverse_relations": [],
        "confidence": 0.4,
    } for index in range(5)]
    payload = {
        "dynamic_edges": [{
            "source": "marker_01",
            "target": "pot_01",
            "samples": samples,
            "segments": [],
        }],
        "snapshots": {"final": {
            "frame_idx": 4,
            "edges": [{
                "source": "marker_01",
                "target": "pot_01",
                "valid": True,
                "relations": [],
                "inverse_relations": [],
            }],
        }},
    }

    report = _apply_validated_named_destination_relation(
        payload,
        manipulated_instance_id="marker_01",
        wrist_merge={
            "endpoint_verified": True,
            "release_frame": 2,
            "post_release_wrist_frame_indices": [],
            "direct_wrist_visibility": {
                "status": "verified",
                "manipulated_instance_id": "marker_01",
                "direct_wrist_frame_indices": [2, 3, 4],
            },
            "named_destination_occlusion": {"status": "not_applied"},
            "metric_wrist_carry_completion": {
                "status": "passed",
                "complete_held_metric_timeline": True,
                "geometry_anchor_mode": (
                    "pregrasp_fixed_rgbd_contact_plus_"
                    "wrist_mask_reprojection"
                ),
                "held_wrist_inlier_indices": [0, 1, 2, 3],
                "validation_uncertainty_p95_m": 0.025,
                "pregrasp_contact_model": {
                    "status": "passed",
                    "wrist_mask_reprojection_error_p90_px": 7.9,
                },
            },
            "metric_named_destination_endpoint": {
                "status": "passed",
                "complete_postrelease_metric_timeline": True,
                "destination_instance_id": "pot_01",
            },
        },
        destination_report={
            "status": "passed",
            "relation": "in",
            "matched_destination_instance_id": "pot_01",
            "matched_destination_label": "metal pot",
            "endpoint_to_destination_obb_gap_m": 0.015,
            "maximum_obb_gap_m": 0.032,
        },
    )

    assert report["status"] == "verified"
    assert report["evidence_mode"] == (
        "fixed_contact_8px_carry_plus_three_frame_wrist_visibility"
    )
    assert report["frame_indices"] == [2, 3, 4]
    assert payload["dynamic_edges"][0]["samples"][2]["relations"] == ["in"]
    assert payload["dynamic_edges"][0]["samples"][2][
        "container_event"
    ]["inference"] == report["evidence_mode"]
    assert report["final_snapshot_marked"] is True


def test_validated_wrist_observation_brackets_closed_gripper_gap():
    evidence = SimpleNamespace(
        temporal_states=[
            {"frame_idx": index, "mask_source": "none", "occluded_by": []}
            for index in range(6)
        ],
        motion_evidence={},
    )
    temporal = SimpleNamespace(objects={"cup_01": evidence}, motion_policy={})
    # A rejected primary-view flow hypothesis must not suppress a separately
    # validated direct wrist RGB-D observation of the same target.
    evidence.temporal_states[4]["flow_collision_instance"] = "tray_01"
    merged = []
    wrist = []
    for index in range(6):
        is_anchor = index in {0, 4}
        merged.append(SimpleNamespace(frame_idx=index, valid=is_anchor))
        wrist.append(SimpleNamespace(
            frame_idx=index,
            valid=index == 4,
            source=(
                "droid_wrist_gt_depth_validated_hand_eye"
                if index == 4 else "missing"
            ),
        ))

    report = _mark_validated_wrist_observation_and_carry_gaps(
        temporal,
        manipulated_instance_id="cup_01",
        merged_geometry=merged,
        wrist_geometry=wrist,
        grasp_frame=0,
        release_frame=5,
        cross_view_verified=True,
        validated_wrist_frame_indices=(4,),
    )

    assert report["direct_wrist_observed_frame_indices"] == [4]
    assert report["closed_gripper_occlusion_frame_indices"] == [1, 2, 3]
    assert evidence.temporal_states[4]["cross_view_observed"] is True
    assert evidence.temporal_states[4][
        "primary_flow_collision_bypassed_by_validated_wrist_rgbd"
    ] is True
    assert evidence.temporal_states[2]["target_recovery_occlusion_verified"] is True


def test_unverified_wrist_geometry_cannot_mark_cross_view_observations():
    evidence = SimpleNamespace(
        temporal_states=[{"frame_idx": 0, "mask_source": "none"}],
        motion_evidence={},
    )
    temporal = SimpleNamespace(objects={"cup_01": evidence}, motion_policy={})
    geometry = [SimpleNamespace(
        frame_idx=0,
        valid=True,
        source="droid_wrist_gt_depth_validated_hand_eye",
    )]

    report = _mark_validated_wrist_observation_and_carry_gaps(
        temporal,
        manipulated_instance_id="cup_01",
        merged_geometry=geometry,
        wrist_geometry=geometry,
        grasp_frame=0,
        release_frame=1,
        cross_view_verified=False,
    )

    assert report["status"] == "not_applied"
    assert report["reason"] == "same_target_cross_view_geometry_not_verified"
    assert "cross_view_observed" not in evidence.temporal_states[0]


def test_direct_wrist_mask_completes_only_categorical_primary_visibility():
    states = [
        {"frame_idx": index, "mask_source": "none", "flow_collision_instance": None}
        for index in range(6)
    ]
    states[0]["mask_source"] = "sam31_observed"
    states[4]["flow_collision_instance"] = "other_01"
    evidence = SimpleNamespace(temporal_states=states, motion_evidence={})
    temporal = SimpleNamespace(
        objects={"marker_01": evidence}, motion_policy={},
    )
    mask = np.zeros((180, 320), dtype=bool)
    mask[80:90, 150:170] = True
    wrist = TrackedObjectInstance(
        instance_id="marker_wrist_01",
        label="white marker",
        display_name="white marker",
        masks=[mask.copy() for _ in range(6)],
        raw_masks=[mask.copy() for _ in range(6)],
        scores=[0.9] * 6,
        identity_confidence=0.8,
        semantic_confidence=0.9,
    )

    report = _augment_temporal_wrist_visibility(
        temporal,
        manipulated_instance_id="marker_01",
        wrist_instances=[wrist],
        requested_target="white marker",
        n_frames=6,
    )

    assert report["status"] == "verified"
    assert report["primary_mask_gap_frame_indices"] == [1, 2, 3, 5]
    assert report["mask_pixels_synthesized"] is False
    assert report["metric_geometry_synthesized"] is False
    assert states[1]["cross_view_observed"] is True
    assert states[1]["cross_view_metric_geometry"] is False
    assert states[1]["mask_source"] == "none"
    assert "cross_view_observed" not in states[0]
    assert "cross_view_observed" not in states[4]


def test_direct_wrist_visibility_rejects_ambiguous_same_label_tracks():
    temporal = SimpleNamespace(
        objects={
            "cup_01": SimpleNamespace(
                temporal_states=[
                    {"frame_idx": index, "mask_source": "none"}
                    for index in range(6)
                ],
                motion_evidence={},
            ),
        },
        motion_policy={},
    )
    first = _instance("cup_wrist_01", "orange cup")
    second = _instance("cup_wrist_02", "orange cup")
    for instance in (first, second):
        instance.masks = [instance.masks[0].copy() for _ in range(6)]
        instance.raw_masks = [mask.copy() for mask in instance.masks]
        instance.scores = [0.9] * 6

    report = _augment_temporal_wrist_visibility(
        temporal,
        manipulated_instance_id="cup_01",
        wrist_instances=[first, second],
        requested_target="orange cup",
        n_frames=6,
    )

    assert report["status"] == "not_applied"
    assert report["reason"] == "wrist_target_same_label_track_ambiguous"
    assert all(
        "cross_view_observed" not in state
        for state in temporal.objects["cup_01"].temporal_states
    )


def test_direct_wrist_brackets_short_metric_closed_gripper_gap():
    states = [
        {
            "frame_idx": index,
            "mask_source": (
                "sam31_observed" if index in {0, 4, 5} else "none"
            ),
            "flow_collision_instance": None,
        }
        for index in range(6)
    ]
    geometry = [
        {
            "frame_idx": index,
            "valid": True,
            "center_base": [0.30 + 0.01 * index, 0.0, 0.20],
            "source": "droid_gt_depth_temporal_cv",
            "uncertainty_p95_m": 0.018,
        }
        for index in range(6)
    ]
    node = {
        "instance_id": "marker_01",
        "temporal_states": states,
        "frame_geometry": geometry,
    }
    payload = {
        "n_frames": 6,
        "instances": [node],
        "nodes": [node],
        "motion_policy": {},
    }

    report = _apply_direct_wrist_bracketed_carry_visibility(
        payload,
        manipulated_instance_id="marker_01",
        wrist_visibility={
            "status": "verified",
            "selected_wrist_instance_id": "marker_wrist_01",
            "direct_wrist_frame_indices": [0, 4],
        },
        grasp_frame=0,
        release_frame=5,
    )

    assert report["status"] == "verified"
    assert report["closed_gripper_occlusion_frame_indices"] == [1, 2, 3]
    assert report["missing_visible_frames_before"] == 3
    assert report["missing_visible_frames_after"] == 0
    assert node["segmentation"]["verified_recovery_occlusion_frames"] == 3
    assert node["frame_geometry"] == geometry
    assert states[2]["mask_source"] == "none"
    assert states[2]["target_recovery_occlusion_verified"] is True


def test_direct_wrist_carry_visibility_rejects_uncertain_metric_gap():
    states = [
        {
            "frame_idx": index,
            "mask_source": (
                "sam31_observed" if index in {0, 2, 3} else "none"
            ),
        }
        for index in range(4)
    ]
    geometry = [
        {
            "frame_idx": index,
            "valid": True,
            "center_base": [0.3, 0.0, 0.2],
            "source": "droid_gt_depth_temporal_cv",
            "uncertainty_p95_m": 0.01 if index != 1 else 0.04,
        }
        for index in range(4)
    ]
    node = {
        "instance_id": "marker_01",
        "temporal_states": states,
        "frame_geometry": geometry,
    }
    payload = {
        "n_frames": 4,
        "instances": [node],
        "nodes": [node],
        "motion_policy": {},
    }

    report = _apply_direct_wrist_bracketed_carry_visibility(
        payload,
        manipulated_instance_id="marker_01",
        wrist_visibility={
            "status": "verified",
            "selected_wrist_instance_id": "marker_wrist_01",
            "direct_wrist_frame_indices": [0, 2],
        },
        grasp_frame=0,
        release_frame=3,
    )

    assert report["status"] == "not_applied"
    assert report["rejected_runs"] == [{
        "frames": [1],
        "anchors": [0, 2],
        "reason": "complete_bounded_metric_geometry_missing",
    }]
    assert report["missing_visible_frames_after"] == 1
    assert "target_recovery_occlusion_verified" not in states[1]


def test_pregrasp_stationary_metric_hold_publishes_maskless_occlusion():
    states = [
        {
            "frame_idx": index,
            "mask_source": (
                "sam31_observed" if index in {0, 1, 4} else "none"
            ),
            "flow_collision_instance": None,
        }
        for index in range(5)
    ]
    held_flags = [
        "global_direct_fixed_rgbd_stationary_consensus",
        "pregrasp_robot_occlusion_metric_hold",
        "mask_pixels_not_synthesized",
    ]
    geometry = [
        {
            "frame_idx": index,
            "valid": True,
            "center_base": [0.30, 0.02, 0.10],
            "source": (
                "droid_pregrasp_stationary_metric_hold"
                if index in {2, 3} else
                "droid_gt_depth_single_fixed_view"
            ),
            "quality_flags": held_flags if index in {2, 3} else [],
            "uncertainty_p95_m": 0.018,
        }
        for index in range(5)
    ]
    node = {
        "instance_id": "plate_01",
        "temporal_states": states,
        "frame_geometry": geometry,
    }
    payload = {
        "n_frames": 5,
        "instances": [node],
        "nodes": [node],
        "motion_policy": {},
    }

    report = _apply_pregrasp_stationary_occlusion_visibility(
        payload,
        manipulated_instance_id="plate_01",
        completion_report={
            "status": "passed",
            "filled_frame_indices": [2, 3],
        },
        grasp_frame=4,
    )

    assert report["status"] == "verified"
    assert report["stationary_metric_occlusion_frame_indices"] == [2, 3]
    assert report["missing_visible_frames_before"] == 2
    assert report["missing_visible_frames_after"] == 0
    assert node["segmentation"]["stationary_metric_occlusion_frames"] == 2
    assert states[2]["mask_source"] == "none"
    assert states[2]["stationary_metric_occlusion_verified"] is True
    assert node["frame_geometry"] == geometry


def test_pregrasp_visibility_rejects_unproven_metric_hold():
    states = [
        {"frame_idx": 0, "mask_source": "sam31_observed"},
        {"frame_idx": 1, "mask_source": "none"},
        {"frame_idx": 2, "mask_source": "sam31_observed"},
    ]
    geometry = [
        {
            "frame_idx": index,
            "valid": True,
            "center_base": [0.3, 0.0, 0.1],
            "source": "droid_pregrasp_stationary_metric_hold",
            "quality_flags": [],
            "uncertainty_p95_m": 0.01,
        }
        for index in range(3)
    ]
    node = {
        "instance_id": "plate_01",
        "temporal_states": states,
        "frame_geometry": geometry,
    }
    payload = {
        "n_frames": 3,
        "instances": [node],
        "nodes": [node],
        "motion_policy": {},
    }

    report = _apply_pregrasp_stationary_occlusion_visibility(
        payload,
        manipulated_instance_id="plate_01",
        completion_report={
            "status": "passed", "filled_frame_indices": [1],
        },
        grasp_frame=2,
    )

    assert report["status"] == "validated_no_fill"
    assert report["missing_visible_frames_after"] == 1
    assert report["rejected_frames"] == [{
        "frame_idx": 1,
        "reason": "stationary_metric_geometry_provenance_invalid",
    }]
    assert "stationary_metric_occlusion_verified" not in states[1]


def test_droid_release_anchor_stays_fixed_and_samples_late_frames():
    points = np.column_stack((np.arange(12, dtype=float), np.full(12, 50.0)))
    opening = np.asarray([
        1.0, 1.0, 0.8, 0.2, 0.1, 0.1, 0.2, 0.8, 1.0, 1.0, 1.0, 1.0,
    ])

    schedule = _droid_target_anchor_schedule(
        points, opening, maximum_priority_frames=4,
    )

    assert schedule["status"] == "grasp_release_anchor_available"
    assert schedule["grasp_frame"] == 3
    assert schedule["release_frame"] == 7
    assert schedule["priority_frames"] == (7, 8, 10, 11)
    assert np.all(schedule["points_2d"][:3, 0] == 3.0)
    assert np.all(schedule["points_2d"][7:, 0] == 6.0)


def test_droid_wrist_target_timing_selects_matching_closure_interval():
    points = np.column_stack((np.arange(18, dtype=float), np.full(18, 50.0)))
    opening = np.asarray([
        1.0, 1.0, 0.2, 0.1, 0.2, 1.0, 1.0, 1.0, 1.0,
        1.0, 0.2, 0.1, 0.1, 0.2, 1.0, 1.0, 1.0, 1.0,
    ])

    schedule = _droid_target_anchor_schedule(
        points,
        opening,
        auxiliary_target_visible_frames=(9, 10, 11, 12, 13, 14),
        maximum_priority_frames=3,
    )

    assert schedule["grasp_frame"] == 10
    assert schedule["release_frame"] == 14
    assert schedule["interval_selection_source"] == (
        "wrist_target_semantic_timing"
    )
    assert schedule["wrist_target_timing_support_margin"] == 6
    assert [
        item["auxiliary_target_visible_frames"]
        for item in schedule["closure_intervals"]
    ] == [0, 6]


def test_robointer_target_contact_timing_precedes_wrist_interval_hint():
    points = np.column_stack((np.arange(18, dtype=float), np.full(18, 50.0)))
    opening = np.asarray([
        1.0, 1.0, 0.2, 0.1, 0.2, 1.0, 1.0, 1.0, 1.0,
        1.0, 0.2, 0.1, 0.1, 0.2, 1.0, 1.0, 1.0, 1.0,
    ])

    schedule = _droid_target_anchor_schedule(
        points,
        opening,
        auxiliary_target_visible_frames=(9, 10, 11, 12, 13, 14),
        robointer_target_contact_frames=(3,),
        maximum_priority_frames=3,
    )

    assert schedule["grasp_frame"] == 2
    assert schedule["release_frame"] == 5
    assert schedule["interval_selection_source"] == (
        "robointer_target_contact_timing"
    )
    assert [
        item["robointer_target_contact_frames"]
        for item in schedule["closure_intervals"]
    ] == [1, 0]
    assert schedule["failed_grasp_recovery"] is None


def test_robointer_short_failed_grasp_yields_to_verified_target_transport():
    points = np.column_stack((
        np.arange(110, dtype=float), np.full(110, 50.0),
    ))
    opening = np.ones(110, dtype=float)
    opening[30:33] = 0.1
    opening[38:78] = 0.1

    schedule = _droid_target_anchor_schedule(
        points,
        opening,
        auxiliary_target_visible_frames=tuple([
            *range(27, 35), *range(38, 74),
        ]),
        robointer_target_contact_frames=(30,),
        robointer_target_primitive_segments=({
            "annotation_start_frame": 30,
            "annotation_end_frame_inclusive": 32,
            "subtask": "pick up the plate",
            "primitive_skill": "pick",
        }, {
            "annotation_start_frame": 38,
            "annotation_end_frame_inclusive": 77,
            "subtask": "transfer the plate to the counter",
            "primitive_skill": "transfer",
        }),
        maximum_priority_frames=3,
    )

    assert schedule["grasp_frame"] == 38
    assert schedule["release_frame"] == 78
    assert schedule["interval_selection_source"] == (
        "robointer_failed_grasp_then_target_transport"
    )
    assert schedule["failed_grasp_recovery"] == {
        "short_contact_interval": [30, 33],
        "selected_transport_interval": [38, 78],
        "evidence": [
            "short_contact_closure",
            "sustained_robointer_target_primitive",
            "sustained_direct_wrist_target_visibility",
        ],
        "maximum_failed_grasp_frames": 5,
    }


def test_robointer_target_primitive_segment_precedes_noisy_wrist_hint():
    points = np.column_stack((np.arange(30, dtype=float), np.full(30, 50.0)))
    opening = np.asarray([
        *([1.0] * 3), *([0.2] * 8), *([1.0] * 5),
        *([0.2] * 2), *([1.0] * 3), *([0.2] * 7), *([1.0] * 2),
    ])

    schedule = _droid_target_anchor_schedule(
        points,
        opening,
        # A moving wrist camera happens to see the target around a two-frame
        # failed grasp, while the exact RoboInter target primitive covers the
        # later sustained transport interval.
        auxiliary_target_visible_frames=(14, 15, 16, 17),
        robointer_target_primitive_segments=({
            "annotation_start_frame": 13,
            "annotation_end_frame_inclusive": 27,
            "subtask": "pick up the mug",
            "primitive_skill": "pick",
        },),
        maximum_priority_frames=3,
    )

    assert schedule["grasp_frame"] == 21
    assert schedule["release_frame"] == 28
    assert schedule["interval_selection_source"] == (
        "robointer_target_primitive_segment_timing"
    )
    assert [
        item["robointer_target_primitive_frames"]
        for item in schedule["closure_intervals"]
    ] == [0, 2, 7]


def test_droid_detects_large_object_blocked_gripper_plateau():
    points = np.column_stack((np.arange(30, dtype=float), np.full(30, 50.0)))
    # First interval closes almost fully.  The second grasps a large object and
    # therefore plateaus at only 0.19 closed_fraction (0.81 open_fraction).
    opening = np.asarray([
        *([1.0] * 3), 0.8, 0.3, 0.3, 0.8, *([1.0] * 4),
        *([0.81] * 14), *([1.0] * 5),
    ])

    schedule = _droid_target_anchor_schedule(
        points,
        opening,
        auxiliary_target_visible_frames=tuple(range(12, 25)),
        maximum_priority_frames=3,
    )

    assert schedule["grasp_frame"] == 11
    assert schedule["release_frame"] == 25
    assert schedule["interval_selection_source"] == (
        "wrist_target_semantic_timing"
    )
    assert len(schedule["closure_intervals"]) == 2


def test_validated_wrist_metric_centers_only_schedule_fixed_sam_crops():
    schedule = {
        "points_2d": np.zeros((5, 2), dtype=np.float64),
        "priority_frames": (4,),
    }
    geometry = [
        SimpleNamespace(
            valid=index in {1, 2},
            center_base=np.array([0.0, 0.0, 1.0]),
            source=(
                "droid_wrist_gt_depth_validated_hand_eye"
                if index in {1, 2} else "missing"
            ),
        )
        for index in range(5)
    ]

    result = _apply_wrist_metric_target_anchors(
        schedule,
        geometry,
        _camera("ext1_cam"),
        preferred_frames=(2,),
        maximum_priority_frames=1,
    )

    assert result["wrist_metric_anchor_status"] == "applied"
    assert result["priority_frames"] == (2,)
    np.testing.assert_allclose(result["points_2d"][2], [160.0, 90.0])
    assert result["mask_synthesized"] is False


def test_droid_frame_source_mapping_mismatch_rejects_before_segmentation():
    callbacks = []
    episode = _episode()
    episode.frames[1].metadata["source_frame_index"] = 4
    result = DROIDGTSceneGraphPipeline(
        get_default_config("droid"), segmentation_client=object()
    ).annotate(
        episode,
        gpu_phase_complete_callback=lambda: callbacks.append(True),
    )
    assert result["success"] is False
    assert result["filtering"]["model_inference_started"] is False
    assert "droid_frame_source_index_mismatch" in result["filtering"][
        "rejection_reasons"
    ]
    assert callbacks == [True]


def test_unsuccessful_metric_graph_is_not_production_eligible():
    filtering = _production_filtering({
        "success": False,
        "quality": {
            "fatal_reasons": ["manipulated_geometry_incomplete:object_01:4"]
        },
    })
    assert filtering["eligible"] is False
    assert filtering["calibration_eligible"] is True
    assert filtering["rejection_stage"] == "metric_scene_graph_quality"
    assert filtering["rejection_reasons"] == [
        "manipulated_geometry_incomplete:object_01:4"
    ]


def test_droid_metric_input_contract_rejects_before_segmentation():
    callbacks = []
    result = DROIDGTSceneGraphPipeline(
        get_default_config("droid"), segmentation_client=object()
    ).annotate(
        _episode(with_state=False),
        gpu_phase_complete_callback=lambda: callbacks.append(True),
    )
    assert result["success"] is False
    assert result["filtering"]["model_inference_started"] is False
    assert result["performance"]["preflight_rejected_before_gpu"] is True
    assert "invalid_eef_position_timeline" in result["filtering"][
        "rejection_reasons"
    ]
    assert callbacks == [True]


def test_droid_object_list_identity_mismatch_rejects_before_segmentation():
    callbacks = []
    episode = _episode()
    episode.metadata["droid_object_list"].source_episode_index = 9999
    result = DROIDGTSceneGraphPipeline(
        get_default_config("droid"), segmentation_client=object()
    ).annotate(
        episode,
        gpu_phase_complete_callback=lambda: callbacks.append(True),
    )
    assert result["success"] is False
    assert result["filtering"]["rejection_stage"] == "object_list_contract"
    assert result["filtering"]["model_inference_started"] is False
    assert result["performance"]["preflight_rejected_before_gpu"] is True
    assert result["source_episode_idx"] == 1234
    assert "droid_object_list_source_episode_mismatch" in result["filtering"][
        "rejection_reasons"
    ]
    assert callbacks == [True]


def test_droid_visual_calibration_rejects_before_object_segmentation(
    monkeypatch,
):
    import annotator.pipeline.droid_gt_scene_graph as module

    monkeypatch.setattr(
        module,
        "resolve_droid_fixed_camera_binding",
        lambda **_kwargs: {
            "status": "rejected",
            "publishable": False,
            "model_inference_started": True,
            "rejection_reasons": ["eef_robot_visual_alignment_failed"],
        },
    )

    def forbidden_object_segmentation(*_args, **_kwargs):
        raise AssertionError("object SAM must not run after calibration rejection")

    monkeypatch.setattr(
        module,
        "discover_and_track_instances_every_frame",
        forbidden_object_segmentation,
    )
    config = get_default_config("droid")
    config.dataset.droid_visual_calibration_preflight = True
    result = DROIDGTSceneGraphPipeline(
        config, segmentation_client=object()
    ).annotate(_episode())
    assert result["success"] is False
    assert result["filtering"]["rejection_stage"] == (
        "visual_absolute_calibration_preflight"
    )
    assert result["filtering"]["model_inference_started"] is True
    assert result["scene_graph_v3"]["calibration"]["publishable"] is False


def test_disabled_visual_calibration_requires_measured_manifest_without_model_request():
    config = get_default_config("droid")
    config.dataset.droid_visual_calibration_preflight = False
    episode = _episode()
    episode.metadata["droid_manifest"].pop("extrinsic_validation")
    result = DROIDGTSceneGraphPipeline(
        config, segmentation_client=object()
    ).annotate(episode)
    assert result["success"] is False
    assert result["filtering"]["rejection_stage"] == (
        "visual_absolute_calibration_preflight"
    )
    assert result["filtering"]["model_inference_started"] is False
    assert result["performance"]["preflight_rejected_before_gpu"] is True
    assert "dual_view_gripper_depth_validation_missing" in result[
        "filtering"
    ]["rejection_reasons"]


def test_episode_annotator_droid_never_constructs_da3_and_serializes_filter(
    monkeypatch,
):
    def forbidden_metric_pipeline(**_kwargs):
        raise AssertionError("DROID must not construct SingleViewMetricPipeline")

    class FakeEEFTracker:
        def __init__(self, **_kwargs):
            pass

    monkeypatch.setattr(
        annotate_module, "SingleViewMetricPipeline", forbidden_metric_pipeline
    )
    import annotator.pipeline.calibration.eef_tracker as eef_module
    monkeypatch.setattr(eef_module, "EEFTracker", FakeEEFTracker)

    annotator = annotate_module.EpisodeAnnotator(
        get_default_config("droid"),
        depth_client=object(),
        gsam2_client=object(),
        cotracker_client=object(),
        enable_eef=False,
        logger=logging.getLogger(__name__),
    )
    assert annotator.pipeline is None
    assert annotator._depth_prefetch_executor is None

    report = {
        "status": "rejected",
        "stage": "offline_candidate_manifest",
        "episode_index": 3,
        "rejection_reasons": ["episode_not_in_approved_manifest"],
        "model_inference_started": False,
    }

    class RejectingLoader:
        def load_episode(self, episode_idx):
            raise DROIDPreflightRejected(episode_idx, report)

    annotator._loader = RejectingLoader()
    callbacks = []
    result = annotator.annotate(
        3, gpu_phase_complete_callback=lambda: callbacks.append(True)
    )
    assert result["success"] is False
    assert result["filtering"]["model_inference_started"] is False
    assert result["performance"]["da3_calls"] == 0
    assert callbacks == [True]
