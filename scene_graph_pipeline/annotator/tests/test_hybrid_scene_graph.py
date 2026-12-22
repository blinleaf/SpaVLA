"""Regression tests for the object-only hybrid scene graph."""

import json
import unittest
from types import SimpleNamespace

import numpy as np

from annotator.pipeline.scene_graph.hybrid_scene_graph import (
    FrameGeometry,
    HybridSceneGraph,
    HybridObjectNode,
    _axis_relations,
    _apply_dynamic_container_events,
    _apply_image_space_container_events,
    _aggregate_node,
    _apply_static_geometry_episode_consensus,
    _build_deformation_events,
    _event_region_mask,
    _fold_axis_payload,
    _inverse_relations,
    _relation_sample,
    _select_manipulated_object,
    _task_words_without_operated_target,
    _calibration_publishability,
    build_hybrid_scene_graph,
    clean_dynamic_geometry,
    detect_identity_conflicts,
    estimate_geometry_series,
)
from annotator.pipeline.scene_graph.temporal_object_graph import (
    MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
    validate_scene_graph_v3,
)


def _frame(index, center=None, *, valid=True):
    return FrameGeometry(
        frame_idx=index,
        center_base=(None if center is None else np.asarray(center, dtype=np.float64)),
        extents_m=(np.array([0.08, 0.04, 0.02]) if valid else None),
        rotation_base=(np.eye(3) if valid else None),
        confidence=0.9 if valid else 0.0,
        valid=valid,
        source="synthetic",
        quality_flags=[] if valid else ["missing"],
    )


def _node(instance_id, label, center, extents, *, role="static_object"):
    return HybridObjectNode(
        label=instance_id,
        semantic_label=label,
        display_name=label,
        role=role,
        geometry_status="valid",
        center_base=np.asarray(center, dtype=np.float64),
        extents_m=np.asarray(extents, dtype=np.float64),
        rotation_base=np.eye(3),
        center_std_m=np.zeros(3),
        confidence=1.0,
        n_observations=4,
        observation_ratio=1.0,
    )


class _FakeMetricEstimator:
    def estimate_single_frame(self, *, mask, **kwargs):
        del kwargs
        rows, cols = np.where(mask)
        width = float(cols.max() - cols.min() + 1)
        center = np.array([
            (float(cols.mean()) - 16.0) / 100.0,
            (16.0 - float(rows.mean())) / 100.0,
            1.0,
        ])
        return SimpleNamespace(
            center=center,
            obb_center=center,
            obb_extents=np.array([width / 100.0, 0.05, 0.02]),
            obb_rotation=np.eye(3),
            confidence=0.95,
            quality_flags=set(),
        )


class _RecordingMetricEstimator(_FakeMetricEstimator):
    def __init__(self):
        self.mask_areas = []

    def estimate_single_frame(self, *, mask, **kwargs):
        self.mask_areas.append(int(np.asarray(mask).astype(bool).sum()))
        return super().estimate_single_frame(mask=mask, **kwargs)


class _ForbiddenMetricEstimator:
    def estimate_single_frame(self, **_kwargs):
        raise AssertionError("precomputed DROID geometry must bypass estimation")


def _mask(x0, width=6, y0=12):
    result = np.zeros((32, 32), dtype=bool)
    result[y0:y0 + 6, x0:x0 + width] = True
    return result


def test_verified_target_does_not_reuse_stale_recovery_failure_code():
    graph = HybridSceneGraph(
        n_frames=1,
        manipulated_object="patterned_white_mug_01",
        manipulated_object_source="object_list",
        nodes=[],
        static_edges=[],
        dynamic_edges=[],
        snapshots={},
        identity_conflicts=[],
        quality={"calibration_status": "ok", "confidence": 0.5},
        manipulated_object_validation={"status": "verified"},
        motion_policy={
            "manipulated_object_recovery": {
                "failure_code": "target_recovery_failed",
            },
        },
        fatal_reasons=["required_instance_metric_unavailable:small_white_cup_01"],
    )

    status = graph.to_dict()["annotation_status"]
    assert status["success"] is False
    assert status["failure_code"] == "metric_graph_incomplete"


def _synthetic_inputs(quality_status="ok"):
    n_frames = 5
    dynamic_masks = [
        _mask(12, 6),
        _mask(14, 6),
        _mask(16, 10),
        _mask(18, 10),
        _mask(20, 6),
    ]
    masks = {
        "green cloth": dynamic_masks,
        "white bowl": [_mask(4, 6, 5) for _ in range(n_frames)],
        "wooden table": [_mask(23, 7, 23) for _ in range(n_frames)],
    }
    scores = {label: [0.9] * n_frames for label in masks}
    seed_metrics = {
        label: SimpleNamespace(
            obb_extents=np.array([0.08, 0.06, 0.03]),
            obb_rotation=np.eye(3),
        )
        for label in masks
    }
    alignment = SimpleNamespace(
        R_cb=np.eye(3),
        t_cb=np.zeros(3),
        scale=1.0,
        quality_status=quality_status,
        quality_report={
            "publishable": quality_status in {"ok", "weak"},
            "reproj_median_px": 3.0,
            "reproj_95p_px": 7.0,
        },
    )
    temporal_analysis = SimpleNamespace(
        objects={},
        manipulated_objects=[],
        active_object_segments=[],
        occlusion_edges=[],
        motion_policy={
            "dataset": "bridge",
            "object_mask_mode": "synthetic_verified",
            "manipulated_object_validation": {
                "version": "target_evidence_v1",
                "status": "verified",
                "requested_label": "green cloth",
                "selected_instance_id": "green cloth",
                "selected_instance_ids": ["green cloth"],
                "action_class": "deformable",
                "reason": "target_behavior_verified",
            },
        },
    )
    return {
        "labels": list(masks),
        "requested_manipulated_object": "green cloth",
        "per_frame_masks": masks,
        "per_frame_mask_scores": scores,
        "per_frame_depth": [np.ones((32, 32), dtype=np.float32) for _ in range(n_frames)],
        "intrinsics": np.array([[100.0, 0.0, 16.0], [0.0, 100.0, 16.0], [0.0, 0.0, 1.0]]),
        "alignment": alignment,
        "seed_object_metrics": seed_metrics,
        "support_surface_name": "wooden table",
        "task_instruction": "fold the green cloth",
        "tracking_source": "synthetic",
        "metric_estimator": _FakeMetricEstimator(),
        "temporal_analysis": temporal_analysis,
    }


class HybridSceneGraphTest(unittest.TestCase):
    def test_reference_words_consume_operated_phrase_but_keep_later_object(self):
        self.assertEqual(
            _task_words_without_operated_target(
                "Push the door handle down", "black door handle",
            ),
            ["push", "the", "down"],
        )
        self.assertEqual(
            _task_words_without_operated_target(
                "Push the door handle down and open the door",
                "black door handle",
            ),
            ["push", "the", "down", "and", "open", "the", "door"],
        )
        self.assertEqual(
            _task_words_without_operated_target(
                "Put the k-cup into the small black pot",
                "white coffee pod",
            ),
            ["put", "the", "into", "the", "small", "black", "pot"],
        )
        self.assertEqual(
            _task_words_without_operated_target(
                "Move the cup to the right", "patterned white mug",
            ),
            ["move", "the", "to", "the", "right"],
        )
        self.assertEqual(
            _task_words_without_operated_target(
                "Put it in the cup", "patterned white mug",
            ),
            ["put", "it", "in", "the", "cup"],
        )

    def test_precomputed_metric_geometry_bypasses_monocular_estimator(self):
        inputs = _synthetic_inputs()
        precomputed = {}
        for object_index, label in enumerate(inputs["labels"]):
            frames = []
            for frame_index in range(5):
                frame = _frame(
                    frame_index,
                    [0.1 * object_index, 0.0, 0.8 + 0.1 * object_index],
                )
                frame.source = "droid_gt_depth_fused_fixed_views"
                frames.append(frame)
            precomputed[label] = frames
        inputs["precomputed_frame_geometry"] = precomputed
        inputs["metric_geometry_contract"] = "droid_test_fixed_gt"
        inputs["metric_estimator"] = _ForbiddenMetricEstimator()

        graph = build_hybrid_scene_graph(**inputs)

        self.assertTrue(graph.metadata["precomputed_metric_geometry"])
        self.assertEqual(
            graph.metadata["metric_geometry_contract"],
            "droid_test_fixed_gt",
        )

    def test_sparse_dual_anchor_deformation_builds_localized_event(self):
        node = _node(
            "blue_cloth_01", "blue cloth", [0.0, 0.0, 1.0],
            [0.2, 0.1, 0.01], role="manipulated_object",
        )
        node.shape_mode = "deformable_observed"
        node.temporal_states = [
            {
                "frame_idx": frame_idx,
                "motion_state": "deforming" if frame_idx in (1, 3) else "static",
                "interaction_state": (
                    "actively_manipulated" if frame_idx in (1, 3) else "none"
                ),
                "shape_evidence_eligible": True,
                "confidence": 0.9,
                "eef_center_uv": [
                    8.0 if frame_idx <= 1 else 24.0,
                    16.0,
                ],
            }
            for frame_idx in range(5)
        ]
        source = np.zeros((32, 32), dtype=bool)
        target = np.zeros((32, 32), dtype=bool)
        source[8:24, 4:20] = True
        target[8:24, 12:28] = True
        masks = [source, source, source, target, target]
        alignment = SimpleNamespace(
            R_cb=np.eye(3), t_cb=np.zeros(3), scale=1.0,
        )

        events = _build_deformation_events(
            node,
            masks,
            [np.ones((32, 32), dtype=np.float32) for _ in masks],
            np.array([
                [100.0, 0.0, 16.0],
                [0.0, 100.0, 16.0],
                [0.0, 0.0, 1.0],
            ]),
            alignment,
        )

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["start_frame"], 1)
        self.assertEqual(events[0]["end_frame"], 3)
        registration = events[0]["object_frame_registration"]
        self.assertEqual(
            registration["method"], "centroid_pca_rigid_registration",
        )
        self.assertGreaterEqual(registration["registered_iou"], 0.99)

    def test_whole_object_deformation_fallback_does_not_invent_local_region(self):
        node = _node(
            "patterned_cloth_01", "patterned cloth", [0.0, 0.0, 1.0],
            [0.2, 0.1, 0.01], role="manipulated_object",
        )
        node.shape_mode = "deformable_observed"
        node.shape_evidence = {
            "positive_signals": 2,
            "required_positive_signals": 2,
            "high_quality_frames": 5,
        }
        node.motion_evidence = {
            "raw_deforming": True,
            "deformation_interaction_supported": True,
        }
        node.temporal_states = [
            {
                "frame_idx": frame_idx,
                "motion_state": "deforming",
                "interaction_state": "actively_manipulated",
                "shape_evidence_eligible": True,
                "robot_occluded": False,
                "confidence": 0.9,
                "eef_center_uv": [16.0, 16.0],
            }
            for frame_idx in range(5)
        ]
        node.frame_geometry = [
            _frame(frame_idx, [0.01 * frame_idx, 0.0, 1.0])
            for frame_idx in range(5)
        ]
        source = np.zeros((32, 32), dtype=bool)
        target = np.zeros((32, 32), dtype=bool)
        source[14:19, 14:19] = True
        target[12:21, 14:19] = True
        masks = [source, source, target, target, target]
        alignment = SimpleNamespace(
            R_cb=np.eye(3), t_cb=np.zeros(3), scale=1.0,
        )

        events = _build_deformation_events(
            node,
            masks,
            [np.ones((32, 32), dtype=np.float32) for _ in masks],
            np.array([
                [100.0, 0.0, 16.0],
                [0.0, 100.0, 16.0],
                [0.0, 0.0, 1.0],
            ]),
            alignment,
        )

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event_type"], "whole_object_deformation")
        self.assertEqual(events[0]["localization_scope"], "whole_object")
        self.assertIsNone(events[0]["stationary_region"])
        self.assertIn(
            "localized_stationary_region_unavailable",
            events[0]["evidence"],
        )

    def test_whole_object_deformation_fallback_requires_two_shape_signals(self):
        node = _node(
            "cloth_01", "cloth", [0.0, 0.0, 1.0],
            [0.2, 0.1, 0.01], role="manipulated_object",
        )
        node.shape_mode = "deformable_observed"
        node.shape_evidence = {
            "positive_signals": 1,
            "required_positive_signals": 2,
            "high_quality_frames": 5,
        }
        node.motion_evidence = {
            "raw_deforming": True,
            "deformation_interaction_supported": True,
        }
        node.temporal_states = [
            {
                "frame_idx": frame_idx,
                "motion_state": "deforming",
                "interaction_state": "actively_manipulated",
                "shape_evidence_eligible": True,
                "robot_occluded": False,
                "confidence": 0.9,
                "eef_center_uv": [16.0, 16.0],
            }
            for frame_idx in range(5)
        ]
        source = np.zeros((32, 32), dtype=bool)
        target = np.zeros((32, 32), dtype=bool)
        source[14:19, 14:19] = True
        target[12:21, 14:19] = True
        masks = [source, source, target, target, target]
        alignment = SimpleNamespace(
            R_cb=np.eye(3), t_cb=np.zeros(3), scale=1.0,
        )

        events = _build_deformation_events(
            node,
            masks,
            [np.ones((32, 32), dtype=np.float32) for _ in masks],
            np.array([
                [100.0, 0.0, 16.0],
                [0.0, 100.0, 16.0],
                [0.0, 0.0, 1.0],
            ]),
            alignment,
        )

        self.assertEqual(events, [])

    def test_verified_operated_identity_recovers_at_058_semantic_floor(self):
        inputs = _synthetic_inputs()
        inputs["instance_identity"] = {
            "green cloth": {
                "confidence": 0.32,
                "semantic_confidence": 0.59,
            },
        }

        graph = build_hybrid_scene_graph(**inputs)

        target = next(
            node for node in graph.nodes if node.label == "green cloth"
        )
        self.assertEqual(target.identity_confidence, 0.55)
        self.assertTrue(target.relation_ready)

    def test_static_metric_geometry_freezes_from_unoccluded_consensus(self):
        masks = [
            _mask(4), _mask(4), _mask(9, width=3), _mask(10, width=2),
            _mask(4),
        ]
        states = [
            {
                "state_frozen": True,
                "robot_occluded": frame_idx in {2, 3},
                "visibility_state": (
                    "partially_occluded" if frame_idx in {2, 3} else "visible"
                ),
            }
            for frame_idx in range(5)
        ]
        frames = estimate_geometry_series(
            label="metal_pot_01",
            semantic_label="metal pot",
            masks=masks,
            mask_scores=[0.9] * 5,
            per_frame_depth=[np.ones((32, 32), dtype=np.float32)] * 5,
            intrinsics=np.array([
                [100.0, 0.0, 16.0],
                [0.0, 100.0, 16.0],
                [0.0, 0.0, 1.0],
            ]),
            alignment=SimpleNamespace(
                R_cb=np.eye(3), t_cb=np.zeros(3), scale=1.0,
            ),
            metric_estimator=_FakeMetricEstimator(),
            dynamic=False,
            full_geometry_frame_indices=range(5),
            temporal_states=states,
        )

        self.assertTrue(all(item.valid for item in frames))
        self.assertTrue(all(
            item.source == "static_episode_consensus" for item in frames
        ))
        for item in frames[1:]:
            np.testing.assert_allclose(item.center_base, frames[0].center_base)
        self.assertIn(
            "static_geometry_episode_consensus", frames[2].quality_flags,
        )

    def test_precomputed_static_geometry_uses_same_occlusion_consensus(self):
        frames = [
            _frame(index, center)
            for index, center in enumerate((
                [0.00, 0.0, 1.0],
                [0.01, 0.0, 1.0],
                [0.40, 0.0, 1.0],
                [-0.35, 0.0, 1.0],
                [0.02, 0.0, 1.0],
            ))
        ]
        states = [
            {
                "state_frozen": True,
                "robot_occluded": index in {2, 3},
                "visibility_state": (
                    "partially_occluded" if index in {2, 3} else "visible"
                ),
            }
            for index in range(5)
        ]

        applied = _apply_static_geometry_episode_consensus(frames, states)

        self.assertTrue(applied)
        self.assertTrue(all(
            item.source == "static_episode_consensus" for item in frames
        ))
        for item in frames[1:]:
            np.testing.assert_allclose(item.center_base, frames[0].center_base)

    def test_static_metric_geometry_uses_lowest_occlusion_when_arm_never_leaves(self):
        masks = [
            _mask(4), _mask(5), _mask(8), _mask(10, width=3), _mask(6),
        ]
        states = [
            {
                "state_frozen": True,
                "robot_occluded": True,
                "visibility_state": "partially_occluded",
                "occlusion_fraction": fraction,
            }
            for fraction in (0.08, 0.12, 0.55, 0.72, 0.18)
        ]
        frames = estimate_geometry_series(
            label="white_surface_01",
            semantic_label="white surface",
            masks=masks,
            mask_scores=[0.9] * 5,
            per_frame_depth=[np.ones((32, 32), dtype=np.float32)] * 5,
            intrinsics=np.array([
                [100.0, 0.0, 16.0],
                [0.0, 100.0, 16.0],
                [0.0, 0.0, 1.0],
            ]),
            alignment=SimpleNamespace(
                R_cb=np.eye(3), t_cb=np.zeros(3), scale=1.0,
            ),
            metric_estimator=_FakeMetricEstimator(),
            dynamic=False,
            full_geometry_frame_indices=range(5),
            temporal_states=states,
        )

        self.assertTrue(all(
            item.source == "static_episode_consensus" for item in frames
        ))
        for item in frames[1:]:
            np.testing.assert_allclose(item.center_base, frames[0].center_base)
        self.assertTrue(all(
            "static_geometry_lowest_occlusion_consensus"
            in item.quality_flags for item in frames
        ))

        node = _aggregate_node(
            "white_surface_01", "white surface", "white surface #1",
            "support_surface", frames, conflicted=False, n_frames=5,
        )
        payload = node.to_dict()
        self.assertEqual(payload["geometry_source"], "static_episode_consensus")
        self.assertIn(
            "static_geometry_lowest_occlusion_consensus",
            payload["quality_flags"],
        )
        self.assertIsNotNone(payload["geometry_uncertainty_p95_m"])

    def test_aggregate_node_serializes_components_and_tool_interaction(self):
        frames = [
            _frame(frame_idx, [0.02 * frame_idx, 0.0, 0.02])
            for frame_idx in range(5)
        ]
        node = _aggregate_node(
            "black_pellets_01",
            "black pellets",
            "black pellets #1",
            "manipulated_object",
            frames,
            conflicted=False,
            n_frames=5,
            identity_flags=["aggregate_union_mask", "tool_mediated_motion"],
            instance_kind="aggregate",
            aggregate_component_counts=[7, 8, 9, 6, 5],
        )

        payload = node.to_dict()
        self.assertEqual(payload["instance_kind"], "aggregate")
        self.assertEqual(payload["shape_prior"], "aggregate")
        self.assertEqual(payload["shape_mode"], "deformable_observed")
        self.assertEqual(payload["interaction_evidence"], "tool_mediated_motion")
        self.assertEqual(payload["aggregate_component_counts"], [7, 8, 9, 6, 5])

    def test_stationary_control_is_verified_without_fake_translation(self):
        frames = [
            _frame(frame_idx, [0.40, -0.20, 0.05])
            for frame_idx in range(5)
        ]
        node = _aggregate_node(
            "red_button_01",
            "red button",
            "red button #1",
            "manipulated_object",
            frames,
            conflicted=False,
            n_frames=5,
            temporal_info={
                "motion_evidence": {
                    "target_recovery_stationary_articulated_control": True,
                },
            },
        )

        payload = node.to_dict()
        self.assertEqual(payload["trajectory_span_m"], 0.0)
        self.assertEqual(
            payload["interaction_evidence"], "articulated_state_change",
        )
        self.assertNotIn(
            "manipulated_object_interaction_unverified",
            payload["quality_flags"],
        )

    def test_borderline_calibration_requires_explicit_strong_fit_diagnostic(self):
        alignment = SimpleNamespace(
            R_cb=np.eye(3),
            t_cb=np.zeros(3),
            scale=1.0,
            quality_status="weak",
            quality_report={
                "publishable": True,
                "reproj_median_px": 21.2,
                "reproj_95p_px": 28.5,
                "reasons": [],
            },
        )
        publishable, reasons = _calibration_publishability(alignment)
        self.assertFalse(publishable)
        self.assertIn(
            "calibration_reprojection_median_unpublishable", reasons,
        )

        alignment.quality_report["reasons"] = [
            "borderline_holdout_supported_by_strong_fit:21.20>20",
        ]
        publishable, reasons = _calibration_publishability(alignment)
        self.assertTrue(publishable)
        self.assertEqual(reasons, [])

    def test_axis_convention_and_inverse(self):
        relations = _axis_relations(
            np.array([0.10, 0.20, 0.30]), np.array([0.03, 0.03, 0.03]),
        )
        self.assertEqual(
            relations,
            {"x": "in_front_of", "y": "left_of", "z": "above"},
        )
        self.assertEqual(
            _inverse_relations(relations),
            {"x": "behind", "y": "right_of", "z": "below"},
        )

    def test_precision_relations_emit_support_containment_and_abstain(self):
        table = _node(
            "table_01", "wooden table", [0.0, 0.0, 0.0],
            [0.6, 0.6, 0.02], role="support_surface",
        )
        cup = _node(
            "cup_01", "cup", [0.01, 0.0, 0.06],
            [0.06, 0.06, 0.10],
        )
        on_sample = _relation_sample(cup, table)
        self.assertIn("on", on_sample["relations"])
        self.assertIn("supports", on_sample["inverse_relations"])
        self.assertIn("x", on_sample["abstained_axes"])

        box = _node(
            "box_01", "cardboard box", [0.0, 0.0, 0.1],
            [0.4, 0.4, 0.4],
        )
        item = _node(
            "item_01", "red block", [0.0, 0.0, 0.1],
            [0.05, 0.05, 0.05],
        )
        in_sample = _relation_sample(item, box)
        self.assertIn("in", in_sample["relations"])
        self.assertIn("contains", in_sample["inverse_relations"])

    def test_dynamic_container_event_emits_entering_then_persistent_in(self):
        item = _node(
            "red_item_01", "red item", [0.0, 0.0, 0.02],
            [0.03, 0.02, 0.02], role="manipulated_object",
        )
        pot = _node(
            "pot_01", "metal pot", [0.0, 0.0, 0.0],
            [0.12, 0.10, 0.04],
        )
        heights = [0.07, 0.06, 0.045, 0.028, 0.02, 0.018, 0.017]
        samples = []
        for frame_idx, height in enumerate(heights):
            samples.append({
                "frame_idx": frame_idx,
                "valid": True,
                "trusted": True,
                "delta_xyz_m": [0.0, 0.0, height],
                "relations": ["near"],
                "inverse_relations": ["near"],
            })
        _apply_dynamic_container_events(samples, item, pot)
        self.assertTrue(any(
            "entering" in sample["relations"] for sample in samples[:-3]
        ))
        self.assertTrue(all(
            "in" in sample["relations"] for sample in samples[-3:]
        ))
        self.assertTrue(all(
            "contains" in sample["inverse_relations"]
            for sample in samples[-3:]
        ))

    def test_image_space_container_event_survives_missing_metric_geometry(self):
        item = _node(
            "red_item_01", "red item", [0.0, 0.0, 0.02],
            [0.03, 0.02, 0.02], role="manipulated_object",
        )
        pot = _node(
            "pot_01", "metal pot", [0.0, 0.0, 0.0],
            [0.12, 0.10, 0.04],
        )
        y_values = [82, 88, 98, 112, 130, 150, 162, 164, 165]
        item.temporal_states = [
            {
                "frame_idx": frame_idx,
                "center_uv": [126.0, float(y)],
                "confidence": 0.85,
                "occluded_by": ["pot_01"] if frame_idx >= 4 else [],
            }
            for frame_idx, y in enumerate(y_values)
        ]
        pot.temporal_states = [
            {
                "frame_idx": frame_idx,
                "amodal_bbox_uv": [86.0, 120.0, 178.0, 188.0],
                "confidence": 0.9,
            }
            for frame_idx in range(len(y_values))
        ]
        samples = [
            {
                "frame_idx": frame_idx,
                "valid": False,
                "trusted": False,
                "delta_xyz_m": None,
                "relations": [],
                "inverse_relations": [],
                "confidence": 0.0,
                "reasons": ["dynamic_geometry_invalid"],
            }
            for frame_idx in range(len(y_values))
        ]
        _apply_image_space_container_events(samples, item, pot)
        self.assertTrue(any(
            "entering" in sample["relations"] for sample in samples
        ))
        self.assertTrue(all(
            "in" in sample["relations"] for sample in samples[-3:]
        ))
        self.assertTrue(all(
            sample.get("image_space_valid") and not sample["trusted"]
            for sample in samples[-3:]
        ))
        self.assertEqual(
            samples[-1]["container_event"]["coordinate_space"], "image_uv",
        )

    def test_identity_conflict_requires_repeated_high_overlap(self):
        shared = [_mask(4) for _ in range(4)]
        distinct = [_mask(20) for _ in range(4)]
        conflicts = detect_identity_conflicts({
            "cup": shared,
            "mug": [item.copy() for item in shared],
            "plate": distinct,
        })
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["labels"], ["cup", "mug"])

    def test_deformation_event_region_accepts_boolean_masks(self):
        mask = np.zeros((32, 32), dtype=bool)
        mask[4:28, 4:28] = True
        region = _event_region_mask(mask, [16.0, 16.0], np.zeros_like(mask))
        self.assertEqual(region.dtype, np.bool_)
        self.assertGreater(int(region.sum()), 20)
        self.assertTrue(np.all(region <= mask))

        active = np.zeros((32, 32), dtype=bool)
        stationary = np.zeros((32, 32), dtype=bool)
        active[6:26, 5:16] = True
        stationary[6:26, 16:27] = True
        axis = _fold_axis_payload(
            active,
            stationary,
            np.ones((32, 32), dtype=np.float32),
            np.asarray([
                [100.0, 0.0, 16.0],
                [0.0, 100.0, 16.0],
                [0.0, 0.0, 1.0],
            ]),
            SimpleNamespace(
                R_cb=np.eye(3), t_cb=np.zeros(3), scale=1.0,
            ),
        )
        self.assertIsNotNone(axis)
        self.assertGreater(axis["length_m"], 0.0)

    def test_exact_seed_conflict_survives_empty_propagation(self):
        shared = _mask(4)
        empty = np.zeros_like(shared)
        conflicts = detect_identity_conflicts({
            "tray": [shared, empty, empty],
            "rack": [shared.copy(), empty, empty],
        })
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["max_mask_iou"], 1.0)
        self.assertFalse(conflicts[0]["fatal"])
        self.assertEqual(conflicts[0]["type"], "transient_frame_collision")
        self.assertEqual(conflicts[0]["conflict_frames"], [0])

    def test_explicit_target_cannot_fall_back_to_destination_identity(self):
        geometry = {
            "blue_bowl_01": [
                _frame(index, [0.17, 0.0, 0.0]) for index in range(4)
            ],
        }
        selected, source, evidence = _select_manipulated_object(
            "green pear",
            geometry,
            semantic_labels={"blue_bowl_01": "blue bowl"},
            eef_positions=np.zeros((4, 3), dtype=np.float64),
        )

        self.assertIsNone(selected)
        self.assertEqual(source, "unknown")
        self.assertIn(
            "requested_semantic_target_unavailable",
            evidence["rejection_reasons"],
        )

    def test_no_target_eef_fallback_uses_modest_18cm_bound(self):
        geometry = {
            "green_block_01": [
                _frame(index, [0.17, 0.0, 0.0]) for index in range(4)
            ],
        }
        selected, source, evidence = _select_manipulated_object(
            None,
            geometry,
            semantic_labels={"green_block_01": "green block"},
            eef_positions=np.zeros((4, 3), dtype=np.float64),
        )

        self.assertEqual(selected, "green_block_01")
        self.assertEqual(source, "eef_interaction_fallback")
        self.assertEqual(evidence["maximum_eef_distance_m"], 0.18)
        self.assertEqual(evidence["status"], "accepted")

    def test_short_gap_interpolates_but_long_gap_remains_invalid(self):
        original = [
            _frame(0, [0.0, 0.0, 0.0]),
            _frame(1, valid=False),
            _frame(2, [0.04, 0.0, 0.0]),
            _frame(3, valid=False),
            _frame(4, valid=False),
            _frame(5, valid=False),
            _frame(6, [0.08, 0.0, 0.0]),
        ]
        cleaned = clean_dynamic_geometry(original, max_interpolation_gap=2)
        self.assertTrue(cleaned[1].valid)
        np.testing.assert_allclose(cleaned[1].center_base, [0.02, 0.0, 0.0])
        self.assertFalse(cleaned[3].valid)
        self.assertFalse(cleaned[4].valid)
        self.assertFalse(cleaned[5].valid)
        self.assertFalse(original[1].valid, "cleaning must not mutate caller data")

    def test_default_interpolation_covers_three_frame_occlusion_boundary(self):
        original = [
            _frame(0, [0.0, 0.0, 0.0]),
            _frame(1, valid=False),
            _frame(2, valid=False),
            _frame(3, valid=False),
            _frame(4, [0.04, 0.0, 0.0]),
        ]

        cleaned = clean_dynamic_geometry(original)

        self.assertTrue(all(item.valid for item in cleaned))
        for index in (1, 2, 3):
            self.assertEqual(cleaned[index].source, "short_gap_interpolation")
            self.assertLessEqual(
                cleaned[index].uncertainty_m,
                MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
            )

    def test_verified_release_endpoint_supersedes_single_view_jump_outlier(self):
        frames = [
            _frame(index, [0.005 * index, 0.0, 0.75])
            for index in range(10)
        ]
        for frame in frames:
            frame.source = "droid_gt_depth_single_fixed_view"
            frame.uncertainty_m = 0.02
        # The first jump happens to resemble EEF motion, so a forward-only
        # cleaner retains it.  The independently verified release endpoint
        # proves that this preceding single-view centre was the outlier.
        frames[8].center_base = np.asarray([0.20, 0.0, 0.75])
        frames[9].quality_flags.append(
            "direct_fixed_wrist_gt_depth_release_consensus_verified"
        )
        eef = np.zeros((10, 3), dtype=np.float64)
        eef[8, 0] = 0.20
        eef[9, 0] = 0.20

        cleaned = clean_dynamic_geometry(
            frames,
            eef_positions=eef,
            allow_rigid_eef_prediction=False,
        )

        self.assertTrue(cleaned[9].valid)
        self.assertIn(
            "direct_fixed_wrist_gt_depth_release_consensus_verified",
            cleaned[9].quality_flags,
        )
        self.assertTrue(cleaned[8].valid)
        self.assertEqual(cleaned[8].source, "short_gap_interpolation")
        self.assertIn(
            "superseded_by_verified_release_endpoint",
            cleaned[8].quality_flags,
        )

    def test_temporal_endpoint_propagates_metric_anchor_uncertainty(self):
        original = [
            _frame(index, [0.001 * index, 0.0, 0.0])
            for index in range(5)
        ] + [_frame(5, valid=False)]
        for frame in original[:5]:
            frame.uncertainty_m = 0.025

        cleaned = clean_dynamic_geometry(
            original,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
        )

        self.assertTrue(cleaned[5].valid)
        self.assertEqual(cleaned[5].source, "temporal_cv_endpoint_hold")
        self.assertGreaterEqual(cleaned[5].uncertainty_m, 0.025)

    def test_single_robot_occluded_dynamic_endpoint_uses_stable_metric_steps(self):
        frames = [
            _frame(index, [0.001 * index, 0.0, 0.75])
            for index in range(3)
        ] + [_frame(3, valid=False)]
        for frame in frames[:3]:
            frame.uncertainty_m = 0.029
            frame.source = "flow_fused_depth"
        frames[3].source = "flow_predicted_visible_depth"
        frames[3].uncertainty_m = 0.029
        frames[3].quality_flags.append("unsupported_trajectory_jump")
        states = [{
            "frame_idx": index,
            "observed": index < 3,
            "mask_source": (
                "flow_fused" if index < 3 else "flow_predicted_visible"
            ),
            "interaction_state": "actively_manipulated",
            "robot_occluded": index == 3,
            "flow_visible_fraction": 0.4,
            "flow_collision_instance": None,
        } for index in range(4)]

        cleaned = clean_dynamic_geometry(
            frames, temporal_states=states,
        )

        self.assertTrue(cleaned[3].valid)
        self.assertEqual(
            cleaned[3].source, "bounded_dynamic_endpoint_prediction",
        )
        np.testing.assert_allclose(
            cleaned[3].center_base, [0.003, 0.0, 0.75], atol=1e-6,
        )
        self.assertLessEqual(
            cleaned[3].uncertainty_m,
            MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
        )

    def test_dynamic_endpoint_completion_rejects_visible_or_multiframe_gap(self):
        for robot_occluded, missing_count in ((False, 1), (True, 2)):
            frame_count = 3 + missing_count
            frames = [
                _frame(index, [0.001 * index, 0.0, 0.75])
                for index in range(3)
            ] + [
                _frame(index, valid=False)
                for index in range(3, frame_count)
            ]
            for frame in frames[:3]:
                frame.uncertainty_m = 0.01
            for frame in frames[3:]:
                frame.source = "flow_predicted_visible_depth"
                frame.uncertainty_m = 0.01
            states = [{
                "frame_idx": index,
                "observed": index < 3,
                "mask_source": (
                    "flow_fused" if index < 3 else
                    "flow_predicted_visible"
                ),
                "interaction_state": "actively_manipulated",
                "robot_occluded": robot_occluded and index >= 3,
                "flow_visible_fraction": 0.4,
                "flow_collision_instance": None,
            } for index in range(frame_count)]

            cleaned = clean_dynamic_geometry(
                frames, temporal_states=states,
            )

            self.assertFalse(cleaned[-1].valid)

    def test_four_frame_gap_requires_verified_local_rigid_occlusion(self):
        eef = np.asarray([
            [0.01 * index, 0.0, 0.50] for index in range(6)
        ])
        offset = np.asarray([0.02, -0.01, 0.03])
        frames = [
            _frame(index, eef[index] + offset)
            if index in {0, 5} else _frame(index, valid=False)
            for index in range(6)
        ]
        quaternions = np.tile(
            np.asarray([1.0, 0.0, 0.0, 0.0]), (6, 1),
        )
        temporal_states = [
            {
                "frame_idx": index,
                "observed": index in {0, 5},
                "mask_source": (
                    "sam31_observed" if index in {0, 5}
                    else "flow_predicted_occluded"
                ),
                "robot_occluded": index not in {0, 5},
                "motion_state": "moving",
                "interaction_state": "actively_manipulated",
                "publication_visibility_state": (
                    None if index in {0, 5} else "occluded"
                ),
            }
            for index in range(6)
        ]

        cleaned = clean_dynamic_geometry(
            frames,
            eef_positions=eef,
            eef_quaternions=quaternions,
            gripper_open_fraction=np.zeros(6),
            temporal_states=temporal_states,
        )

        self.assertTrue(all(item.valid for item in cleaned))
        for index in range(1, 5):
            self.assertEqual(
                cleaned[index].source,
                "verified_rigid_occlusion_pose_interpolation",
            )
            self.assertLessEqual(
                cleaned[index].uncertainty_m,
                MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
            )

    def test_four_frame_gap_accepts_nearby_semantic_boundary_support(self):
        frame_count = 10
        eef = np.asarray([
            [0.005 * index, 0.0, 0.50] for index in range(frame_count)
        ])
        offset = np.asarray([0.02, -0.01, 0.03])
        frames = [
            _frame(index, eef[index] + offset)
            if index not in {3, 4, 5, 6} else _frame(index, valid=False)
            for index in range(frame_count)
        ]
        for index in (2, 7):
            frames[index].uncertainty_m = 0.02
            frames[index].source = "flow_predicted_visible_depth"
        quaternions = np.tile(
            np.asarray([1.0, 0.0, 0.0, 0.0]), (frame_count, 1),
        )
        states = []
        for index in range(frame_count):
            direct = index in {1, 8}
            missing = index in {3, 4, 5, 6}
            states.append({
                "frame_idx": index,
                "observed": direct,
                "mask_source": (
                    "sam31_observed" if direct else
                    "flow_predicted_occluded" if missing else
                    "flow_predicted_visible"
                ),
                "robot_occluded": missing,
                "motion_state": "static",
                "interaction_state": "none",
                "publication_visibility_state": (
                    "occluded" if missing else None
                ),
                "flow_visible_fraction": 0.5 if missing else 1.0,
                "flow_collision_instance": None,
            })

        cleaned = clean_dynamic_geometry(
            frames,
            eef_positions=eef,
            eef_quaternions=quaternions,
            gripper_open_fraction=np.zeros(frame_count),
            temporal_states=states,
        )

        for index in range(3, 7):
            self.assertTrue(cleaned[index].valid)
            self.assertEqual(
                cleaned[index].source,
                "verified_rigid_occlusion_pose_interpolation",
            )
            self.assertLessEqual(
                cleaned[index].uncertainty_m,
                MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
            )

    def test_four_frame_precontact_gap_uses_bounded_metric_interpolation(self):
        frame_count = 10
        frames = [
            _frame(index, [0.002 * index, 0.0, 0.75])
            if index not in {3, 4, 5, 6} else _frame(index, valid=False)
            for index in range(frame_count)
        ]
        for index in (2, 7):
            frames[index].uncertainty_m = 0.02
            frames[index].source = "flow_predicted_visible_depth"
        states = []
        for index in range(frame_count):
            direct = index in {1, 8}
            missing = index in {3, 4, 5, 6}
            states.append({
                "frame_idx": index,
                "observed": direct,
                "mask_source": (
                    "sam31_observed" if direct else
                    "flow_predicted_occluded" if missing else
                    "flow_predicted_visible"
                ),
                "robot_occluded": missing,
                "interaction_state": "none",
                "publication_visibility_state": (
                    "occluded" if missing else None
                ),
                "flow_visible_fraction": 0.5 if missing else 1.0,
                "flow_collision_instance": None,
            })
        eef = np.zeros((frame_count, 3), dtype=np.float64)
        quaternions = np.tile(
            np.asarray([1.0, 0.0, 0.0, 0.0]), (frame_count, 1),
        )

        cleaned = clean_dynamic_geometry(
            frames,
            eef_positions=eef,
            eef_quaternions=quaternions,
            gripper_open_fraction=np.ones(frame_count),
            temporal_states=states,
        )

        for index in range(3, 7):
            self.assertTrue(cleaned[index].valid)
            self.assertEqual(
                cleaned[index].source,
                "bounded_metric_occlusion_interpolation",
            )
            self.assertLessEqual(
                cleaned[index].uncertainty_m,
                MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
            )

        frames[7].center_base = np.asarray([0.08, 0.0, 0.75])
        rejected = clean_dynamic_geometry(
            frames,
            eef_positions=eef,
            eef_quaternions=quaternions,
            gripper_open_fraction=np.ones(frame_count),
            temporal_states=states,
        )
        self.assertNotEqual(
            rejected[3].source,
            "bounded_metric_occlusion_interpolation",
        )

    def test_completion_stage_boundary_closes_short_metric_seam(self):
        frame_count = 12
        measured_x = {
            0: 0.0,
            1: 0.20,
            2: -0.20,
            3: 0.20,
            4: 0.0,
            9: 0.025,
            10: 0.025,
            11: 0.025,
        }
        frames = [
            _frame(index, [measured_x[index], 0.0, 0.75])
            if index in measured_x else _frame(index, valid=False)
            for index in range(frame_count)
        ]
        for item in frames:
            if item.valid:
                item.uncertainty_m = 0.01
        states = [{
            "frame_idx": index,
            "observed": index in measured_x,
            "mask_source": (
                "sam31_observed" if index in measured_x else "none"
            ),
            "robot_occluded": index not in measured_x,
            "interaction_state": (
                "actively_manipulated" if index <= 6 else "none"
            ),
            "motion_state": "moving" if index <= 6 else "static",
        } for index in range(frame_count)]

        cleaned = clean_dynamic_geometry(
            frames,
            temporal_states=states,
        )

        for index in (5, 6):
            self.assertTrue(cleaned[index].valid)
            self.assertEqual(
                cleaned[index].source,
                "post_completion_metric_seam_interpolation",
            )
            self.assertLessEqual(
                cleaned[index].uncertainty_m,
                MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
            )

    def test_four_frame_gap_rejects_open_gripper_or_offset_change(self):
        eef = np.asarray([
            [0.01 * index, 0.0, 0.50] for index in range(6)
        ])
        offset = np.asarray([0.02, -0.01, 0.03])
        quaternions = np.tile(
            np.asarray([1.0, 0.0, 0.0, 0.0]), (6, 1),
        )
        temporal_states = [
            {
                "frame_idx": index,
                "observed": index in {0, 5},
                "mask_source": (
                    "sam31_observed" if index in {0, 5}
                    else "flow_predicted_occluded"
                ),
                "robot_occluded": index not in {0, 5},
                "motion_state": "moving",
                "interaction_state": "actively_manipulated",
                "publication_visibility_state": "occluded",
            }
            for index in range(6)
        ]

        for name, opening, right_offset in (
            ("open", np.ones(6), offset),
            (
                "offset_changed", np.zeros(6),
                offset + np.asarray([0.04, 0.0, 0.0]),
            ),
        ):
            with self.subTest(name=name):
                frames = [
                    _frame(
                        index,
                        eef[index] + (right_offset if index == 5 else offset),
                    )
                    if index in {0, 5} else _frame(index, valid=False)
                    for index in range(6)
                ]
                cleaned = clean_dynamic_geometry(
                    frames,
                    eef_positions=eef,
                    eef_quaternions=quaternions,
                    gripper_open_fraction=opening,
                    temporal_states=temporal_states,
                )
                self.assertFalse(any(
                    cleaned[index].valid for index in range(1, 5)
                ))

    def test_four_frame_gap_uses_cross_validated_time_varying_eef_offset(self):
        frame_count = 10
        eef = np.asarray([
            [0.005 * index, 0.0, 0.50]
            for index in range(frame_count)
        ])
        quaternions = np.tile(
            np.asarray([1.0, 0.0, 0.0, 0.0]), (frame_count, 1),
        )
        measurement_indices = {0, 1, 2, 3, 8, 9}
        frames = []
        for index in range(frame_count):
            if index in measurement_indices:
                offset = np.asarray([0.02 + 0.01 * index, 0.0, 0.03])
                frames.append(_frame(index, eef[index] + offset))
            else:
                frames.append(_frame(index, valid=False))
        states = [
            {
                "frame_idx": index,
                "observed": index in measurement_indices,
                "mask_source": (
                    "sam31_observed"
                    if index in measurement_indices
                    else "flow_predicted_occluded"
                ),
                "robot_occluded": index not in measurement_indices,
                "motion_state": "moving",
                "interaction_state": "actively_manipulated",
                "publication_visibility_state": (
                    "occluded" if index not in measurement_indices else None
                ),
            }
            for index in range(frame_count)
        ]

        cleaned = clean_dynamic_geometry(
            frames,
            eef_positions=eef,
            eef_quaternions=quaternions,
            gripper_open_fraction=np.zeros(frame_count),
            temporal_states=states,
        )

        for index in range(4, 8):
            self.assertTrue(cleaned[index].valid)
            self.assertEqual(
                cleaned[index].source,
                "cross_validated_local_eef_offset_interpolation",
            )
            self.assertLessEqual(
                cleaned[index].uncertainty_m,
                MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
            )

    def test_verified_eef_transform_fills_long_rigid_gap(self):
        eef = np.asarray([
            [0.00, 0.00, 0.50],
            [0.01, 0.00, 0.50],
            [0.02, 0.00, 0.50],
            [0.03, 0.00, 0.50],
            [0.04, 0.00, 0.50],
            [0.05, 0.00, 0.50],
        ])
        offset = np.asarray([0.02, -0.01, 0.03])
        frames = [
            _frame(index, eef[index] + offset, valid=True)
            if index < 3 else _frame(index, None, valid=False)
            for index in range(6)
        ]
        states = [
            {
                "frame_idx": index,
                "interaction_state": "actively_manipulated",
                "eef_proximity": 1.0,
            }
            for index in range(6)
        ]
        cleaned = clean_dynamic_geometry(
            frames,
            eef_positions=eef,
            temporal_states=states,
            max_interpolation_gap=0,
        )
        for index in range(3, 6):
            self.assertTrue(cleaned[index].valid)
            self.assertEqual(cleaned[index].source, "eef_rigid_prediction")
            np.testing.assert_allclose(
                cleaned[index].center_base, eef[index] + offset,
            )
            self.assertGreater(cleaned[index].uncertainty_m, 0.0)

    def test_cross_validated_eef_transform_accepts_sub_three_cm_dispersion(self):
        eef = np.column_stack([
            0.01 * np.arange(10),
            np.zeros(10),
            np.full(10, 0.50),
        ])
        offsets = {
            0: np.asarray([0.020, -0.010, 0.030]),
            2: np.asarray([0.035, -0.010, 0.030]),
            4: np.asarray([0.005, -0.010, 0.030]),
            6: np.asarray([0.030, -0.010, 0.030]),
        }
        frames = [
            _frame(index, eef[index] + offsets[index])
            if index in offsets else _frame(index, None, valid=False)
            for index in range(10)
        ]
        states = [
            {
                "frame_idx": index,
                "interaction_state": "actively_manipulated",
                "eef_proximity": 1.0,
            }
            for index in range(10)
        ]

        cleaned = clean_dynamic_geometry(
            frames,
            eef_positions=eef,
            temporal_states=states,
            max_interpolation_gap=0,
        )

        for index in (7, 8, 9):
            self.assertTrue(cleaned[index].valid)
            self.assertEqual(cleaned[index].source, "eef_rigid_prediction")
            self.assertLessEqual(
                cleaned[index].uncertainty_m,
                MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
            )

    def test_deformable_centroid_can_follow_cross_validated_eef_without_rigid_shape(self):
        eef = np.column_stack([
            0.01 * np.arange(7),
            np.zeros(7),
            np.full(7, 0.50),
        ])
        offset = np.asarray([0.02, -0.01, 0.03])
        frames = [
            _frame(index, eef[index] + offset)
            if index < 4 else _frame(index, None, valid=False)
            for index in range(7)
        ]
        states = [{
            "frame_idx": index,
            "interaction_state": "actively_manipulated",
            "eef_proximity": 1.0,
        } for index in range(7)]

        cleaned = clean_dynamic_geometry(
            frames,
            eef_positions=eef,
            temporal_states=states,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
        )

        for index in range(4, 7):
            self.assertTrue(cleaned[index].valid)
            self.assertEqual(cleaned[index].source, "eef_centroid_prediction")
            self.assertIsNone(cleaned[index].extents_m)
            self.assertIsNone(cleaned[index].rotation_base)
            np.testing.assert_allclose(
                cleaned[index].center_base, eef[index] + offset,
            )

    def test_nonrigid_centroid_uses_cross_validated_time_varying_eef_offset(self):
        eef = np.column_stack([
            0.01 * np.arange(10),
            np.zeros(10),
            np.full(10, 0.50),
        ])
        anchor_indices = {0, 2, 4, 6}
        frames = []
        for index in range(10):
            if index not in anchor_indices:
                frames.append(_frame(index, None, valid=False))
                continue
            changing_offset = np.asarray([0.02, 0.015 * index, 0.03])
            frames.append(_frame(index, eef[index] + changing_offset))
        states = [{
            "frame_idx": index,
            "interaction_state": "actively_manipulated",
            "eef_proximity": 1.0,
        } for index in range(10)]

        cleaned = clean_dynamic_geometry(
            frames,
            eef_positions=eef,
            temporal_states=states,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
        )

        self.assertTrue(all(item.valid for item in cleaned))
        self.assertEqual(
            cleaned[3].source, "eef_centroid_offset_interpolation",
        )
        np.testing.assert_allclose(
            cleaned[3].center_base,
            eef[3] + np.asarray([0.02, 0.045, 0.03]),
        )
        self.assertLessEqual(
            cleaned[3].uncertainty_m,
            MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
        )

    def test_prismatic_drawer_uses_closed_gripper_progress_between_metric_endpoints(self):
        frame_count = 16
        start = np.asarray([0.20, -0.04, 0.03])
        end = np.asarray([0.08, -0.04, 0.03])
        anchor_centers = {
            0: start + np.asarray([0.001, 0.0, 0.0]),
            1: start - np.asarray([0.001, 0.0, 0.0]),
            2: start,
            15: end,
        }
        frames = [
            _frame(index, anchor_centers[index])
            if index in anchor_centers
            else _frame(index, None, valid=False)
            for index in range(frame_count)
        ]
        for index in anchor_centers:
            frames[index].uncertainty_m = 0.01
        frames[0].uncertainty_m = 0.0335
        eef = np.zeros((frame_count, 3), dtype=np.float64)
        eef[:, 2] = 0.05
        eef[5:13, 1] = np.linspace(0.0, 0.11, 8)
        eef[13:, 1] = 0.11
        opening = np.ones(frame_count, dtype=np.float64)
        opening[5:13] = 0.10
        states = [{
            "frame_idx": index,
            "observed": index in anchor_centers,
            "robot_occluded": index not in anchor_centers,
            "mask_source": (
                "sam31_observed" if index in anchor_centers
                else "flow_predicted_occluded"
            ),
            "interaction_state": (
                "actively_manipulated" if 5 <= index <= 12 else "none"
            ),
        } for index in range(frame_count)]

        cleaned = clean_dynamic_geometry(
            frames,
            eef_positions=eef,
            gripper_open_fraction=opening,
            temporal_states=states,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
            articulation_model="prismatic_drawer",
        )

        self.assertTrue(all(item.valid for item in cleaned))
        self.assertEqual(
            cleaned[8].source,
            "articulated_prismatic_eef_progress_prediction",
        )
        self.assertAlmostEqual(cleaned[8].center_base[0], 0.14857, places=4)
        self.assertLessEqual(
            cleaned[8].uncertainty_m,
            MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
        )
        self.assertIn(
            "metric_endpoint_constrained_prismatic_articulation",
            cleaned[8].quality_flags,
        )

    def test_prismatic_drawer_rejects_gripper_object_travel_mismatch(self):
        frame_count = 16
        start = np.asarray([0.20, -0.04, 0.03])
        end = np.asarray([0.08, -0.04, 0.03])
        anchor_centers = {0: start, 1: start, 2: start, 15: end}
        frames = [
            _frame(index, anchor_centers[index])
            if index in anchor_centers
            else _frame(index, None, valid=False)
            for index in range(frame_count)
        ]
        eef = np.zeros((frame_count, 3), dtype=np.float64)
        eef[5:13, 1] = np.linspace(0.0, 0.04, 8)
        eef[13:, 1] = 0.04
        opening = np.ones(frame_count, dtype=np.float64)
        opening[5:13] = 0.10
        states = [{
            "frame_idx": index,
            "observed": index in anchor_centers,
            "robot_occluded": index not in anchor_centers,
            "mask_source": (
                "sam31_observed" if index in anchor_centers
                else "flow_predicted_occluded"
            ),
            "interaction_state": (
                "actively_manipulated" if 5 <= index <= 12 else "none"
            ),
        } for index in range(frame_count)]

        cleaned = clean_dynamic_geometry(
            frames,
            eef_positions=eef,
            gripper_open_fraction=opening,
            temporal_states=states,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
            articulation_model="prismatic_drawer",
        )

        self.assertFalse(cleaned[8].valid)
        self.assertNotEqual(
            cleaned[8].source,
            "articulated_prismatic_eef_progress_prediction",
        )

    def test_cross_validated_temporal_smoother_fills_long_gap_under_3cm(self):
        frames = [
            _frame(index, [0.01 * index, 0.0, 0.0])
            if index in {0, 3, 6, 9}
            else _frame(index, None, valid=False)
            for index in range(10)
        ]

        cleaned = clean_dynamic_geometry(
            frames,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
        )

        self.assertTrue(all(item.valid for item in cleaned))
        self.assertTrue(all(
            (item.uncertainty_m or 0.0)
            <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
            for item in cleaned
        ))
        self.assertEqual(cleaned[4].source, "temporal_cv_interpolation")
        np.testing.assert_allclose(cleaned[4].center_base, [0.04, 0.0, 0.0])

    def test_temporal_cv_rejects_one_depth_outlier_then_completes(self):
        frames = []
        for index in range(12):
            if index % 2:
                frames.append(_frame(index, None, valid=False))
                continue
            center = np.asarray([0.005 * index, 0.0, 0.0])
            if index == 4:
                center[1] = 0.10
            frames.append(_frame(index, center))

        cleaned = clean_dynamic_geometry(
            frames,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
        )

        self.assertTrue(all(item.valid for item in cleaned))
        self.assertEqual(cleaned[4].source, "temporal_cv_interpolation")
        self.assertIn(
            "depth_observation_rejected_by_temporal_cv",
            cleaned[4].quality_flags,
        )
        self.assertLessEqual(
            cleaned[4].uncertainty_m,
            MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
        )
        np.testing.assert_allclose(
            cleaned[4].center_base, [0.02, 0.0, 0.0], atol=1e-6,
        )

    def test_high_uncertainty_flow_depth_is_replaced_by_temporal_cv(self):
        frames = [
            _frame(index, [0.01 * index, 0.0, 0.0])
            for index in range(10)
        ]
        frames[4].source = "flow_predicted_visible_depth"
        frames[4].uncertainty_m = 0.033

        cleaned = clean_dynamic_geometry(
            frames,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
        )

        self.assertTrue(cleaned[4].valid)
        self.assertEqual(cleaned[4].source, "temporal_cv_interpolation")
        self.assertLessEqual(
            cleaned[4].uncertainty_m,
            MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
        )
        self.assertIn(
            "flow_prediction_above_metric_limit_rejected",
            cleaned[4].quality_flags,
        )

    def test_local_temporal_cv_isolates_unrelated_nonlinear_phase(self):
        frames = [
            _frame(index, None, valid=False) for index in range(37)
        ]
        for index in (0, 2, 4, 6, 14, 16, 18, 20):
            frames[index] = _frame(index, [0.002 * index, 0.0, 0.0])
            frames[index].uncertainty_m = 0.01
        for ordinal, index in enumerate((28, 30, 32, 34, 36)):
            frames[index] = _frame(
                index,
                [0.002 * index, 0.20 if ordinal % 2 else -0.20, 0.0],
            )
            frames[index].uncertainty_m = 0.01

        cleaned = clean_dynamic_geometry(
            frames,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
        )

        for index in range(7, 14):
            self.assertTrue(cleaned[index].valid)
            self.assertEqual(
                cleaned[index].source, "local_temporal_cv_interpolation",
            )
            self.assertLessEqual(
                cleaned[index].uncertainty_m,
                MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
            )

    def test_aggregate_subset_jump_is_replaced_by_flow_brackets(self):
        frames = [
            _frame(index, None, valid=False) for index in range(16)
        ]
        for index in (0, 2, 4, 12, 14, 15):
            frames[index] = _frame(index, [0.005 * index, 0.0, 0.0])
            frames[index].source = "flow_predicted_visible_depth"
            frames[index].uncertainty_m = 0.01
        frames[8] = _frame(8, [0.04, 0.15, 0.0])
        frames[8].source = "aggregate_component_obb"
        frames[8].uncertainty_m = 0.01

        cleaned = clean_dynamic_geometry(
            frames,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
        )

        self.assertTrue(cleaned[8].valid)
        np.testing.assert_allclose(
            cleaned[8].center_base, [0.04, 0.0, 0.0], atol=1e-6,
        )
        self.assertIn(
            "aggregate_subset_center_rejected_by_flow_brackets",
            cleaned[8].quality_flags,
        )

    def test_short_static_gap_holds_only_low_uncertainty_side(self):
        frames = [
            _frame(0, None, valid=False),
            _frame(1, [0.10, -0.02, 0.03]),
            _frame(2, None, valid=False),
            _frame(3, None, valid=False),
            _frame(4, [0.20, 0.08, 0.03]),
            _frame(5, [0.20, 0.08, 0.03]),
        ]
        frames[1].uncertainty_m = 0.015
        frames[4].uncertainty_m = 0.040
        frames[5].uncertainty_m = 0.040
        states = [
            {
                "frame_idx": index,
                "interaction_state": (
                    "none" if index in {2, 3} else "actively_manipulated"
                ),
                "motion_state": "static" if index in {2, 3} else "moving",
            }
            for index in range(6)
        ]

        cleaned = clean_dynamic_geometry(
            frames,
            temporal_states=states,
            max_interpolation_gap=3,
            allow_rigid_eef_prediction=False,
        )

        for index in (2, 3):
            self.assertTrue(cleaned[index].valid)
            self.assertEqual(cleaned[index].source, "bounded_static_metric_hold")
            self.assertLess(
                float(np.linalg.norm(
                    cleaned[index].center_base
                    - np.asarray([0.10, -0.02, 0.03]),
                )),
                0.04,
            )
            self.assertLessEqual(
                cleaned[index].uncertainty_m,
                MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
            )

    def test_unverified_noisy_aggregate_endpoint_uses_stable_consensus(self):
        frames = [
            _frame(index, None, valid=False) for index in range(20)
        ]
        for ordinal, index in enumerate((0, 2, 4, 6, 8)):
            frames[index] = _frame(
                index,
                [0.10, 0.20 if ordinal % 2 else -0.20, 0.03],
            )
            frames[index].source = "flow_predicted_visible_depth"
            frames[index].uncertainty_m = 0.015
        stable_center = np.asarray([0.20, -0.10, 0.03])
        for ordinal, index in enumerate((11, 13, 15, 17)):
            frames[index] = _frame(
                index,
                stable_center + np.asarray([0.001 * ordinal, 0.0, 0.0]),
            )
            frames[index].source = "aggregate_component_obb"
            frames[index].uncertainty_m = 0.015
        frames[19] = _frame(19, [0.28, 0.02, 0.03])
        frames[19].source = "aggregate_component_obb"
        frames[19].uncertainty_m = 0.040
        states = [
            {
                "frame_idx": index,
                "observed": index in {
                    0, 2, 4, 6, 8, 11, 13, 15, 17,
                },
                "interaction_state": "none",
                "motion_state": "static",
            }
            for index in range(20)
        ]

        cleaned = clean_dynamic_geometry(
            frames,
            temporal_states=states,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
        )

        for index in (18, 19):
            self.assertTrue(cleaned[index].valid)
            self.assertEqual(
                cleaned[index].source,
                "aggregate_endpoint_consensus_prediction",
            )
            self.assertLess(
                float(np.linalg.norm(
                    cleaned[index].center_base - stable_center,
                )),
                0.005,
            )
            self.assertLessEqual(
                cleaned[index].uncertainty_m,
                MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
            )
        self.assertIn(
            "unverified_aggregate_metric_above_limit_rejected",
            cleaned[19].quality_flags,
        )

    def test_static_phase_cv_fills_long_prefix_without_crossing_interaction(self):
        frames = [
            _frame(index, None, valid=False)
            if index < 4
            else _frame(index, [0.2, -0.1, 0.04])
            for index in range(12)
        ]
        states = [
            {
                "frame_idx": index,
                "interaction_state": (
                    "none" if index < 8 else "actively_manipulated"
                ),
            }
            for index in range(12)
        ]

        cleaned = clean_dynamic_geometry(
            frames,
            temporal_states=states,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
        )

        self.assertTrue(all(item.valid for item in cleaned))
        for index in range(4):
            self.assertEqual(
                cleaned[index].source, "static_phase_cv_prediction",
            )
            self.assertLessEqual(
                cleaned[index].uncertainty_m,
                MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M,
            )
            np.testing.assert_allclose(
                cleaned[index].center_base, [0.2, -0.1, 0.04],
            )

    def test_static_phase_cv_accepts_three_cross_validated_depth_anchors(self):
        frames = [
            _frame(index, None, valid=False)
            if index < 4 or index > 6
            else _frame(index, [0.2, -0.1, 0.04])
            for index in range(10)
        ]
        states = [
            {
                "frame_idx": index,
                "interaction_state": (
                    "none" if index < 7 else "actively_manipulated"
                ),
            }
            for index in range(10)
        ]

        cleaned = clean_dynamic_geometry(
            frames,
            temporal_states=states,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
        )

        self.assertTrue(all(cleaned[index].valid for index in range(7)))
        self.assertTrue(all(
            cleaned[index].source == "static_phase_cv_prediction"
            for index in range(4)
        ))

    def test_stationary_control_uses_three_direct_gt_depth_anchors(self):
        centers = {
            1: [0.40, -0.20, 0.05],
            5: [0.405, -0.198, 0.051],
            8: [0.398, -0.203, 0.049],
        }
        frames = [
            _frame(index, centers[index])
            if index in centers else _frame(index, None, valid=False)
            for index in range(10)
        ]
        for index in centers:
            frames[index].uncertainty_m = 0.02
        states = [{
            "frame_idx": index,
            "observed": index in centers,
            "interaction_state": (
                "actively_manipulated" if index == 5 else "none"
            ),
        } for index in range(10)]

        cleaned = clean_dynamic_geometry(
            frames,
            temporal_states=states,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
            articulation_model="stationary_control",
        )

        self.assertTrue(all(item.valid for item in cleaned))
        self.assertTrue(all(
            item.source == "stationary_control_cv_endpoint_hold"
            for index, item in enumerate(cleaned) if index not in centers
        ))
        self.assertTrue(all(
            item.uncertainty_m
            <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
            for item in cleaned if "endpoint_hold" in item.source
        ))

    def test_stationary_control_rejects_inconsistent_depth_anchors(self):
        centers = {
            1: [0.30, -0.20, 0.05],
            5: [0.45, -0.20, 0.05],
            8: [0.60, -0.20, 0.05],
        }
        frames = [
            _frame(index, centers[index])
            if index in centers else _frame(index, None, valid=False)
            for index in range(10)
        ]
        for index in centers:
            frames[index].uncertainty_m = 0.02
        states = [{
            "frame_idx": index,
            "observed": index in centers,
            "interaction_state": "none",
        } for index in range(10)]

        cleaned = clean_dynamic_geometry(
            frames,
            temporal_states=states,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
            articulation_model="stationary_control",
        )

        self.assertFalse(cleaned[0].valid)
        self.assertFalse(cleaned[-1].valid)

    def test_stationary_control_robust_consensus_removes_robot_depth_pixel(self):
        centers = {
            1: [0.6422, -0.1088, -0.0817],
            2: [0.6554, -0.1299, -0.0952],
            3: [0.6518, -0.1239, -0.0941],
            4: [0.6779, -0.1505, -0.1074],
            5: [0.6795, -0.1523, -0.1085],
            6: [0.6746, -0.1448, -0.1071],
            7: [0.6785, -0.1495, -0.1092],
            8: [0.6544, -0.1219, -0.0924],
        }
        frames = [
            _frame(index, centers[index])
            if index in centers else _frame(index, None, valid=False)
            for index in range(10)
        ]
        for index in centers:
            frames[index].uncertainty_m = 0.025
        states = [{
            "frame_idx": index,
            "observed": index in centers,
            "mask_source": (
                "sam31_observed" if index in centers else "none"
            ),
            "interaction_state": "none",
        } for index in range(10)]

        cleaned = clean_dynamic_geometry(
            frames,
            temporal_states=states,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
            articulation_model="stationary_control",
        )

        self.assertTrue(all(item.valid for item in cleaned))
        output_centers = np.stack([item.center_base for item in cleaned])
        self.assertLess(float(np.ptp(output_centers, axis=0).max()), 1e-12)
        self.assertEqual(
            cleaned[1].source,
            "stationary_control_trimmed_direct_denoised",
        )
        self.assertTrue(all(
            item.uncertainty_m
            <= MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
            for item in cleaned
        ))

    def test_stationary_control_does_not_treat_flow_gt_depth_as_direct(self):
        centers = {
            1: [0.40, -0.20, 0.05],
            5: [0.401, -0.199, 0.051],
            8: [0.399, -0.201, 0.049],
        }
        frames = [
            _frame(index, centers[index])
            if index in centers else _frame(index, None, valid=False)
            for index in range(10)
        ]
        for index in centers:
            frames[index].source = "droid_gt_depth_single_fixed_view"
            frames[index].uncertainty_m = 0.02
        states = [{
            "frame_idx": index,
            "observed": False,
            "mask_source": (
                "flow_predicted_visible" if index in centers else "none"
            ),
            "interaction_state": "none",
        } for index in range(10)]

        cleaned = clean_dynamic_geometry(
            frames,
            temporal_states=states,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
            articulation_model="stationary_control",
        )

        self.assertFalse(cleaned[0].valid)
        self.assertFalse(cleaned[-1].valid)

    def test_droid_workspace_quarantines_metric_background_drift(self):
        frames = [
            _frame(0, [0.45, 0.00, 0.10]),
            _frame(1, [3.00, -0.50, 0.05]),
            _frame(2, [0.46, 0.01, 0.10]),
        ]
        frames[1].source = "flow_predicted_visible_depth"
        frames[1].uncertainty_m = 0.025
        eef = np.asarray([
            [0.40, 0.00, 0.20],
            [0.45, 0.00, 0.15],
            [0.50, 0.00, 0.20],
        ])

        cleaned = clean_dynamic_geometry(
            frames,
            eef_positions=eef,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
            enforce_manipulator_workspace=True,
        )

        self.assertFalse(cleaned[1].valid)
        self.assertEqual(
            cleaned[1].source,
            "manipulator_workspace_outlier_rejected",
        )
        self.assertIn(
            "operated_geometry_outside_manipulator_workspace",
            cleaned[1].quality_flags,
        )

    def test_droid_small_target_rejects_giant_mask_even_if_obb_touches_eef(self):
        frames = [_frame(0, [1.10, 0.0, 0.10])]
        frames[0].extents_m = np.asarray([1.40, 0.20, 0.10])
        eef = np.asarray([[0.40, 0.0, 0.15]])

        cleaned = clean_dynamic_geometry(
            frames,
            eef_positions=eef,
            max_interpolation_gap=0,
            allow_rigid_eef_prediction=False,
            enforce_manipulator_workspace=True,
            operated_semantic_label="white marker",
        )

        self.assertFalse(cleaned[0].valid)
        self.assertEqual(
            cleaned[0].source,
            "manipulator_workspace_outlier_rejected",
        )
        self.assertIn(
            "maximum_allowed_obb_extent_m:0.5500",
            cleaned[0].quality_flags,
        )

    def test_unique_operated_target_recovers_low_coverage_identity(self):
        inputs = _synthetic_inputs()
        inputs["instance_identity"] = {
            "green cloth": {
                "confidence": 0.20,
                "semantic_confidence": 0.95,
                "flags": [],
            },
        }

        graph = build_hybrid_scene_graph(**inputs)

        operated = next(
            node for node in graph.nodes if node.label == "green cloth"
        )
        self.assertEqual(operated.identity_confidence, 0.55)
        self.assertIn(
            "instruction_temporal_identity_recovered",
            operated.identity_flags,
        )
        self.assertTrue(operated.relation_ready)

    def test_unique_named_operated_target_recovers_single_reference_identity(self):
        inputs = _synthetic_inputs()
        inputs["task_instruction"] = "move the green cloth"
        inputs["instance_identity"] = {
            "green cloth": {
                "confidence": 0.10,
                "semantic_confidence": 0.95,
                "flags": ["single_reference_identity"],
            },
        }

        graph = build_hybrid_scene_graph(**inputs)

        operated = next(
            node for node in graph.nodes if node.label == "green cloth"
        )
        self.assertEqual(operated.identity_confidence, 0.55)
        self.assertIn(
            "instruction_temporal_identity_recovered",
            operated.identity_flags,
        )
        self.assertTrue(operated.relation_ready)

    def test_verified_operated_target_can_survive_expected_robot_overlap(self):
        inputs = _synthetic_inputs()
        inputs["instance_identity"] = {
            "green cloth": {
                "confidence": 0.10,
                "semantic_confidence": 0.95,
                "flags": ["persistent_robot_mask_overlap"],
            },
        }
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={},
            manipulated_objects=["green cloth"],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={},
        )

        graph = build_hybrid_scene_graph(**inputs)

        operated = next(
            node for node in graph.nodes if node.label == "green cloth"
        )
        self.assertEqual(operated.identity_confidence, 0.55)
        self.assertEqual(operated.geometry_status, "valid")
        self.assertIn(
            "instruction_operated_robot_overlap_recovered",
            operated.identity_flags,
        )
        self.assertNotIn(
            "persistent_robot_mask_overlap", operated.identity_flags,
        )

    def test_reviewed_metric_target_survives_grasp_overlap_without_flow_motion(self):
        inputs = _synthetic_inputs()
        precomputed = {}
        for object_index, label in enumerate(inputs["labels"]):
            precomputed[label] = [
                _frame(
                    frame_index,
                    [0.1 * object_index, 0.0, 0.8 + 0.1 * object_index],
                )
                for frame_index in range(5)
            ]
            for frame in precomputed[label]:
                frame.source = "droid_gt_depth_single_fixed_view"
        inputs["precomputed_frame_geometry"] = precomputed
        inputs["instance_identity"] = {
            "green cloth": {
                "confidence": 0.10,
                "semantic_confidence": 0.95,
                "flags": [
                    "persistent_robot_mask_overlap",
                    "robointer_human_reviewed_sam2_direct_mask",
                    "identity_bound_robointer_box_plus_droid_gt_depth",
                ],
            },
        }
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={},
            manipulated_objects=[],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={
                "manipulated_object_validation": {
                    "status": "verified",
                    "selected_instance_id": "green cloth",
                },
            },
        )

        graph = build_hybrid_scene_graph(**inputs)

        operated = next(
            node for node in graph.nodes if node.label == "green cloth"
        )
        self.assertEqual(operated.geometry_status, "valid")
        self.assertIn(
            "instruction_operated_robot_overlap_recovered",
            operated.identity_flags,
        )
        self.assertNotIn(
            "persistent_robot_mask_overlap", operated.identity_flags,
        )

    def test_empty_task_uses_requested_target_only_with_flow_and_metric_anchors(self):
        inputs = _synthetic_inputs()
        inputs["task_instruction"] = ""
        inputs["instance_identity"] = {
            "green cloth": {
                "confidence": 0.10,
                "semantic_confidence": 0.0,
                "flags": [],
            },
        }
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={},
            manipulated_objects=["green cloth"],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={},
        )

        graph = build_hybrid_scene_graph(**inputs)

        operated = next(
            node for node in graph.nodes if node.label == "green cloth"
        )
        self.assertEqual(operated.identity_confidence, 0.55)
        self.assertTrue(operated.relation_ready)

    def test_nonempty_mismatched_task_cannot_use_empty_task_recovery(self):
        inputs = _synthetic_inputs()
        inputs["task_instruction"] = "pick up the white object"
        inputs["instance_identity"] = {
            "green cloth": {
                "confidence": 0.10,
                "semantic_confidence": 0.0,
                "flags": [],
            },
        }
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={},
            manipulated_objects=["green cloth"],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={},
        )

        graph = build_hybrid_scene_graph(**inputs)

        operated = next(
            node for node in graph.nodes if node.label == "green cloth"
        )
        self.assertLess(operated.identity_confidence, 0.5)
        self.assertFalse(operated.relation_ready)

    def test_unique_instruction_reference_recovers_low_identity_with_metric_support(self):
        inputs = _synthetic_inputs()
        inputs["task_instruction"] = "put the green cloth in the white bowl"
        inputs["instance_identity"] = {
            "white bowl": {
                "confidence": 0.25,
                "semantic_confidence": 0.80,
                "flags": [],
            },
        }

        graph = build_hybrid_scene_graph(**inputs)

        reference = next(
            node for node in graph.nodes if node.label == "white bowl"
        )
        self.assertEqual(reference.identity_confidence, 0.55)
        self.assertIn(
            "instruction_reference_identity_recovered",
            reference.identity_flags,
        )

    def test_unique_instruction_reference_can_recover_single_reference_identity(self):
        inputs = _synthetic_inputs()
        inputs["task_instruction"] = "put the green cloth in the white bowl"
        inputs["instance_identity"] = {
            "white bowl": {
                "confidence": 0.10,
                "semantic_confidence": 0.80,
                "flags": ["single_reference_identity"],
            },
        }

        graph = build_hybrid_scene_graph(**inputs)

        reference = next(
            node for node in graph.nodes if node.label == "white bowl"
        )
        self.assertEqual(reference.identity_confidence, 0.55)
        self.assertIn(
            "instruction_reference_identity_recovered",
            reference.identity_flags,
        )
        self.assertTrue(reference.relation_ready)

    def test_instruction_metric_target_is_not_replaced_by_unrelated_mask_motion(self):
        inputs = _synthetic_inputs()
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={},
            manipulated_objects=["white bowl"],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={},
        )

        graph = build_hybrid_scene_graph(**inputs)

        self.assertEqual(graph.manipulated_object, "green cloth")
        self.assertEqual(
            graph.manipulated_object_source,
            "instruction_metric_target_mismatch",
        )
        self.assertEqual(graph.manipulated_objects, ["green cloth"])
        self.assertTrue(any(
            reason.startswith("task_action_mismatch:")
            for reason in graph.fatal_reasons
        ))

    def test_explicit_multistage_bridge_retains_verified_second_mover(self):
        inputs = _synthetic_inputs()
        inputs["task_instruction"] = (
            "put the white bowl on the table and put the green cloth in the bowl"
        )
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={
                "white bowl": {
                    "temporal_states": [],
                    "motion_state": "moving",
                    "motion_evidence": {
                        "raw_moving": True,
                        "eef_boundary_interaction_frames": 3,
                    },
                    "motion_segments": [],
                    "identity_events": [],
                },
            },
            manipulated_objects=["white bowl"],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={
                "dataset": "bridge",
                "manipulated_object_validation": {
                    "version": "target_evidence_v1",
                    "status": "verified",
                    "requested_label": "green cloth",
                    "selected_instance_id": "green cloth",
                    "selected_instance_ids": ["green cloth"],
                    "action_class": "deformable",
                    "reason": "target_behavior_verified",
                },
            },
        )

        graph = build_hybrid_scene_graph(**inputs)
        payload = graph.to_dict()

        self.assertEqual(
            graph.manipulated_objects, ["green cloth", "white bowl"],
        )
        self.assertFalse(any(
            reason.startswith("task_action_mismatch:")
            for reason in graph.fatal_reasons
        ))
        self.assertTrue(payload["success"])
        self.assertEqual(
            validate_scene_graph_v3(
                payload, expected_frames=5, require_metric=True,
            ),
            [],
        )

    def test_explicit_multistage_retains_secondary_when_primary_also_moves(self):
        inputs = _synthetic_inputs()
        inputs["dataset_name"] = "droid"
        inputs["instance_labels"] = {
            "green cloth": "green cloth",
            "white bowl": "open drawer",
            "wooden table": "wooden table",
        }
        inputs["task_instruction"] = (
            "Put the green cloth in the open drawer and close the drawer"
        )
        motion = {
            "raw_moving": True,
            "articulated_moving": True,
            "eef_boundary_interaction_frames": 3,
        }
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={
                "green cloth": {
                    "temporal_states": [],
                    "motion_state": "moving",
                    "motion_evidence": {
                        "raw_moving": True,
                        "eef_boundary_interaction_frames": 3,
                    },
                    "motion_segments": [],
                    "identity_events": [],
                },
                "white bowl": {
                    "temporal_states": [],
                    "motion_state": "moving",
                    "motion_evidence": motion,
                    "motion_segments": [],
                    "identity_events": [],
                },
            },
            manipulated_objects=["green cloth", "white bowl"],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={
                "dataset": "droid",
                "manipulated_object_validation": {
                    "version": "target_evidence_v1",
                    "status": "verified",
                    "requested_label": "green cloth",
                    "selected_instance_id": "green cloth",
                    "selected_instance_ids": ["green cloth"],
                    "action_class": "deformable",
                    "reason": "target_behavior_verified",
                },
            },
        )

        graph = build_hybrid_scene_graph(**inputs)

        self.assertEqual(
            graph.manipulated_objects, ["green cloth", "white bowl"],
        )
        self.assertEqual(
            graph.manipulated_object_source,
            "instruction_multistage_temporal",
        )
        self.assertTrue(graph.to_dict()["success"])

    def test_explicit_multistage_accepts_unique_unmodified_head(self):
        inputs = _synthetic_inputs()
        inputs["instance_labels"] = {
            "green cloth": "green cloth",
            "white bowl": "metal bowl",
            "wooden table": "wooden table",
        }
        inputs["task_instruction"] = (
            "put the bowl on the table and put the green cloth in the bowl"
        )
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={
                "white bowl": {
                    "temporal_states": [],
                    "motion_state": "moving",
                    "motion_evidence": {
                        "raw_moving": True,
                        "eef_boundary_interaction_frames": 3,
                    },
                    "motion_segments": [],
                    "identity_events": [],
                },
            },
            manipulated_objects=["white bowl"],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={
                "manipulated_object_validation": {
                    "version": "target_evidence_v1",
                    "status": "verified",
                    "requested_label": "green cloth",
                    "selected_instance_id": "green cloth",
                    "action_class": "deformable",
                    "reason": "target_behavior_verified",
                },
            },
        )

        graph = build_hybrid_scene_graph(**inputs)

        self.assertEqual(
            graph.manipulated_objects, ["green cloth", "white bowl"],
        )
        self.assertFalse(any(
            reason.startswith("task_action_mismatch:")
            for reason in graph.fatal_reasons
        ))

    def test_pick_and_place_does_not_enable_multistage_bridge_budget(self):
        inputs = _synthetic_inputs()
        inputs["task_instruction"] = "pick the green cloth and place it in the white bowl"
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={},
            manipulated_objects=["white bowl"],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={},
        )

        graph = build_hybrid_scene_graph(**inputs)

        self.assertEqual(graph.manipulated_objects, ["green cloth"])
        self.assertTrue(any(
            reason.startswith("task_action_mismatch:")
            for reason in graph.fatal_reasons
        ))

    def test_plural_droid_target_retains_two_same_category_movers(self):
        inputs = _synthetic_inputs()
        inputs["requested_manipulated_object"] = "copper can"
        inputs["instance_labels"] = {
            "green cloth": "copper can",
            "white bowl": "silver can",
            "wooden table": "wooden table",
        }
        inputs["task_instruction"] = (
            "pick up the two cans and put them inside the bin one by one"
        )
        inputs["dataset_name"] = "droid"
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={
                "white bowl": {
                    "temporal_states": [],
                    "motion_state": "moving",
                    "motion_evidence": {"raw_moving": True},
                    "motion_segments": [],
                    "identity_events": [],
                },
            },
            manipulated_objects=["white bowl"],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={
                "dataset": "droid",
                "explicit_multistage_task": {
                    "enabled": True,
                    "source": "parsed_direct_object_plurality",
                },
                "manipulated_object_validation": {
                    "version": "target_evidence_v1",
                    "status": "verified",
                    "requested_label": "copper can",
                    "selected_instance_id": "green cloth",
                    "selected_instance_ids": ["green cloth"],
                    "action_class": "rigid",
                    "reason": "target_behavior_verified",
                },
            },
        )

        graph = build_hybrid_scene_graph(**inputs)

        self.assertEqual(
            graph.manipulated_objects, ["green cloth", "white bowl"],
        )
        self.assertFalse(any(
            reason.startswith("task_action_mismatch:")
            for reason in graph.fatal_reasons
        ))

    def test_visual_object_list_limit_blocks_plural_language_expansion(self):
        inputs = _synthetic_inputs()
        inputs["requested_manipulated_object"] = "copper can"
        inputs["instance_labels"] = {
            "green cloth": "copper can",
            "white bowl": "silver can",
            "wooden table": "wooden table",
        }
        inputs["task_instruction"] = (
            "pick up the two cans and put them inside the bin one by one"
        )
        inputs["dataset_name"] = "droid"
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={},
            manipulated_objects=["green cloth", "white bowl"],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={
                "maximum_episode_dynamic_objects": 1,
                "maximum_episode_dynamic_objects_source": "caller_contract",
                "manipulated_object_validation": {
                    "version": "target_evidence_v1",
                    "status": "verified",
                    "requested_label": "copper can",
                    "selected_instance_id": "green cloth",
                    "selected_instance_ids": ["green cloth"],
                    "action_class": "rigid",
                    "reason": "target_behavior_verified",
                },
            },
        )

        graph = build_hybrid_scene_graph(**inputs)

        self.assertEqual(graph.manipulated_objects, ["green cloth"])

    def test_explicit_object_list_target_rejects_temporal_mismatch(self):
        inputs = _synthetic_inputs()
        inputs["task_instruction"] = ""
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={},
            manipulated_objects=["white bowl"],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={"default_episode_dynamic_budget": 1},
        )

        graph = build_hybrid_scene_graph(**inputs)

        self.assertEqual(graph.manipulated_object, "green cloth")
        self.assertEqual(graph.manipulated_objects, ["green cloth"])
        self.assertEqual(
            graph.manipulated_object_source,
            "instruction_metric_target_mismatch",
        )
        self.assertTrue(any(
            reason.startswith("task_action_mismatch:")
            for reason in graph.fatal_reasons
        ))

    def test_missing_same_head_instruction_reference_is_fatal(self):
        inputs = _synthetic_inputs()
        inputs["task_instruction"] = "put the green cloth through a cloth"
        inputs["expected_object_labels"] = [
            "green cloth", "blue cloth", "white bowl", "wooden table",
        ]

        graph = build_hybrid_scene_graph(**inputs)

        self.assertIn(
            "required_instruction_reference_missing:blue_cloth",
            graph.fatal_reasons,
        )

    def test_unique_head_keeps_descriptively_named_task_reference(self):
        inputs = _synthetic_inputs()
        inputs["task_instruction"] = (
            "fold the green cloth and put it in the pot"
        )
        inputs["instance_labels"] = {
            "green cloth": "green cloth",
            "white bowl": "metal pot",
            "wooden table": "wooden table",
        }
        inputs["expected_object_labels"] = [
            "green cloth", "metal pot", "wooden table",
        ]

        graph = build_hybrid_scene_graph(**inputs)

        nodes = {node.label: node for node in graph.nodes}
        self.assertTrue(nodes["white bowl"].required_for_instruction)
        self.assertEqual(nodes["white bowl"].instruction_role, "reference")
        self.assertIn(
            "task_unique_head_reference",
            nodes["white bowl"].retention_reasons,
        )
        self.assertTrue(any(
            edge["source"] == "green cloth"
            and edge["target"] == "white bowl"
            for edge in graph.dynamic_edges
        ))

    def test_missing_unique_head_instruction_reference_is_fatal(self):
        inputs = _synthetic_inputs()
        inputs["task_instruction"] = (
            "fold the green cloth and put it in the pot"
        )
        inputs["expected_object_labels"] = [
            "green cloth", "metal pot", "wooden table",
        ]

        graph = build_hybrid_scene_graph(**inputs)

        self.assertIn(
            "required_instruction_reference_missing:metal_pot",
            graph.fatal_reasons,
        )

    def test_operated_compound_noun_does_not_consume_independent_reference(self):
        base = _synthetic_inputs()
        base["requested_manipulated_object"] = "black door handle"
        base["instance_labels"] = {
            "green cloth": "black door handle",
            "white bowl": "white door",
            "wooden table": "wooden table",
        }
        base["expected_object_labels"] = [
            "black door handle", "white door", "wooden table",
        ]
        base["task_instruction"] = "push the door handle down"

        handle_only = build_hybrid_scene_graph(**base)
        handle_only_nodes = {node.label: node for node in handle_only.nodes}
        self.assertFalse(
            handle_only_nodes["white bowl"].required_for_instruction
        )

        base["task_instruction"] = (
            "push the door handle down and open the door"
        )
        opens_door = build_hybrid_scene_graph(**base)
        opens_door_nodes = {node.label: node for node in opens_door.nodes}
        self.assertTrue(opens_door_nodes["white bowl"].required_for_instruction)
        self.assertEqual(
            opens_door_nodes["white bowl"].instruction_role, "reference",
        )

    def test_articulated_parent_keeps_per_frame_metric_relations(self):
        inputs = _synthetic_inputs()
        inputs["requested_manipulated_object"] = "black door handle"
        inputs["instance_labels"] = {
            "green cloth": "black door handle",
            "white bowl": "white door",
            "wooden table": "wooden table",
        }
        inputs["expected_object_labels"] = [
            "black door handle", "white door", "wooden table",
        ]
        inputs["task_instruction"] = (
            "push the door handle down and open the door"
        )
        inputs["per_frame_masks"]["white bowl"] = [
            _mask(3 + 2 * frame_idx, 8, 5) for frame_idx in range(5)
        ]
        inputs["instance_identity"] = {
            label: {
                "confidence": 0.90,
                "semantic_confidence": 0.90,
                "flags": (
                    ["articulated_part_parent_semantic_routing"]
                    if label == "white bowl" else []
                ),
            }
            for label in inputs["labels"]
        }

        graph = build_hybrid_scene_graph(**inputs)

        nodes = {node.label: node for node in graph.nodes}
        parent = nodes["white bowl"]
        operated = nodes["green cloth"]
        self.assertEqual(parent.role, "articulated_parent")
        self.assertEqual(parent.shape_mode, "articulated_rigid")
        self.assertTrue(parent.required_for_instruction)
        self.assertTrue(parent.relation_ready)
        self.assertEqual(len(parent.frame_geometry), 5)
        self.assertNotIn(parent, [
            node for node in graph.nodes
            if node.role not in {"manipulated_object", "articulated_parent"}
        ])
        edge = next(
            item for item in graph.dynamic_edges
            if item["source"] == "green cloth"
            and item["target"] == "white bowl"
        )
        self.assertTrue(all(sample["valid"] for sample in edge["samples"]))
        for sample, source_geometry, target_geometry in zip(
            edge["samples"], operated.frame_geometry, parent.frame_geometry,
        ):
            expected = source_geometry.center_base - target_geometry.center_base
            np.testing.assert_allclose(
                sample["delta_xyz_m"], expected, atol=1e-4,
            )

    def test_explicit_metric_target_recovers_identity_and_drops_false_mover(self):
        inputs = _synthetic_inputs()
        # The task may omit a detected color modifier.  Because "cloth" is a
        # unique semantic head in this episode, direct metric anchors may
        # still ground it without weakening reference-object matching.
        inputs["task_instruction"] = "move the cloth"
        inputs["instance_identity"] = {
            "green cloth": {
                "confidence": 0.20,
                "semantic_confidence": 0.0,
                "flags": [],
            },
        }
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={},
            manipulated_objects=["white bowl"],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={"default_episode_dynamic_budget": 1},
        )

        graph = build_hybrid_scene_graph(**inputs)

        self.assertEqual(graph.manipulated_objects, ["green cloth"])
        operated = next(
            node for node in graph.nodes if node.label == "green cloth"
        )
        self.assertEqual(operated.identity_confidence, 0.55)
        self.assertIn(
            "instruction_metric_identity_recovered",
            operated.identity_flags,
        )
        self.assertTrue(operated.relation_ready)

    def test_builds_static_and_time_varying_xyz_edges(self):
        graph = build_hybrid_scene_graph(**_synthetic_inputs())
        self.assertEqual(graph.manipulated_object, "green cloth")
        self.assertEqual(graph.manipulated_object_source, "object_list")
        self.assertEqual(len(graph.static_edges), 1)
        self.assertEqual(len(graph.dynamic_edges), 2)
        self.assertEqual(len(graph.dynamic_edges[0]["samples"]), 5)
        self.assertIsNotNone(graph.snapshots["initial"])
        self.assertIsNotNone(graph.snapshots["final"])

        nodes = {node.label: node for node in graph.nodes}
        self.assertEqual(
            nodes["green cloth"].shape_mode, "deformable_observed",
        )
        self.assertEqual(
            nodes["green cloth"].shape_prior, "deformable_candidate",
        )
        self.assertEqual(nodes["green cloth"].interaction_evidence, "deformation")
        self.assertEqual(nodes["wooden table"].role, "support_surface")
        first_edge = next(
            edge for edge in graph.dynamic_edges if edge["target"] == "white bowl"
        )
        expected = (
            nodes["green cloth"].frame_geometry[0].center_base
            - nodes["white bowl"].center_base
        )
        np.testing.assert_allclose(first_edge["samples"][0]["delta_xyz_m"], expected, atol=1e-4)

        # The canonical payload is strict JSON: no NaN/Infinity extensions.
        payload = graph.to_dict()
        self.assertEqual(payload["schema_version"], 3)
        self.assertEqual(payload["graph_type"], "instance_spatiotemporal")
        self.assertEqual(len(payload["instances"]), 3)
        json.dumps(payload, allow_nan=False)

    def test_support_surface_cannot_be_eef_fallback_manipulated(self):
        inputs = _synthetic_inputs()
        inputs["requested_manipulated_object"] = None
        inputs["task_instruction"] = None
        # Put EEF closest to the support surface; generic fallback must still
        # select a physical object or abstain, never promote the table.
        inputs["eef_positions"] = np.tile(
            np.asarray([0.105, -0.095, 1.0]), (5, 1),
        )
        graph = build_hybrid_scene_graph(**inputs)
        self.assertNotEqual(graph.manipulated_object, "wooden table")
        self.assertIn(
            "wooden table",
            graph.metadata["structural_manipulation_candidates_excluded"],
        )

        inputs = _synthetic_inputs()
        inputs["requested_manipulated_object"] = None
        inputs["task_instruction"] = None
        inputs["instance_labels"] = {
            "green cloth": "green cloth",
            "white bowl": "blue plastic sink",
            "wooden table": "wooden table",
        }
        inputs["eef_positions"] = np.tile(
            np.asarray([-0.09, 0.08, 1.0]), (5, 1),
        )
        graph = build_hybrid_scene_graph(**inputs)
        self.assertNotEqual(graph.manipulated_object, "white bowl")
        self.assertIn(
            "white bowl",
            graph.metadata["structural_manipulation_candidates_excluded"],
        )

    def test_temporal_analysis_can_publish_multiple_manipulated_objects(self):
        inputs = _synthetic_inputs()
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={},
            manipulated_objects=["green cloth", "white bowl"],
            active_object_segments=[{
                "start_frame": 1,
                "end_frame": 2,
                "primary_instance_id": "white bowl",
                "passive_instance_ids": [],
                "confidence": 0.8,
                "prior_override": False,
            }],
            occlusion_edges=[],
            motion_policy={"default_episode_dynamic_budget": 3},
        )
        inputs["dataset_name"] = "fractal"
        graph = build_hybrid_scene_graph(**inputs)
        self.assertEqual(
            graph.manipulated_objects,
            ["green cloth", "white bowl"],
        )
        self.assertEqual(
            {edge["source"] for edge in graph.dynamic_edges},
            {"green cloth", "white bowl"},
        )
        payload = graph.to_dict()
        self.assertEqual(len(payload["manipulated_objects"]), 2)
        self.assertEqual(len(payload["active_object_segments"]), 1)

    def test_predicted_occlusion_mask_never_creates_measured_3d_geometry(self):
        inputs = _synthetic_inputs()
        hidden_mask = _mask(9, 12)
        hidden_area = int(hidden_mask.sum())
        inputs["per_frame_masks"]["green cloth"][2] = hidden_mask
        recorder = _RecordingMetricEstimator()
        inputs["metric_estimator"] = recorder
        states = [
            {
                "frame_idx": frame_idx,
                "observed": frame_idx != 2,
                "visibility_state": (
                    "fully_occluded" if frame_idx == 2 else "visible"
                ),
                "interaction_state": "actively_manipulated",
            }
            for frame_idx in range(5)
        ]
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={
                "green cloth": {
                    "temporal_states": states,
                    "motion_state": "moving",
                    "motion_evidence": {},
                    "motion_segments": [],
                    "identity_events": [],
                },
            },
            manipulated_objects=["green cloth"],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={},
        )
        graph = build_hybrid_scene_graph(**inputs)
        self.assertNotIn(hidden_area, recorder.mask_areas)
        hidden_geometry = {
            item.frame_idx: item
            for item in next(
                node for node in graph.nodes if node.label == "green cloth"
            ).frame_geometry
        }[2]
        self.assertEqual(hidden_geometry.source, "short_gap_interpolation")
        self.assertIn("interpolated", hidden_geometry.quality_flags)
        hidden_samples = [
            sample
            for edge in graph.dynamic_edges
            for sample in edge["samples"]
            if sample["frame_idx"] == 2
        ]
        self.assertTrue(hidden_samples)
        self.assertTrue(all(not sample["trusted"] for sample in hidden_samples))

    def test_same_semantic_label_prunes_unreliable_context_and_selects_eef_neighbor(self):
        inputs = _synthetic_inputs()
        cloth_masks = inputs["per_frame_masks"].pop("green cloth")
        cloth_scores = inputs["per_frame_mask_scores"].pop("green cloth")
        cloth_metrics = inputs["seed_object_metrics"].pop("green cloth")
        second_masks = [_mask(19, 6) for _ in range(5)]
        inputs["labels"] = [
            "spoon_01", "spoon_02", "white bowl", "wooden table",
        ]
        inputs["requested_manipulated_object"] = "spoon"
        inputs["per_frame_masks"]["spoon_01"] = cloth_masks
        inputs["per_frame_masks"]["spoon_02"] = second_masks
        inputs["per_frame_mask_scores"]["spoon_01"] = cloth_scores
        inputs["per_frame_mask_scores"]["spoon_02"] = [0.9] * 5
        inputs["seed_object_metrics"]["spoon_01"] = cloth_metrics
        inputs["seed_object_metrics"]["spoon_02"] = cloth_metrics
        inputs["instance_labels"] = {
            "spoon_01": "spoon",
            "spoon_02": "spoon",
            "white bowl": "white bowl",
            "wooden table": "wooden table",
        }
        inputs["display_names"] = {
            "spoon_01": "spoon #1",
            "spoon_02": "spoon #2",
            "white bowl": "white bowl #1",
            "wooden table": "wooden table #1",
        }
        # spoon_02 is near x=0.055 in the fake base coordinates.
        inputs["eef_positions"] = np.tile(
            np.array([0.055, 0.015, 1.0]), (5, 1),
        )
        graph = build_hybrid_scene_graph(**inputs)
        self.assertEqual(graph.manipulated_object, "spoon_02")
        self.assertEqual(graph.manipulated_object_source, "eef_interaction")
        nodes = {node.label: node for node in graph.nodes}
        self.assertNotIn("spoon_01", nodes)
        self.assertEqual(nodes["spoon_02"].display_name, "spoon #2")
        self.assertEqual(
            graph.discarded_instances,
            [{
                "instance_id": "spoon_01",
                "label": "spoon",
                "role": "static_object",
                "reason": "same_label_nonoperated_candidate",
            }],
        )
        self.assertFalse(graph.quality["trusted"])
        self.assertIn(
            "same_label_multiplicity_unverified:spoon",
            graph.quality["reasons"],
        )
        self.assertEqual(
            graph.metadata["semantic_multiplicity_unverified"], ["spoon"],
        )
        valid_samples = [
            sample
            for edge in graph.dynamic_edges
            for sample in edge["samples"]
            if sample["valid"]
        ]
        self.assertTrue(valid_samples)
        self.assertTrue(all(not sample["trusted"] for sample in valid_samples))

    def test_cross_semantic_mask_conflict_uses_large_score_margin_only(self):
        inputs = _synthetic_inputs()
        inputs["per_frame_masks"]["white bowl"] = [
            mask.copy() for mask in inputs["per_frame_masks"]["wooden table"]
        ]
        inputs["instance_identity"] = {
            "green cloth": {"semantic_confidence": 0.8},
            "white bowl": {"semantic_confidence": 0.9},
            "wooden table": {"semantic_confidence": 0.2},
        }
        graph = build_hybrid_scene_graph(**inputs)
        self.assertEqual(len(graph.identity_conflicts), 1)
        resolution = graph.identity_conflicts[0]["resolution"]
        self.assertEqual(resolution["status"], "semantic_score_assignment")
        self.assertEqual(resolution["winner"], "white bowl")
        self.assertEqual(resolution["loser"], "wooden table")
        nodes = {node.label: node for node in graph.nodes}
        self.assertEqual(nodes["white bowl"].geometry_status, "valid")
        self.assertNotIn("wooden table", nodes)
        self.assertEqual(
            graph.discarded_instances[0]["instance_id"], "wooden table",
        )
        self.assertEqual(
            graph.discarded_instances[0]["reason"],
            "optional_metric_geometry_unavailable",
        )
        self.assertEqual(
            graph.metadata["identity_conflict_resolution"][
                "relation_blocked_losers"
            ],
            ["wooden table"],
        )

    def test_verified_requested_target_resolves_contradictory_color_collision(self):
        inputs = _synthetic_inputs()
        target_masks = inputs["per_frame_masks"].pop("green cloth")
        target_scores = inputs["per_frame_mask_scores"].pop("green cloth")
        target_metrics = inputs["seed_object_metrics"].pop("green cloth")
        inputs["labels"] = [
            "red_can_01", "blue_can_01", "white bowl", "wooden table",
        ]
        inputs["requested_manipulated_object"] = "red can"
        inputs["task_instruction"] = "place the red can upright"
        inputs["per_frame_masks"]["red_can_01"] = target_masks
        inputs["per_frame_masks"]["blue_can_01"] = [
            mask.copy() for mask in target_masks
        ]
        inputs["per_frame_mask_scores"]["red_can_01"] = target_scores
        inputs["per_frame_mask_scores"]["blue_can_01"] = [0.95] * 5
        inputs["seed_object_metrics"]["red_can_01"] = target_metrics
        inputs["seed_object_metrics"]["blue_can_01"] = target_metrics
        inputs["instance_labels"] = {
            "red_can_01": "red can",
            "blue_can_01": "blue can",
            "white bowl": "white bowl",
            "wooden table": "wooden table",
        }
        inputs["instance_identity"] = {
            "red_can_01": {"semantic_confidence": 0.75},
            "blue_can_01": {"semantic_confidence": 0.80},
            "white bowl": {"semantic_confidence": 0.90},
            "wooden table": {"semantic_confidence": 0.90},
        }
        validation = inputs["temporal_analysis"].motion_policy[
            "manipulated_object_validation"
        ]
        validation.update({
            "requested_label": "red can",
            "selected_instance_id": "red_can_01",
            "selected_instance_ids": ["red_can_01"],
            "action_class": "free_rigid",
        })

        graph = build_hybrid_scene_graph(**inputs)

        conflict = next(
            item for item in graph.identity_conflicts
            if set(item["labels"]) == {"red_can_01", "blue_can_01"}
        )
        self.assertEqual(
            conflict["resolution"]["status"],
            "verified_requested_target_assignment",
        )
        self.assertEqual(graph.manipulated_object, "red_can_01")
        self.assertNotIn("blue_can_01", {node.label for node in graph.nodes})

    def test_explicit_task_reference_beats_unmentioned_structural_duplicate(self):
        inputs = _synthetic_inputs()
        duplicate_masks = [_mask(20, 10) for _ in range(5)]
        duplicate_metrics = inputs["seed_object_metrics"]["white bowl"]
        inputs["labels"].extend(["top_drawer_01", "gray_drawer_unit_01"])
        inputs["per_frame_masks"].update({
            "top_drawer_01": duplicate_masks,
            "gray_drawer_unit_01": [mask.copy() for mask in duplicate_masks],
        })
        inputs["per_frame_mask_scores"].update({
            "top_drawer_01": [0.78] * 5,
            "gray_drawer_unit_01": [0.82] * 5,
        })
        inputs["seed_object_metrics"].update({
            "top_drawer_01": duplicate_metrics,
            "gray_drawer_unit_01": duplicate_metrics,
        })
        inputs["instance_labels"] = {
            "green cloth": "green cloth",
            "white bowl": "white bowl",
            "wooden table": "wooden table",
            "top_drawer_01": "top drawer",
            "gray_drawer_unit_01": "gray drawer unit",
        }
        inputs["instance_identity"] = {
            "top_drawer_01": {"semantic_confidence": 0.67},
            "gray_drawer_unit_01": {"semantic_confidence": 0.71},
        }
        inputs["task_instruction"] = (
            "fold the green cloth and place it in the top drawer"
        )
        inputs["expected_object_labels"] = [
            "green cloth", "white bowl", "wooden table", "top drawer",
            "gray drawer unit",
        ]

        graph = build_hybrid_scene_graph(**inputs)

        conflict = next(
            item for item in graph.identity_conflicts
            if set(item["labels"])
            == {"top_drawer_01", "gray_drawer_unit_01"}
        )
        self.assertEqual(
            conflict["resolution"]["status"],
            "explicit_task_reference_assignment",
        )
        nodes = {node.label: node for node in graph.nodes}
        self.assertEqual(nodes["top_drawer_01"].geometry_status, "valid")
        self.assertTrue(nodes["top_drawer_01"].required_for_instruction)
        self.assertNotIn("gray_drawer_unit_01", nodes)

    def test_droid_exact_mask_duplicate_keeps_only_required_reference(self):
        inputs = _synthetic_inputs()
        duplicate_masks = [_mask(2, 9, 2) for _ in range(5)]
        duplicate_metrics = inputs["seed_object_metrics"]["white bowl"]
        inputs["labels"].extend(["black_pot_01", "teal_bowl_01"])
        inputs["per_frame_masks"].update({
            "black_pot_01": duplicate_masks,
            "teal_bowl_01": [mask.copy() for mask in duplicate_masks],
        })
        inputs["per_frame_mask_scores"].update({
            "black_pot_01": [0.72] * 5,
            "teal_bowl_01": [0.76] * 5,
        })
        inputs["seed_object_metrics"].update({
            "black_pot_01": duplicate_metrics,
            "teal_bowl_01": duplicate_metrics,
        })
        inputs["instance_labels"] = {
            "green cloth": "green cloth",
            "white bowl": "white bowl",
            "wooden table": "wooden table",
            "black_pot_01": "black pot",
            "teal_bowl_01": "teal bowl",
        }
        inputs["instance_identity"] = {
            "black_pot_01": {"semantic_confidence": 0.54},
            "teal_bowl_01": {"semantic_confidence": 0.72},
        }
        inputs["task_instruction"] = "remove the green cloth from the black pot"
        inputs["expected_object_labels"] = [
            "green cloth", "white bowl", "wooden table",
            "black pot", "teal bowl",
        ]
        inputs["dataset_name"] = "droid"

        graph = build_hybrid_scene_graph(**inputs)

        conflict = next(
            item for item in graph.identity_conflicts
            if set(item["labels"]) == {"black_pot_01", "teal_bowl_01"}
        )
        self.assertEqual(
            conflict["resolution"]["status"],
            "exact_mask_task_reference_assignment",
        )
        self.assertTrue(
            conflict["resolution"]["color_contradiction_advisory"]
        )
        nodes = {node.label: node for node in graph.nodes}
        self.assertIn("black_pot_01", nodes)
        self.assertTrue(nodes["black_pot_01"].required_for_instruction)
        self.assertNotIn("teal_bowl_01", nodes)
        self.assertNotIn(
            "black_pot_01",
            graph.metadata["identity_conflict_resolution"][
                "unresolved_instances"
            ],
        )

    def test_calibration_quality_propagates_to_graph_and_edges(self):
        graph = build_hybrid_scene_graph(**_synthetic_inputs("weak"))
        payload = graph.to_dict()
        self.assertTrue(payload["success"])
        self.assertTrue(payload["annotation_status"]["metric_only"])
        self.assertTrue(payload["calibration"]["success"])
        self.assertTrue(payload["calibration"]["publishable"])
        self.assertFalse(payload["calibration"]["trusted"])
        self.assertEqual(payload["calibration"]["status"], "weak")
        self.assertEqual(
            validate_scene_graph_v3(
                payload, expected_frames=5, require_metric=True,
            ),
            [],
        )
        self.assertFalse(graph.quality["trusted"])
        self.assertTrue(graph.quality["approximate"])
        self.assertIn("calibration_weak", graph.quality["reasons"])
        valid_samples = [
            sample for edge in graph.dynamic_edges for sample in edge["samples"]
            if sample["valid"]
        ]
        self.assertTrue(valid_samples)
        self.assertTrue(all(not sample["trusted"] for sample in valid_samples))
        self.assertFalse(any(
            sample.get("image_space_valid")
            for edge in graph.dynamic_edges
            for sample in edge["samples"]
        ))

    def test_task_required_metric_failure_rejects_whole_episode(self):
        inputs = _synthetic_inputs()
        inputs["task_instruction"] = "put the green cloth in the white bowl"
        inputs["per_frame_masks"]["white bowl"] = [None] * 5
        inputs["per_frame_mask_scores"]["white bowl"] = [0.0] * 5
        graph = build_hybrid_scene_graph(**inputs)
        payload = graph.to_dict()
        self.assertFalse(payload["success"])
        bowl = next(node for node in graph.nodes if node.label == "white bowl")
        self.assertTrue(bowl.required_for_instruction)
        self.assertEqual(bowl.instruction_role, "reference")
        self.assertIn(
            "required_instance_metric_unavailable:white bowl",
            graph.fatal_reasons,
        )
        self.assertEqual(payload["static_edges"], [])
        self.assertEqual(payload["dynamic_edges"], [])
        self.assertEqual(payload["occlusion_edges"], [])
        self.assertEqual(payload["deformation_events"], [])
        self.assertEqual(payload["snapshots"], [])
        self.assertEqual(
            validate_scene_graph_v3(
                payload,
                expected_frames=5,
                require_metric=True,
                allow_rejection=True,
            ),
            [],
        )
        self.assertIn(
            "annotation_unsuccessful",
            validate_scene_graph_v3(
                payload, expected_frames=5, require_metric=True,
            ),
        )

    def test_strict_validator_rejects_any_invalid_retained_relation(self):
        payload = build_hybrid_scene_graph(**_synthetic_inputs()).to_dict()
        self.assertEqual(
            validate_scene_graph_v3(
                payload, expected_frames=5, require_metric=True,
            ),
            [],
        )
        payload["dynamic_edges"][0]["samples"][2]["valid"] = False
        self.assertIn(
            "retained_relation_invalid",
            validate_scene_graph_v3(
                payload, expected_frames=5, require_metric=True,
            ),
        )

    def test_strict_validator_rejects_dangling_occlusion_edge(self):
        payload = build_hybrid_scene_graph(**_synthetic_inputs()).to_dict()
        payload["occlusion_edges"].append({
            "source": "discarded_container_01",
            "target": "green cloth",
            "relation": "occludes",
            "samples": [],
        })

        reasons = validate_scene_graph_v3(
            payload, expected_frames=5, require_metric=True,
        )

        self.assertIn(
            "edge_endpoint_missing:occlusion_edges:"
            "discarded_container_01:green cloth",
            reasons,
        )

    def test_flow_predicted_metric_frame_obeys_3p2cm_bound(self):
        payload = build_hybrid_scene_graph(**_synthetic_inputs()).to_dict()
        operated = next(
            node for node in payload["instances"]
            if node["instance_id"] == "green cloth"
        )
        operated["frame_geometry"][0]["source"] = (
            "flow_predicted_visible_depth"
        )
        operated["frame_geometry"][0]["uncertainty_p95_m"] = 0.031

        self.assertNotIn(
            "manipulated_prediction_uncertainty_exceeded:green cloth",
            validate_scene_graph_v3(
                payload, expected_frames=5, require_metric=True,
            ),
        )

        operated["frame_geometry"][0]["uncertainty_p95_m"] = 0.033

        self.assertIn(
            "manipulated_prediction_uncertainty_exceeded:green cloth",
            validate_scene_graph_v3(
                payload, expected_frames=5, require_metric=True,
            ),
        )

        operated["frame_geometry"][0]["source"] = (
            "droid_pregrasp_stationary_metric_hold"
        )
        self.assertIn(
            "manipulated_prediction_uncertainty_exceeded:green cloth",
            validate_scene_graph_v3(
                payload, expected_frames=5, require_metric=True,
            ),
        )

    def test_flow_static_evidence_keeps_depth_jitter_relation_ready(self):
        inputs = _synthetic_inputs()
        inputs["per_frame_masks"]["white bowl"] = [
            _mask(3 + 3 * frame_idx, 6, 5) for frame_idx in range(5)
        ]
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={
                "white bowl": {
                    "temporal_states": [],
                    "motion_state": "static",
                    "motion_evidence": {"source": "camera_compensated_flow"},
                    "motion_segments": [],
                    "identity_events": [],
                },
            },
            manipulated_objects=["green cloth"],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={},
        )
        graph = build_hybrid_scene_graph(**inputs)
        bowl = next(node for node in graph.nodes if node.label == "white bowl")
        self.assertEqual(bowl.geometry_status, "valid")
        self.assertIn("metric_center_jitter_flow_static", bowl.quality_flags)
        self.assertTrue(bowl.relation_ready)
        self.assertTrue(graph.static_edges)
        self.assertTrue(all(edge["valid"] for edge in graph.static_edges))

    def test_single_reference_identity_is_published_and_graph_is_approximate(self):
        inputs = _synthetic_inputs()
        inputs["instance_identity"] = {
            label: {
                "confidence": 0.55,
                "semantic_confidence": 0.8,
                "flags": ["single_reference_identity"],
                "reference_frame_indices": [2],
                "first_visible_frame": 0,
                "last_visible_frame": 4,
            }
            for label in inputs["labels"]
        }
        graph = build_hybrid_scene_graph(**inputs)
        self.assertFalse(graph.quality["trusted"])
        self.assertTrue(any(
            reason.startswith("identity_evidence_limited:")
            for reason in graph.quality["reasons"]
        ))
        payload = graph.to_dict()
        node = next(
            item for item in payload["instances"]
            if item["instance_id"] == "white bowl"
        )
        self.assertEqual(node["reference_frame_indices"], [2])
        self.assertEqual(node["first_visible_frame"], 0)
        self.assertEqual(node["last_visible_frame"], 4)

    def test_low_motion_rigid_interaction_is_not_marked_trusted(self):
        inputs = _synthetic_inputs()
        fixed = [_mask(12, 6) for _ in range(5)]
        inputs["per_frame_masks"]["green cloth"] = fixed
        graph = build_hybrid_scene_graph(**inputs)
        dynamic = next(
            node for node in graph.nodes if node.role == "manipulated_object"
        )
        self.assertEqual(dynamic.shape_mode, "deformable_possible")
        self.assertEqual(dynamic.interaction_evidence, "unverified")
        self.assertLess(dynamic.trajectory_span_m, 0.04)
        self.assertIn("legacy_metric_interaction_weak", graph.quality["reasons"])
        self.assertNotIn(
            "dynamic_object_interaction_unverified", graph.quality["reasons"],
        )
        self.assertNotIn(
            "dynamic_object_interaction_unverified", graph.fatal_reasons,
        )
        self.assertTrue(graph.to_dict()["success"])
        valid_samples = [
            sample for edge in graph.dynamic_edges for sample in edge["samples"]
            if sample["valid"]
        ]
        self.assertTrue(valid_samples)
        self.assertTrue(all(not sample["trusted"] for sample in valid_samples))

    def test_elastic_band_uses_deformable_shape_prior(self):
        inputs = _synthetic_inputs()
        inputs["labels"][0] = "tan elastic band"
        inputs["requested_manipulated_object"] = "tan elastic band"
        inputs["per_frame_masks"]["tan elastic band"] = (
            inputs["per_frame_masks"].pop("green cloth")
        )
        inputs["per_frame_mask_scores"]["tan elastic band"] = (
            inputs["per_frame_mask_scores"].pop("green cloth")
        )
        inputs["seed_object_metrics"]["tan elastic band"] = (
            inputs["seed_object_metrics"].pop("green cloth")
        )
        inputs["task_instruction"] = "pull the tan elastic band"
        validation = inputs["temporal_analysis"].motion_policy[
            "manipulated_object_validation"
        ]
        validation["requested_label"] = "tan elastic band"
        validation["selected_instance_id"] = "tan elastic band"
        validation["selected_instance_ids"] = ["tan elastic band"]

        graph = build_hybrid_scene_graph(**inputs)

        dynamic = next(
            node for node in graph.nodes if node.role == "manipulated_object"
        )
        self.assertEqual(dynamic.semantic_label, "tan elastic band")
        self.assertEqual(dynamic.shape_mode, "deformable_observed")

    def test_low_motion_gate_remains_fatal_when_target_validator_rejects(self):
        inputs = _synthetic_inputs()
        inputs["per_frame_masks"]["green cloth"] = [
            _mask(12, 6) for _ in range(5)
        ]
        validation = inputs["temporal_analysis"].motion_policy[
            "manipulated_object_validation"
        ]
        validation.update({
            "status": "rejected",
            "reason": "target_behavior_mismatch",
            "negative_flags": ["camera_compensated_motion_unverified"],
        })

        graph = build_hybrid_scene_graph(**inputs)

        self.assertFalse(graph.to_dict()["success"])
        self.assertIn(
            "dynamic_object_interaction_unverified", graph.fatal_reasons,
        )
        self.assertIn(
            "manipulated_object_validation_failed:"
            "camera_compensated_motion_unverified",
            graph.fatal_reasons,
        )

    def test_missing_task_does_not_fabricate_positive_validation_failure(self):
        inputs = _synthetic_inputs()
        inputs["task_instruction"] = ""

        graph = build_hybrid_scene_graph(**inputs)

        self.assertFalse(graph.to_dict()["success"])
        self.assertIn("missing_task_instruction", graph.fatal_reasons)
        self.assertFalse(any(
            reason.startswith("manipulated_object_validation_failed:")
            for reason in graph.fatal_reasons
        ))
        self.assertNotIn(
            "target_behavior_verified", " ".join(graph.fatal_reasons),
        )

    def test_robot_occluded_frames_do_not_create_observed_deformation(self):
        inputs = _synthetic_inputs()
        inputs["temporal_analysis"] = SimpleNamespace(
            objects={
                "green cloth": {
                    "temporal_states": [
                        {
                            "frame_idx": frame_idx,
                            "observed": True,
                            "robot_occluded": frame_idx in (2, 3),
                            "shape_evidence_eligible": frame_idx not in (2, 3),
                        }
                        for frame_idx in range(5)
                    ],
                    "motion_state": "moving",
                    "motion_evidence": {"raw_deforming": False},
                    "motion_segments": [],
                    "identity_events": [],
                },
            },
            manipulated_objects=["green cloth"],
            active_object_segments=[],
            occlusion_edges=[],
            motion_policy={"default_episode_dynamic_budget": 1},
        )
        graph = build_hybrid_scene_graph(**inputs)
        dynamic = next(
            node for node in graph.nodes if node.role == "manipulated_object"
        )
        self.assertEqual(dynamic.shape_mode, "deformable_possible")
        self.assertEqual(
            dynamic.shape_evidence["robot_occluded_frames_excluded"], 2,
        )
        self.assertEqual(dynamic.shape_evidence["high_quality_frames"], 3)
        self.assertIn(
            "robot_occluded_shape_frames_excluded", dynamic.quality_flags,
        )

    def test_robot_occluded_mask_gap_is_not_reported_as_visible_loss(self):
        node = _node(
            "apple_01", "apple", [0.1, 0.2, 0.3], [0.04, 0.04, 0.04],
            role="manipulated_object",
        )
        node.temporal_states = [
            {
                "frame_idx": 0,
                "mask_source": "sam31_observed",
                "visibility_state": "visible",
                "robot_occluded": False,
            },
            {
                "frame_idx": 1,
                "mask_source": "flow_predicted_occluded",
                "visibility_state": "partially_occluded",
                "robot_occluded": True,
            },
            {
                "frame_idx": 2,
                "mask_source": "none",
                "visibility_state": "tracking_lost",
                "robot_occluded": False,
            },
        ]
        segmentation = node.to_dict()["segmentation"]
        self.assertEqual(segmentation["maskless_occluded_frames"], 1)
        self.assertEqual(segmentation["missing_visible_frames"], 1)

        node.temporal_states[2]["robot_occluded"] = True
        segmentation = node.to_dict()["segmentation"]
        self.assertEqual(segmentation["maskless_occluded_frames"], 2)
        self.assertEqual(segmentation["missing_visible_frames"], 0)

    def test_rigid_semantic_prior_does_not_turn_extent_jitter_into_deformation(self):
        inputs = _synthetic_inputs()
        inputs["labels"][0] = "metal spoon"
        inputs["requested_manipulated_object"] = "metal spoon"
        inputs["per_frame_masks"]["metal spoon"] = (
            inputs["per_frame_masks"].pop("green cloth")
        )
        inputs["per_frame_mask_scores"]["metal spoon"] = (
            inputs["per_frame_mask_scores"].pop("green cloth")
        )
        inputs["seed_object_metrics"]["metal spoon"] = (
            inputs["seed_object_metrics"].pop("green cloth")
        )
        graph = build_hybrid_scene_graph(**inputs)
        dynamic = next(
            node for node in graph.nodes if node.role == "manipulated_object"
        )
        self.assertEqual(dynamic.shape_prior, "rigid")
        self.assertEqual(dynamic.shape_mode, "rigid_assumed")
        self.assertNotEqual(dynamic.interaction_evidence, "deformation")


if __name__ == "__main__":
    unittest.main()
