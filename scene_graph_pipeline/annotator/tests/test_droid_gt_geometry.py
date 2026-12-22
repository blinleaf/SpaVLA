from __future__ import annotations

import numpy as np

from annotator.datasets.droid.gt_loader import DROIDFixedCamera
from annotator.pipeline.droid_gt_geometry import (
    DROID_STATIC_CONTEXT_SOURCE,
    DROIDInstanceUnion,
    DROIDMetricAlignment,
    FUSED_SOURCE,
    SINGLE_VIEW_SOURCE,
    STATIONARY_BOUNDARY_HOLD_SOURCE,
    TEMPORAL_MASK_SOURCE,
    build_fixed_view_instance_union,
    build_fused_frame_geometry,
    complete_droid_stationary_context_geometry,
    primary_metric_depths,
    project_eef_trajectory,
    _track_observations,
    _ViewObservation,
)
from annotator.pipeline.scene_graph.hybrid_scene_graph import (
    FrameGeometry,
    _apply_temporal_geometry_provenance,
    _calibration_publishability,
)
from annotator.visualization.episode_objects import TrackedObjectInstance


def _camera(name: str, *, translation=(0.0, 0.0, 0.0)) -> DROIDFixedCamera:
    transform = np.eye(4)
    transform[:3, 3] = translation
    return DROIDFixedCamera(
        name=name,
        image_key=name,
        serial=name,
        K=np.array([
            [100.0, 0.0, 16.0],
            [0.0, 100.0, 9.0],
            [0.0, 0.0, 1.0],
        ]),
        cam_to_base=transform,
        depth_mm=np.full((3, 18, 32), 1000, dtype=np.uint16),
        timestamps_ns=np.array([0, 1, 2], dtype=np.int64),
        extrinsic_quality=0.9,
    )


def _instance(instance_id: str, label: str, *, visible=True):
    mask = np.zeros((18, 32), dtype=bool)
    mask[5:14, 11:22] = True
    masks = [mask.copy(), mask.copy()] if visible else [None, None]
    return TrackedObjectInstance(
        instance_id=instance_id,
        label=label,
        display_name=label,
        masks=masks,
        scores=[0.95, 0.95] if visible else [0.0, 0.0],
        raw_masks=list(masks),
        identity_confidence=0.95,
        semantic_confidence=0.95,
    )


def test_droid_gt_alignment_does_not_require_monocular_reprojection_fields():
    alignment = DROIDMetricAlignment.from_camera(
        _camera("ext1_cam"),
        preflight={"status": "passed", "quality_warnings": []},
        minimum_external_iou=0.8,
    )
    publishable, reasons = _calibration_publishability(alignment)
    assert publishable is True
    assert reasons == []


def test_sparse_secondary_context_uses_strict_global_direct_rgbd_consensus():
    direct_indices = {0, 2, 5, 7, 9}
    timeline = []
    for index in range(10):
        direct = index in direct_indices
        timeline.append(FrameGeometry(
            frame_idx=index,
            center_base=(
                np.array([0.60 + 0.001 * (index % 2), -0.1, 0.04])
                if direct else None
            ),
            extents_m=np.array([0.20, 0.12, 0.04]) if direct else None,
            rotation_base=np.eye(3) if direct else None,
            confidence=0.8 if direct else 0.0,
            valid=direct,
            source=SINGLE_VIEW_SOURCE if direct else "droid_gt_depth_unobserved",
            uncertainty_m=0.025 if direct else None,
        ))

    completed, report = complete_droid_stationary_context_geometry(
        timeline, motion_state="unknown",
    )

    assert report["status"] == "passed"
    assert report["inlier_anchor_indices"] == [0, 2, 5, 7, 9]
    assert report["filled_frame_indices"] == [1, 3, 4, 6, 8]
    assert report["mask_pixels_synthesized"] is False
    assert all(item.valid for item in completed)
    assert all(item.source == DROID_STATIC_CONTEXT_SOURCE for item in completed)


def test_stationary_context_consensus_rejects_motion_or_local_anchors():
    timeline = []
    for index in range(10):
        direct = index in {0, 1, 2, 3, 4}
        timeline.append(FrameGeometry(
            frame_idx=index,
            center_base=np.array([0.04 * index, 0.0, 0.0]) if direct else None,
            extents_m=np.full(3, 0.05) if direct else None,
            rotation_base=np.eye(3) if direct else None,
            confidence=0.9 if direct else 0.0,
            valid=direct,
            source=SINGLE_VIEW_SOURCE if direct else "droid_gt_depth_unobserved",
            uncertainty_m=0.01 if direct else None,
        ))

    unchanged, local = complete_droid_stationary_context_geometry(timeline)
    assert local["reason"] == "stationary_direct_anchors_temporally_local"
    assert sum(item.valid for item in unchanged) == 5

    unchanged, moving = complete_droid_stationary_context_geometry(
        timeline, motion_state="moving",
    )
    assert moving["reason"] == "context_has_nonstatic_temporal_evidence"
    assert moving["metric_motion_override_failure_reason"] == (
        "stationary_direct_anchor_support_insufficient"
    )
    assert sum(item.valid for item in unchanged) == 5


def test_stationary_context_metric_consensus_overrides_false_flow_motion():
    timeline = []
    for index in range(10):
        timeline.append(FrameGeometry(
            frame_idx=index,
            center_base=np.array([
                0.50 + 0.001 * (index % 2), -0.12, 0.04,
            ]),
            extents_m=np.array([0.20, 0.12, 0.03]),
            rotation_base=np.eye(3),
            confidence=0.9,
            valid=True,
            source=SINGLE_VIEW_SOURCE,
            uncertainty_m=0.025,
        ))

    completed, report = complete_droid_stationary_context_geometry(
        timeline, motion_state="moving",
    )

    assert report["status"] == "passed"
    assert report["temporal_motion_overridden_by_metric_consensus"] is True
    assert report["effective_minimum_direct_anchors"] == 8
    assert report["effective_minimum_inlier_fraction"] == 0.85
    assert report["effective_minimum_temporal_span_ratio"] == 0.80
    assert all(item.valid for item in completed)
    assert all(item.source == DROID_STATIC_CONTEXT_SOURCE for item in completed)


def test_stationary_context_excludes_robot_occluded_rgbd_outliers():
    clean_indices = {0, 2, 4, 7, 9}
    timeline = []
    for index in range(10):
        clean = index in clean_indices
        timeline.append(FrameGeometry(
            frame_idx=index,
            center_base=np.array([
                0.50 + 0.001 * (index % 2),
                -0.12 if clean else 0.08,
                0.04,
            ]),
            extents_m=np.array([0.20, 0.12, 0.03]),
            rotation_base=np.eye(3),
            confidence=0.9,
            valid=True,
            source=SINGLE_VIEW_SOURCE,
            uncertainty_m=0.025,
        ))

    completed, report = complete_droid_stationary_context_geometry(
        timeline,
        motion_state="moving",
        excluded_direct_frame_indices=sorted(set(range(10)) - clean_indices),
    )

    assert report["status"] == "passed"
    assert report["robot_occlusion_clean_anchor_override_applied"] is True
    assert report["eligible_direct_anchor_indices"] == sorted(clean_indices)
    assert report["effective_minimum_direct_anchors"] == 5
    assert report["effective_minimum_inlier_fraction"] == 0.80
    assert report["effective_minimum_temporal_span_ratio"] == 0.80
    assert all(item.valid for item in completed)
    assert all(item.source == DROID_STATIC_CONTEXT_SOURCE for item in completed)


def test_stationary_context_does_not_override_real_metric_motion():
    timeline = []
    for index in range(10):
        timeline.append(FrameGeometry(
            frame_idx=index,
            center_base=np.array([0.04 * index, 0.0, 0.05]),
            extents_m=np.full(3, 0.05),
            rotation_base=np.eye(3),
            confidence=0.9,
            valid=True,
            source=SINGLE_VIEW_SOURCE,
            uncertainty_m=0.01,
        ))

    unchanged, report = complete_droid_stationary_context_geometry(
        timeline, motion_state="moving",
    )

    assert report["status"] == "not_applied"
    assert report["reason"] == "context_has_nonstatic_temporal_evidence"
    assert report["metric_motion_override_failure_reason"] == (
        "stationary_direct_anchor_consensus_insufficient"
    )
    assert [item.center_base.tolist() for item in unchanged] == [
        item.center_base.tolist() for item in timeline
    ]


def test_two_fixed_views_are_associated_and_fused_in_base_frame():
    first = _camera("ext1_cam")
    second = _camera("ext2_cam")
    union = build_fixed_view_instance_union(
        [_instance("cup_1", "cup")],
        [_instance("cup_other", "cup")],
        primary_camera=first,
        secondary_camera=second,
        n_frames=2,
    )
    assert len(union.instances) == 1
    assert union.association["pairs"][0]["status"] == "associated"
    result = build_fused_frame_geometry(
        union,
        cameras={"ext1_cam": first, "ext2_cam": second},
        n_frames=2,
    )
    frames = result.frame_geometry["cup_1"]
    assert all(frame.valid and frame.source == FUSED_SOURCE for frame in frames)
    np.testing.assert_allclose(frames[0].center_base[2], 1.0, atol=1e-3)
    assert result.per_instance_diagnostics["cup_1"][
        "fused_two_fixed_view_frames"
    ] == 2


def test_droid_geometry_prefers_strict_metric_masks_over_visibility_masks():
    instance = _instance("cup_1", "cup")
    instance.metric_masks = [instance.raw_masks[0].copy(), None]

    observations = _track_observations(instance, _camera("ext1_cam"), 2)

    assert observations[0] is not None
    assert observations[1] is None


def test_visibility_only_tracks_do_not_make_hungarian_assignment_infeasible():
    primary = _instance("red_pen_01", "red pen")
    secondary = _instance("red_pen_other", "red pen")
    primary.metric_masks = [None, None]
    secondary.metric_masks = [None, None]

    union = build_fixed_view_instance_union(
        [primary], [secondary],
        primary_camera=_camera("ext1_cam"),
        secondary_camera=_camera("ext2_cam"),
        n_frames=2,
    )

    assert len(union.instances) == 2
    assert not any(
        row["status"] == "associated"
        for row in union.association["pairs"]
    )
    assert any(
        row["status"] == "secondary_view_only_retained"
        for row in union.association["pairs"]
    )


def test_identity_bound_reviewed_tracks_associate_without_inventing_geometry():
    primary = _instance("red_pen_01", "red pen")
    secondary = _instance("red_pen_01", "red pen")
    required_flags = [
        "robointer_human_reviewed_sam2_direct_mask",
        "reviewed_visibility_separate_from_metric_masks",
    ]
    for instance in (primary, secondary):
        instance.metric_masks = [None, None]
        instance.identity_flags.extend(required_flags)

    first = _camera("ext1_cam")
    second = _camera("ext2_cam")
    union = build_fixed_view_instance_union(
        [primary], [secondary],
        primary_camera=first,
        secondary_camera=second,
        n_frames=2,
    )

    assert len(union.instances) == 1
    assert union.association["pairs"] == [{
        "canonical_instance_id": "red_pen_01",
        "secondary_instance_id": "red_pen_01",
        "label": "red pen",
        "median_center_distance_m": None,
        "co_visible_frames": 0,
        "status": "associated_by_identity_bound_reviewed_target",
    }]
    geometry = build_fused_frame_geometry(
        union,
        cameras={"ext1_cam": first, "ext2_cam": second},
        n_frames=2,
    )
    assert all(
        not frame.valid
        for frame in geometry.frame_geometry["red_pen_01"]
    )


def test_secondary_only_object_is_retained_without_fake_primary_mask():
    first = _camera("ext1_cam")
    second = _camera("ext2_cam")
    union = build_fixed_view_instance_union(
        [],
        [_instance("bag_1", "bag")],
        primary_camera=first,
        secondary_camera=second,
        n_frames=2,
    )
    assert len(union.instances) == 1
    canonical = union.instances[0]
    assert canonical.masks == [None, None]
    assert "secondary_fixed_view_only" in canonical.identity_flags
    result = build_fused_frame_geometry(
        union,
        cameras={"ext1_cam": first, "ext2_cam": second},
        n_frames=2,
    )
    assert all(
        frame.valid and frame.source == SINGLE_VIEW_SOURCE
        for frame in result.frame_geometry[canonical.instance_id]
    )


def test_temporal_mask_depth_is_not_counted_as_direct_fixed_view_evidence():
    first = _camera("ext1_cam")
    second = _camera("ext2_cam")
    primary = _instance("cup_1", "cup")
    secondary = _instance("cup_other", "cup")
    # The current masks have been filled through time, while raw_masks retain
    # the only independently observed frame in each view.
    primary.raw_masks[1] = None
    secondary.raw_masks[1] = None
    union = build_fixed_view_instance_union(
        [primary], [secondary],
        primary_camera=first,
        secondary_camera=second,
        n_frames=2,
    )

    result = build_fused_frame_geometry(
        union,
        cameras={"ext1_cam": first, "ext2_cam": second},
        n_frames=2,
    )

    assert result.frame_geometry["cup_1"][0].source == FUSED_SOURCE
    assert result.frame_geometry["cup_1"][1].source == TEMPORAL_MASK_SOURCE
    assert result.per_instance_diagnostics["cup_1"][
        "temporal_mask_metric_frames"
    ] == 1


def test_one_direct_view_wins_over_other_views_temporal_mask():
    first = _camera("ext1_cam")
    second = _camera("ext2_cam", translation=(0.5, 0.0, 0.0))
    primary = _instance("cup_1", "cup")
    secondary = _instance("cup_other", "cup")
    secondary.raw_masks = [None, None]
    union = build_fixed_view_instance_union(
        [primary], [secondary],
        primary_camera=first,
        secondary_camera=second,
        n_frames=2,
        maximum_association_distance_m=1.0,
    )

    result = build_fused_frame_geometry(
        union,
        cameras={"ext1_cam": first, "ext2_cam": second},
        n_frames=2,
    )

    frames = result.frame_geometry["cup_1"]
    assert all(frame.source == SINGLE_VIEW_SOURCE for frame in frames)
    assert all("single_fixed_view_visible" in frame.quality_flags for frame in frames)
    assert all(frame.center_base[0] < 0.1 for frame in frames)


def test_secondary_direct_geometry_is_not_relabelled_by_primary_flow_state():
    direct = FrameGeometry(
        frame_idx=0,
        center_base=np.asarray([0.1, 0.2, 0.3]),
        extents_m=np.asarray([0.02, 0.03, 0.04]),
        rotation_base=np.eye(3),
        confidence=0.9,
        valid=True,
        source=SINGLE_VIEW_SOURCE,
        uncertainty_m=0.025,
    )

    _apply_temporal_geometry_provenance(
        [direct],
        {"temporal_states": [{"mask_source": "flow_predicted_visible"}]},
    )

    assert direct.source == SINGLE_VIEW_SOURCE
    assert direct.confidence == 0.9


def test_depth_and_eef_use_exact_primary_camera_contract():
    camera = _camera("ext1_cam")
    depths = primary_metric_depths(camera, 2)
    assert len(depths) == 2
    np.testing.assert_allclose(depths[0], 1.0)
    np.testing.assert_allclose(depths[1], 1.0)
    points, visible = project_eef_trajectory(
        np.array([[0.0, 0.0, 1.0], [0.01, 0.0, 1.0]]), camera
    )
    assert visible.tolist() == [True, True]
    np.testing.assert_allclose(points[0], [16.0, 9.0])


def test_moderate_boundary_disagreement_selects_real_direct_view_not_average():
    instance = _instance("cloth_1", "blue shirt")
    instance.masks = [instance.masks[0].copy() for _ in range(8)]
    instance.raw_masks = list(instance.masks)
    instance.scores = [0.95] * 8

    def observation(x: float, camera_name: str) -> _ViewObservation:
        grid = np.array([
            [x + dx, dy, 1.0 + dz]
            for dx in np.linspace(-0.01, 0.01, 5)
            for dy in np.linspace(-0.01, 0.01, 4)
            for dz in (0.0,)
        ])
        return _ViewObservation(
            points_base=grid,
            center_base=np.median(grid, axis=0),
            score=0.95,
            mask_area_px=100,
            mask_aspect_ratio=1.0,
            valid_depth_ratio=1.0,
            camera_name=camera_name,
        )

    first = [observation(0.0, "ext1_cam") for _ in range(8)]
    second = [observation(0.0, "ext2_cam") for _ in range(8)]
    # Both are real depth observations, but one frame's secondary mask covers
    # a neighbouring patch.  Their 10 cm disagreement is above the 6.4 cm
    # fusion bound: averaging would shift frame 0 by 5 cm and violate the
    # advertised 3.2 cm half-disagreement uncertainty budget.
    second[0] = observation(0.10, "ext2_cam")
    union = DROIDInstanceUnion(
        instances=[instance],
        sources={"cloth_1": {"ext1_cam": instance, "ext2_cam": instance}},
        observations={
            "cloth_1": {"ext1_cam": first, "ext2_cam": second},
        },
        association={},
    )

    result = build_fused_frame_geometry(
        union,
        cameras={
            "ext1_cam": _camera("ext1_cam"),
            "ext2_cam": _camera("ext2_cam"),
        },
        n_frames=8,
    )
    boundary = result.frame_geometry["cloth_1"][0]
    assert boundary.valid is True
    assert boundary.source == SINGLE_VIEW_SOURCE
    assert "moderate_cross_view_disagreement_single_view" in (
        boundary.quality_flags
    )
    np.testing.assert_allclose(boundary.center_base[0], 0.0, atol=1e-6)
    assert result.per_instance_diagnostics["cloth_1"][
        "boundary_direct_view_reselected_frames"
    ] == []


def test_unobserved_first_frame_uses_strict_stationary_direct_rgbd_hold():
    instance = _instance("marker_1", "black marker")
    instance.masks = [None, *[
        instance.masks[0].copy() for _ in range(7)
    ]]
    instance.raw_masks = list(instance.masks)
    instance.scores = [0.0, *([0.95] * 7)]

    def observation(frame_index: int, camera_name: str):
        if frame_index == 0:
            return None
        points = np.array([
            [0.20 + dx, 0.10 + dy, 1.0]
            for dx in np.linspace(-0.01, 0.01, 5)
            for dy in np.linspace(-0.01, 0.01, 4)
        ])
        return _ViewObservation(
            points_base=points,
            center_base=np.median(points, axis=0),
            score=0.95,
            mask_area_px=100,
            mask_aspect_ratio=2.0,
            valid_depth_ratio=1.0,
            camera_name=camera_name,
        )

    union = DROIDInstanceUnion(
        instances=[instance],
        sources={"marker_1": {
            "ext1_cam": instance,
            "ext2_cam": instance,
        }},
        observations={
            "marker_1": {
                camera_name: [
                    observation(index, camera_name) for index in range(8)
                ]
                for camera_name in ("ext1_cam", "ext2_cam")
            },
        },
        association={},
    )

    result = build_fused_frame_geometry(
        union,
        cameras={
            "ext1_cam": _camera("ext1_cam"),
            "ext2_cam": _camera("ext2_cam"),
        },
        n_frames=8,
    )

    first = result.frame_geometry["marker_1"][0]
    assert first.valid is True
    assert first.source == STATIONARY_BOUNDARY_HOLD_SOURCE
    assert first.uncertainty_m <= 0.032
    np.testing.assert_allclose(first.center_base, [0.20, 0.10, 1.0])
    assert result.per_instance_diagnostics["marker_1"][
        "boundary_stationary_metric_hold_frames"
    ] == [0]


def test_boundary_hold_refuses_motion_and_cross_view_conflict():
    instance = _instance("marker_1", "black marker")
    instance.masks = [None, *[
        instance.masks[0].copy() for _ in range(7)
    ]]
    instance.raw_masks = list(instance.masks)
    instance.scores = [0.0, *([0.95] * 7)]

    def observation(x: float, camera_name: str) -> _ViewObservation:
        points = np.array([
            [x + dx, 0.10 + dy, 1.0]
            for dx in np.linspace(-0.01, 0.01, 5)
            for dy in np.linspace(-0.01, 0.01, 4)
        ])
        return _ViewObservation(
            points_base=points,
            center_base=np.median(points, axis=0),
            score=0.95,
            mask_area_px=100,
            mask_aspect_ratio=2.0,
            valid_depth_ratio=1.0,
            camera_name=camera_name,
        )

    moving = DROIDInstanceUnion(
        instances=[instance],
        sources={"marker_1": {
            "ext1_cam": instance,
            "ext2_cam": instance,
        }},
        observations={
            "marker_1": {
                camera_name: [None, *[
                    observation(0.02 * index, camera_name)
                    for index in range(1, 8)
                ]]
                for camera_name in ("ext1_cam", "ext2_cam")
            },
        },
        association={},
    )
    moving_result = build_fused_frame_geometry(
        moving,
        cameras={
            "ext1_cam": _camera("ext1_cam"),
            "ext2_cam": _camera("ext2_cam"),
        },
        n_frames=8,
    )
    assert moving_result.frame_geometry["marker_1"][0].valid is False

    stable_first = [observation(0.20, "ext1_cam") for _ in range(8)]
    stable_second = [observation(0.20, "ext2_cam") for _ in range(8)]
    stable_second[0] = observation(0.60, "ext2_cam")
    conflict = DROIDInstanceUnion(
        instances=[instance],
        sources={"marker_1": {
            "ext1_cam": instance,
            "ext2_cam": instance,
        }},
        observations={
            "marker_1": {
                "ext1_cam": stable_first,
                "ext2_cam": stable_second,
            },
        },
        association={},
    )
    conflict_result = build_fused_frame_geometry(
        conflict,
        cameras={
            "ext1_cam": _camera("ext1_cam"),
            "ext2_cam": _camera("ext2_cam"),
        },
        n_frames=8,
    )
    first = conflict_result.frame_geometry["marker_1"][0]
    # The older boundary policy may select one *actual* direct camera sample
    # that agrees with the stable neighbourhood, but the new maskless hold
    # must never be the mechanism that overwrites a cross-view conflict.
    assert first.source == SINGLE_VIEW_SOURCE
    assert first.source != STATIONARY_BOUNDARY_HOLD_SOURCE
    assert conflict_result.per_instance_diagnostics["marker_1"][
        "boundary_stationary_metric_hold_frames"
    ] == []
