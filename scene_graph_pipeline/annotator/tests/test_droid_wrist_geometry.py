from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from annotator.datasets.droid.gt_loader import DROIDFixedCamera, DROIDWristCamera
from annotator.pipeline.droid_wrist_geometry import (
    DROIDWristHandEye,
    WRIST_GEOMETRY_SOURCE,
    build_wrist_target_geometry,
    calibrate_droid_wrist_hand_eye,
    complete_droid_bracketed_release_transition_geometry,
    complete_droid_rigid_grasp_geometry,
    complete_droid_metric_grasp_acquisition_geometry,
    complete_droid_metric_wrist_carry_geometry,
    complete_droid_named_destination_endpoint_geometry,
    complete_droid_pregrasp_stationary_occlusion_geometry,
    merge_wrist_target_geometry,
)
from annotator.pipeline.scene_graph.hybrid_scene_graph import FrameGeometry


def _invalid(frame_index: int) -> FrameGeometry:
    return FrameGeometry(
        frame_idx=frame_index,
        center_base=None,
        extents_m=None,
        rotation_base=None,
        confidence=0.0,
        valid=False,
        source="missing",
    )


def _direct_geometry(frame_index: int, center) -> FrameGeometry:
    return FrameGeometry(
        frame_idx=frame_index,
        center_base=np.asarray(center, dtype=np.float64),
        extents_m=np.asarray([0.10, 0.08, 0.02]),
        rotation_base=np.eye(3),
        confidence=0.9,
        valid=True,
        source="droid_gt_depth_single_fixed_view",
        uncertainty_m=0.025,
    )


def _unobserved(frame_index: int) -> FrameGeometry:
    value = _invalid(frame_index)
    value.source = "droid_gt_depth_unobserved"
    return value


def test_pregrasp_stationary_completion_fills_only_bilateral_gap():
    geometry = [
        _direct_geometry(index, [0.70, 0.08, -0.02])
        if index < 8 or index >= 20
        else _unobserved(index)
        for index in range(30)
    ]

    completed, report = (
        complete_droid_pregrasp_stationary_occlusion_geometry(
            geometry, grasp_frame=28,
        )
    )

    assert report["status"] == "passed"
    assert report["filled_frame_indices"] == list(range(8, 20))
    assert report["metric_geometry_inferred"] is True
    assert report["mask_pixels_synthesized"] is False
    assert all(
        completed[index].source
        == "droid_pregrasp_stationary_metric_hold"
        for index in range(8, 20)
    )
    assert all(completed[index].uncertainty_m <= 0.032 for index in range(8, 20))


def test_pregrasp_stationary_completion_rejects_leading_or_moving_gap():
    leading = [
        _unobserved(index) if index < 6
        else _direct_geometry(index, [0.70, 0.08, -0.02])
        for index in range(24)
    ]
    unchanged, leading_report = (
        complete_droid_pregrasp_stationary_occlusion_geometry(
            leading, grasp_frame=22,
        )
    )
    assert leading_report["status"] == "not_applied"
    assert leading_report["filled_frame_indices"] == []
    assert not unchanged[0].valid

    moving = [
        _direct_geometry(index, [0.70, 0.08, -0.02])
        if index < 8
        else _unobserved(index)
        if index < 16
        else _direct_geometry(index, [0.76, 0.08, -0.02])
        for index in range(24)
    ]
    unchanged, moving_report = (
        complete_droid_pregrasp_stationary_occlusion_geometry(
            moving, grasp_frame=22,
        )
    )
    assert moving_report["status"] == "not_applied"
    assert moving_report["rejected_runs"][0]["reason"] == (
        "bilateral_stationary_consensus_failed"
    )
    assert not unchanged[10].valid


def test_two_frame_pregrasp_gap_allows_55_percent_bilateral_inliers():
    stable = np.asarray([0.70, 0.08, -0.02])
    geometry = [_invalid(index) for index in range(30)]
    # Eleven left candidates retain ten stationary inliers; seven right
    # candidates retain four. The global span is deliberately below 70%, so
    # this exercises only the short bilateral-gap rule.
    for index in range(4, 15):
        geometry[index] = _direct_geometry(index, stable)
    geometry[4] = _direct_geometry(4, stable + [0.10, 0.0, 0.0])
    geometry[15] = _unobserved(15)
    geometry[16] = _unobserved(16)
    for index in range(17, 24):
        geometry[index] = _direct_geometry(index, stable)
    for index in (17, 18, 19):
        geometry[index] = _direct_geometry(
            index, stable + [0.10, 0.0, 0.0],
        )

    completed, report = (
        complete_droid_pregrasp_stationary_occlusion_geometry(
            geometry, grasp_frame=30,
        )
    )

    assert report["status"] == "passed"
    assert report["filled_frame_indices"] == [15, 16]
    assert report["accepted_runs"][0]["minimum_side_inlier_fraction"] == 0.55
    assert completed[15].uncertainty_m <= 0.032


def test_pregrasp_global_consensus_bridges_sparse_long_arm_occlusion():
    count = 63
    stable = np.asarray([0.73, 0.08, -0.026])
    geometry = [_unobserved(index) for index in range(count)]
    # Direct outliers remain auditably measured but cannot dominate the
    # 14-frame stationary consensus.
    for index, center in {
        0: [0.38, -0.10, 0.44],
        2: [0.69, 0.06, 0.03],
        14: [0.69, 0.06, 0.03],
    }.items():
        geometry[index] = _direct_geometry(index, center)
    for index in [*range(3, 14), 36, 37, 57]:
        geometry[index] = _direct_geometry(
            index, stable + np.asarray([0.0002 * (index % 3), 0.0, 0.0]),
        )
    # A short flow-derived section is already metric-valid and must not be
    # overwritten by this missing-geometry completion.
    for index in range(15, 24):
        geometry[index] = FrameGeometry(
            frame_idx=index,
            center_base=stable.copy(),
            extents_m=np.asarray([0.10, 0.08, 0.02]),
            rotation_base=None,
            confidence=0.5,
            valid=True,
            source="flow_predicted_visible_depth",
            uncertainty_m=0.025,
        )

    completed, report = (
        complete_droid_pregrasp_stationary_occlusion_geometry(
            geometry, grasp_frame=63,
        )
    )

    expected = [
        *range(24, 36), *range(38, 57), *range(58, 63),
    ]
    assert report["status"] == "passed"
    assert report["filled_frame_indices"] == expected
    assert report["global_stationary_consensus"]["status"] == "passed"
    assert report["global_stationary_consensus"]["inlier_fraction"] >= 0.75
    assert all(completed[index].valid for index in expected)
    assert completed[15].source == "flow_predicted_visible_depth"


def test_missing_wrist_asset_is_fail_closed():
    result = calibrate_droid_wrist_hand_eye(
        wrist_images=[],
        fixed_images_by_camera={},
        wrist_camera=None,
        fixed_cameras={},
        eef_positions_base=np.empty((0, 3)),
        eef_quaternions_wxyz=np.empty((0, 4)),
    )

    assert result.publishable is False
    assert result.diagnostics["rejection_reasons"] == [
        "wrist_metric_asset_unavailable"
    ]


def _official_prior_inputs(prior: np.ndarray):
    depth = np.full((5, 180, 320), 1000, dtype=np.uint16)
    K = np.array([
        [200.0, 0.0, 160.0],
        [0.0, 200.0, 90.0],
        [0.0, 0.0, 1.0],
    ])
    wrist = DROIDWristCamera(
        name="wrist_cam",
        image_key="wrist_image_left",
        serial="wrist",
        K=K,
        depth_mm=depth,
        timestamps_ns=np.arange(5, dtype=np.int64),
        source_frame_stride=1,
        source_frame_phase=0,
        eef_from_wrist_prior=prior,
        hand_eye_prior_provenance={"episode_id": "episode"},
    )
    fixed = {
        name: DROIDFixedCamera(
            name=name,
            image_key=name,
            serial=name,
            K=K,
            cam_to_base=np.eye(4),
            depth_mm=depth,
            timestamps_ns=np.arange(5, dtype=np.int64),
            extrinsic_quality=0.9,
            source_frame_stride=1,
            source_frame_phase=0,
        )
        for name in ("ext1_cam", "ext2_cam")
    }
    images = {
        name: [np.zeros((180, 320, 3), dtype=np.uint8) for _ in range(5)]
        for name in fixed
    }
    return wrist, fixed, images


def test_identity_bound_raw_metadata_prior_passes_dual_depth_validation():
    wrist, fixed, images = _official_prior_inputs(np.eye(4))

    result = calibrate_droid_wrist_hand_eye(
        wrist_images=[np.zeros((180, 320, 3), dtype=np.uint8) for _ in range(5)],
        fixed_images_by_camera=images,
        wrist_camera=wrist,
        fixed_cameras=fixed,
        eef_positions_base=np.zeros((5, 3)),
        eef_quaternions_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (5, 1)),
    )

    assert result.publishable is True
    assert result.diagnostics["source"] == "droid_raw_metadata_identity_verified"
    assert result.diagnostics["official_prior_validation"]["status"] == "passed"


def test_wrong_raw_metadata_prior_is_not_published():
    prior = np.eye(4)
    prior[0, 3] = 10.0
    wrist, fixed, images = _official_prior_inputs(prior)

    result = calibrate_droid_wrist_hand_eye(
        wrist_images=[np.zeros((180, 320, 3), dtype=np.uint8) for _ in range(5)],
        fixed_images_by_camera=images,
        wrist_camera=wrist,
        fixed_cameras=fixed,
        eef_positions_base=np.zeros((5, 3)),
        eef_quaternions_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (5, 1)),
    )

    assert result.publishable is False
    prior_report = result.diagnostics["official_prior_validation"]
    assert prior_report["status"] == "rejected"
    assert any(
        reason.endswith("insufficient_dense_depth_correspondences")
        for reason in prior_report["rejection_reasons"]
    )


def test_direct_wrist_mask_uses_exact_source_depth_and_dynamic_eef_pose():
    depth = np.zeros((7, 18, 32), dtype=np.uint16)
    depth[0] = 1000
    depth[3] = 1000
    depth[6] = 1000
    camera = DROIDWristCamera(
        name="wrist_cam",
        image_key="wrist_image_left",
        serial="wrist-serial",
        K=np.array([
            [100.0, 0.0, 16.0],
            [0.0, 100.0, 9.0],
            [0.0, 0.0, 1.0],
        ]),
        depth_mm=depth,
        timestamps_ns=np.arange(7, dtype=np.int64),
        source_frame_stride=3,
        source_frame_phase=0,
    )
    mask = np.zeros((18, 32), dtype=bool)
    mask[4:15, 10:23] = True
    instance = SimpleNamespace(
        label="red cup",
        raw_masks=[mask.copy(), mask.copy(), mask.copy()],
        scores=[0.9, 0.9, 0.9],
    )
    hand_eye = DROIDWristHandEye(
        status="passed",
        eef_from_wrist=np.eye(4),
        diagnostics={"holdout_3d_error_p95_m": 0.01},
    )
    positions = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
    quaternions = np.tile([1.0, 0.0, 0.0, 0.0], (3, 1))

    geometry, diagnostics = build_wrist_target_geometry(
        wrist_instances=[instance],
        requested_target="red cup",
        wrist_camera=camera,
        hand_eye=hand_eye,
        eef_positions_base=positions,
        eef_quaternions_wxyz=quaternions,
        n_frames=3,
    )

    assert diagnostics["valid_frame_indices"] == [0, 1, 2]
    assert all(item.source == WRIST_GEOMETRY_SOURCE for item in geometry)
    np.testing.assert_allclose(
        [geometry[index].center_base[0] - positions[index, 0] for index in range(3)],
        np.repeat(geometry[0].center_base[0], 3),
        atol=1e-6,
    )


def test_wrist_merge_requires_three_stable_post_release_observations():
    fixed = [_invalid(index) for index in range(7)]
    wrist = [_invalid(index) for index in range(7)]
    for index, x in zip((0, 1, 2, 4, 5, 6), (
        0.200, 0.205, 0.198, 0.201, 0.204, 0.199,
    )):
        wrist[index] = FrameGeometry(
            frame_idx=index,
            center_base=np.array([x, 0.1, 0.2]),
            extents_m=np.array([0.05, 0.04, 0.03]),
            rotation_base=np.eye(3),
            confidence=0.8,
            valid=True,
            source=WRIST_GEOMETRY_SOURCE,
            uncertainty_m=0.01,
        )
    for index, x in zip((0, 1, 2), (0.201, 0.204, 0.200)):
        fixed[index] = FrameGeometry(
            frame_idx=index,
            center_base=np.array([x, 0.1, 0.2]),
            extents_m=np.array([0.05, 0.04, 0.03]),
            rotation_base=np.eye(3),
            confidence=0.8,
            valid=True,
            source="droid_gt_depth_multiview",
            uncertainty_m=0.01,
        )

    merged, report = merge_wrist_target_geometry(
        fixed, wrist, release_frame=4,
    )

    assert report["cross_view_validation"]["status"] == "passed"
    assert report["inserted_frame_indices"] == [4, 5, 6]
    assert report["endpoint_verified"] is True
    assert all(merged[index].valid for index in (4, 5, 6))


def test_wrist_merge_does_not_publish_without_cross_view_target_agreement():
    fixed = [_invalid(index) for index in range(5)]
    wrist = [_invalid(index) for index in range(5)]
    for index in (2, 3, 4):
        wrist[index] = FrameGeometry(
            frame_idx=index,
            center_base=np.array([1.4, -0.3, 1.3]),
            extents_m=np.array([0.05, 0.04, 0.03]),
            rotation_base=np.eye(3),
            confidence=0.8,
            valid=True,
            source=WRIST_GEOMETRY_SOURCE,
            uncertainty_m=0.01,
        )

    merged, report = merge_wrist_target_geometry(
        fixed, wrist, release_frame=2,
    )

    assert report["cross_view_validation"]["status"] == "rejected"
    assert report["inserted_frame_indices"] == []
    assert report["endpoint_verified"] is False
    assert not any(item.valid for item in merged)


def test_wrist_merge_does_not_extrapolate_pregrasp_agreement_into_held_phase():
    fixed = [_invalid(index) for index in range(8)]
    wrist = [_invalid(index) for index in range(8)]
    for index in range(8):
        wrist[index] = FrameGeometry(
            frame_idx=index,
            center_base=np.array([0.2 + 0.001 * index, 0.1, 0.2]),
            extents_m=np.array([0.05, 0.04, 0.03]),
            rotation_base=np.eye(3),
            confidence=0.8,
            valid=True,
            source=WRIST_GEOMETRY_SOURCE,
            uncertainty_m=0.01,
        )
    for index in (0, 1, 2):
        fixed[index] = FrameGeometry(
            frame_idx=index,
            center_base=np.array([0.2 + 0.001 * index, 0.1, 0.2]),
            extents_m=np.array([0.05, 0.04, 0.03]),
            rotation_base=np.eye(3),
            confidence=0.8,
            valid=True,
            source="droid_gt_depth_multiview",
            uncertainty_m=0.01,
        )

    merged, report = merge_wrist_target_geometry(
        fixed, wrist, grasp_frame=3, release_frame=7,
    )

    phases = report["cross_view_validation"]["phase_validation"]
    assert phases["pre_grasp"]["status"] == "passed"
    assert phases["held"]["status"] == "rejected"
    assert report["validated_wrist_frame_indices"] == [0, 1, 2]
    assert report["inserted_frame_indices"] == []
    assert not any(merged[index].valid for index in range(3, 8))


def test_rigid_grasp_completion_uses_only_bilateral_fixed_rgbd_anchors():
    count = 14
    positions = np.column_stack((
        np.linspace(0.0, 0.13, count),
        np.zeros(count),
        np.zeros(count),
    ))
    quaternions = np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))
    frames = [_invalid(index) for index in range(count)]
    direct = (2, 3, 4, 5, 10, 11, 12)
    for index in direct:
        frames[index] = FrameGeometry(
            frame_idx=index,
            center_base=positions[index] + np.array([0.0, 0.0, 0.16]),
            extents_m=np.array([0.06, 0.05, 0.04]),
            rotation_base=np.eye(3),
            confidence=0.9,
            valid=True,
            source="droid_gt_depth_single_fixed_view",
            uncertainty_m=0.01,
        )
    frames[7] = FrameGeometry(
        frame_idx=7,
        center_base=np.array([2.0, 2.0, 2.0]),
        extents_m=np.array([0.06, 0.05, 0.04]),
        rotation_base=np.eye(3),
        confidence=0.8,
        valid=True,
        source=WRIST_GEOMETRY_SOURCE,
        uncertainty_m=0.032,
    )

    completed, report = complete_droid_rigid_grasp_geometry(
        frames,
        eef_positions_base=positions,
        eef_quaternions_wxyz=quaternions,
        grasp_frame=2,
        release_frame=13,
    )

    assert report["status"] == "passed"
    assert report["filled_frame_indices"] == [6, 7, 8, 9]
    assert report["overwritten_wrist_frame_indices"] == [7]
    np.testing.assert_allclose(
        report["release_center_base"],
        positions[13] + np.array([0.0, 0.0, 0.16]),
    )
    assert report["release_prediction_within_metric_gate"] is True
    assert report["release_prediction_uncertainty_m"] <= 0.032
    for index in (6, 7, 8, 9):
        assert completed[index].source == "droid_rigid_grasp_eef_prediction"
        np.testing.assert_allclose(
            completed[index].center_base,
            positions[index] + np.array([0.0, 0.0, 0.16]),
        )


def test_rigid_grasp_marks_matching_direct_release_without_mutating_input():
    count = 12
    positions = np.column_stack((
        np.linspace(0.0, 0.11, count),
        np.zeros(count),
        np.zeros(count),
    ))
    quaternions = np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))
    offset = np.array([0.0, 0.0, 0.16])
    frames = [_invalid(index) for index in range(count)]
    for index in range(2, 9):
        frames[index] = FrameGeometry(
            frame_idx=index,
            center_base=positions[index] + offset,
            extents_m=np.array([0.06, 0.02, 0.02]),
            rotation_base=np.eye(3),
            confidence=0.9,
            valid=True,
            source="droid_gt_depth_single_fixed_view",
            uncertainty_m=0.01,
        )
    release = 10
    frames[release] = FrameGeometry(
        frame_idx=release,
        center_base=positions[release] + offset + np.array([0.005, 0.0, 0.0]),
        extents_m=np.array([0.06, 0.02, 0.02]),
        rotation_base=np.eye(3),
        confidence=0.9,
        valid=True,
        source="droid_gt_depth_single_fixed_view",
        uncertainty_m=0.02,
    )

    completed, report = complete_droid_rigid_grasp_geometry(
        frames,
        eef_positions_base=positions,
        eef_quaternions_wxyz=quaternions,
        grasp_frame=2,
        release_frame=release,
    )

    assert report["release_direct_fixed_rgbd_consensus_verified"] is True
    assert report["release_direct_fixed_rgbd_error_m"] == 0.005
    assert (
        "fixed_rgbd_rigid_grasp_release_consensus_verified"
        in completed[release].quality_flags
    )
    assert (
        "fixed_rgbd_rigid_grasp_release_consensus_verified"
        not in frames[release].quality_flags
    )


def test_metric_grasp_acquisition_completes_hidden_rigid_target():
    count = 12
    positions = np.column_stack((
        np.linspace(0.0, 0.11, count),
        np.zeros(count),
        np.zeros(count),
    ))
    quaternions = np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))
    fixed = [_invalid(index) for index in range(count)]
    wrist = [_invalid(index) for index in range(count)]
    offset = np.array([0.0, 0.0, 0.16])
    held_anchor = 6
    fixed[held_anchor] = FrameGeometry(
        frame_idx=held_anchor,
        center_base=positions[held_anchor] + offset,
        extents_m=np.array([0.06, 0.02, 0.02]),
        rotation_base=np.eye(3),
        confidence=0.9,
        valid=True,
        source="droid_gt_depth_single_fixed_view",
        uncertainty_m=0.025,
    )
    wrist[held_anchor] = FrameGeometry(
        frame_idx=held_anchor,
        center_base=positions[held_anchor] + offset + np.array([0.003, 0, 0]),
        extents_m=np.array([0.06, 0.02, 0.02]),
        rotation_base=np.eye(3),
        confidence=0.8,
        valid=True,
        source=WRIST_GEOMETRY_SOURCE,
        uncertainty_m=0.032,
    )
    endpoint = positions[8] + offset
    for index, jitter in zip((9, 10, 11), (-0.002, 0.0, 0.002)):
        fixed[index] = FrameGeometry(
            frame_idx=index,
            center_base=endpoint + np.array([jitter, 0.0, 0.0]),
            extents_m=np.array([0.06, 0.02, 0.02]),
            rotation_base=np.eye(3),
            confidence=0.9,
            valid=True,
            source="droid_gt_depth_single_fixed_view",
            uncertainty_m=0.025,
        )

    completed, report = complete_droid_metric_grasp_acquisition_geometry(
        fixed,
        wrist,
        eef_positions_base=positions,
        eef_quaternions_wxyz=quaternions,
        grasp_frame=2,
        release_frame=8,
        validated_fixed_frame_indices=(6, 9, 10, 11),
    )

    assert report["status"] == "passed"
    assert report["complete_metric_timeline"] is True
    assert all(item.valid for item in completed)
    np.testing.assert_allclose(completed[0].center_base, positions[2] + offset)
    np.testing.assert_allclose(completed[5].center_base, positions[5] + offset)
    np.testing.assert_allclose(completed[8].center_base, endpoint)
    assert completed[0].source.endswith("pregrasp_hold")
    assert completed[5].source.endswith("eef_prediction")
    assert completed[8].source.endswith("postrelease_hold")


def test_metric_grasp_acquisition_rejects_wrong_release_endpoint():
    count = 12
    positions = np.column_stack((
        np.linspace(0.0, 0.11, count),
        np.zeros(count),
        np.zeros(count),
    ))
    quaternions = np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))
    fixed = [_invalid(index) for index in range(count)]
    wrist = [_invalid(index) for index in range(count)]
    for timeline, source in (
        (fixed, "droid_gt_depth_single_fixed_view"),
        (wrist, WRIST_GEOMETRY_SOURCE),
    ):
        timeline[6] = FrameGeometry(
            frame_idx=6,
            center_base=positions[6] + np.array([0.0, 0.0, 0.16]),
            extents_m=np.array([0.06, 0.02, 0.02]),
            rotation_base=np.eye(3),
            confidence=0.9,
            valid=True,
            source=source,
            uncertainty_m=0.025,
        )
    for index in (9, 10, 11):
        fixed[index] = FrameGeometry(
            frame_idx=index,
            center_base=positions[8] + np.array([0.10, 0.0, 0.16]),
            extents_m=np.array([0.06, 0.02, 0.02]),
            rotation_base=np.eye(3),
            confidence=0.9,
            valid=True,
            source="droid_gt_depth_single_fixed_view",
            uncertainty_m=0.025,
        )

    completed, report = complete_droid_metric_grasp_acquisition_geometry(
        fixed,
        wrist,
        eef_positions_base=positions,
        eef_quaternions_wxyz=quaternions,
        grasp_frame=2,
        release_frame=8,
        validated_fixed_frame_indices=(6, 9, 10, 11),
    )

    assert report["status"] == "not_applied"
    assert report["reason"] == "transported_release_endpoint_validation_failed"
    assert not completed[0].valid


def test_metric_wrist_carry_completes_held_gap_then_named_endpoint():
    count = 13
    positions = np.column_stack((
        np.linspace(0.0, 0.22, count),
        np.zeros(count),
        np.zeros(count),
    ))
    quaternions = np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))
    fixed = [_invalid(index) for index in range(count)]
    wrist = [_invalid(index) for index in range(count)]
    offset = np.array([0.0, 0.0, 0.16])
    fixed[3] = FrameGeometry(
        frame_idx=3,
        center_base=positions[3] + offset,
        extents_m=np.array([0.06, 0.02, 0.02]),
        rotation_base=np.eye(3),
        confidence=0.9,
        valid=True,
        source="droid_gt_depth_single_fixed_view",
        uncertainty_m=0.01,
    )
    for index in range(4, 9):
        wrist[index] = FrameGeometry(
            frame_idx=index,
            center_base=positions[index] + offset,
            extents_m=np.array([0.06, 0.02, 0.02]),
            rotation_base=np.eye(3),
            confidence=0.85,
            valid=True,
            source=WRIST_GEOMETRY_SOURCE,
            uncertainty_m=0.01,
        )

    carried, carry = complete_droid_metric_wrist_carry_geometry(
        fixed,
        wrist,
        eef_positions_base=positions,
        eef_quaternions_wxyz=quaternions,
        grasp_frame=3,
        release_frame=10,
        cross_view_validation={
            "phase_validation": {
                "pre_grasp": {
                    "status": "passed",
                    "overlap_frames": 3,
                    "center_error_p90_m": 0.008,
                },
            },
        },
    )

    assert carry["status"] == "passed"
    assert carry["held_wrist_inlier_indices"] == [4, 5, 6, 7, 8]
    assert carry["complete_held_metric_timeline"] is True
    assert carried[9].source == (
        "droid_metric_wrist_rigid_carry_eef_prediction"
    )
    np.testing.assert_allclose(carry["release_center_base"], positions[10] + offset)

    completed, endpoint = complete_droid_named_destination_endpoint_geometry(
        carried,
        release_frame=10,
        release_center_base=carry["release_center_base"],
        validation_uncertainty_m=carry["validation_uncertainty_p95_m"],
        destination_report={
            "status": "passed",
            "relation": "in",
            "matched_destination_instance_id": "pot_01",
            "matched_destination_label": "metal pot",
            "endpoint_to_destination_obb_gap_m": 0.01,
        },
    )

    assert endpoint["status"] == "passed"
    assert endpoint["complete_postrelease_metric_timeline"] is True
    assert endpoint["filled_frame_indices"] == [10, 11, 12]
    assert all(item.valid for item in completed[3:])


def test_metric_wrist_carry_completes_open_ended_hold_without_fake_release():
    count = 12
    grasp = 3
    positions = np.column_stack((
        np.linspace(0.0, 0.22, count),
        np.zeros(count),
        np.zeros(count),
    ))
    quaternions = np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))
    fixed = [_invalid(index) for index in range(count)]
    wrist = [_invalid(index) for index in range(count)]
    offset = np.array([0.0, 0.0, 0.16])
    fixed[grasp] = FrameGeometry(
        frame_idx=grasp,
        center_base=positions[grasp] + offset,
        extents_m=np.array([0.06, 0.02, 0.02]),
        rotation_base=np.eye(3),
        confidence=0.9,
        valid=True,
        source="droid_gt_depth_single_fixed_view",
        uncertainty_m=0.01,
    )
    for index in range(grasp + 1, count):
        wrist[index] = FrameGeometry(
            frame_idx=index,
            center_base=positions[index] + offset,
            extents_m=np.array([0.06, 0.02, 0.02]),
            rotation_base=np.eye(3),
            confidence=0.85,
            valid=True,
            source=WRIST_GEOMETRY_SOURCE,
            uncertainty_m=0.01,
        )

    carried, report = complete_droid_metric_wrist_carry_geometry(
        fixed,
        wrist,
        eef_positions_base=positions,
        eef_quaternions_wxyz=quaternions,
        grasp_frame=grasp,
        release_frame=None,
        cross_view_validation={
            "phase_validation": {
                "pre_grasp": {
                    "status": "passed",
                    "overlap_frames": 3,
                    "center_error_p90_m": 0.008,
                },
            },
        },
        allow_open_ended_hold=True,
    )

    assert report["status"] == "passed"
    assert report["open_ended_hold"] is True
    assert report["held_interval_end_exclusive"] == count
    assert report["release_frame"] is None
    assert report["release_center_base"] is None
    assert report["release_endpoint_published"] is False
    assert report["terminal_held_frame"] == count - 1
    np.testing.assert_allclose(
        report["terminal_held_center_base"], positions[-1] + offset,
    )
    assert report["complete_held_metric_timeline"] is True
    assert all(item.valid for item in carried[grasp:])


def test_metric_wrist_carry_marks_direct_cross_view_release_endpoint():
    count = 12
    grasp, release = 2, 10
    positions = np.column_stack((
        np.linspace(0.0, 0.22, count),
        np.zeros(count),
        np.zeros(count),
    ))
    quaternions = np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))
    fixed = [_invalid(index) for index in range(count)]
    wrist = [_invalid(index) for index in range(count)]
    offset = np.array([0.0, 0.0, 0.16])
    for index in range(3, 9):
        wrist[index] = FrameGeometry(
            frame_idx=index,
            center_base=positions[index] + offset,
            extents_m=np.array([0.06, 0.02, 0.02]),
            rotation_base=np.eye(3),
            confidence=0.85,
            valid=True,
            source=WRIST_GEOMETRY_SOURCE,
            uncertainty_m=0.01,
        )
    endpoint = np.array([0.48, -0.04, 0.03])
    fixed[release] = FrameGeometry(
        frame_idx=release,
        center_base=endpoint.copy(),
        extents_m=np.array([0.06, 0.02, 0.02]),
        rotation_base=np.eye(3),
        confidence=0.9,
        valid=True,
        source="droid_gt_depth_single_fixed_view",
        uncertainty_m=0.02,
    )
    wrist[release] = FrameGeometry(
        frame_idx=release,
        center_base=endpoint + np.array([0.006, 0.0, 0.0]),
        extents_m=np.array([0.06, 0.02, 0.02]),
        rotation_base=np.eye(3),
        confidence=0.8,
        valid=True,
        source=WRIST_GEOMETRY_SOURCE,
        uncertainty_m=0.02,
    )

    carried, report = complete_droid_metric_wrist_carry_geometry(
        fixed,
        wrist,
        eef_positions_base=positions,
        eef_quaternions_wxyz=quaternions,
        grasp_frame=grasp,
        release_frame=release,
        cross_view_validation={
            "phase_validation": {
                "pre_grasp": {
                    "status": "passed",
                    "overlap_frames": 3,
                    "center_error_p90_m": 0.008,
                },
            },
        },
    )

    assert report["status"] == "passed"
    assert report["release_direct_fixed_wrist_consensus_verified"] is True
    assert report["release_direct_fixed_wrist_error_m"] == 0.006
    assert (
        "direct_fixed_wrist_gt_depth_release_consensus_verified"
        in carried[release].quality_flags
    )
    assert (
        "direct_fixed_wrist_gt_depth_release_consensus_verified"
        not in fixed[release].quality_flags
    )


def test_metric_wrist_carry_measures_reach_from_grasp_tcp_not_eef_origin():
    """A long target may be >25 cm from EEF while still near the grasp TCP."""

    count = 13
    positions = np.column_stack((
        np.linspace(0.0, 0.22, count),
        np.zeros(count),
        np.zeros(count),
    ))
    quaternions = np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))
    fixed = [_invalid(index) for index in range(count)]
    wrist = [_invalid(index) for index in range(count)]
    offset = np.array([-0.06, -0.04, 0.33])
    for index in range(4, 9):
        wrist[index] = FrameGeometry(
            frame_idx=index,
            center_base=positions[index] + offset,
            extents_m=np.array([0.16, 0.02, 0.02]),
            rotation_base=np.eye(3),
            confidence=0.85,
            valid=True,
            source=WRIST_GEOMETRY_SOURCE,
            uncertainty_m=0.01,
        )

    _carried, report = complete_droid_metric_wrist_carry_geometry(
        fixed,
        wrist,
        eef_positions_base=positions,
        eef_quaternions_wxyz=quaternions,
        grasp_frame=3,
        release_frame=10,
        cross_view_validation={
            "phase_validation": {
                "pre_grasp": {
                    "status": "passed",
                    "overlap_frames": 3,
                    "center_error_p90_m": 0.008,
                },
            },
        },
    )

    assert report["status"] == "passed"
    assert report["object_to_eef_offset_norm_m"] > 0.25
    assert report["object_to_tcp_offset_norm_m"] < 0.25
    assert report["tcp_from_eef_m"] == [0.0, 0.0, 0.15]


def test_named_destination_endpoint_accepts_on_support_but_not_on_cable():
    geometry = [_invalid(index) for index in range(4)]
    common = dict(
        geometry=geometry,
        release_frame=1,
        release_center_base=[0.4, 0.1, 0.02],
        validation_uncertainty_m=0.02,
    )
    completed, report = complete_droid_named_destination_endpoint_geometry(
        **common,
        destination_report={
            "status": "passed",
            "relation": "on",
            "matched_destination_instance_id": "countertop_01",
            "matched_destination_label": "white countertop",
            "endpoint_to_destination_obb_gap_m": 0.01,
        },
    )
    assert report["status"] == "passed"
    assert report["filled_frame_indices"] == [1, 2, 3]
    assert all(
        "named_support_surface_destination" in item.quality_flags
        for item in completed[1:]
    )

    unchanged, rejected = complete_droid_named_destination_endpoint_geometry(
        **common,
        destination_report={
            "status": "passed",
            "relation": "on",
            "matched_destination_instance_id": "cable_01",
            "matched_destination_label": "extension cable",
            "endpoint_to_destination_obb_gap_m": 0.0,
        },
    )
    assert rejected["status"] == "not_applied"
    assert rejected["reason"] == "named_destination_metric_contract_not_passed"
    assert not any(item.valid for item in unchanged)


def test_metric_wrist_carry_prefers_fixed_contact_anchor_over_bad_thin_depth():
    """Partial SAM visibility verifies identity without using leaked depth."""

    count = 14
    grasp, release = 5, 12
    positions = np.column_stack((
        np.linspace(0.0, 0.13, count),
        np.zeros(count),
        np.zeros(count),
    ))
    quaternions = np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))
    fixed = [_invalid(index) for index in range(count)]
    wrist = [_invalid(index) for index in range(count)]
    fixed_center = np.array([positions[grasp, 0], 0.0, 0.16])
    for index in range(grasp):
        fixed[index] = FrameGeometry(
            frame_idx=index,
            center_base=fixed_center.copy(),
            extents_m=np.array([0.08, 0.02, 0.005]),
            rotation_base=np.eye(3),
            confidence=0.9,
            valid=True,
            source="droid_gt_depth_single_fixed_view",
            uncertainty_m=0.01,
        )
    # Stereo depth penetrates this thin target and lands on the background.
    # It is deliberately rigid but 17 cm behind the true contact anchor.
    for index in range(grasp + 1, release - 1):
        wrist[index] = FrameGeometry(
            frame_idx=index,
            center_base=positions[index] + np.array([0.0, 0.0, 0.33]),
            extents_m=np.array([0.08, 0.02, 0.005]),
            rotation_base=np.eye(3),
            confidence=0.85,
            valid=True,
            source=WRIST_GEOMETRY_SOURCE,
            uncertainty_m=0.01,
        )

    # The true contact centre projects to (50, 50).  Under partial gripper
    # occlusion the visible mask ends at x=41, so its raw centre-to-box gap is
    # 9 px.  The measured 2 cm in-plane object extent projects to a 6.25 px
    # radius. The resulting surface-to-mask gap is under three pixels.
    mask_boxes = {
        str(index): [35.0, 47.0, 41.0, 53.0]
        for index in range(grasp + 1, release - 1)
    }
    common = dict(
        eef_positions_base=positions,
        eef_quaternions_wxyz=quaternions,
        grasp_frame=grasp,
        release_frame=release,
        cross_view_validation={
            "phase_validation": {
                "pre_grasp": {
                    "status": "rejected",
                    "overlap_frames": 5,
                    "center_error_p90_m": 0.17,
                },
            },
        },
        wrist_mask_boxes_xyxy=mask_boxes,
        wrist_intrinsics=np.array([
            [100.0, 0.0, 50.0],
            [0.0, 100.0, 50.0],
            [0.0, 0.0, 1.0],
        ]),
        eef_from_wrist=np.eye(4),
    )
    strict_carried, strict_report = (
        complete_droid_metric_wrist_carry_geometry(
            fixed, wrist, **common,
        )
    )
    assert strict_report["status"] == "not_applied"
    assert strict_report["reason"] == (
        "pregrasp_fixed_wrist_target_identity_not_verified"
    )
    assert not strict_carried[grasp].valid

    # Without reviewed masks, an exact unique model track may use the same
    # geometric test only when the raw visible-surface centre discrepancy is
    # still bounded by 6 cm.  The fixed metric centre, not wrist depth, remains
    # the published geometry source.
    model_common = dict(common)
    model_common["cross_view_validation"] = {
        "phase_validation": {
            "pre_grasp": {
                "status": "rejected",
                "overlap_frames": 5,
                "center_error_p90_m": 0.05,
            },
        },
    }
    model_carried, model_report = (
        complete_droid_metric_wrist_carry_geometry(
            fixed,
            wrist,
            **model_common,
            allow_model_only_mask_reprojection_identity=True,
        )
    )
    assert model_report["status"] == "passed"
    assert model_report[
        "model_only_mask_reprojection_identity_enabled"
    ] is True
    assert model_report["held_wrist_depth_used_for_geometry"] is False
    assert all(model_carried[index].valid for index in range(grasp, release))

    carried, report = complete_droid_metric_wrist_carry_geometry(
        fixed,
        wrist,
        **common,
        allow_authoritative_mask_reprojection_identity=True,
    )

    assert report["status"] == "passed"
    assert report["policy"] == "droid_metric_wrist_rigid_carry_completion_v2"
    assert report["geometry_anchor_mode"] == (
        "pregrasp_fixed_rgbd_contact_plus_wrist_mask_reprojection"
    )
    contact = report["pregrasp_contact_model"]
    assert contact["status"] == "passed"
    assert min(contact["wrist_mask_center_to_box_distance_px"].values()) > 8.0
    assert max(contact["wrist_mask_reprojection_error_px"].values()) <= 8.0
    assert report["held_wrist_depth_used_for_geometry"] is False
    assert report["pregrasp_center_disagreement_advisory"] is True
    assert report["validation_uncertainty_p95_m"] <= 0.032
    assert report["complete_held_metric_timeline"] is True
    assert all(
        carried[index].source == "droid_metric_wrist_rigid_carry_eef_prediction"
        for index in range(grasp, release)
    )
    np.testing.assert_allclose(
        report["release_center_base"],
        positions[release] + np.array([0.0, 0.0, 0.16]),
    )

    missing_p90_common = dict(common)
    missing_p90_common["cross_view_validation"] = {
        "phase_validation": {
            "pre_grasp": {"status": "rejected", "overlap_frames": 0},
        },
    }
    _, missing_p90_report = complete_droid_metric_wrist_carry_geometry(
        fixed,
        wrist,
        **missing_p90_common,
        allow_authoritative_mask_reprojection_identity=True,
    )
    assert missing_p90_report["status"] == "passed"
    assert missing_p90_report["pregrasp_cross_view_error_p90_m"] is None


def test_metric_wrist_carry_accepts_stable_direct_closure_frame_anchor():
    """A verified closure-frame RGB-D sample may bridge an old pregrasp gap."""

    count = 25
    grasp, release = 15, 23
    positions = np.column_stack((
        np.linspace(0.0, 0.24, count),
        np.zeros(count),
        np.zeros(count),
    ))
    quaternions = np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))
    fixed = [_unobserved(index) for index in range(count)]
    wrist = [_invalid(index) for index in range(count)]
    fixed_center = positions[grasp] + np.array([0.0, 0.0, 0.16])
    # The last historical observation is too old for contact by itself.  A
    # two-view metric sample at closure agrees with that stationary consensus.
    for index in (0, 1, 2, 3, grasp):
        fixed[index] = FrameGeometry(
            frame_idx=index,
            center_base=fixed_center.copy(),
            extents_m=np.array([0.08, 0.02, 0.005]),
            rotation_base=np.eye(3),
            confidence=0.9,
            valid=True,
            source="droid_gt_depth_fused_fixed_views",
            uncertainty_m=0.01,
        )

    carried, report = complete_droid_metric_wrist_carry_geometry(
        fixed,
        wrist,
        eef_positions_base=positions,
        eef_quaternions_wxyz=quaternions,
        grasp_frame=grasp,
        release_frame=release,
        cross_view_validation={
            "phase_validation": {
                "pre_grasp": {
                    "status": "rejected",
                    "overlap_frames": 0,
                },
            },
        },
        wrist_mask_boxes_xyxy={
            str(index): [47.0, 47.0, 53.0, 53.0]
            for index in range(grasp, release)
        },
        wrist_intrinsics=np.array([
            [100.0, 0.0, 50.0],
            [0.0, 100.0, 50.0],
            [0.0, 0.0, 1.0],
        ]),
        eef_from_wrist=np.eye(4),
        allow_authoritative_mask_reprojection_identity=True,
    )

    assert report["status"] == "passed"
    assert report["geometry_anchor_mode"] == (
        "pregrasp_fixed_rgbd_contact_plus_wrist_mask_reprojection"
    )
    assert report["pregrasp_stationary_hold_frame_indices"] == list(
        range(4, grasp)
    )
    assert report["complete_pregrasp_metric_timeline"] is True
    assert all(carried[index].valid for index in range(grasp))
    assert all(
        carried[index].source == "droid_metric_pregrasp_contact_hold"
        for index in range(4, grasp)
    )
    assert report["mask_pixels_synthesized"] is False
    contact = report["pregrasp_contact_model"]
    assert contact["status"] == "passed"
    assert contact["fixed_inlier_indices"] == [0, 1, 2, 3, grasp]
    assert contact["last_fixed_anchor_gap_frames"] == 0
    assert report["carry_start_frame"] == grasp
    assert report["complete_held_metric_timeline"] is True
    assert all(carried[index].valid for index in range(grasp, release))


def test_bracketed_release_transition_fills_four_frame_occlusion_gap():
    timeline = [_invalid(index) for index in range(10)]
    timeline[4] = FrameGeometry(
        frame_idx=4,
        center_base=np.array([0.5915, -0.0911, 0.0007]),
        extents_m=np.array([0.3576, 0.1087, 0.0319]),
        rotation_base=np.eye(3),
        confidence=0.8,
        valid=True,
        source=WRIST_GEOMETRY_SOURCE,
        uncertainty_m=0.032,
    )
    timeline[9] = FrameGeometry(
        frame_idx=9,
        center_base=np.array([0.5894, -0.0818, 0.0011]),
        extents_m=np.array([0.3677, 0.1031, 0.0343]),
        rotation_base=np.eye(3),
        confidence=0.9,
        valid=True,
        source="droid_gt_depth_single_fixed_view",
        uncertainty_m=0.025,
    )

    completed, report = complete_droid_bracketed_release_transition_geometry(
        timeline, release_frame=5,
    )

    assert report["status"] == "passed"
    assert report["filled_frame_indices"] == [5, 6, 7, 8]
    assert report["center_disagreement_m"] < 0.01
    assert all(completed[index].valid for index in range(5, 9))
    assert all(
        completed[index].source
        == "droid_metric_bracketed_release_transition"
        for index in range(5, 9)
    )


def test_bracketed_release_transition_rejects_metric_drift_or_next_grasp():
    timeline = [_invalid(index) for index in range(10)]
    timeline[4] = FrameGeometry(
        frame_idx=4, center_base=np.zeros(3), extents_m=np.ones(3) * 0.05,
        rotation_base=np.eye(3), confidence=0.8, valid=True,
        source=WRIST_GEOMETRY_SOURCE, uncertainty_m=0.01,
    )
    timeline[9] = FrameGeometry(
        frame_idx=9, center_base=np.array([0.04, 0.0, 0.0]),
        extents_m=np.ones(3) * 0.05, rotation_base=np.eye(3),
        confidence=0.9, valid=True,
        source="droid_gt_depth_single_fixed_view", uncertainty_m=0.01,
    )

    unchanged, drift = complete_droid_bracketed_release_transition_geometry(
        timeline, release_frame=5,
    )
    assert drift["reason"] == "release_anchor_metric_disagreement"
    assert not unchanged[5].valid

    timeline[9] = FrameGeometry(
        frame_idx=9, center_base=np.array([0.01, 0.0, 0.0]),
        extents_m=np.ones(3) * 0.05, rotation_base=np.eye(3),
        confidence=0.9, valid=True,
        source="droid_gt_depth_single_fixed_view", uncertainty_m=0.01,
    )
    unchanged, closure = complete_droid_bracketed_release_transition_geometry(
        timeline, release_frame=5, next_grasp_frame=8,
    )
    assert closure["reason"] == "release_gap_crosses_next_grasp"
    assert not unchanged[5].valid
