"""Regression tests for conservative per-frame metric-depth calibration."""

from __future__ import annotations

import base64
import io
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from annotator.configs.pipeline_config import CalibrationParams
from annotator.pipeline.metric_3d.gripper_consensus import (
    GripperConsensusCalibrator,
)
from annotator.utils.depth_client import DepthClient


def _synthetic_inputs(scale: float, frame_count: int = 14):
    """Create a trajectory whose metric displacement is ``scale * raw``."""
    height = width = 64
    intrinsics = np.array(
        [[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    raw_x = np.linspace(-0.025, 0.025, frame_count)
    raw_z = np.linspace(0.78, 0.92, frame_count)
    raw_points = np.column_stack(
        [raw_x, np.zeros(frame_count), raw_z],
    )
    reference = scale * raw_points + np.array([0.31, -0.12, 0.08])
    points_2d = np.column_stack(
        [
            intrinsics[0, 0] * raw_x / raw_z + intrinsics[0, 2],
            np.full(frame_count, intrinsics[1, 2]),
        ]
    )
    depths = [
        np.full((height, width), z, dtype=np.float32) for z in raw_z
    ]
    confidences = [
        np.linspace(0.2, 1.0, height * width, dtype=np.float32).reshape(
            height, width,
        )
        for _ in range(frame_count)
    ]
    masks = [np.ones((height, width), dtype=bool) for _ in range(frame_count)]
    visibility = np.ones(frame_count, dtype=bool)
    openings = np.linspace(0.0, 1.0, frame_count)
    return {
        "depth_maps": depths,
        "confidence_maps": confidences,
        "eef_reference_positions": reference,
        "eef_points_2d": points_2d,
        "eef_visibility": visibility,
        "eef_masks": masks,
        "intrinsics": intrinsics,
        "image_shape": (height, width),
        "gripper_openings": openings,
    }


def _calibrate(trajectory_scale: float, size_scale=None):
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")
    measured_size = trajectory_scale if size_scale is None else size_scale
    calibrator.size_calibrator.compute_scale_from_eef_region = (
        lambda **_: measured_size
    )
    return calibrator.calibrate(**_synthetic_inputs(trajectory_scale))


@pytest.mark.parametrize("scale", [0.5, 0.8, 1.0, 1.2, 2.0])
def test_recovers_supported_metric_scale(scale):
    result = _calibrate(scale)
    assert result.trajectory.valid
    assert result.gripper_size.valid
    assert result.trajectory.scale == pytest.approx(scale, rel=0.025)
    assert result.gripper_size.scale == pytest.approx(scale)
    if abs(scale - 1.0) <= 0.08:
        assert result.status == "identity"
        assert result.applied_scale == 1.0
    else:
        assert result.status == "applied"
        assert result.applied_scale == pytest.approx(scale, rel=0.025)


def test_identity_deadband_does_not_add_small_correction():
    result = _calibrate(1.06)
    assert result.status == "identity"
    assert result.applied_scale == 1.0


def test_disagreeing_evidence_falls_back_to_identity():
    result = _calibrate(0.8, size_scale=1.2)
    assert result.status == "native_unverified"
    assert result.applied_scale == 1.0
    assert not result.metric_verified
    assert result.rejection_stage == "evidence_disagreement"
    assert result.rejection_reason.startswith("relative_difference:")
    assert not result.cross_validated_weak


def test_evidence_sources_are_fused_equally_not_by_correlated_pair_count():
    result = _calibrate(0.8, size_scale=0.9)
    assert result.status == "applied"
    assert result.applied_scale == pytest.approx(np.sqrt(0.8 * 0.9), rel=0.025)


def test_long_baselines_recover_scale_despite_short_trajectory_depth_jitter():
    frame_count = 25
    scale = 1.07
    time = np.linspace(0.0, 1.0, frame_count)
    raw_points = np.column_stack([
        0.038 / scale * time,
        0.003 * np.sin(4.0 * time),
        0.008 * time,
    ])
    reference = scale * raw_points + np.array([0.3, -0.1, 0.2])
    alternating_jitter = 0.008 * np.array([
        0.0, 1.0, -1.0, 0.5, -0.5,
        1.5, -1.5, 0.2, -0.2, 1.0,
        -1.0, 0.4, -0.4, 0.8, -0.8,
        1.2, -1.2, 0.1, -0.1, 0.6,
        -0.6, 0.9, -0.9, 0.3, -0.3,
    ])
    noisy_points = raw_points.copy()
    noisy_points[:, 2] += alternating_jitter
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")

    evidence = calibrator._trajectory_evidence(
        dict(enumerate(noisy_points)), reference,
    )

    assert evidence.valid
    assert evidence.scale == pytest.approx(scale, rel=0.03)
    assert evidence.diagnostics["selected_long_baseline_pairs"] < (
        evidence.diagnostics["candidate_pairs"]
    )
    assert evidence.diagnostics["temporal_median_window"] == 5


def test_pose_predicted_depth_and_gripper_size_drive_production_consensus():
    scale = 1.35
    inputs = _synthetic_inputs(scale, frame_count=16)
    predicted_depths = scale * np.asarray([
        float(depth[0, 0]) for depth in inputs["depth_maps"]
    ])
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
        metric_pose_depth_min_frames=8,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")
    calibrator.size_calibrator.compute_scale_from_eef_region = (
        lambda **_: scale
    )

    result = calibrator.calibrate(
        **inputs,
        eef_predicted_camera_depths=predicted_depths,
    )

    assert result.pose_depth.valid
    assert result.pose_depth.scale == pytest.approx(scale)
    assert result.scale_source == "pose_depth+gripper_size"
    assert result.status == "applied"
    assert result.metric_verified
    assert result.model_type == "scale"
    assert result.applied_scale == pytest.approx(scale)


def test_marginal_dispersion_requires_and_passes_unseen_3d_validation():
    scale = 1.4
    inputs = _synthetic_inputs(scale, frame_count=16)
    predicted_depths = scale * np.asarray([
        float(depth[0, 0]) for depth in inputs["depth_maps"]
    ])
    noisy_size_scales = iter(np.linspace(1.15, 1.65, 16))
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")
    calibrator.size_calibrator.compute_scale_from_eef_region = (
        lambda **_: float(next(noisy_size_scales))
    )

    result = calibrator.calibrate(
        **inputs,
        eef_predicted_camera_depths=predicted_depths,
    )

    assert not result.gripper_size.valid
    assert result.cross_validated_weak
    assert result.status == "applied"
    assert result.applied_scale == pytest.approx(scale, rel=0.02)
    assert result.validation_frames == 16
    assert result.validation_3d_p95_m <= 0.03


def test_consistent_median_but_bad_unseen_depth_is_rejected():
    inputs = _synthetic_inputs(1.4, frame_count=16)
    raw_depths = np.asarray([
        float(depth[0, 0]) for depth in inputs["depth_maps"]
    ])
    # The median scale agrees with CAD, but its large temporal drift cannot
    # predict a frame excluded from the fit within the production 3 cm bound.
    predicted_depths = raw_depths * np.linspace(1.2, 1.6, 16)
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")
    calibrator.size_calibrator.compute_scale_from_eef_region = lambda **_: 1.4

    result = calibrator.calibrate(
        **inputs,
        eef_predicted_camera_depths=predicted_depths,
    )

    assert result.status == "native_unverified"
    assert result.applied_scale == 1.0
    assert not result.metric_verified
    assert result.rejection_stage == "validation_failed"
    assert result.validation_3d_p95_m > 0.03
    assert not result.cross_validated_weak


def test_isolated_depth_spikes_are_trimmed_from_scale_validation():
    scale = 1.4
    inputs = _synthetic_inputs(scale, frame_count=20)
    native_depths = np.asarray([
        float(depth[0, 0]) for depth in inputs["depth_maps"]
    ])
    predicted_depths = scale * native_depths
    for frame_idx in (4, 15):
        inputs["depth_maps"][frame_idx] = (
            inputs["depth_maps"][frame_idx] + 0.15
        )
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")
    calibrator.size_calibrator.compute_scale_from_eef_region = lambda **_: scale

    result = calibrator.calibrate(
        **inputs,
        eef_predicted_camera_depths=predicted_depths,
    )

    assert result.status == "applied"
    assert result.applied_scale == pytest.approx(scale, rel=0.025)
    assert result.cross_validated_weak
    assert result.validation_outlier_frames == 2
    assert result.validation_inlier_frames == 18
    assert result.validation_3d_raw_p95_m > 0.03
    assert result.validation_3d_p95_m <= 0.03


def test_depth_spikes_in_multiple_temporal_blocks_still_fail_validation():
    scale = 1.4
    inputs = _synthetic_inputs(scale, frame_count=20)
    native_depths = np.asarray([
        float(depth[0, 0]) for depth in inputs["depth_maps"]
    ])
    predicted_depths = scale * native_depths
    for frame_idx in (1, 4, 7, 10, 13, 16, 19):
        inputs["depth_maps"][frame_idx] = (
            inputs["depth_maps"][frame_idx] + 0.15
        )
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")
    calibrator.size_calibrator.compute_scale_from_eef_region = lambda **_: scale

    result = calibrator.calibrate(
        **inputs,
        eef_predicted_camera_depths=predicted_depths,
    )

    assert result.status == "native_unverified"
    assert result.applied_scale == 1.0
    assert not result.metric_verified
    candidate = result.model_diagnostics["rejected_candidate"]["validation"]
    assert candidate["outlier_frames"] == 7
    assert candidate["passing_blocks"] < 4
    assert result.validation_3d_p95_m > 0.03
    assert not result.cross_validated_weak


def test_identity_deadband_cannot_hide_more_than_three_cm_depth_error():
    scale = 1.06
    inputs = _synthetic_inputs(scale, frame_count=16)
    predicted_depths = scale * np.asarray([
        float(depth[0, 0]) for depth in inputs["depth_maps"]
    ])
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")
    calibrator.size_calibrator.compute_scale_from_eef_region = lambda **_: scale

    result = calibrator.calibrate(
        **inputs,
        eef_predicted_camera_depths=predicted_depths,
    )

    assert result.status == "applied"
    assert result.applied_scale == pytest.approx(scale)
    assert result.validation_3d_p95_m <= 0.03


def test_pose_depth_disagreement_still_keeps_identity_for_safety():
    inputs = _synthetic_inputs(1.0, frame_count=16)
    predicted_depths = 1.25 * np.asarray([
        float(depth[0, 0]) for depth in inputs["depth_maps"]
    ])
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")
    calibrator.size_calibrator.compute_scale_from_eef_region = lambda **_: 1.0

    result = calibrator.calibrate(
        **inputs,
        eef_predicted_camera_depths=predicted_depths,
    )

    assert result.status == "native_unverified"
    assert result.applied_scale == 1.0
    assert result.rejection_stage == "evidence_disagreement"
    assert not result.cross_validated_weak


def test_absolute_pose_can_verify_identity_when_cad_mask_is_censored():
    inputs = _synthetic_inputs(1.0, frame_count=20)
    predicted_depths = np.asarray([
        float(depth[0, 0]) for depth in inputs["depth_maps"]
    ])
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")
    calibrator.size_calibrator.compute_scale_from_eef_region = lambda **_: 1.5

    result = calibrator.calibrate(
        **inputs,
        eef_predicted_camera_depths=predicted_depths,
    )

    assert result.status == "identity"
    assert result.metric_verified
    assert result.model_type == "native_identity"
    assert result.applied_scale == 1.0
    assert result.rejection_reason is None
    assert result.validation_passing_blocks == 5


def test_affine_bias_requires_and_wins_blocked_cross_validation():
    frame_count = 25
    inputs = _synthetic_inputs(1.16, frame_count=frame_count)
    raw_depths = np.linspace(0.55, 0.95, frame_count)
    raw_x = np.linspace(-0.025, 0.025, frame_count)
    intrinsics = inputs["intrinsics"]
    inputs["eef_points_2d"] = np.column_stack([
        intrinsics[0, 0] * raw_x / raw_depths + intrinsics[0, 2],
        np.full(frame_count, intrinsics[1, 2]),
    ])
    inputs["depth_maps"] = [
        np.full((64, 64), depth, dtype=np.float32)
        for depth in raw_depths
    ]
    raw_points = np.column_stack([
        raw_x, np.zeros(frame_count), raw_depths,
    ])
    effective_scale = 1.16
    inputs["eef_reference_positions"] = (
        effective_scale * raw_points + np.array([0.31, -0.12, 0.08])
    )
    true_scale = 1.10
    true_bias = 0.045
    predicted_depths = true_scale * raw_depths + true_bias
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")
    calibrator.size_calibrator.compute_scale_from_eef_region = (
        lambda **_: effective_scale
    )

    result = calibrator.calibrate(
        **inputs,
        eef_predicted_camera_depths=predicted_depths,
    )

    assert result.status == "applied"
    assert result.metric_verified
    assert result.model_type == "affine"
    assert result.applied_scale == pytest.approx(true_scale, abs=1e-3)
    assert result.applied_bias_m == pytest.approx(true_bias, abs=1e-3)
    assert result.validation_method == (
        "leave_one_temporal_block_out_pose_depth_affine"
    )
    assert result.validation_passing_blocks == 5
    affine = result.model_diagnostics["affine_candidate"]
    assert affine["relative_improvement"] >= 0.20
    assert affine["absolute_improvement_m"] >= 0.005


def test_partial_gripper_mask_can_bound_pose_trajectory_consensus():
    scale = 1.2
    inputs = _synthetic_inputs(scale, frame_count=18)
    predicted_depths = scale * np.asarray([
        float(depth[0, 0]) for depth in inputs["depth_maps"]
    ])
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")
    # A partial SAM mask under-measures the CAD width, so its implied scale is
    # high.  It remains close enough to serve as a physical sanity bound.
    calibrator.size_calibrator.compute_scale_from_eef_region = (
        lambda **_: 1.25 * scale
    )

    result = calibrator.calibrate(
        **inputs,
        eef_predicted_camera_depths=predicted_depths,
    )

    assert result.status == "applied"
    assert result.applied_scale == pytest.approx(scale, rel=0.025)
    assert result.cross_validated_weak
    assert result.scale_source == (
        "pose_depth+trajectory+gripper_size_partial_bound"
    )
    assert result.validation_method == (
        "leave_one_frame_out_pose_trajectory_depth_temporal_blocks"
    )
    assert result.validation_3d_p95_m <= 0.03


def test_partial_gripper_bound_rejects_implausible_size_gap():
    scale = 1.2
    inputs = _synthetic_inputs(scale, frame_count=18)
    predicted_depths = scale * np.asarray([
        float(depth[0, 0]) for depth in inputs["depth_maps"]
    ])
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")
    calibrator.size_calibrator.compute_scale_from_eef_region = (
        lambda **_: 1.60 * scale
    )

    result = calibrator.calibrate(
        **inputs,
        eef_predicted_camera_depths=predicted_depths,
    )

    assert result.status == "native_unverified"
    assert result.applied_scale == 1.0
    assert result.rejection_stage == "evidence_disagreement"
    assert not result.cross_validated_weak


def test_failed_pose_size_validation_retries_pose_trajectory_with_size_bound():
    scale = 1.2
    inputs = _synthetic_inputs(scale, frame_count=18)
    predicted_depths = scale * np.asarray([
        float(depth[0, 0]) for depth in inputs["depth_maps"]
    ])
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")
    # This is close enough to enter the primary equal-weight pair, but its
    # bias makes that scale miss held-out camera-z by more than three cm.
    calibrator.size_calibrator.compute_scale_from_eef_region = (
        lambda **_: 1.12 * scale
    )

    result = calibrator.calibrate(
        **inputs,
        eef_predicted_camera_depths=predicted_depths,
    )

    assert result.status == "applied"
    assert result.applied_scale == pytest.approx(scale, rel=0.025)
    assert result.cross_validated_weak
    assert result.validation_method == (
        "leave_one_frame_out_pose_trajectory_depth_temporal_blocks"
    )
    assert result.validation_3d_p95_m <= 0.03
    assert (
        result.gripper_size.diagnostics[
            "primary_pose_size_validation_p95_m"
        ] > 0.03
    )


def test_failed_size_measurements_are_not_mistaken_for_true_identity():
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")
    calibrator.size_calibrator.compute_scale_from_eef_region = (
        lambda **_: None
    )
    result = calibrator.calibrate(**_synthetic_inputs(0.8))
    assert result.trajectory.valid
    assert not result.gripper_size.valid
    assert result.gripper_size.n_samples == 0
    assert result.applied_scale == 1.0
    assert "too_few_samples" in result.rejection_reason


def test_pose_trajectory_cross_validates_when_cad_extent_is_censored():
    scale = 1.2
    inputs = _synthetic_inputs(scale, frame_count=18)
    predicted_depths = scale * np.asarray([
        float(depth[0, 0]) for depth in inputs["depth_maps"]
    ])
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")
    calibrator.size_calibrator.compute_scale_from_eef_region = lambda **_: None

    result = calibrator.calibrate(
        **inputs,
        eef_predicted_camera_depths=predicted_depths,
    )

    assert result.status == "applied"
    assert result.applied_scale == pytest.approx(scale, rel=0.025)
    assert result.scale_source == "pose_depth+trajectory+cad_censored"
    assert result.cross_validated_weak
    assert result.validation_3d_p95_m <= 0.03


def test_dedicated_cad_masks_do_not_replace_eef_anchor_masks():
    scale = 1.2
    inputs = _synthetic_inputs(scale, frame_count=14)
    dedicated = []
    for _ in inputs["eef_masks"]:
        mask = np.zeros((64, 64), dtype=bool)
        mask[20:30, 20:30] = True
        dedicated.append(mask)
    observed_mask_areas = []
    config = CalibrationParams(
        metric_min_pair_distance_m=0.008,
        metric_min_pair_count=12,
        metric_min_valid_frames=8,
        metric_size_min_frames=6,
    )
    calibrator = GripperConsensusCalibrator(config, dataset_name="bridge")

    def measure(**kwargs):
        observed_mask_areas.append(int(kwargs["eef_mask"].sum()))
        return scale

    calibrator.size_calibrator.compute_scale_from_eef_region = measure
    result = calibrator.calibrate(
        **inputs,
        gripper_cad_masks=dedicated,
    )

    assert result.valid_frames == 14
    # The confidence keep-fraction retains 70% of the 100-pixel dedicated
    # mask.  Reusing the EEF anchor mask would expose thousands of pixels.
    assert observed_mask_areas == [70] * 14
    assert result.robot_cad["mask_source"] == "dedicated_sam31"


def test_each_frame_uses_its_own_depth_observation():
    inputs = _synthetic_inputs(1.2)
    assert len({float(depth[0, 0]) for depth in inputs["depth_maps"]}) > 1
    result = _calibrate(1.2)
    assert result.trajectory.scale == pytest.approx(1.2, rel=0.025)


def test_depth_client_decodes_binary_confidence():
    depth = np.arange(12, dtype=np.float32).reshape(3, 4)
    confidence = np.linspace(0.0, 1.0, 12, dtype=np.float32).reshape(3, 4)

    def encode(array):
        buffer = io.BytesIO()
        np.save(buffer, array, allow_pickle=False)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    decoded = DepthClient.decode_result(
        {
            "depth_base64": encode(depth),
            "confidence_base64": encode(confidence),
            "is_metric": 1,
        }
    )
    np.testing.assert_array_equal(decoded["depth"], depth)
    np.testing.assert_array_equal(decoded["confidence"], confidence)
    assert decoded["is_metric"] == 1
