from types import SimpleNamespace

import numpy as np
import pytest

from annotator.configs.pipeline_config import CalibrationParams
from annotator.pipeline.calibration.camera_calibrator import CameraCalibrator
from annotator.pipeline.calibration.quality import (
    CalibrationQuality,
    CalibrationQualityReport,
    evaluate_calibration_quality,
)
from annotator.pipeline.metric_3d.depth_corrector import Alignment3DResult
from annotator.pipeline.annotate_episode import save_result


def _evaluate(**overrides):
    values = {
        "config": CalibrationParams(),
        "fit_reproj_median_px": 3.0,
        "fit_reproj_95p_px": 7.0,
        "holdout_reproj_median_px": 4.0,
        "holdout_reproj_95p_px": 9.0,
        "n_total_frames": 25,
        "n_valid_frames": 20,
        "n_fit_frames": 16,
        "n_holdout_frames": 4,
        "n_anchor_observations": 40,
        "n_fit_observations": 32,
        "n_robust_inliers": 28,
        "frame_coverage_ratio": 0.8,
        "temporal_span_ratio": 1.0,
        "dual_anchor_coverage_ratio": 0.8,
        "translation_span_m": 0.12,
        "rotation_span_deg": 30.0,
        "depth_scale": 1.0,
        "time_offset_s": 0.01,
        "optimization_success": True,
    }
    values.update(overrides)
    return evaluate_calibration_quality(**values)


def test_quality_prefers_holdout_error():
    report = _evaluate(
        fit_reproj_median_px=2.0,
        fit_reproj_95p_px=4.0,
        holdout_reproj_median_px=15.0,
        holdout_reproj_95p_px=30.0,
    )

    assert report.status == CalibrationQuality.WEAK
    assert report.reprojection_source == "holdout"
    assert report.reproj_median_px == 15.0
    assert any(reason.startswith("reproj_median_weak") for reason in report.reasons)


def test_quality_hard_fail_is_invalid_and_serializable():
    report = _evaluate(depth_scale=3.0)

    assert report.status == CalibrationQuality.INVALID
    assert report.approximate is True
    assert any(reason.startswith("depth_scale_out_of_range") for reason in report.reasons)
    assert report.to_dict()["status"] == "invalid"


def test_quality_keeps_frame_and_anchor_counts_distinct():
    report = _evaluate(
        n_valid_frames=12,
        n_fit_frames=10,
        n_holdout_frames=2,
        n_anchor_observations=24,
        n_fit_observations=20,
        n_robust_inliers=17,
    )
    payload = report.to_dict()

    assert payload["n_valid_frames"] == 12
    assert payload["n_anchor_observations"] == 24
    assert payload["n_fit_observations"] == 20
    assert payload["n_robust_inliers"] == 17


def test_quality_inlier_threshold_matches_ok_reprojection_envelope():
    config = CalibrationParams()

    assert config.reproj_error_threshold == 5.0
    assert config.quality_robust_reproj_threshold_px == 12.0

    report = _evaluate(robust_inlier_threshold_px=12.0)
    assert report.to_dict()["robust_inlier_threshold_px"] == 12.0


def test_temporal_holdout_is_deterministic_and_frame_aligned():
    calibrator = CameraCalibrator(CalibrationParams())
    observations = np.ones((20, 2), dtype=bool)

    first = calibrator._build_holdout_mask(observations)
    second = calibrator._build_holdout_mask(observations)

    assert np.array_equal(first, second)
    assert first.any(axis=1).sum() == 4
    assert np.all(first[first.any(axis=1)])
    assert not first[0].any()
    assert not first[-1].any()


def test_small_trajectory_does_not_lose_fit_frames_to_holdout():
    calibrator = CameraCalibrator(CalibrationParams())
    observations = np.ones((14, 2), dtype=bool)

    holdout = calibrator._build_holdout_mask(observations)
    assert holdout.any(axis=1).sum() == 1
    assert not holdout[0].any()
    assert not holdout[-1].any()


def test_cross_validated_short_fit_is_publishable_weak():
    report = _evaluate(
        n_total_frames=9,
        n_valid_frames=8,
        n_fit_frames=7,
        n_holdout_frames=1,
        n_anchor_observations=8,
        n_fit_observations=7,
        n_robust_inliers=6,
        frame_coverage_ratio=8 / 9,
    )

    assert report.status == CalibrationQuality.WEAK
    assert report.publishable is True
    assert any(
        reason.startswith("small_cross_validated_sample")
        for reason in report.reasons
    )


def test_weak_reprojection_cannot_publish_with_too_few_robust_inliers():
    report = _evaluate(
        n_total_frames=15,
        n_valid_frames=7,
        n_fit_frames=6,
        n_holdout_frames=1,
        n_anchor_observations=7,
        n_fit_observations=6,
        n_robust_inliers=1,
        frame_coverage_ratio=7 / 15,
        holdout_reproj_median_px=17.0,
        holdout_reproj_95p_px=17.0,
    )

    assert report.status == CalibrationQuality.INVALID
    assert report.publishable is False
    assert "too_few_robust_inliers:1<3" in report.reasons


def test_three_robust_inliers_are_publishable_but_never_trusted():
    report = _evaluate(n_robust_inliers=3)

    assert report.status == CalibrationQuality.WEAK
    assert report.publishable is True
    assert report.trusted is False
    assert "limited_robust_inliers:3<4" in report.reasons


def test_borderline_holdout_is_weak_when_strong_fit_and_three_frames_agree():
    report = _evaluate(
        fit_reproj_median_px=1.9,
        fit_reproj_95p_px=4.0,
        holdout_reproj_median_px=21.2,
        holdout_reproj_95p_px=28.5,
        holdout_robust_reproj_95p_px=28.5,
        holdout_inlier_fraction=1.0,
        n_holdout_frames=3,
        n_holdout_inlier_frames=3,
        n_robust_inliers=11,
        frame_coverage_ratio=0.33,
        temporal_span_ratio=0.93,
    )

    assert report.status == CalibrationQuality.WEAK
    assert report.publishable is True
    assert any(
        reason.startswith("borderline_holdout_supported_by_strong_fit")
        for reason in report.reasons
    )


def test_borderline_holdout_without_strong_fit_remains_invalid():
    report = _evaluate(
        fit_reproj_median_px=15.0,
        fit_reproj_95p_px=30.0,
        holdout_reproj_median_px=21.2,
        holdout_reproj_95p_px=28.5,
        holdout_robust_reproj_95p_px=28.5,
        holdout_inlier_fraction=1.0,
        n_holdout_frames=3,
        n_holdout_inlier_frames=3,
        n_robust_inliers=11,
        frame_coverage_ratio=0.33,
        temporal_span_ratio=0.93,
    )

    assert report.status == CalibrationQuality.INVALID
    assert report.publishable is False
    assert any(reason.startswith("reproj_median_high") for reason in report.reasons)


def test_holdout_single_frame_outlier_is_weak_not_episode_fatal():
    report = _evaluate(
        holdout_reproj_median_px=2.0,
        holdout_reproj_95p_px=80.0,
        holdout_robust_reproj_95p_px=7.0,
        holdout_inlier_fraction=5 / 6,
        n_holdout_frames=6,
        n_holdout_inlier_frames=5,
    )

    assert report.status == CalibrationQuality.WEAK
    assert report.publishable is True
    assert report.reprojection_source == "holdout_robust_majority"
    assert report.reproj_95p_px == 7.0
    assert "holdout_outliers_trimmed:1/6" in report.reasons


def test_holdout_outlier_majority_still_fails():
    report = _evaluate(
        holdout_reproj_median_px=50.0,
        holdout_reproj_95p_px=80.0,
        holdout_robust_reproj_95p_px=7.0,
        holdout_inlier_fraction=3 / 6,
        n_holdout_frames=6,
        n_holdout_inlier_frames=3,
    )

    assert report.status == CalibrationQuality.INVALID
    assert report.publishable is False
    assert report.reprojection_source == "holdout"


def test_nonconverged_optimizer_is_never_publishable():
    report = _evaluate(optimization_success=False)

    assert report.status == CalibrationQuality.INVALID
    assert report.publishable is False
    assert "optimization_not_converged" in report.reasons


def test_calibrator_reports_holdout_and_unique_frame_counts():
    n_frames = 20
    phase = np.linspace(0.0, 1.0, n_frames)
    eef_positions = np.column_stack([
        -0.18 + 0.36 * phase,
        0.08 * np.sin(2.0 * np.pi * phase),
        0.65 + 0.18 * np.cos(np.pi * phase),
    ])
    eef_quaternions = np.tile([1.0, 0.0, 0.0, 0.0], (n_frames, 1))
    intrinsics = np.array([
        [180.0, 0.0, 128.0],
        [0.0, 180.0, 128.0],
        [0.0, 0.0, 1.0],
    ])
    primary_points = np.column_stack([
        intrinsics[0, 0] * eef_positions[:, 0] / eef_positions[:, 2] + intrinsics[0, 2],
        intrinsics[1, 1] * eef_positions[:, 1] / eef_positions[:, 2] + intrinsics[1, 2],
    ])
    points_2d = np.repeat(primary_points[:, None, :], 2, axis=1)

    result = CameraCalibrator(CalibrationParams()).calibrate(
        points_2d=points_2d,
        eef_positions=eef_positions,
        eef_quaternions=eef_quaternions,
        valid_mask=np.ones((n_frames, 2), dtype=bool),
        image_shape=(256, 256),
        fixed_intrinsics=intrinsics,
        init_offsets=np.zeros((2, 3)),
        optimize_offsets=False,
    )

    assert result.n_valid_frames == 20
    assert result.n_fit_frames == 16
    assert result.n_holdout_frames == 4
    assert result.n_anchor_observations == 40
    assert result.n_fit_observations == 32
    assert result.quality_report.reprojection_source == "holdout"
    assert result.quality_report.status == CalibrationQuality.OK


def test_2d_only_calibration_keeps_depth_scale_fixed():
    """The 2-D extrinsic stage must not optimize an unobservable scale."""
    n_frames = 20
    phase = np.linspace(0.0, 1.0, n_frames)
    eef_positions = np.column_stack([
        -0.15 + 0.30 * phase,
        0.06 * np.sin(2.0 * np.pi * phase),
        0.70 + 0.12 * np.cos(np.pi * phase),
    ])
    quaternions = np.tile([1.0, 0.0, 0.0, 0.0], (n_frames, 1))
    intrinsics = np.array([
        [180.0, 0.0, 128.0],
        [0.0, 180.0, 128.0],
        [0.0, 0.0, 1.0],
    ])
    points = np.column_stack([
        intrinsics[0, 0] * eef_positions[:, 0] / eef_positions[:, 2]
        + intrinsics[0, 2],
        intrinsics[1, 1] * eef_positions[:, 1] / eef_positions[:, 2]
        + intrinsics[1, 2],
    ])

    result = CameraCalibrator(CalibrationParams()).calibrate(
        points_2d=points,
        eef_positions=eef_positions,
        eef_quaternions=quaternions,
        valid_mask=np.ones(n_frames, dtype=bool),
        image_shape=(256, 256),
        fixed_intrinsics=intrinsics,
        optimize_offsets=False,
        depth_map=None,
    )

    assert result.depth_scale == 1.0


def test_alignment_preserves_quality_metadata():
    report = _evaluate()
    calibration = SimpleNamespace(
        rotation=np.eye(3),
        translation=np.array([0.1, 0.2, 0.3]),
        depth_scale=1.02,
        offset=np.array([0.01, 0.0, -0.02]),
        tau=0.03,
        num_inliers=32,
        n_fit_observations=32,
        n_robust_inliers=28,
        quality_report=report,
    )

    alignment = Alignment3DResult.from_calibration(calibration)

    assert alignment.quality_status == "ok"
    assert alignment.approximate is False
    assert alignment.n_inliers == 28
    assert alignment.n_samples == 32
    assert alignment.quality_report["reprojection_source"] == "holdout"


def test_non_finite_values_become_json_null():
    report = CalibrationQualityReport(
        status=CalibrationQuality.INVALID,
        reproj_median_px=float("inf"),
        reproj_95p_px=float("nan"),
    )

    payload = report.to_dict()
    assert payload["reproj_median_px"] is None
    assert payload["reproj_95p_px"] is None


def test_annotation_save_writes_separate_quality_report(tmp_path):
    quality = _evaluate().to_dict()
    annotation = {"episode_idx": 3, "calibration_quality": quality}

    annotation_path = save_result(annotation, tmp_path, 3)

    assert annotation_path.exists()
    assert (tmp_path / "episode_000003_calibration_quality.json").exists()


def test_annotation_save_rejects_nonfinite_json_before_mask_sidecar(tmp_path):
    annotation = {
        "episode_idx": 4,
        "scene_graph_v3": {"provenance": {"diagnostic": float("inf")}},
        "_mask_cache_payload": {
            "labels": np.asarray(["target"]),
            "masks": np.zeros((1, 1, 2, 2), dtype=bool),
        },
    }

    with pytest.raises(ValueError, match="Out of range float values"):
        save_result(annotation, tmp_path, 4)

    assert not (tmp_path / "episode_000004_annotation.json").exists()
    assert not (
        tmp_path / "episode_000004_hybrid_scene_graph_masks.npz"
    ).exists()
