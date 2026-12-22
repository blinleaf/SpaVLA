"""Metric geometry helpers for DROID GT-depth multi-view validation."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation


def scaled_intrinsic(
    camera_matrix: Sequence[float],
    *,
    source_size: tuple[int, int] = (1280, 720),
    target_size: tuple[int, int] = (320, 180),
) -> np.ndarray:
    """Build a target-resolution K from DROID ``[fx, cx, fy, cy]``."""

    if len(camera_matrix) != 4:
        raise ValueError("DROID cameraMatrix must contain [fx, cx, fy, cy]")
    fx, cx, fy, cy = (float(value) for value in camera_matrix)
    sx = target_size[0] / source_size[0]
    sy = target_size[1] / source_size[1]
    result = np.array(
        [[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    if not np.isfinite(result).all() or result[0, 0] <= 0 or result[1, 1] <= 0:
        raise ValueError("invalid DROID intrinsic matrix")
    return result


def pose6_to_matrix(pose: Sequence[float]) -> np.ndarray:
    """Convert DROID cam-to-base ``[xyz, euler_xyz]`` to a 4x4 matrix."""

    values = np.asarray(pose, dtype=np.float64)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("DROID cam-to-base pose must be six finite values")
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = Rotation.from_euler("xyz", values[3:]).as_matrix()
    result[:3, 3] = values[:3]
    return result


def annotation_to_depth_index(
    frame_index: int,
    *,
    stride: int = 2,
    phase: int = 0,
) -> int:
    """Map an annotation frame to its original 15 Hz GT-depth frame.

    The 7.5 Hz legacy conversion uses ``stride=2``; the 5 Hz object-list
    subset uses ``stride=3``.  Both currently use phase zero and drop the final
    selected frame because no next-state delta action exists.
    """

    if frame_index < 0 or stride < 1 or phase < 0:
        raise ValueError(
            "frame_index/phase must be non-negative and stride positive"
        )
    return int(frame_index) * int(stride) + int(phase)


def expected_downsampled_length(source_length: int, *, stride: int = 2) -> int:
    """Return length after ``[::stride]`` followed by dropping the last row."""

    if source_length < 1 or stride < 1:
        raise ValueError("source_length and stride must be positive")
    return max(0, (int(source_length) + stride - 1) // stride - 1)


def _empty_consistency() -> dict[str, float | int]:
    return {
        "source_valid_points": 0,
        "projected_in_bounds": 0,
        "target_depth_valid": 0,
        "visible_correspondences": 0,
        "occluded_correspondences": 0,
        "overlap_ratio": 0.0,
        "occluded_ratio": 0.0,
        "median_abs_error_m": math.inf,
        "p90_abs_error_m": math.inf,
        "inlier_02m": 0.0,
        "inlier_05m": 0.0,
        "inlier_10m": 0.0,
    }


def reproject_depth_consistency(
    source_depth_mm: np.ndarray,
    target_depth_mm: np.ndarray,
    source_K: np.ndarray,
    target_K: np.ndarray,
    source_cam_to_base: np.ndarray,
    target_cam_to_base: np.ndarray,
    *,
    sample_stride: int = 4,
    min_depth_m: float = 0.05,
    max_depth_m: float = 5.0,
    occlusion_margin_m: float = 0.03,
) -> dict[str, float | int]:
    """Measure source-depth agreement after projection into the target view.

    Target pixels whose observed surface is clearly in front of the projected
    source point are marked as occluded rather than calibration errors.  The
    reverse direction should also be evaluated to avoid one-view bias.
    """

    source_depth_mm = np.asarray(source_depth_mm)
    target_depth_mm = np.asarray(target_depth_mm)
    if source_depth_mm.ndim != 2 or target_depth_mm.ndim != 2:
        raise ValueError("depth frames must be two-dimensional")
    if sample_stride < 1:
        raise ValueError("sample_stride must be positive")

    height, width = source_depth_mm.shape
    target_height, target_width = target_depth_mm.shape
    rows, columns = np.mgrid[0:height:sample_stride, 0:width:sample_stride]
    depth = source_depth_mm[::sample_stride, ::sample_stride].astype(
        np.float64
    ) / 1000.0
    valid = (depth > min_depth_m) & (depth < max_depth_m)
    if not np.any(valid):
        return _empty_consistency()

    u = columns[valid].astype(np.float64)
    v = rows[valid].astype(np.float64)
    z = depth[valid]
    x = (u - source_K[0, 2]) * z / source_K[0, 0]
    y = (v - source_K[1, 2]) * z / source_K[1, 1]
    points = np.stack((x, y, z, np.ones_like(z)), axis=0)

    source_to_target = np.linalg.inv(target_cam_to_base) @ source_cam_to_base
    target_points = source_to_target @ points
    target_z = target_points[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        target_u = np.rint(
            target_K[0, 0] * target_points[0] / target_z + target_K[0, 2]
        ).astype(np.int64)
        target_v = np.rint(
            target_K[1, 1] * target_points[1] / target_z + target_K[1, 2]
        ).astype(np.int64)

    in_bounds = (
        np.isfinite(target_z)
        & (target_z > min_depth_m)
        & (target_z < max_depth_m)
        & (target_u >= 0)
        & (target_u < target_width)
        & (target_v >= 0)
        & (target_v < target_height)
    )
    target_z = target_z[in_bounds]
    target_u = target_u[in_bounds]
    target_v = target_v[in_bounds]
    observed_z = (
        target_depth_mm[target_v, target_u].astype(np.float64) / 1000.0
    )
    target_valid = (observed_z > min_depth_m) & (observed_z < max_depth_m)
    target_z = target_z[target_valid]
    observed_z = observed_z[target_valid]
    if target_z.size == 0:
        result = _empty_consistency()
        result["source_valid_points"] = int(valid.sum())
        result["projected_in_bounds"] = int(in_bounds.sum())
        return result

    occluded = observed_z + occlusion_margin_m < target_z
    errors = np.abs(target_z[~occluded] - observed_z[~occluded])
    result = _empty_consistency()
    result.update(
        {
            "source_valid_points": int(valid.sum()),
            "projected_in_bounds": int(in_bounds.sum()),
            "target_depth_valid": int(target_valid.sum()),
            "visible_correspondences": int(errors.size),
            "occluded_correspondences": int(occluded.sum()),
            "overlap_ratio": float(errors.size / max(1, int(valid.sum()))),
            "occluded_ratio": float(occluded.mean()),
        }
    )
    if errors.size:
        result.update(
            {
                "median_abs_error_m": float(np.median(errors)),
                "p90_abs_error_m": float(np.percentile(errors, 90)),
                "inlier_02m": float(np.mean(errors < 0.02)),
                "inlier_05m": float(np.mean(errors < 0.05)),
                "inlier_10m": float(np.mean(errors < 0.10)),
            }
        )
    return result


def aggregate_bidirectional_consistency(
    forward: Mapping[str, float | int],
    backward: Mapping[str, float | int],
) -> dict[str, float | int]:
    """Combine two directed reprojection results without hiding bad views."""

    count_keys = {
        "source_valid_points",
        "projected_in_bounds",
        "target_depth_valid",
        "visible_correspondences",
        "occluded_correspondences",
    }
    result: dict[str, float | int] = {}
    for key in forward:
        if key in count_keys:
            result[key] = int(forward[key]) + int(backward[key])
        else:
            result[key] = float(np.mean([float(forward[key]), float(backward[key])]))
    return result


def project_base_point(
    point_base: Sequence[float],
    K: np.ndarray,
    cam_to_base: np.ndarray,
) -> tuple[np.ndarray, float, bool]:
    """Project a base-frame point into one DROID external camera."""

    point = np.asarray(point_base, dtype=np.float64)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("point_base must contain three finite values")
    point_camera = np.linalg.inv(cam_to_base) @ np.r_[point, 1.0]
    z = float(point_camera[2])
    if not math.isfinite(z) or z <= 0:
        return np.array([math.nan, math.nan]), z, False
    pixel_h = K @ point_camera[:3]
    pixel = pixel_h[:2] / pixel_h[2]
    return pixel.astype(np.float64), z, bool(np.isfinite(pixel).all())


def gripper_depth_alignment(
    gripper_positions_base: np.ndarray,
    depth_mm: np.ndarray,
    K: np.ndarray,
    cam_to_base: np.ndarray,
    *,
    depth_stride: int = 2,
    depth_phase: int = 0,
    maximum_depth_error_m: float = 0.05,
    minimum_inlier_fraction: float = 1.0 / 3.0,
    minimum_tested_frames: int = 3,
) -> dict[str, object]:
    """Validate one fixed-camera extrinsic with DROID's gripper trajectory.

    DROID's ``observation.cartesian_position[:3]`` is already the robot-base
    gripper/EEF point used by the official calibration example, so this check
    deliberately does not add an installation-dependent TCP offset.  Each
    Annotation frame ``i`` is compared with same-camera GT depth frame
    ``depth_stride * i + depth_phase``.  Only projections inside the image
    form the tested denominator; missing/invalid depth at such a pixel is a
    failed test.

    The result passes only when the strict inlier fraction is *greater than*
    ``minimum_inlier_fraction``.  This implements the RoboTracer-style
    ``abs(D(u) - z_gripper_camera) < 5 cm`` criterion without a visual-model
    or cross-camera-nearest-timestamp fallback.
    """

    positions = np.asarray(gripper_positions_base, dtype=np.float64)
    depths = np.asarray(depth_mm)
    intrinsic = np.asarray(K, dtype=np.float64)
    transform = np.asarray(cam_to_base, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("gripper_positions_base must have shape (T, 3)")
    if not np.isfinite(positions).all():
        raise ValueError("gripper_positions_base contains non-finite values")
    if depths.ndim != 3:
        raise ValueError("depth_mm must have shape (N, H, W)")
    if intrinsic.shape != (3, 3) or transform.shape != (4, 4):
        raise ValueError("invalid intrinsic or cam_to_base matrix shape")
    if not np.isfinite(intrinsic).all() or not np.isfinite(transform).all():
        raise ValueError("intrinsic or cam_to_base matrix contains non-finite values")
    if depth_stride < 1 or depth_phase < 0:
        raise ValueError("depth_stride must be positive and phase non-negative")
    if maximum_depth_error_m <= 0:
        raise ValueError("maximum_depth_error_m must be positive")
    if not 0.0 <= minimum_inlier_fraction <= 1.0:
        raise ValueError("minimum_inlier_fraction must be in [0, 1]")
    if minimum_tested_frames < 1:
        raise ValueError("minimum_tested_frames must be positive")

    frame_count = int(len(positions))
    required_depth_indices = (
        np.arange(frame_count, dtype=np.int64) * int(depth_stride)
        + int(depth_phase)
    )
    required_last = int(required_depth_indices[-1]) if frame_count else None
    coverage_ok = bool(
        frame_count > 0
        and required_last is not None
        and required_last < int(len(depths))
    )
    base_result: dict[str, object] = {
        "passed": False,
        "annotation_frames": frame_count,
        "depth_frames": int(len(depths)),
        "depth_stride": int(depth_stride),
        "depth_phase": int(depth_phase),
        "required_last_depth_index": required_last,
        "depth_coverage_ok": coverage_ok,
        "projected_in_bounds": 0,
        "projected_in_bounds_fraction": 0.0,
        "valid_depth_samples": 0,
        "valid_depth_fraction": 0.0,
        "inlier_frames": 0,
        "inlier_fraction": 0.0,
        "median_abs_depth_error_m": None,
        "p90_abs_depth_error_m": None,
        "maximum_depth_error_m": float(maximum_depth_error_m),
        "minimum_inlier_fraction_exclusive": float(minimum_inlier_fraction),
        "minimum_tested_frames": int(minimum_tested_frames),
    }
    if not coverage_ok:
        base_result["failure_reason"] = "depth_too_short_for_annotation"
        return base_result

    homogeneous = np.concatenate(
        (positions, np.ones((frame_count, 1), dtype=np.float64)), axis=1
    )
    base_to_camera = np.linalg.inv(transform)
    camera_points = (base_to_camera @ homogeneous.T).T[:, :3]
    camera_z = camera_points[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        pixel_h = (intrinsic @ camera_points.T).T
        pixels = pixel_h[:, :2] / pixel_h[:, 2:3]

    height, width = depths.shape[1:]
    rounded = np.zeros((frame_count, 2), dtype=np.int64)
    finite_pixels = np.isfinite(pixels).all(axis=1) & np.isfinite(camera_z)
    rounded[finite_pixels] = np.rint(pixels[finite_pixels]).astype(np.int64)
    in_bounds = (
        finite_pixels
        & (camera_z > 0.0)
        & (rounded[:, 0] >= 0)
        & (rounded[:, 0] < width)
        & (rounded[:, 1] >= 0)
        & (rounded[:, 1] < height)
    )
    tested_indices = np.flatnonzero(in_bounds)
    tested_count = int(len(tested_indices))
    base_result["projected_in_bounds"] = tested_count
    base_result["projected_in_bounds_fraction"] = float(
        tested_count / max(1, frame_count)
    )
    if tested_count < minimum_tested_frames:
        base_result["failure_reason"] = "insufficient_in_bounds_gripper_frames"
        return base_result

    observed_mm = depths[
        required_depth_indices[tested_indices],
        rounded[tested_indices, 1],
        rounded[tested_indices, 0],
    ]
    observed_m = observed_mm.astype(np.float64) / 1000.0
    valid_depth = (
        np.isfinite(observed_m) & (observed_m > 0.05) & (observed_m < 5.0)
    )
    valid_count = int(valid_depth.sum())
    base_result["valid_depth_samples"] = valid_count
    base_result["valid_depth_fraction"] = float(valid_count / tested_count)

    errors = np.full(tested_count, np.inf, dtype=np.float64)
    errors[valid_depth] = np.abs(
        observed_m[valid_depth] - camera_z[tested_indices][valid_depth]
    )
    inliers = errors < float(maximum_depth_error_m)
    inlier_count = int(inliers.sum())
    inlier_fraction = float(inlier_count / tested_count)
    base_result["inlier_frames"] = inlier_count
    base_result["inlier_fraction"] = inlier_fraction
    finite_errors = errors[np.isfinite(errors)]
    if finite_errors.size:
        base_result["median_abs_depth_error_m"] = float(
            np.median(finite_errors)
        )
        base_result["p90_abs_depth_error_m"] = float(
            np.percentile(finite_errors, 90)
        )
    passed = bool(inlier_fraction > float(minimum_inlier_fraction))
    base_result["passed"] = passed
    if not passed:
        base_result["failure_reason"] = "gripper_depth_inlier_fraction_too_low"
    return base_result
