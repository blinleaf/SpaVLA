"""Fail-closed metric geometry from DROID's moving wrist RGB-D stream.

The wrist camera has intrinsics and GT depth but no static camera-to-base
transform.  Raw DROID metadata does retain the episode's physical
camera-to-EEF mount transform indirectly; this module validates that transform
against both fixed GT-depth views.  A feature-derived estimate remains a
fail-closed fallback for historical inputs without the raw metadata sidecar:

``wrist depth -> EEF <- fixed depth -> verified fixed cam-to-base``.

Passing either path only makes wrist geometry a candidate.  Publication also
requires several same-frame, directly segmented target centers to agree
between fixed and wrist RGB-D.  Otherwise callers retain the two-fixed-camera
pipeline and record the structured reason; no static wrist extrinsic or
image-space fallback is invented.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from annotator.datasets.droid.gt_loader import (
    DROIDFixedCamera,
    DROIDWristCamera,
)
from annotator.datasets.droid.gt_multiview import annotation_to_depth_index
from annotator.pipeline.droid_gt_geometry import _fit_robust_obb
from annotator.pipeline.metric_3d.robot_cad import get_robot_cad_profile
from annotator.pipeline.scene_graph.hybrid_scene_graph import FrameGeometry


WRIST_GEOMETRY_SOURCE = "droid_wrist_gt_depth_validated_hand_eye"
HAND_EYE_VERSION = "droid_wrist_rgbd_hand_eye_v2"
OFFICIAL_PRIOR_VALIDATION_VERSION = "droid_raw_hand_eye_dual_depth_v1"

_DROID_CAD = get_robot_cad_profile("droid")
if _DROID_CAD is None:  # pragma: no cover - import-time invariant
    raise RuntimeError("the pinned DROID Franka Hand CAD profile is missing")
_DROID_TCP_FROM_GRIPPER_M = np.asarray(
    _DROID_CAD.tcp_from_gripper_xyz_m, dtype=np.float64,
)


def _object_to_tcp_offsets(object_to_gripper_offsets: np.ndarray) -> np.ndarray:
    """Express gripper-frame object centres relative to the grasp TCP."""

    values = np.asarray(object_to_gripper_offsets, dtype=np.float64)
    return values - _DROID_TCP_FROM_GRIPPER_M


def _point_to_box_distance_px(
    point: Sequence[float], box_xyxy: Sequence[float],
) -> float:
    """Euclidean distance from one image point to an inclusive XYXY box."""

    u, v = (float(value) for value in point[:2])
    x1, y1, x2, y2 = (float(value) for value in box_xyxy[:4])
    dx = max(x1 - u, 0.0, u - x2)
    dy = max(y1 - v, 0.0, v - y2)
    return float(math.hypot(dx, dy))


@dataclass(frozen=True)
class DROIDWristHandEye:
    """Episode-local wrist-to-EEF candidate; target geometry has another gate."""

    status: str
    eef_from_wrist: Optional[np.ndarray]
    diagnostics: dict[str, Any]

    @property
    def publishable(self) -> bool:
        return bool(
            self.status == "passed"
            and self.eef_from_wrist is not None
            and np.asarray(self.eef_from_wrist).shape == (4, 4)
        )


@dataclass(frozen=True)
class _Correspondences:
    wrist_points: np.ndarray
    eef_points: np.ndarray
    fixed_pixels: np.ndarray
    frame_indices: np.ndarray
    camera_names: np.ndarray

    def subset(self, keep: np.ndarray) -> "_Correspondences":
        return _Correspondences(
            wrist_points=self.wrist_points[keep],
            eef_points=self.eef_points[keep],
            fixed_pixels=self.fixed_pixels[keep],
            frame_indices=self.frame_indices[keep],
            camera_names=self.camera_names[keep],
        )

    def __len__(self) -> int:
        return int(len(self.wrist_points))


def _eef_transforms(
    positions: np.ndarray,
    quaternions_wxyz: np.ndarray,
) -> np.ndarray:
    positions = np.asarray(positions, dtype=np.float64)
    quaternions = np.asarray(quaternions_wxyz, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("EEF positions must have shape (T,3)")
    if quaternions.shape != (len(positions), 4):
        raise ValueError("EEF quaternions must have shape (T,4)")
    norms = np.linalg.norm(quaternions, axis=1)
    if not np.isfinite(positions).all() or np.any(norms < 1e-8):
        raise ValueError("EEF trajectory contains invalid values")
    quaternions = quaternions / norms[:, None]
    transforms = np.tile(np.eye(4, dtype=np.float64), (len(positions), 1, 1))
    transforms[:, :3, :3] = Rotation.from_quat(
        quaternions[:, [1, 2, 3, 0]]
    ).as_matrix()
    transforms[:, :3, 3] = positions
    return transforms


def _depth_at_pixel(depth_mm: np.ndarray, pixel: Sequence[float]) -> Optional[float]:
    """Return a local robust depth while retaining the exact source frame."""

    depth = np.asarray(depth_mm)
    if depth.ndim != 2:
        return None
    u, v = (int(round(float(value))) for value in pixel[:2])
    height, width = depth.shape
    if not (0 <= u < width and 0 <= v < height):
        return None
    radius = 2
    patch = depth[
        max(0, v - radius):min(height, v + radius + 1),
        max(0, u - radius):min(width, u + radius + 1),
    ].astype(np.float64) / 1000.0
    valid = patch[(patch > 0.05) & (patch < 5.0) & np.isfinite(patch)]
    if not len(valid):
        return None
    return float(np.median(valid))


def _backproject(pixel: Sequence[float], depth_m: float, K: np.ndarray) -> np.ndarray:
    u, v = (float(value) for value in pixel[:2])
    return np.array([
        (u - K[0, 2]) * depth_m / K[0, 0],
        (v - K[1, 2]) * depth_m / K[1, 1],
        depth_m,
    ], dtype=np.float64)


def _fit_rigid(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("rigid correspondences must both have shape (N,3)")
    if len(source) < 3:
        raise ValueError("at least three correspondences are required")
    source_center = np.mean(source, axis=0)
    target_center = np.mean(target, axis=0)
    covariance = (source - source_center).T @ (target - target_center)
    left, _, right_t = np.linalg.svd(covariance)
    rotation = right_t.T @ left.T
    if np.linalg.det(rotation) < 0:
        right_t[-1] *= -1.0
        rotation = right_t.T @ left.T
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = target_center - rotation @ source_center
    return transform


def _transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    return points @ transform[:3, :3].T + transform[:3, 3]


def _ransac_rigid(
    correspondences: _Correspondences,
    *,
    threshold_m: float,
    iterations: int,
    seed: int,
) -> tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
    count = len(correspondences)
    empty = np.zeros(count, dtype=bool)
    if count < 3:
        return None, empty, np.full(count, np.inf)
    rng = np.random.default_rng(int(seed))
    best_mask = empty
    best_key = (-1, -math.inf)
    for _ in range(max(1, int(iterations))):
        chosen = rng.choice(count, size=3, replace=False)
        source = correspondences.wrist_points[chosen]
        # Reject almost-collinear minimal sets before SVD can manufacture a
        # numerically valid but physically unconstrained rotation.
        if np.linalg.matrix_rank(source - source.mean(axis=0), tol=1e-5) < 2:
            continue
        try:
            candidate = _fit_rigid(
                source, correspondences.eef_points[chosen]
            )
        except (ValueError, np.linalg.LinAlgError):
            continue
        errors = np.linalg.norm(
            _transform_points(candidate, correspondences.wrist_points)
            - correspondences.eef_points,
            axis=1,
        )
        mask = errors <= float(threshold_m)
        inliers = int(mask.sum())
        median = float(np.median(errors[mask])) if inliers else math.inf
        key = (inliers, -median)
        if key > best_key:
            best_key = key
            best_mask = mask
    if int(best_mask.sum()) < 3:
        return None, empty, np.full(count, np.inf)
    transform = _fit_rigid(
        correspondences.wrist_points[best_mask],
        correspondences.eef_points[best_mask],
    )
    # Two deterministic refits let borderline points enter without changing
    # the physical 3.2 cm acceptance bound.
    for _ in range(2):
        errors = np.linalg.norm(
            _transform_points(transform, correspondences.wrist_points)
            - correspondences.eef_points,
            axis=1,
        )
        refined = errors <= float(threshold_m)
        if int(refined.sum()) < 3 or np.array_equal(refined, best_mask):
            best_mask = refined
            break
        best_mask = refined
        transform = _fit_rigid(
            correspondences.wrist_points[best_mask],
            correspondences.eef_points[best_mask],
        )
    errors = np.linalg.norm(
        _transform_points(transform, correspondences.wrist_points)
        - correspondences.eef_points,
        axis=1,
    )
    return transform, best_mask, errors


def _feature_pairs(
    wrist_image: Any,
    fixed_image: Any,
    *,
    maximum_pairs: int = 24,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Return spatially distributed, two-view-consistent SIFT matches."""

    wrist = cv2.cvtColor(np.asarray(wrist_image, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    fixed = cv2.cvtColor(np.asarray(fixed_image, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    detector = cv2.SIFT_create(
        nfeatures=1400, contrastThreshold=0.02, edgeThreshold=12,
    )
    wrist_keys, wrist_desc = detector.detectAndCompute(wrist, None)
    fixed_keys, fixed_desc = detector.detectAndCompute(fixed, None)
    if wrist_desc is None or fixed_desc is None:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(wrist_desc, fixed_desc, k=2)
    reverse = matcher.knnMatch(fixed_desc, wrist_desc, k=2)
    reverse_best = {
        pair[0].queryIdx: pair[0].trainIdx
        for pair in reverse
        if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance
    }
    matches = [
        pair[0] for pair in forward
        if len(pair) == 2
        and pair[0].distance < 0.78 * pair[1].distance
        and reverse_best.get(pair[0].trainIdx) == pair[0].queryIdx
    ]
    if len(matches) >= 8:
        wrist_pixels = np.float32([
            wrist_keys[item.queryIdx].pt for item in matches
        ])
        fixed_pixels = np.float32([
            fixed_keys[item.trainIdx].pt for item in matches
        ])
        _, fundamental_mask = cv2.findFundamentalMat(
            wrist_pixels,
            fixed_pixels,
            cv2.FM_RANSAC,
            1.5,
            0.995,
        )
        if fundamental_mask is not None and int(fundamental_mask.sum()) >= 6:
            matches = [
                item for item, keep in zip(matches, fundamental_mask.ravel())
                if bool(keep)
            ]
    selected: list[tuple[np.ndarray, np.ndarray, float]] = []
    for item in sorted(matches, key=lambda value: float(value.distance)):
        wrist_pixel = np.asarray(wrist_keys[item.queryIdx].pt, dtype=np.float64)
        fixed_pixel = np.asarray(fixed_keys[item.trainIdx].pt, dtype=np.float64)
        if any(
            np.linalg.norm(wrist_pixel - previous[0]) < 5.0
            or np.linalg.norm(fixed_pixel - previous[1]) < 5.0
            for previous in selected
        ):
            continue
        selected.append((wrist_pixel, fixed_pixel, float(item.distance)))
        if len(selected) >= int(maximum_pairs):
            break
    return selected


def _collect_correspondences(
    *,
    wrist_images: Sequence[Any],
    fixed_images_by_camera: Mapping[str, Sequence[Any]],
    wrist_camera: DROIDWristCamera,
    fixed_cameras: Mapping[str, DROIDFixedCamera],
    eef_from_base: np.ndarray,
    sampled_frames: Sequence[int],
) -> tuple[_Correspondences, dict[str, Any]]:
    wrist_points: list[np.ndarray] = []
    eef_points: list[np.ndarray] = []
    fixed_pixels: list[np.ndarray] = []
    frame_indices: list[int] = []
    camera_names: list[str] = []
    raw_matches: dict[str, int] = {}
    depth_valid_matches: dict[str, int] = {}
    for frame_index in sampled_frames:
        wrist_depth_index = annotation_to_depth_index(
            int(frame_index),
            stride=wrist_camera.source_frame_stride,
            phase=wrist_camera.source_frame_phase,
        )
        wrist_depth = wrist_camera.depth_mm[wrist_depth_index]
        for camera_name in sorted(fixed_cameras):
            camera = fixed_cameras[camera_name]
            pairs = _feature_pairs(
                wrist_images[frame_index],
                fixed_images_by_camera[camera_name][frame_index],
            )
            key = f"{int(frame_index)}:{camera_name}"
            raw_matches[key] = len(pairs)
            fixed_depth_index = annotation_to_depth_index(
                int(frame_index),
                stride=camera.source_frame_stride,
                phase=camera.source_frame_phase,
            )
            fixed_depth = camera.depth_mm[fixed_depth_index]
            valid_count = 0
            for wrist_pixel, fixed_pixel, _ in pairs:
                wrist_z = _depth_at_pixel(wrist_depth, wrist_pixel)
                fixed_z = _depth_at_pixel(fixed_depth, fixed_pixel)
                if wrist_z is None or fixed_z is None:
                    continue
                point_wrist = _backproject(wrist_pixel, wrist_z, wrist_camera.K)
                point_fixed = _backproject(fixed_pixel, fixed_z, camera.K)
                point_base = (
                    camera.cam_to_base
                    @ np.r_[point_fixed, 1.0]
                )[:3]
                point_eef = (
                    eef_from_base[frame_index]
                    @ np.r_[point_base, 1.0]
                )[:3]
                wrist_points.append(point_wrist)
                eef_points.append(point_eef)
                fixed_pixels.append(fixed_pixel)
                frame_indices.append(int(frame_index))
                camera_names.append(str(camera_name))
                valid_count += 1
            depth_valid_matches[key] = valid_count
    empty_points = np.empty((0, 3), dtype=np.float64)
    correspondences = _Correspondences(
        wrist_points=(
            np.stack(wrist_points) if wrist_points else empty_points.copy()
        ),
        eef_points=np.stack(eef_points) if eef_points else empty_points.copy(),
        fixed_pixels=(
            np.stack(fixed_pixels)
            if fixed_pixels else np.empty((0, 2), dtype=np.float64)
        ),
        frame_indices=np.asarray(frame_indices, dtype=np.int64),
        camera_names=np.asarray(camera_names, dtype=object),
    )
    return correspondences, {
        "raw_mutual_feature_matches": raw_matches,
        "depth_valid_feature_matches": depth_valid_matches,
    }


def _project_validation_pixels(
    transform: np.ndarray,
    correspondences: _Correspondences,
    *,
    base_from_eef: np.ndarray,
    fixed_cameras: Mapping[str, DROIDFixedCamera],
) -> np.ndarray:
    point_eef = _transform_points(transform, correspondences.wrist_points)
    errors = np.full(len(correspondences), np.inf, dtype=np.float64)
    for index in range(len(correspondences)):
        frame_index = int(correspondences.frame_indices[index])
        camera = fixed_cameras[str(correspondences.camera_names[index])]
        point_base = (
            base_from_eef[frame_index] @ np.r_[point_eef[index], 1.0]
        )[:3]
        point_camera = (
            np.linalg.inv(camera.cam_to_base) @ np.r_[point_base, 1.0]
        )[:3]
        if not np.isfinite(point_camera).all() or point_camera[2] <= 0.05:
            continue
        predicted = np.array([
            camera.K[0, 0] * point_camera[0] / point_camera[2] + camera.K[0, 2],
            camera.K[1, 1] * point_camera[1] / point_camera[2] + camera.K[1, 2],
        ])
        errors[index] = float(np.linalg.norm(
            predicted - correspondences.fixed_pixels[index]
        ))
    return errors


def _counts(values: np.ndarray, mask: np.ndarray) -> dict[str, int]:
    return {
        str(value): int(np.sum(mask & (values == value)))
        for value in sorted(set(values.tolist()), key=str)
    }


def _validate_official_hand_eye_prior(
    *,
    prior: np.ndarray,
    wrist_camera: DROIDWristCamera,
    fixed_cameras: Mapping[str, DROIDFixedCamera],
    base_from_eef: np.ndarray,
    sampled_frames: Sequence[int],
    maximum_depth_error_m: float = 0.05,
    minimum_inlier_fraction: float = 1.0 / 3.0,
    sample_stride: int = 6,
) -> dict[str, Any]:
    """Validate a raw-metadata mount transform without fitting to audit data.

    Wrist points are backprojected with wrist GT depth, moved through the raw
    metadata prior and robot pose, and compared with same-frame fixed-view GT
    depth.  Occluded samples remain mismatches in the denominator, matching the
    DROID/RoboTracer-style policy where enough unoccluded observations must
    survive naturally.  Both fixed cameras and at least three temporal samples
    must independently clear the strict ``> 1/3`` depth-consistency gate.
    """

    transform = np.asarray(prior, dtype=np.float64)
    reasons: list[str] = []
    if (
        transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0])
    ):
        return {
            "version": OFFICIAL_PRIOR_VALIDATION_VERSION,
            "status": "rejected",
            "rejection_reasons": ["raw_metadata_hand_eye_matrix_invalid"],
        }
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        reasons.append("raw_metadata_hand_eye_rotation_not_orthonormal")
    if not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-5):
        reasons.append("raw_metadata_hand_eye_rotation_determinant_invalid")

    height, width = wrist_camera.depth_mm.shape[1:]
    rows, columns = np.mgrid[
        sample_stride // 2:height:sample_stride,
        sample_stride // 2:width:sample_stride,
    ]
    camera_reports: dict[str, dict[str, Any]] = {}
    for camera_name, camera in fixed_cameras.items():
        camera_from_base = np.linalg.inv(camera.cam_to_base)
        frame_reports: list[dict[str, Any]] = []
        all_errors: list[np.ndarray] = []
        tested_total = 0
        inlier_total = 0
        supported_frames = 0
        for frame_index in sampled_frames:
            wrist_depth_index = annotation_to_depth_index(
                int(frame_index),
                stride=wrist_camera.source_frame_stride,
                phase=wrist_camera.source_frame_phase,
            )
            fixed_depth_index = annotation_to_depth_index(
                int(frame_index),
                stride=camera.source_frame_stride,
                phase=camera.source_frame_phase,
            )
            wrist_depth = (
                wrist_camera.depth_mm[wrist_depth_index].astype(np.float64)
                / 1000.0
            )
            fixed_depth = (
                camera.depth_mm[fixed_depth_index].astype(np.float64) / 1000.0
            )
            depth = wrist_depth[rows, columns]
            valid_wrist = (
                np.isfinite(depth) & (depth > 0.05) & (depth < 5.0)
            )
            if not np.any(valid_wrist):
                frame_reports.append({
                    "annotation_frame": int(frame_index),
                    "tested_correspondences": 0,
                    "inlier_fraction_5cm": 0.0,
                })
                continue
            z = depth[valid_wrist]
            u = columns[valid_wrist].astype(np.float64)
            v = rows[valid_wrist].astype(np.float64)
            wrist_points = np.stack((
                (u - wrist_camera.K[0, 2]) * z / wrist_camera.K[0, 0],
                (v - wrist_camera.K[1, 2]) * z / wrist_camera.K[1, 1],
                z,
            ), axis=1)
            base_from_wrist = base_from_eef[int(frame_index)] @ transform
            base_points = _transform_points(base_from_wrist, wrist_points)
            fixed_points = _transform_points(camera_from_base, base_points)
            positive = fixed_points[:, 2] > 0.05
            projected_u = np.rint(
                camera.K[0, 0] * fixed_points[:, 0] / fixed_points[:, 2]
                + camera.K[0, 2]
            ).astype(np.int64)
            projected_v = np.rint(
                camera.K[1, 1] * fixed_points[:, 1] / fixed_points[:, 2]
                + camera.K[1, 2]
            ).astype(np.int64)
            in_bounds = (
                positive
                & (projected_u >= 0) & (projected_u < fixed_depth.shape[1])
                & (projected_v >= 0) & (projected_v < fixed_depth.shape[0])
            )
            observed = np.full(len(fixed_points), np.nan, dtype=np.float64)
            observed[in_bounds] = fixed_depth[
                projected_v[in_bounds], projected_u[in_bounds]
            ]
            observed_valid = (
                in_bounds & np.isfinite(observed)
                & (observed > 0.05) & (observed < 5.0)
            )
            signed_error = observed - fixed_points[:, 2]
            # Keep fixed-view foreground occlusion in the denominator.  A
            # correct episode needs enough other samples to clear > 1/3;
            # excluding all closer surfaces would let a bad transform hide
            # almost every conflict as "occlusion".
            fixed_foreground_occlusion = (
                observed_valid & (signed_error < -float(maximum_depth_error_m))
            )
            tested = observed_valid
            errors = np.abs(signed_error[tested])
            inliers = errors <= float(maximum_depth_error_m)
            tested_count = int(len(errors))
            inlier_count = int(inliers.sum())
            if tested_count >= 64:
                supported_frames += 1
            tested_total += tested_count
            inlier_total += inlier_count
            if tested_count:
                all_errors.append(errors)
            frame_reports.append({
                "annotation_frame": int(frame_index),
                "wrist_depth_frame": int(wrist_depth_index),
                "fixed_depth_frame": int(fixed_depth_index),
                "tested_correspondences": tested_count,
                "fixed_foreground_occluded": int(
                    fixed_foreground_occlusion.sum()
                ),
                "inliers_5cm": inlier_count,
                "inlier_fraction_5cm": round(
                    inlier_count / tested_count, 4
                ) if tested_count else 0.0,
                "median_abs_depth_error_m": round(
                    float(np.median(errors)), 5
                ) if tested_count else None,
            })
        concatenated = (
            np.concatenate(all_errors) if all_errors else np.empty(0)
        )
        inlier_fraction = inlier_total / tested_total if tested_total else 0.0
        camera_reasons = []
        if supported_frames < 3 or tested_total < 192:
            camera_reasons.append("insufficient_dense_depth_correspondences")
        if not inlier_fraction > float(minimum_inlier_fraction):
            camera_reasons.append("dense_depth_inlier_fraction_too_low")
        if camera_reasons:
            reasons.extend(
                f"{camera_name}:{reason}" for reason in camera_reasons
            )
        camera_reports[camera_name] = {
            "serial": camera.serial,
            "supported_frames": int(supported_frames),
            "tested_correspondences": int(tested_total),
            "inliers_5cm": int(inlier_total),
            "inlier_fraction_5cm": round(float(inlier_fraction), 4),
            "median_abs_depth_error_m": round(
                float(np.median(concatenated)), 5
            ) if len(concatenated) else None,
            "p90_abs_depth_error_m": round(
                float(np.percentile(concatenated, 90)), 5
            ) if len(concatenated) else None,
            "rejection_reasons": camera_reasons,
            "frames": frame_reports,
        }
    return {
        "version": OFFICIAL_PRIOR_VALIDATION_VERSION,
        "status": "passed" if not reasons else "rejected",
        "publishable": not reasons,
        "source": "droid_raw_metadata_identity_verified",
        "validation_policy": "dual_fixed_view_dense_gt_depth",
        "sampled_annotation_frames": [int(value) for value in sampled_frames],
        "maximum_depth_error_m": float(maximum_depth_error_m),
        "minimum_inlier_fraction_exclusive": float(minimum_inlier_fraction),
        "fixed_foreground_occlusion_policy": "count_as_depth_mismatch",
        "cameras": camera_reports,
        "rejection_reasons": list(dict.fromkeys(reasons)),
    }


def calibrate_droid_wrist_hand_eye(
    *,
    wrist_images: Sequence[Any],
    fixed_images_by_camera: Mapping[str, Sequence[Any]],
    wrist_camera: Optional[DROIDWristCamera],
    fixed_cameras: Mapping[str, DROIDFixedCamera],
    eef_positions_base: np.ndarray,
    eef_quaternions_wxyz: np.ndarray,
    sample_frame_count: int = 7,
    maximum_3d_error_m: float = 0.032,
    maximum_reprojection_error_px: float = 8.0,
) -> DROIDWristHandEye:
    """Recover and validate one episode-local wrist-camera hand-eye transform."""

    base_report: dict[str, Any] = {
        "version": HAND_EYE_VERSION,
        "status": "rejected",
        "publishable": False,
        "metric_geometry_enabled": False,
        "maximum_3d_error_m": float(maximum_3d_error_m),
        "maximum_holdout_reprojection_p90_px": float(
            maximum_reprojection_error_px
        ),
        "rejection_reasons": [],
    }

    def rejected(*reasons: str, **extra: Any) -> DROIDWristHandEye:
        report = {**base_report, **extra}
        report["rejection_reasons"] = list(dict.fromkeys(
            str(reason) for reason in reasons if reason
        ))
        return DROIDWristHandEye("rejected", None, report)

    if wrist_camera is None:
        return rejected("wrist_metric_asset_unavailable")
    n_frames = len(wrist_images)
    if n_frames < 5 or any(
        len(images) != n_frames for images in fixed_images_by_camera.values()
    ):
        return rejected("wrist_hand_eye_rgb_timeline_invalid")
    if set(fixed_images_by_camera) != set(fixed_cameras):
        return rejected("wrist_hand_eye_fixed_camera_binding_incomplete")
    try:
        base_from_eef = _eef_transforms(
            eef_positions_base, eef_quaternions_wxyz
        )
    except ValueError as exc:
        return rejected("wrist_hand_eye_eef_timeline_invalid", error=str(exc))
    if len(base_from_eef) != n_frames:
        return rejected("wrist_hand_eye_eef_timeline_length_mismatch")
    eef_from_base = np.linalg.inv(base_from_eef)
    sampled_frames = tuple(sorted(set(
        int(value) for value in np.linspace(
            0, n_frames - 1, min(n_frames, max(5, int(sample_frame_count)))
        ).round()
    )))
    prior_validation: Optional[dict[str, Any]] = None
    if wrist_camera.eef_from_wrist_prior is not None:
        prior_validation = _validate_official_hand_eye_prior(
            prior=wrist_camera.eef_from_wrist_prior,
            wrist_camera=wrist_camera,
            fixed_cameras=fixed_cameras,
            base_from_eef=base_from_eef,
            sampled_frames=sampled_frames,
        )
        if prior_validation["status"] == "passed":
            prior_provenance = dict(
                wrist_camera.hand_eye_prior_provenance or {}
            )
            report = {
                **base_report,
                "status": "passed",
                "publishable": True,
                "metric_geometry_enabled": True,
                "rejection_reasons": [],
                "source": "droid_raw_metadata_identity_verified",
                "eef_from_wrist": np.asarray(
                    wrist_camera.eef_from_wrist_prior
                ).tolist(),
                "transform_semantics": (
                    "p_base(frame)=T_base_eef(frame)*T_eef_wrist*p_wrist"
                ),
                "validation_policy": "dual_fixed_view_dense_gt_depth",
                "validation_scope": (
                    "depth_sanity_prior_only; target_geometry_publication_"
                    "requires_same_target_cross_view_validation"
                ),
                "held_out_reprojection_gate_applied": False,
                "official_prior_validation": prior_validation,
                "official_prior_provenance": prior_provenance,
            }
            return DROIDWristHandEye(
                "passed",
                np.asarray(
                    wrist_camera.eef_from_wrist_prior, dtype=np.float64
                ),
                report,
            )
        base_report["official_prior_validation"] = prior_validation
    try:
        correspondences, matching_report = _collect_correspondences(
            wrist_images=wrist_images,
            fixed_images_by_camera=fixed_images_by_camera,
            wrist_camera=wrist_camera,
            fixed_cameras=fixed_cameras,
            eef_from_base=eef_from_base,
            sampled_frames=sampled_frames,
        )
    except (cv2.error, ValueError, IndexError) as exc:
        return rejected(
            "wrist_hand_eye_feature_matching_failed",
            sampled_annotation_frames=list(sampled_frames),
            error=str(exc),
        )
    available_frames = tuple(sorted(set(correspondences.frame_indices.tolist())))
    report_common = {
        "sampled_annotation_frames": list(sampled_frames),
        "sampled_source_frames": [
            annotation_to_depth_index(
                value,
                stride=wrist_camera.source_frame_stride,
                phase=wrist_camera.source_frame_phase,
            )
            for value in sampled_frames
        ],
        "source_frame_stride": int(wrist_camera.source_frame_stride),
        "source_frame_phase": int(wrist_camera.source_frame_phase),
        "wrist_serial": wrist_camera.serial,
        "fixed_serials": {
            name: camera.serial for name, camera in fixed_cameras.items()
        },
        "available_match_frames": list(available_frames),
        "depth_valid_correspondences": len(correspondences),
        **matching_report,
    }
    if len(correspondences) < 20 or len(available_frames) < 4:
        return rejected("wrist_hand_eye_insufficient_correspondences", **report_common)

    # Hold out two complete frames.  No feature from these frames participates
    # in the candidate transform used by the 8 px acceptance gate.
    # Reserve one complete interior frame from each temporal half.  Prefer the
    # frame with fewer raw correspondences so validation cannot starve the
    # already small cross-view fit (while still spanning early and late motion).
    # Selection uses counts only, never residuals from the fitted transform.
    frame_counts = {
        frame: int(np.sum(correspondences.frame_indices == frame))
        for frame in available_frames
    }
    midpoint = len(available_frames) // 2
    early_candidates = available_frames[1:max(2, midpoint)]
    late_candidates = available_frames[
        min(midpoint + 1, len(available_frames) - 1):-1
    ]
    if not early_candidates:
        early_candidates = available_frames[:1]
    if not late_candidates:
        late_candidates = available_frames[-1:]
    holdout_frames = tuple(sorted(set((
        min(early_candidates, key=lambda frame: (frame_counts[frame], frame)),
        min(late_candidates, key=lambda frame: (frame_counts[frame], -frame)),
    ))))
    holdout_mask = np.isin(correspondences.frame_indices, holdout_frames)
    training = correspondences.subset(~holdout_mask)
    holdout = correspondences.subset(holdout_mask)
    transform, training_inliers, training_errors = _ransac_rigid(
        training,
        threshold_m=maximum_3d_error_m,
        iterations=1200,
        seed=230923,
    )
    training_frames = set(training.frame_indices[training_inliers].tolist())
    training_camera_counts = _counts(training.camera_names, training_inliers)
    if (
        transform is None
        or int(training_inliers.sum()) < 12
        or float(np.mean(training_inliers)) < 0.20
        or len(training_frames) < 3
        or any(training_camera_counts.get(name, 0) < 2 for name in fixed_cameras)
    ):
        return rejected(
            "wrist_hand_eye_training_consensus_failed",
            **report_common,
            holdout_annotation_frames=list(holdout_frames),
            training_correspondences=len(training),
            training_inliers=int(training_inliers.sum()),
            training_inlier_ratio=round(float(np.mean(training_inliers)), 4),
            training_inlier_frames=sorted(training_frames),
            training_inliers_by_camera=training_camera_counts,
        )

    holdout_3d = np.linalg.norm(
        _transform_points(transform, holdout.wrist_points) - holdout.eef_points,
        axis=1,
    )
    holdout_inliers = holdout_3d <= float(maximum_3d_error_m)
    holdout_pixels = _project_validation_pixels(
        transform,
        holdout,
        base_from_eef=base_from_eef,
        fixed_cameras=fixed_cameras,
    )
    finite_validation = holdout_inliers & np.isfinite(holdout_pixels)
    validation_count = int(finite_validation.sum())
    validation_ratio = float(np.mean(holdout_inliers)) if len(holdout) else 0.0
    validation_frame_count = len(set(
        holdout.frame_indices[finite_validation].tolist()
    ))
    validation_3d_p95 = (
        float(np.percentile(holdout_3d[finite_validation], 95))
        if validation_count else math.inf
    )
    validation_pixel_p90 = (
        float(np.percentile(holdout_pixels[finite_validation], 90))
        if validation_count else math.inf
    )
    holdout_report = {
        "holdout_annotation_frames": list(holdout_frames),
        "holdout_correspondences": len(holdout),
        "holdout_inliers": validation_count,
        "holdout_inlier_ratio": round(validation_ratio, 4),
        "holdout_inlier_frames": int(validation_frame_count),
        "holdout_3d_error_p95_m": (
            round(validation_3d_p95, 5) if math.isfinite(validation_3d_p95) else None
        ),
        "holdout_reprojection_error_p90_px": (
            round(validation_pixel_p90, 3)
            if math.isfinite(validation_pixel_p90) else None
        ),
    }
    holdout_failures = []
    if validation_count < 4 or validation_ratio < 0.15 or validation_frame_count < 2:
        holdout_failures.append("wrist_hand_eye_holdout_consensus_failed")
    if validation_3d_p95 > float(maximum_3d_error_m):
        holdout_failures.append("wrist_hand_eye_holdout_3d_error_exceeded")
    if validation_pixel_p90 > float(maximum_reprojection_error_px):
        holdout_failures.append("wrist_hand_eye_holdout_8px_error_exceeded")
    if holdout_failures:
        return rejected(
            *holdout_failures,
            **report_common,
            **holdout_report,
            training_correspondences=len(training),
            training_inliers=int(training_inliers.sum()),
        )

    # Refit on every correspondence only after independent validation passes.
    final_transform, final_inliers, final_errors = _ransac_rigid(
        correspondences,
        threshold_m=maximum_3d_error_m,
        iterations=1600,
        seed=230924,
    )
    final_frames = set(correspondences.frame_indices[final_inliers].tolist())
    final_camera_counts = _counts(correspondences.camera_names, final_inliers)
    singular_values = np.linalg.svd(
        correspondences.wrist_points[final_inliers]
        - np.mean(correspondences.wrist_points[final_inliers], axis=0),
        compute_uv=False,
    ) if int(final_inliers.sum()) >= 3 else np.zeros(3)
    final_failures = []
    if final_transform is None or int(final_inliers.sum()) < 16:
        final_failures.append("wrist_hand_eye_final_consensus_failed")
    if int(final_inliers.sum()) and float(np.mean(final_inliers)) < 0.20:
        final_failures.append("wrist_hand_eye_final_inlier_ratio_low")
    if len(final_frames) < 4:
        final_failures.append("wrist_hand_eye_temporal_support_low")
    if any(final_camera_counts.get(name, 0) < 2 for name in fixed_cameras):
        final_failures.append("wrist_hand_eye_dual_fixed_view_support_missing")
    if len(singular_values) < 3 or float(singular_values[-1]) < 0.01:
        final_failures.append("wrist_hand_eye_spatial_conditioning_failed")
    if final_failures:
        return rejected(
            *final_failures,
            **report_common,
            **holdout_report,
            final_inliers=int(final_inliers.sum()),
            final_inlier_ratio=round(float(np.mean(final_inliers)), 4),
            final_inlier_frames=sorted(final_frames),
            final_inliers_by_camera=final_camera_counts,
            spatial_singular_values=[round(float(value), 6) for value in singular_values],
        )

    final_inlier_errors = final_errors[final_inliers]
    final_report = {
        **base_report,
        **report_common,
        **holdout_report,
        "status": "passed",
        "publishable": True,
        "metric_geometry_enabled": True,
        "rejection_reasons": [],
        "training_correspondences": len(training),
        "training_inliers": int(training_inliers.sum()),
        "training_3d_error_p95_m": round(float(np.percentile(
            training_errors[training_inliers], 95
        )), 5),
        "final_inliers": int(final_inliers.sum()),
        "final_inlier_ratio": round(float(np.mean(final_inliers)), 4),
        "final_inlier_frames": sorted(int(value) for value in final_frames),
        "final_inliers_by_camera": final_camera_counts,
        "final_3d_error_median_m": round(float(np.median(final_inlier_errors)), 5),
        "final_3d_error_p95_m": round(float(np.percentile(
            final_inlier_errors, 95
        )), 5),
        "spatial_singular_values": [
            round(float(value), 6) for value in singular_values
        ],
        "eef_from_wrist": final_transform.tolist(),
        "transform_semantics": (
            "p_base(frame)=T_base_eef(frame)*T_eef_wrist*p_wrist"
        ),
        "validation_policy": (
            "complete_frame_holdout_3d_and_fixed_view_reprojection"
        ),
    }
    return DROIDWristHandEye("passed", final_transform, final_report)


def _mask_points_base(
    mask: Any,
    depth_mm: np.ndarray,
    K: np.ndarray,
    base_from_wrist: np.ndarray,
    *,
    maximum_points: int = 5000,
) -> tuple[Optional[np.ndarray], float, int, Optional[float]]:
    if mask is None:
        return None, 0.0, 0, None
    boolean = np.asarray(mask, dtype=bool)
    if boolean.shape != tuple(depth_mm.shape) or int(boolean.sum()) < 20:
        return None, 0.0, int(boolean.sum()), None
    original_area = int(boolean.sum())
    eroded = cv2.erode(
        boolean.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)
    ).astype(bool)
    if int(eroded.sum()) >= max(20, int(0.20 * original_area)):
        boolean = eroded
    rows, columns = np.where(boolean)
    depths = depth_mm[rows, columns].astype(np.float64) / 1000.0
    finite = np.isfinite(depths) & (depths > 0.05) & (depths < 5.0)
    valid_ratio = float(np.mean(finite)) if len(finite) else 0.0
    if int(finite.sum()) < 20:
        return None, valid_ratio, original_area, None
    rows, columns, depths = rows[finite], columns[finite], depths[finite]
    median = float(np.median(depths))
    mad = float(np.median(np.abs(depths - median)))
    keep = np.abs(depths - median) <= max(0.04, 4.5 * 1.4826 * mad)
    if int(keep.sum()) >= 20:
        rows, columns, depths = rows[keep], columns[keep], depths[keep]
    x = (columns - K[0, 2]) * depths / K[0, 0]
    y = (rows - K[1, 2]) * depths / K[1, 1]
    points_wrist = np.stack((x, y, depths), axis=1)
    points_base = _transform_points(base_from_wrist, points_wrist)
    center = np.median(points_base, axis=0)
    radial = np.linalg.norm(points_base - center, axis=1)
    radial_median = float(np.median(radial))
    radial_mad = float(np.median(np.abs(radial - radial_median)))
    radial_keep = radial <= max(
        0.03, radial_median + 4.5 * 1.4826 * radial_mad
    )
    if int(radial_keep.sum()) >= 20:
        points_base = points_base[radial_keep]
    if len(points_base) > maximum_points:
        selected = np.linspace(
            0, len(points_base) - 1, maximum_points, dtype=np.int64
        )
        points_base = points_base[selected]
    mask_rows, mask_columns = np.where(np.asarray(mask, dtype=bool))
    aspect = float(
        (mask_columns.max() - mask_columns.min() + 1)
        / max(1, mask_rows.max() - mask_rows.min() + 1)
    )
    return points_base, valid_ratio, original_area, aspect


def build_wrist_target_geometry(
    *,
    wrist_instances: Sequence[Any],
    requested_target: str,
    wrist_camera: Optional[DROIDWristCamera],
    hand_eye: DROIDWristHandEye,
    eef_positions_base: np.ndarray,
    eef_quaternions_wxyz: np.ndarray,
    n_frames: int,
) -> tuple[list[FrameGeometry], dict[str, Any]]:
    """Backproject direct target masks; predicted/flow masks are never used."""

    invalid = [
        FrameGeometry(
            frame_idx=frame_index,
            center_base=None,
            extents_m=None,
            rotation_base=None,
            confidence=0.0,
            valid=False,
            source="droid_wrist_metric_unavailable",
            quality_flags=["no_validated_wrist_metric_observation"],
        )
        for frame_index in range(n_frames)
    ]
    diagnostics: dict[str, Any] = {
        "status": "disabled",
        "source": WRIST_GEOMETRY_SOURCE,
        "requested_target": requested_target,
        "direct_mask_only": True,
        "direct_mask_boxes_xyxy": {},
        "valid_frame_indices": [],
        "rejection_reasons": [],
    }
    if wrist_camera is None or not hand_eye.publishable:
        diagnostics["rejection_reasons"] = list(
            hand_eye.diagnostics.get("rejection_reasons")
            or ["wrist_hand_eye_not_publishable"]
        )
        return invalid, diagnostics
    matches = [
        instance for instance in wrist_instances
        if " ".join(str(instance.label).lower().split()) ==
        " ".join(str(requested_target).lower().split())
    ]
    if not matches:
        diagnostics["rejection_reasons"] = ["wrist_target_instance_missing"]
        return invalid, diagnostics
    try:
        base_from_eef = _eef_transforms(
            eef_positions_base, eef_quaternions_wxyz
        )
    except ValueError as exc:
        diagnostics.update({
            "status": "rejected",
            "rejection_reasons": ["wrist_target_eef_timeline_invalid"],
            "error": str(exc),
        })
        return invalid, diagnostics
    official_prior = bool(
        hand_eye.diagnostics.get("source")
        == "droid_raw_metadata_identity_verified"
    )
    uncertainty = max(
        0.032 if official_prior else 0.008,
        float(hand_eye.diagnostics.get("holdout_3d_error_p95_m") or 0.0),
    )
    result = list(invalid)
    per_frame_candidates: dict[int, list[tuple[float, Any, Any]]] = {}
    for instance in matches:
        raw_masks = instance.raw_masks or []
        for frame_index, mask in enumerate(raw_masks[:n_frames]):
            if mask is None or int(np.asarray(mask, dtype=bool).sum()) < 20:
                continue
            score = (
                float(instance.scores[frame_index])
                if frame_index < len(instance.scores) else 0.0
            )
            per_frame_candidates.setdefault(frame_index, []).append(
                (score, mask, instance)
            )
    rejected_frames: dict[str, str] = {}
    for frame_index, candidates in sorted(per_frame_candidates.items()):
        score, mask, _ = max(candidates, key=lambda value: (
            value[0], int(np.asarray(value[1], dtype=bool).sum())
        ))
        mask_rows, mask_columns = np.where(np.asarray(mask, dtype=bool))
        diagnostics["direct_mask_boxes_xyxy"][str(frame_index)] = [
            int(mask_columns.min()), int(mask_rows.min()),
            int(mask_columns.max()), int(mask_rows.max()),
        ]
        depth_index = annotation_to_depth_index(
            frame_index,
            stride=wrist_camera.source_frame_stride,
            phase=wrist_camera.source_frame_phase,
        )
        base_from_wrist = (
            base_from_eef[frame_index] @ np.asarray(hand_eye.eef_from_wrist)
        )
        points, valid_ratio, area, aspect = _mask_points_base(
            mask,
            wrist_camera.depth_mm[depth_index],
            wrist_camera.K,
            base_from_wrist,
        )
        if points is None:
            rejected_frames[str(frame_index)] = "insufficient_mask_gt_depth"
            continue
        try:
            center, extents, rotation = _fit_robust_obb(points)
        except ValueError:
            rejected_frames[str(frame_index)] = "robust_obb_fit_failed"
            continue
        confidence = float(np.clip(
            max(0.35, score) * valid_ratio
            * math.exp(-uncertainty / 0.064),
            0.0,
            1.0,
        ))
        result[frame_index] = FrameGeometry(
            frame_idx=frame_index,
            center_base=center,
            extents_m=extents,
            rotation_base=rotation,
            confidence=confidence,
            valid=True,
            source=WRIST_GEOMETRY_SOURCE,
            mask_area_px=area,
            mask_aspect_ratio=aspect,
            quality_flags=[
                "direct_sam31_wrist_mask",
                "exact_source_frame_gt_depth",
                *(
                    [
                        "official_raw_hand_eye_depth_sanity_validated",
                        "same_target_cross_view_gate_required_before_publish",
                    ]
                    if official_prior else
                    ["held_out_8px_hand_eye_validated"]
                ),
            ],
            uncertainty_m=uncertainty,
        )
    valid_frames = [item.frame_idx for item in result if item.valid]
    diagnostics.update({
        "status": "passed" if valid_frames else "no_valid_geometry",
        "valid_frame_indices": valid_frames,
        "valid_frames": len(valid_frames),
        "direct_mask_candidate_frames": len(per_frame_candidates),
        "rejected_frames": rejected_frames,
        "uncertainty_p95_m": round(float(uncertainty), 5),
        "hand_eye_version": HAND_EYE_VERSION,
        "source_frame_stride": int(wrist_camera.source_frame_stride),
        "source_frame_phase": int(wrist_camera.source_frame_phase),
    })
    return result, diagnostics


def merge_wrist_target_geometry(
    fixed_geometry: Sequence[FrameGeometry],
    wrist_geometry: Sequence[FrameGeometry],
    *,
    grasp_frame: Optional[int] = None,
    release_frame: Optional[int],
    maximum_endpoint_spread_m: float = 0.032,
    minimum_cross_view_frames: int = 3,
    maximum_cross_view_median_m: float = 0.04,
    maximum_cross_view_p90_m: float = 0.06,
) -> tuple[list[FrameGeometry], dict[str, Any]]:
    """Cross-check wrist geometry, then fill fixed-view metric gaps.

    Raw DROID hand-eye metadata is an episode-local calibration prior, not a
    guarantee of pixel-accurate alignment.  Wrist geometry can therefore be
    published only after the *same directly segmented target* agrees with the
    fixed RGB-D lane on several frames.  Without that overlap the wrist lane
    remains diagnostic and never fills a metric hole.
    """

    if len(fixed_geometry) != len(wrist_geometry):
        raise ValueError("fixed and wrist geometry timelines must have equal length")
    overlap = [
        index for index, (fixed_item, wrist_item) in enumerate(zip(
            fixed_geometry, wrist_geometry
        ))
        if fixed_item.valid
        and wrist_item.valid
        and fixed_item.center_base is not None
        and wrist_item.center_base is not None
    ]
    def validation_report(
        frame_indices: Sequence[int], *, phase: str,
    ) -> dict[str, Any]:
        selected = [int(index) for index in frame_indices]
        errors = np.asarray([
            np.linalg.norm(
                np.asarray(
                    fixed_geometry[index].center_base, dtype=np.float64,
                )
                - np.asarray(
                    wrist_geometry[index].center_base, dtype=np.float64,
                )
            )
            for index in selected
        ], dtype=np.float64)
        median = float(np.median(errors)) if len(errors) else None
        p90 = float(np.percentile(errors, 90)) if len(errors) else None
        verified = bool(
            len(selected) >= max(1, int(minimum_cross_view_frames))
            and median is not None
            and p90 is not None
            and median <= float(maximum_cross_view_median_m)
            and p90 <= float(maximum_cross_view_p90_m)
        )
        return {
            "status": "passed" if verified else "rejected",
            "phase": phase,
            "overlap_frame_indices": selected,
            "overlap_frames": len(selected),
            "center_error_median_m": (
                round(median, 5) if median is not None else None
            ),
            "center_error_p90_m": (
                round(p90, 5) if p90 is not None else None
            ),
            "minimum_overlap_frames": int(minimum_cross_view_frames),
            "maximum_center_error_median_m": float(
                maximum_cross_view_median_m
            ),
            "maximum_center_error_p90_m": float(maximum_cross_view_p90_m),
            "rejection_reasons": (
                [] if verified else [
                    "insufficient_same_target_cross_view_frames"
                    if len(selected) < max(1, int(minimum_cross_view_frames))
                    else "same_target_cross_view_geometry_disagreement"
                ]
            ),
        }

    cross_view_report = validation_report(overlap, phase="whole_episode")
    cross_view_report["policy"] = (
        "same_direct_target_fixed_wrist_rgbd_center_consistency"
    )
    count = len(fixed_geometry)
    grasp = (
        int(grasp_frame)
        if grasp_frame is not None and 0 <= int(grasp_frame) < count
        else None
    )
    release = (
        int(release_frame)
        if release_frame is not None and 0 <= int(release_frame) <= count
        else None
    )
    phase_ranges: dict[str, range]
    if grasp is not None and release is not None and grasp < release:
        phase_ranges = {
            "pre_grasp": range(0, grasp),
            "held": range(grasp, release),
            "post_release": range(release, count),
        }
    elif grasp is not None:
        phase_ranges = {
            "pre_grasp": range(0, grasp),
            "held": range(grasp, count),
        }
    else:
        # Compatibility for callers without a reliable closure interval: one
        # whole-episode gate remains fail-closed and does not pretend to know
        # which manipulation phase a frame belongs to.
        phase_ranges = {"whole_episode": range(0, count)}
    overlap_set = set(overlap)
    phase_reports = {
        phase: validation_report(
            [index for index in indices if index in overlap_set], phase=phase,
        )
        for phase, indices in phase_ranges.items()
    }
    publishable_phases = [
        phase for phase, report in phase_reports.items()
        if report["status"] == "passed"
    ]
    cross_view_report["phase_validation"] = phase_reports
    cross_view_report["publishable_phases"] = publishable_phases

    phase_by_frame = {
        index: phase
        for phase, indices in phase_ranges.items()
        for index in indices
    }
    validated_wrist_frames = [
        index for index, item in enumerate(wrist_geometry)
        if item.valid and phase_by_frame.get(index) in publishable_phases
    ]
    merged = [item for item in fixed_geometry]
    inserted: list[int] = []
    post_release_candidates: list[int] = []
    for index in validated_wrist_frames:
        if fixed_geometry[index].valid:
            continue
        if release is not None and index >= release:
            post_release_candidates.append(index)
            continue
        merged[index] = wrist_geometry[index]
        inserted.append(index)

    endpoint_frames = (
        [index for index in validated_wrist_frames if index >= release]
        if release is not None else []
    )
    endpoint_verified = False
    endpoint_spread = None
    endpoint_center = None
    if len(endpoint_frames) >= 3:
        selected = endpoint_frames[-min(5, len(endpoint_frames)):]
        centers = np.stack([
            wrist_geometry[index].center_base for index in selected
        ])
        endpoint_center_array = np.median(centers, axis=0)
        endpoint_spread = float(np.percentile(
            np.linalg.norm(centers - endpoint_center_array, axis=1), 95
        ))
        endpoint_verified = endpoint_spread <= float(maximum_endpoint_spread_m)
        endpoint_center = endpoint_center_array.tolist()
    if endpoint_verified:
        for index in post_release_candidates:
            merged[index] = wrist_geometry[index]
            inserted.append(index)
    return merged, {
        "policy": (
            "fill_only_phase_validated_direct_wrist_rgbd_metric_gaps"
            if publishable_phases else
            "wrist_metric_diagnostic_only_cross_view_gate_failed"
        ),
        "cross_view_validation": cross_view_report,
        "validated_wrist_frame_indices": validated_wrist_frames,
        "inserted_frame_indices": sorted(inserted),
        "inserted_frames": len(inserted),
        "post_release_insertion_candidates": post_release_candidates,
        "release_frame": release,
        "post_release_wrist_frame_indices": endpoint_frames,
        "endpoint_verified": endpoint_verified,
        "endpoint_support_frames": len(endpoint_frames),
        "endpoint_center_base": endpoint_center,
        "endpoint_center_spread_p95_m": (
            round(endpoint_spread, 5) if endpoint_spread is not None else None
        ),
        "maximum_endpoint_spread_m": float(maximum_endpoint_spread_m),
    }


def complete_droid_pregrasp_stationary_occlusion_geometry(
    geometry: Sequence[FrameGeometry],
    *,
    grasp_frame: Optional[int],
    minimum_left_anchors: int = 5,
    minimum_right_anchors: int = 2,
    maximum_gap_frames: int = 15,
    maximum_global_gap_frames: int = 20,
    support_window_frames: int = 24,
    maximum_stationary_error_m: float = 0.032,
) -> tuple[list[FrameGeometry], dict[str, Any]]:
    """Fill bracketed pre-grasp occlusions from stationary metric anchors.

    DROID tasks normally leave the operated object still until the selected
    grasp. A robot arm can hide that object from both fixed views for several
    seconds even though direct GT-depth observations immediately before and
    after the occlusion agree. This helper fills bracketed missing runs and a
    short grasp-bounded tail under a stricter episode-wide stationary gate.
    It requires robust direct RGB-D support under the unchanged 3.2 cm metric
    bound; leading gaps and cross-view conflicts remain rejected. No mask
    pixel is synthesized.
    """

    result = list(geometry)
    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "droid_pregrasp_stationary_metric_occlusion_v1",
        "grasp_frame": grasp_frame,
        "minimum_left_anchors": int(minimum_left_anchors),
        "minimum_right_anchors": int(minimum_right_anchors),
        "maximum_gap_frames": int(maximum_gap_frames),
        "maximum_global_gap_frames": int(maximum_global_gap_frames),
        "support_window_frames": int(support_window_frames),
        "maximum_stationary_error_m": float(maximum_stationary_error_m),
        "filled_frame_indices": [],
        "accepted_runs": [],
        "rejected_runs": [],
        "mask_pixels_synthesized": False,
        "metric_geometry_inferred": False,
    }
    count = len(result)
    if grasp_frame is None:
        report["reason"] = "grasp_frame_missing"
        return result, report
    grasp = int(grasp_frame)
    if not (0 < grasp <= count):
        report["reason"] = "grasp_frame_invalid"
        return result, report

    direct_sources = {
        "droid_gt_depth_fused_fixed_views",
        "droid_gt_depth_single_fixed_view",
    }

    def direct(index: int) -> bool:
        item = result[index]
        return bool(
            item.valid
            and item.source in direct_sources
            and item.center_base is not None
            and np.asarray(item.center_base).shape == (3,)
            and np.isfinite(item.center_base).all()
        )

    missing = [
        index for index in range(grasp)
        if not result[index].valid
        and result[index].source == "droid_gt_depth_unobserved"
    ]
    runs: list[list[int]] = []
    for index in missing:
        if runs and index == runs[-1][-1] + 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    if not runs:
        report.update({
            "status": "validated_no_fill",
            "reason": "no_pregrasp_unobserved_run",
        })
        return result, report

    def robust_side(indices: Sequence[int]) -> tuple[list[int], np.ndarray]:
        if not indices:
            return [], np.empty((0, 3), dtype=np.float64)
        centers = np.stack([
            np.asarray(result[index].center_base, dtype=np.float64)
            for index in indices
        ])
        center = np.median(centers, axis=0)
        keep = np.linalg.norm(centers - center, axis=1) <= float(
            maximum_stationary_error_m
        )
        if keep.any():
            center = np.median(centers[keep], axis=0)
            keep = np.linalg.norm(centers - center, axis=1) <= float(
                maximum_stationary_error_m
            )
        selected = [
            int(indices[row]) for row in np.flatnonzero(keep)
        ]
        return selected, centers[keep]

    filled: list[int] = []
    for run in runs:
        rejection = {"frames": list(run)}
        if len(run) > int(maximum_gap_frames):
            rejection["reason"] = "pregrasp_occlusion_gap_too_long"
            report["rejected_runs"].append(rejection)
            continue
        left_candidates = [
            index for index in range(
                max(0, run[0] - int(support_window_frames)), run[0],
            )
            if direct(index)
        ]
        right_candidates = [
            index for index in range(
                run[-1] + 1,
                min(grasp, run[-1] + 1 + int(support_window_frames)),
            )
            if direct(index)
        ]
        left_indices, left_centers = robust_side(left_candidates)
        right_indices, right_centers = robust_side(right_candidates)
        minimum_left = max(3, int(minimum_left_anchors))
        minimum_right = max(2, int(minimum_right_anchors))
        # A one/two-frame hole is often just the robot edge crossing a thin
        # target.  Permit one fewer inlier on either side for only that short
        # case; the absolute anchor counts and unchanged 3.2 cm bilateral
        # centre/spread gates still have to pass.
        minimum_side_inlier_fraction = 0.55 if len(run) <= 2 else 0.60
        if (
            len(left_indices) < minimum_left
            or len(right_indices) < minimum_right
            or len(left_indices) < math.ceil(
                minimum_side_inlier_fraction * len(left_candidates)
            )
            or len(right_indices) < math.ceil(
                minimum_side_inlier_fraction * len(right_candidates)
            )
        ):
            rejection.update({
                "reason": "bilateral_direct_stationary_support_insufficient",
                "minimum_side_inlier_fraction": (
                    minimum_side_inlier_fraction
                ),
                "left_candidate_indices": left_candidates,
                "right_candidate_indices": right_candidates,
                "left_inlier_indices": left_indices,
                "right_inlier_indices": right_indices,
            })
            report["rejected_runs"].append(rejection)
            continue
        left_center = np.median(left_centers, axis=0)
        right_center = np.median(right_centers, axis=0)
        side_error = float(np.linalg.norm(left_center - right_center))
        combined = np.concatenate((left_centers, right_centers), axis=0)
        stationary_center = np.median(combined, axis=0)
        spread = float(np.percentile(
            np.linalg.norm(combined - stationary_center, axis=1), 95,
        ))
        if (
            side_error > float(maximum_stationary_error_m)
            or spread > float(maximum_stationary_error_m)
        ):
            rejection.update({
                "reason": "bilateral_stationary_consensus_failed",
                "left_right_center_error_m": round(side_error, 5),
                "stationary_center_spread_p95_m": round(spread, 5),
                "left_inlier_indices": left_indices,
                "right_inlier_indices": right_indices,
            })
            report["rejected_runs"].append(rejection)
            continue

        anchor_indices = [*left_indices, *right_indices]
        uncertainty_values = [
            float(result[index].uncertainty_m)
            for index in anchor_indices
            if result[index].uncertainty_m is not None
            and math.isfinite(float(result[index].uncertainty_m))
        ]
        uncertainty = max(
            0.005,
            spread,
            0.5 * side_error,
            float(np.median(uncertainty_values))
            if uncertainty_values else 0.0,
        )
        if uncertainty > float(maximum_stationary_error_m):
            rejection.update({
                "reason": "stationary_completion_uncertainty_high",
                "uncertainty_m": round(uncertainty, 5),
            })
            report["rejected_runs"].append(rejection)
            continue
        extent_rows = [
            np.asarray(result[index].extents_m, dtype=np.float64)
            for index in anchor_indices
            if result[index].extents_m is not None
            and np.asarray(result[index].extents_m).shape == (3,)
            and np.isfinite(result[index].extents_m).all()
        ]
        extents = (
            np.median(np.stack(extent_rows), axis=0)
            if extent_rows else None
        )
        anchor_confidence = float(np.median([
            float(result[index].confidence) for index in anchor_indices
        ]))
        nearest_anchor = min(
            anchor_indices,
            key=lambda index: min(
                abs(index - run[0]), abs(index - run[-1]),
            ),
        )
        rotation = result[nearest_anchor].rotation_base
        for index in run:
            previous = result[index]
            result[index] = FrameGeometry(
                frame_idx=index,
                center_base=stationary_center.copy(),
                extents_m=None if extents is None else extents.copy(),
                rotation_base=(
                    None if rotation is None
                    else np.asarray(rotation, dtype=np.float64).copy()
                ),
                confidence=float(np.clip(
                    0.55 * anchor_confidence, 0.10, 0.70,
                )),
                valid=True,
                source="droid_pregrasp_stationary_metric_hold",
                mask_area_px=previous.mask_area_px,
                mask_aspect_ratio=previous.mask_aspect_ratio,
                quality_flags=sorted(set([
                    *(previous.quality_flags or ()),
                    "bilateral_direct_fixed_rgbd_stationary_consensus",
                    "pregrasp_robot_occlusion_metric_hold",
                    "mask_pixels_not_synthesized",
                ])),
                uncertainty_m=uncertainty,
            )
            filled.append(index)
        report["accepted_runs"].append({
            "frames": list(run),
            "minimum_side_inlier_fraction": minimum_side_inlier_fraction,
            "left_inlier_indices": left_indices,
            "right_inlier_indices": right_indices,
            "left_right_center_error_m": round(side_error, 5),
            "stationary_center_spread_p95_m": round(spread, 5),
            "uncertainty_m": round(uncertainty, 5),
        })

    # A long arm occlusion can leave only a few direct samples immediately
    # around each hole while the whole pre-grasp phase still contains a very
    # strong stationary consensus. Permit a second, tighter global gate: at
    # least eight direct anchors, >=75% inliers, <=2 cm spread, broad temporal
    # coverage, and a final direct anchor within a short distance of grasp.
    # This can bridge at most four seconds at 5 Hz. It never extrapolates
    # before the first direct anchor; a short tail is bounded by the selected
    # grasp event.
    remaining_runs = [
        list(item["frames"]) for item in report["rejected_runs"]
        if item.get("frames")
    ]
    all_direct = [index for index in range(grasp) if direct(index)]
    global_indices, global_centers = robust_side(all_direct)
    global_ready = False
    global_center = None
    global_spread = None
    if len(global_indices) >= 8 and len(global_indices) >= math.ceil(
        0.75 * len(all_direct)
    ):
        global_center = np.median(global_centers, axis=0)
        global_spread = float(np.percentile(
            np.linalg.norm(global_centers - global_center, axis=1), 95,
        ))
        anchor_span = (
            (max(global_indices) - min(global_indices)) / max(grasp - 1, 1)
        )
        early_bound = max(5, int(math.ceil(0.15 * grasp)))
        late_bound = max(6, int(math.ceil(0.10 * grasp)))
        global_ready = bool(
            global_spread <= min(0.020, float(maximum_stationary_error_m))
            and anchor_span >= 0.70
            and min(global_indices) <= early_bound
            and grasp - max(global_indices) <= late_bound
        )
        report["global_stationary_consensus"] = {
            "status": "passed" if global_ready else "rejected",
            "direct_candidate_indices": all_direct,
            "inlier_indices": global_indices,
            "inlier_fraction": round(
                len(global_indices) / max(len(all_direct), 1), 4,
            ),
            "anchor_span_ratio": round(anchor_span, 4),
            "center_spread_p95_m": round(global_spread, 5),
            "early_anchor_bound_frames": early_bound,
            "late_anchor_bound_frames": late_bound,
        }
    else:
        report["global_stationary_consensus"] = {
            "status": "rejected",
            "direct_candidate_indices": all_direct,
            "inlier_indices": global_indices,
            "inlier_fraction": round(
                len(global_indices) / max(len(all_direct), 1), 4,
            ),
            "reason": "global_direct_stationary_support_insufficient",
        }

    globally_filled_runs: list[list[int]] = []
    if global_ready and global_center is not None and global_spread is not None:
        global_uncertainties = [
            float(result[index].uncertainty_m)
            for index in global_indices
            if result[index].uncertainty_m is not None
            and math.isfinite(float(result[index].uncertainty_m))
        ]
        global_uncertainty = max(
            0.005,
            global_spread,
            float(np.median(global_uncertainties))
            if global_uncertainties else 0.0,
        )
        global_extents = [
            np.asarray(result[index].extents_m, dtype=np.float64)
            for index in global_indices
            if result[index].extents_m is not None
            and np.asarray(result[index].extents_m).shape == (3,)
            and np.isfinite(result[index].extents_m).all()
        ]
        global_extent = (
            np.median(np.stack(global_extents), axis=0)
            if global_extents else None
        )
        global_confidence = float(np.median([
            float(result[index].confidence) for index in global_indices
        ]))
        first_global, last_global = min(global_indices), max(global_indices)
        tail_bound = max(6, int(math.ceil(0.10 * grasp)))
        for run in remaining_runs:
            bracketed = bool(
                run[0] > first_global and run[-1] < last_global
            )
            short_grasp_bounded_tail = bool(
                run[0] > last_global
                and grasp - last_global <= tail_bound
            )
            if (
                len(run) > int(maximum_global_gap_frames)
                or not (bracketed or short_grasp_bounded_tail)
                or global_uncertainty > float(maximum_stationary_error_m)
            ):
                continue
            nearest_anchor = min(
                global_indices,
                key=lambda index: min(
                    abs(index - run[0]), abs(index - run[-1]),
                ),
            )
            rotation = result[nearest_anchor].rotation_base
            for index in run:
                previous = result[index]
                result[index] = FrameGeometry(
                    frame_idx=index,
                    center_base=global_center.copy(),
                    extents_m=(
                        None if global_extent is None
                        else global_extent.copy()
                    ),
                    rotation_base=(
                        None if rotation is None
                        else np.asarray(rotation, dtype=np.float64).copy()
                    ),
                    confidence=float(np.clip(
                        0.50 * global_confidence, 0.10, 0.65,
                    )),
                    valid=True,
                    source="droid_pregrasp_stationary_metric_hold",
                    mask_area_px=previous.mask_area_px,
                    mask_aspect_ratio=previous.mask_aspect_ratio,
                    quality_flags=sorted(set([
                        *(previous.quality_flags or ()),
                        "global_direct_fixed_rgbd_stationary_consensus",
                        "pregrasp_robot_occlusion_metric_hold",
                        "mask_pixels_not_synthesized",
                    ])),
                    uncertainty_m=global_uncertainty,
                )
                filled.append(index)
            globally_filled_runs.append(run)
            report["accepted_runs"].append({
                "frames": list(run),
                "mode": "global_stationary_consensus",
                "global_inlier_indices": global_indices,
                "stationary_center_spread_p95_m": round(
                    global_spread, 5,
                ),
                "uncertainty_m": round(global_uncertainty, 5),
                "grasp_bounded_tail": short_grasp_bounded_tail,
            })
    if globally_filled_runs:
        filled_keys = {tuple(run) for run in globally_filled_runs}
        report["rejected_runs"] = [
            item for item in report["rejected_runs"]
            if tuple(item.get("frames") or ()) not in filled_keys
        ]

    report.update({
        "status": "passed" if filled else "not_applied",
        "reason": (
            "bracketed_pregrasp_stationary_occlusion_completed"
            if filled else "no_pregrasp_run_passed_stationary_gate"
        ),
        "filled_frame_indices": sorted(filled),
        "metric_geometry_inferred": bool(filled),
    })
    return result, report


def complete_droid_rigid_grasp_geometry(
    geometry: Sequence[FrameGeometry],
    *,
    eef_positions_base: np.ndarray,
    eef_quaternions_wxyz: np.ndarray,
    grasp_frame: Optional[int],
    release_frame: Optional[int],
    minimum_direct_anchors: int = 6,
    minimum_inlier_fraction: float = 0.75,
    maximum_cv_error_m: float = 0.032,
    maximum_object_to_tcp_offset_m: float = 0.25,
    maximum_gap_fraction: float = 0.35,
) -> tuple[list[FrameGeometry], dict[str, Any]]:
    """Fill a held rigid target only from fixed-view metric measurements.

    The model is a constant object-center pose in the gripper frame.  Wrist
    geometry is deliberately excluded from fitting: it may be overwritten in
    the held interval only after fixed RGB-D measurements on both sides of a
    gap pass robust leave-one-out validation.  This handles long robot
    occlusions without allowing one wrist calibration or mask track to
    validate itself.
    """

    result = list(geometry)
    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "droid_fixed_rgbd_validated_rigid_grasp_eef_completion_v1",
        "grasp_frame": grasp_frame,
        "release_frame": release_frame,
        "fixed_direct_anchor_indices": [],
        "inlier_anchor_indices": [],
        "filled_frame_indices": [],
        "overwritten_wrist_frame_indices": [],
        "mask_pixels_synthesized": False,
    }
    count = len(result)
    if grasp_frame is None or release_frame is None:
        report["reason"] = "complete_grasp_release_interval_missing"
        return result, report
    grasp, release = int(grasp_frame), int(release_frame)
    if not (0 <= grasp < release <= count):
        report["reason"] = "complete_grasp_release_interval_invalid"
        return result, report
    try:
        base_from_eef = _eef_transforms(
            np.asarray(eef_positions_base, dtype=np.float64),
            np.asarray(eef_quaternions_wxyz, dtype=np.float64),
        )
    except ValueError as exc:
        report.update({
            "reason": "eef_pose_timeline_invalid",
            "error": str(exc),
        })
        return result, report
    if len(base_from_eef) != count:
        report["reason"] = "eef_pose_timeline_length_mismatch"
        return result, report

    direct_sources = {
        "droid_gt_depth_fused_fixed_views",
        "droid_gt_depth_single_fixed_view",
    }
    anchors = [
        index for index in range(grasp, release)
        if result[index].valid
        and result[index].source in direct_sources
        and result[index].center_base is not None
        and np.isfinite(result[index].center_base).all()
    ]
    report["fixed_direct_anchor_indices"] = anchors
    if len(anchors) < max(3, int(minimum_direct_anchors)):
        report["reason"] = "fixed_direct_grasp_anchors_insufficient"
        return result, report
    offsets = np.stack([
        base_from_eef[index, :3, :3].T @ (
            np.asarray(result[index].center_base, dtype=np.float64)
            - base_from_eef[index, :3, 3]
        )
        for index in anchors
    ])
    center = np.median(offsets, axis=0)
    keep = np.linalg.norm(offsets - center, axis=1) <= float(
        maximum_cv_error_m
    )
    if keep.any():
        center = np.median(offsets[keep], axis=0)
        keep = np.linalg.norm(offsets - center, axis=1) <= float(
            maximum_cv_error_m
        )
    minimum_inliers = max(
        int(minimum_direct_anchors),
        int(math.ceil(float(minimum_inlier_fraction) * len(anchors))),
    )
    inlier_rows = np.flatnonzero(keep)
    if len(inlier_rows) < minimum_inliers:
        report["inlier_anchor_indices"] = [
            anchors[int(row)] for row in inlier_rows
        ]
        report["inlier_fraction"] = round(
            len(inlier_rows) / max(len(anchors), 1), 4
        )
        report["reason"] = "rigid_grasp_consensus_insufficient"
        return result, report

    # Mask-derived object centers can retain a small number of partial-
    # occlusion tails even after the radius consensus above.  Prune only the
    # worst leave-one-out residuals, and never below the declared 75% support
    # floor.  This is a robust fit, not a relaxed error threshold.
    cv_pruned_indices: list[int] = []
    while True:
        inlier_offsets = offsets[inlier_rows]
        cv_errors = []
        for held_out in range(len(inlier_offsets)):
            training = np.delete(inlier_offsets, held_out, axis=0)
            predicted = np.median(training, axis=0)
            cv_errors.append(float(np.linalg.norm(
                inlier_offsets[held_out] - predicted
            )))
        if (
            float(np.percentile(cv_errors, 95))
            <= float(maximum_cv_error_m)
            or len(inlier_rows) <= minimum_inliers
        ):
            break
        worst = int(np.argmax(cv_errors))
        cv_pruned_indices.append(anchors[int(inlier_rows[worst])])
        inlier_rows = np.delete(inlier_rows, worst)

    inlier_indices = [anchors[int(row)] for row in inlier_rows]
    inlier_offsets = offsets[inlier_rows]
    center = np.median(inlier_offsets, axis=0)
    report["inlier_anchor_indices"] = inlier_indices
    report["cv_pruned_anchor_indices"] = cv_pruned_indices
    report["inlier_fraction"] = round(
        len(inlier_indices) / max(len(anchors), 1), 4
    )
    cv_p95 = float(np.percentile(cv_errors, 95))
    object_to_eef_offset_p90 = float(np.percentile(
        np.linalg.norm(inlier_offsets, axis=1), 90
    ))
    object_to_tcp_offsets = _object_to_tcp_offsets(inlier_offsets)
    object_to_tcp_offset_p90 = float(np.percentile(
        np.linalg.norm(object_to_tcp_offsets, axis=1), 90
    ))
    report.update({
        "object_to_eef_offset_m": center.tolist(),
        "object_to_eef_offset_p90_m": round(object_to_eef_offset_p90, 5),
        "tcp_from_eef_m": _DROID_TCP_FROM_GRIPPER_M.tolist(),
        "object_to_tcp_offset_m": _object_to_tcp_offsets(center).tolist(),
        "object_to_tcp_offset_p90_m": round(object_to_tcp_offset_p90, 5),
        "leave_one_out_error_p95_m": round(cv_p95, 5),
        "maximum_cv_error_m": float(maximum_cv_error_m),
        "maximum_object_to_tcp_offset_m": float(
            maximum_object_to_tcp_offset_m
        ),
    })
    if cv_p95 > float(maximum_cv_error_m):
        report["reason"] = "rigid_grasp_leave_one_out_error_high"
        return result, report
    if object_to_tcp_offset_p90 > float(maximum_object_to_tcp_offset_m):
        report["reason"] = "rigid_grasp_object_to_tcp_offset_implausible"
        return result, report

    # Expose a release prediction even when there is no *bilaterally*
    # bracketed internal gap to fill.  A downstream named-container check can
    # independently validate this one endpoint against direct fixed-view GT
    # depth.  The prediction alone is never publishable: it must remain below
    # the unchanged 3.2 cm uncertainty bound and land inside/near the named
    # destination OBB before post-release geometry is completed.
    if release < count:
        nearest_release_anchor = min(abs(release - index) for index in inlier_indices)
        release_uncertainty = math.hypot(
            cv_p95, 0.0001 * nearest_release_anchor,
        )
        release_center = (
            base_from_eef[release, :3, 3]
            + base_from_eef[release, :3, :3] @ center
        )
        report.update({
            "release_center_base": release_center.tolist(),
            "release_prediction_uncertainty_m": round(
                release_uncertainty, 5,
            ),
            "release_nearest_fixed_anchor_gap_frames": int(
                nearest_release_anchor
            ),
            "release_prediction_within_metric_gate": bool(
                release_uncertainty <= float(maximum_cv_error_m)
            ),
        })
        # A release-frame fixed RGB-D measurement is independent of the
        # object-to-EEF model fitted above.  Mark it as a verified endpoint
        # only when both uncertainties remain inside the unchanged 3.2 cm
        # metric gate and the two centres agree.  The marker lets the later
        # trajectory cleaner resolve a one-sided single-view outlier without
        # throwing away this independently corroborated endpoint.  It does
        # not create geometry or overwrite any measured value.
        release_item = result[release]
        try:
            release_measurement_uncertainty = float(
                release_item.uncertainty_m
            )
        except (TypeError, ValueError):
            release_measurement_uncertainty = math.inf
        release_direct_error = math.inf
        if (
            release_item.valid
            and release_item.source in direct_sources
            and release_item.center_base is not None
            and np.isfinite(release_item.center_base).all()
        ):
            release_direct_error = float(np.linalg.norm(
                np.asarray(release_item.center_base, dtype=np.float64)
                - release_center
            ))
        release_direct_verified = bool(
            release_uncertainty <= float(maximum_cv_error_m)
            and release_measurement_uncertainty
            <= float(maximum_cv_error_m)
            and release_direct_error <= float(maximum_cv_error_m)
        )
        report.update({
            "release_direct_fixed_rgbd_error_m": (
                round(release_direct_error, 5)
                if math.isfinite(release_direct_error) else None
            ),
            "release_direct_fixed_rgbd_uncertainty_m": (
                round(release_measurement_uncertainty, 5)
                if math.isfinite(release_measurement_uncertainty) else None
            ),
            "release_direct_fixed_rgbd_consensus_verified": (
                release_direct_verified
            ),
        })
        if release_direct_verified:
            result[release] = replace(
                release_item,
                quality_flags=sorted(set([
                    *(release_item.quality_flags or ()),
                    "fixed_rgbd_rigid_grasp_release_consensus_verified",
                ])),
            )

    extents_rows = [
        np.asarray(result[index].extents_m, dtype=np.float64)
        for index in inlier_indices
        if result[index].extents_m is not None
        and np.isfinite(result[index].extents_m).all()
    ]
    extents = np.median(np.stack(extents_rows), axis=0) if extents_rows else None
    anchor_confidence = float(np.median([
        result[index].confidence for index in inlier_indices
    ]))
    replaceable = [
        index for index in range(min(inlier_indices), max(inlier_indices) + 1)
        if result[index].source not in direct_sources
    ]
    runs: list[list[int]] = []
    for index in replaceable:
        if runs and index == runs[-1][-1] + 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    maximum_gap_frames = max(1, int(math.ceil(
        float(maximum_gap_fraction) * count
    )))
    rejected_runs = []
    filled = []
    overwritten_wrist = []
    inlier_array = np.asarray(inlier_indices, dtype=np.int64)
    for run in runs:
        left = [index for index in inlier_indices if index < run[0]]
        right = [index for index in inlier_indices if index > run[-1]]
        if len(run) > maximum_gap_frames or len(left) < 3 or len(right) < 3:
            rejected_runs.append({
                "frames": run,
                "reason": (
                    "rigid_grasp_gap_too_long"
                    if len(run) > maximum_gap_frames
                    else "rigid_grasp_bilateral_support_insufficient"
                ),
            })
            continue
        run_predictions = []
        for index in run:
            nearest = int(np.min(np.abs(inlier_array - index)))
            uncertainty = math.hypot(cv_p95, 0.0001 * nearest)
            if uncertainty > float(maximum_cv_error_m):
                run_predictions = []
                break
            rotation = base_from_eef[index, :3, :3]
            center_base = base_from_eef[index, :3, 3] + rotation @ center
            run_predictions.append((index, center_base, uncertainty, nearest))
        if not run_predictions:
            rejected_runs.append({
                "frames": run,
                "reason": "rigid_grasp_prediction_uncertainty_high",
            })
            continue
        for index, center_base, uncertainty, nearest in run_predictions:
            previous = result[index]
            if previous.source == WRIST_GEOMETRY_SOURCE:
                overwritten_wrist.append(index)
            result[index] = FrameGeometry(
                frame_idx=index,
                center_base=center_base,
                extents_m=None if extents is None else extents.copy(),
                rotation_base=None,
                confidence=float(np.clip(
                    0.60 * anchor_confidence * (0.995 ** nearest),
                    0.10,
                    0.75,
                )),
                valid=True,
                source="droid_rigid_grasp_eef_prediction",
                mask_area_px=previous.mask_area_px,
                mask_aspect_ratio=previous.mask_aspect_ratio,
                quality_flags=sorted(set([
                    *(previous.quality_flags or ()),
                    "fixed_rgbd_leave_one_out_validated",
                    "rigid_object_to_eef_pose_completion",
                ])),
                uncertainty_m=uncertainty,
            )
            filled.append(index)
    report.update({
        "status": "passed" if filled else "validated_no_fill",
        "reason": (
            "fixed_rgbd_rigid_grasp_model_applied"
            if filled else "no_supported_metric_gap"
        ),
        "maximum_gap_frames": maximum_gap_frames,
        "filled_frame_indices": filled,
        "overwritten_wrist_frame_indices": overwritten_wrist,
        "rejected_runs": rejected_runs,
    })
    return result, report


def complete_droid_metric_grasp_acquisition_geometry(
    geometry: Sequence[FrameGeometry],
    wrist_geometry: Sequence[FrameGeometry],
    *,
    eef_positions_base: np.ndarray,
    eef_quaternions_wxyz: np.ndarray,
    grasp_frame: Optional[int],
    release_frame: Optional[int],
    validated_fixed_frame_indices: Sequence[int],
    minimum_postrelease_anchors: int = 3,
    maximum_error_m: float = 0.032,
    maximum_endpoint_spread_m: float = 0.032,
    maximum_object_to_tcp_offset_m: float = 0.25,
) -> tuple[list[FrameGeometry], dict[str, Any]]:
    """Complete a rigid pick from held and post-release metric anchors.

    This covers a tiny object that is invisible before grasp but is directly
    segmented once while held and several times after release.  The held fixed
    RGB-D centre must agree with a same-frame direct wrist RGB-D centre.  That
    one cross-view anchor defines a constant object-to-EEF offset; stable
    post-release fixed RGB-D anchors independently validate its transported
    endpoint.  Only after both gates pass do we publish the ordinary DROID
    single-action prior: stationary before grasp, rigidly carried while closed,
    and stationary after release.  No mask pixel is created.
    """

    result = list(geometry)
    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "droid_metric_grasp_acquisition_completion_v1",
        "grasp_frame": grasp_frame,
        "release_frame": release_frame,
        "validated_fixed_frame_indices": sorted(set(
            int(value) for value in validated_fixed_frame_indices
        )),
        "held_fixed_wrist_anchor_indices": [],
        "postrelease_fixed_anchor_indices": [],
        "filled_frame_indices": [],
        "mask_pixels_synthesized": False,
        "metric_geometry_inferred": False,
    }
    count = len(result)
    if len(wrist_geometry) != count:
        report["reason"] = "wrist_geometry_timeline_length_mismatch"
        return result, report
    if grasp_frame is None or release_frame is None:
        report["reason"] = "complete_grasp_release_interval_missing"
        return result, report
    grasp, release = int(grasp_frame), int(release_frame)
    if not (0 <= grasp < release < count):
        report["reason"] = "complete_grasp_release_interval_invalid"
        return result, report
    try:
        base_from_eef = _eef_transforms(
            np.asarray(eef_positions_base, dtype=np.float64),
            np.asarray(eef_quaternions_wxyz, dtype=np.float64),
        )
    except ValueError as exc:
        report.update({
            "reason": "eef_pose_timeline_invalid",
            "error": str(exc),
        })
        return result, report
    if len(base_from_eef) != count:
        report["reason"] = "eef_pose_timeline_length_mismatch"
        return result, report

    allowed = {
        int(value) for value in validated_fixed_frame_indices
        if 0 <= int(value) < count
    }
    direct_sources = {
        "droid_gt_depth_fused_fixed_views",
        "droid_gt_depth_single_fixed_view",
    }
    held_pairs = []
    for index in sorted(allowed):
        fixed = result[index]
        wrist = wrist_geometry[index]
        if not (
            grasp <= index < release
            and fixed.valid and wrist.valid
            and fixed.source in direct_sources
            and wrist.source == WRIST_GEOMETRY_SOURCE
            and fixed.center_base is not None
            and wrist.center_base is not None
            and np.isfinite(fixed.center_base).all()
            and np.isfinite(wrist.center_base).all()
        ):
            continue
        error = float(np.linalg.norm(
            np.asarray(fixed.center_base, dtype=np.float64)
            - np.asarray(wrist.center_base, dtype=np.float64)
        ))
        if error <= float(maximum_error_m):
            held_pairs.append((index, error))
    report["held_fixed_wrist_anchor_indices"] = [
        index for index, _error in held_pairs
    ]
    report["held_fixed_wrist_errors_m"] = [
        round(error, 5) for _index, error in held_pairs
    ]
    if not held_pairs:
        report["reason"] = "held_fixed_wrist_metric_anchor_missing"
        return result, report

    offsets = np.stack([
        base_from_eef[index, :3, :3].T @ (
            np.asarray(result[index].center_base, dtype=np.float64)
            - base_from_eef[index, :3, 3]
        )
        for index, _error in held_pairs
    ])
    offset = np.median(offsets, axis=0)
    offset_residuals = np.linalg.norm(offsets - offset, axis=1)
    offset_residual_p95 = float(np.percentile(offset_residuals, 95))
    offset_norm = float(np.linalg.norm(offset))
    object_to_tcp_offset = _object_to_tcp_offsets(offset)
    object_to_tcp_offset_norm = float(np.linalg.norm(object_to_tcp_offset))
    report.update({
        "object_to_eef_offset_m": offset.tolist(),
        "object_to_eef_offset_norm_m": round(offset_norm, 5),
        "tcp_from_eef_m": _DROID_TCP_FROM_GRIPPER_M.tolist(),
        "object_to_tcp_offset_m": object_to_tcp_offset.tolist(),
        "object_to_tcp_offset_norm_m": round(object_to_tcp_offset_norm, 5),
        "object_to_eef_offset_residual_p95_m": round(
            offset_residual_p95, 5
        ),
    })
    if offset_residual_p95 > float(maximum_error_m):
        report["reason"] = "held_object_to_eef_consensus_failed"
        return result, report
    if object_to_tcp_offset_norm > float(maximum_object_to_tcp_offset_m):
        report["reason"] = "object_to_tcp_offset_implausible"
        return result, report

    postrelease = [
        index for index in sorted(allowed)
        if index >= release
        and result[index].valid
        and result[index].source in direct_sources
        and result[index].center_base is not None
        and np.isfinite(result[index].center_base).all()
    ]
    report["postrelease_fixed_anchor_indices"] = postrelease
    if len(postrelease) < max(3, int(minimum_postrelease_anchors)):
        report["reason"] = "postrelease_fixed_metric_anchors_insufficient"
        return result, report
    endpoint_rows = np.stack([
        np.asarray(result[index].center_base, dtype=np.float64)
        for index in postrelease
    ])
    endpoint = np.median(endpoint_rows, axis=0)
    endpoint_spread = float(np.percentile(
        np.linalg.norm(endpoint_rows - endpoint, axis=1), 95,
    ))
    release_prediction = (
        base_from_eef[release, :3, 3]
        + base_from_eef[release, :3, :3] @ offset
    )
    endpoint_errors = np.linalg.norm(
        endpoint_rows - release_prediction, axis=1,
    )
    endpoint_error_p95 = float(np.percentile(endpoint_errors, 95))
    report.update({
        "postrelease_center_base": endpoint.tolist(),
        "postrelease_center_spread_p95_m": round(endpoint_spread, 5),
        "transported_release_center_base": release_prediction.tolist(),
        "transported_release_error_p95_m": round(endpoint_error_p95, 5),
        "maximum_error_m": float(maximum_error_m),
        "maximum_endpoint_spread_m": float(maximum_endpoint_spread_m),
    })
    if endpoint_spread > float(maximum_endpoint_spread_m):
        report["reason"] = "postrelease_endpoint_not_stationary"
        return result, report
    if endpoint_error_p95 > float(maximum_error_m):
        report["reason"] = "transported_release_endpoint_validation_failed"
        return result, report

    grasp_center = (
        base_from_eef[grasp, :3, 3]
        + base_from_eef[grasp, :3, :3] @ offset
    )
    transport_displacement = float(np.linalg.norm(endpoint - grasp_center))
    validation_uncertainty = max(
        0.005,
        offset_residual_p95,
        endpoint_spread,
        endpoint_error_p95,
        max(error for _index, error in held_pairs),
    )
    if validation_uncertainty > float(maximum_error_m):
        report["reason"] = "grasp_acquisition_uncertainty_high"
        return result, report
    extents_rows = [
        np.asarray(result[index].extents_m, dtype=np.float64)
        for index in sorted(allowed)
        if result[index].valid
        and result[index].extents_m is not None
        and np.isfinite(result[index].extents_m).all()
    ]
    extents = np.median(np.stack(extents_rows), axis=0) if extents_rows else None
    anchor_confidence = float(np.median([
        result[index].confidence for index in sorted(allowed)
        if result[index].valid
    ]))
    filled = []
    phase_counts = {"pregrasp": 0, "held": 0, "postrelease": 0}
    for index, previous in enumerate(result):
        if previous.valid and previous.center_base is not None:
            continue
        if index < grasp:
            center_base = grasp_center
            phase = "pregrasp"
            source = "droid_metric_grasp_acquisition_pregrasp_hold"
        elif index < release:
            center_base = (
                base_from_eef[index, :3, 3]
                + base_from_eef[index, :3, :3] @ offset
            )
            phase = "held"
            source = "droid_metric_grasp_acquisition_eef_prediction"
        else:
            center_base = endpoint
            phase = "postrelease"
            source = "droid_metric_grasp_acquisition_postrelease_hold"
        result[index] = FrameGeometry(
            frame_idx=index,
            center_base=np.asarray(center_base, dtype=np.float64).copy(),
            extents_m=None if extents is None else extents.copy(),
            rotation_base=None,
            confidence=float(np.clip(0.60 * anchor_confidence, 0.10, 0.75)),
            valid=True,
            source=source,
            mask_area_px=previous.mask_area_px,
            mask_aspect_ratio=previous.mask_aspect_ratio,
            quality_flags=sorted(set([
                *(previous.quality_flags or ()),
                "held_fixed_wrist_rgbd_anchor",
                "postrelease_fixed_rgbd_endpoint_validated",
                "rigid_object_to_eef_transport",
                f"droid_single_action_{phase}_prior",
            ])),
            uncertainty_m=validation_uncertainty,
        )
        filled.append(index)
        phase_counts[phase] += 1
    report.update({
        "status": "passed",
        "reason": "held_and_postrelease_metric_grasp_model_validated",
        "metric_geometry_inferred": bool(filled),
        "validation_uncertainty_p95_m": round(validation_uncertainty, 5),
        "grasp_center_base": grasp_center.tolist(),
        "transport_displacement_m": round(transport_displacement, 5),
        "filled_frame_indices": filled,
        "filled_phase_counts": phase_counts,
        "complete_metric_timeline": bool(all(
            item.valid and item.center_base is not None
            and np.isfinite(item.center_base).all()
            for item in result
        )),
    })
    return result, report


def complete_droid_metric_wrist_carry_geometry(
    geometry: Sequence[FrameGeometry],
    wrist_geometry: Sequence[FrameGeometry],
    *,
    eef_positions_base: np.ndarray,
    eef_quaternions_wxyz: np.ndarray,
    grasp_frame: Optional[int],
    release_frame: Optional[int],
    cross_view_validation: Mapping[str, Any],
    wrist_mask_boxes_xyxy: Optional[Mapping[str | int, Sequence[float]]] = None,
    wrist_intrinsics: Optional[np.ndarray] = None,
    eef_from_wrist: Optional[np.ndarray] = None,
    minimum_wrist_anchors: int = 4,
    minimum_inlier_fraction: float = 0.55,
    maximum_error_m: float = 0.032,
    maximum_object_to_tcp_offset_m: float = 0.25,
    maximum_wrist_reprojection_error_px: float = 8.0,
    maximum_pregrasp_anchor_gap_frames: int = 8,
    allow_authoritative_mask_reprojection_identity: bool = False,
    allow_model_only_mask_reprojection_identity: bool = False,
    allow_open_ended_hold: bool = False,
) -> tuple[list[FrameGeometry], dict[str, Any]]:
    """Complete a fixed-view carry gap from validated direct wrist RGB-D.

    This is the complementary case to
    :func:`complete_droid_metric_grasp_acquisition_geometry`: the target is
    directly cross-validated before grasp, then disappears from both fixed
    views while a persistent wrist track sees it during transport.  At least
    Four held wrist observations spanning three frame intervals are required.
    Prefer a stationary fixed-RGB-D target centre immediately before contact:
    it defines the object-to-gripper offset at closure, while direct wrist SAM
    boxes must contain its projection within 8 px during transport.  This
    avoids treating stereo background leakage through a thin held object as
    object depth.  If that contact model is unavailable, the older direct
    wrist-RGB-D consensus remains a fail-closed fallback.

    Only then may the model fill the held interval and predict a release centre
    for a separate named-destination check.  An episode that ends while the
    gripper is still closed may fill through its final frame when
    ``allow_open_ended_hold`` is explicitly enabled; that mode publishes no
    release event or placement endpoint.  If the exact visual object-list
    identity and a human-reviewed fixed-view target mask are independently
    available, disagreement between fixed and wrist *visible-surface centres*
    may be treated as advisory.  A model-only variant is also permitted when
    the caller has already established a unique exact-label track in both
    fixed views and the wrist view; unlike reviewed evidence it is capped at a
    6 cm raw cross-view surface-centre discrepancy.  Both variants can only
    use the stronger fixed-contact model and must still pass the held
    wrist-mask reprojection at ``maximum_wrist_reprojection_error_px``; wrist
    depth is never used by that path.  No post-release geometry is filled here
    and no mask pixel is created.
    """

    result = list(geometry)
    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "droid_metric_wrist_rigid_carry_completion_v2",
        "grasp_frame": grasp_frame,
        "release_frame": release_frame,
        "held_wrist_candidate_indices": [],
        "held_wrist_inlier_indices": [],
        "direct_wrist_inserted_frame_indices": [],
        "eef_prediction_frame_indices": [],
        "overwritten_non_direct_frame_indices": [],
        "geometry_anchor_mode": None,
        "pregrasp_contact_model": {},
        "mask_pixels_synthesized": False,
        "metric_geometry_inferred": False,
        "open_ended_hold": False,
    }
    count = len(result)
    if len(wrist_geometry) != count:
        report["reason"] = "wrist_geometry_timeline_length_mismatch"
        return result, report
    open_ended_hold = bool(
        allow_open_ended_hold
        and grasp_frame is not None
        and release_frame is None
    )
    if grasp_frame is None or (release_frame is None and not open_ended_hold):
        report["reason"] = "complete_grasp_release_interval_missing"
        return result, report
    grasp = int(grasp_frame)
    release = count if open_ended_hold else int(release_frame)
    if not (
        0 <= grasp < release <= count
        and (open_ended_hold or release < count)
    ):
        report["reason"] = "complete_grasp_release_interval_invalid"
        return result, report
    report.update({
        "open_ended_hold": open_ended_hold,
        "held_interval_end_exclusive": int(release),
    })

    pregrasp = (
        (cross_view_validation.get("phase_validation") or {}).get(
            "pre_grasp"
        ) or {}
    )
    try:
        pregrasp_p90 = float(pregrasp.get("center_error_p90_m"))
    except (TypeError, ValueError):
        pregrasp_p90 = math.inf
    strict_pregrasp_identity = bool(
        pregrasp.get("status") == "passed"
        and int(pregrasp.get("overlap_frames") or 0) >= 3
        and math.isfinite(pregrasp_p90)
        and pregrasp_p90 <= float(maximum_error_m)
    )
    model_only_reprojection_identity = bool(
        allow_model_only_mask_reprojection_identity
        and int(pregrasp.get("overlap_frames") or 0) >= 3
        and math.isfinite(pregrasp_p90)
        and pregrasp_p90 <= 0.06
    )
    mask_reprojection_identity = bool(
        allow_authoritative_mask_reprojection_identity
        or model_only_reprojection_identity
    )
    if not strict_pregrasp_identity and not mask_reprojection_identity:
        report.update({
            "reason": "pregrasp_fixed_wrist_target_identity_not_verified",
            "pregrasp_cross_view_overlap_frames": int(
                pregrasp.get("overlap_frames") or 0
            ),
            "pregrasp_cross_view_error_p90_m": (
                round(pregrasp_p90, 5)
                if math.isfinite(pregrasp_p90) else None
            ),
        })
        return result, report
    report.update({
        "strict_pregrasp_fixed_wrist_center_identity": bool(
            strict_pregrasp_identity
        ),
        "authoritative_mask_reprojection_identity_enabled": bool(
            allow_authoritative_mask_reprojection_identity
        ),
        "model_only_mask_reprojection_identity_enabled": bool(
            model_only_reprojection_identity
        ),
        "pregrasp_center_disagreement_advisory": bool(
            not strict_pregrasp_identity
            and mask_reprojection_identity
        ),
    })
    try:
        base_from_eef = _eef_transforms(
            np.asarray(eef_positions_base, dtype=np.float64),
            np.asarray(eef_quaternions_wxyz, dtype=np.float64),
        )
    except ValueError as exc:
        report.update({"reason": "eef_pose_timeline_invalid", "error": str(exc)})
        return result, report
    if len(base_from_eef) != count:
        report["reason"] = "eef_pose_timeline_length_mismatch"
        return result, report

    direct_sources = {
        "droid_gt_depth_fused_fixed_views",
        "droid_gt_depth_single_fixed_view",
    }

    # Build an independently metric contact anchor from the latest stable
    # fixed-view observations, including a direct observation at the closure
    # frame itself.  Thin targets are often still visible to both fixed
    # cameras at closure even though their later wrist depth penetrates to the
    # background.  The closure sample is admitted only when it agrees with at
    # least four stationary fixed-view centres and its carried projection is
    # independently supported by the held wrist masks below.  DROID/RoboInter
    # contact annotations establish that the gripper-frame pose is sampled at
    # closure; runtime does not require RoboInter and uses the episode's own
    # closure event.
    fixed_candidates = [
        index for index in range(grasp + 1)
        if result[index].valid
        and result[index].source in direct_sources
        and result[index].center_base is not None
        and np.isfinite(result[index].center_base).all()
    ][-12:]
    contact_report: dict[str, Any] = {
        "status": "not_applied",
        "fixed_candidate_indices": fixed_candidates,
        "fixed_inlier_indices": [],
        "wrist_mask_candidate_indices": [],
        "wrist_mask_reprojection_inlier_indices": [],
        "maximum_metric_error_m": float(maximum_error_m),
        "maximum_wrist_reprojection_error_px": float(
            maximum_wrist_reprojection_error_px
        ),
        "mask_pixels_synthesized": False,
    }
    contact_offset: Optional[np.ndarray] = None
    if len(fixed_candidates) < 4:
        contact_report["reason"] = "pregrasp_fixed_metric_anchors_insufficient"
    else:
        fixed_centers = np.stack([
            np.asarray(result[index].center_base, dtype=np.float64)
            for index in fixed_candidates
        ])
        fixed_center = np.median(fixed_centers, axis=0)
        fixed_residuals = np.linalg.norm(fixed_centers - fixed_center, axis=1)
        fixed_keep = fixed_residuals <= float(maximum_error_m)
        if int(fixed_keep.sum()) >= 4:
            fixed_center = np.median(fixed_centers[fixed_keep], axis=0)
            fixed_residuals = np.linalg.norm(
                fixed_centers - fixed_center, axis=1
            )
            fixed_keep = fixed_residuals <= float(maximum_error_m)
        fixed_inliers = [
            fixed_candidates[index]
            for index in np.flatnonzero(fixed_keep).tolist()
        ]
        # Derive the projected object envelope only from the same metric
        # centre inliers.  A rejected depth component must not inflate the
        # mask-overlap allowance.
        fixed_extents_rows = [
            np.asarray(result[index].extents_m, dtype=np.float64)
            for index in fixed_inliers
            if result[index].extents_m is not None
            and np.isfinite(result[index].extents_m).all()
        ]
        fixed_extents = (
            np.median(np.stack(fixed_extents_rows), axis=0)
            if fixed_extents_rows else None
        )
        fixed_spread_p95 = (
            float(np.percentile(fixed_residuals[fixed_keep], 95))
            if fixed_keep.any() else math.inf
        )
        contact_report.update({
            "fixed_inlier_indices": fixed_inliers,
            "fixed_center_base": fixed_center.tolist(),
            "fixed_center_spread_p95_m": (
                round(fixed_spread_p95, 5)
                if math.isfinite(fixed_spread_p95) else None
            ),
            "fixed_object_extents_m": (
                fixed_extents.tolist() if fixed_extents is not None else None
            ),
            "last_fixed_anchor_gap_frames": (
                grasp - max(fixed_inliers) if fixed_inliers else None
            ),
        })
        if len(fixed_inliers) < 4 or fixed_spread_p95 > float(maximum_error_m):
            contact_report["reason"] = "pregrasp_fixed_center_not_stationary"
        elif grasp - max(fixed_inliers) > int(maximum_pregrasp_anchor_gap_frames):
            contact_report["reason"] = "pregrasp_fixed_anchor_too_far_from_contact"
        else:
            candidate_offset = base_from_eef[grasp, :3, :3].T @ (
                fixed_center - base_from_eef[grasp, :3, 3]
            )
            candidate_tcp_offset = _object_to_tcp_offsets(candidate_offset)
            candidate_tcp_norm = float(np.linalg.norm(candidate_tcp_offset))
            contact_report.update({
                "object_to_eef_offset_m": candidate_offset.tolist(),
                "tcp_from_eef_m": _DROID_TCP_FROM_GRIPPER_M.tolist(),
                "object_to_tcp_offset_m": candidate_tcp_offset.tolist(),
                "object_to_tcp_offset_norm_m": round(candidate_tcp_norm, 5),
                "maximum_object_to_tcp_offset_m": float(
                    maximum_object_to_tcp_offset_m
                ),
            })
            if candidate_tcp_norm > float(maximum_object_to_tcp_offset_m):
                contact_report["reason"] = "contact_object_to_tcp_offset_implausible"
            else:
                try:
                    K = np.asarray(wrist_intrinsics, dtype=np.float64)
                    transform = np.asarray(eef_from_wrist, dtype=np.float64)
                    if K.shape != (3, 3) or transform.shape != (4, 4):
                        raise ValueError("invalid wrist projection calibration")
                    point_wrist = np.linalg.inv(transform) @ np.r_[
                        candidate_offset, 1.0
                    ]
                    if not np.isfinite(point_wrist).all() or point_wrist[2] <= 0.05:
                        raise ValueError("contact anchor is behind wrist camera")
                    projected = K @ point_wrist[:3]
                    projected = projected[:2] / projected[2]
                    # A partially occluded mask need not contain the 3-D OBB
                    # centre.  Compare the mask box with a conservative
                    # projected object envelope, using half the second-smallest
                    # measured OBB extent (the smallest is often the observed
                    # surface thickness).  The remaining surface-to-mask gap
                    # must still satisfy the unchanged 8 px gate.
                    projected_object_radius_px = 0.0
                    if fixed_extents is not None:
                        sorted_extents = np.sort(np.maximum(fixed_extents, 0.0))
                        in_plane_radius_m = 0.5 * float(sorted_extents[1])
                        projected_object_radius_px = (
                            max(float(K[0, 0]), float(K[1, 1]))
                            * in_plane_radius_m / float(point_wrist[2])
                        )
                    mask_boxes = wrist_mask_boxes_xyxy or {}
                    mask_rows = []
                    for key, box in mask_boxes.items():
                        index = int(key)
                        if not (grasp <= index < release) or len(box) != 4:
                            continue
                        center_distance = _point_to_box_distance_px(
                            projected, box
                        )
                        surface_distance = max(
                            0.0,
                            center_distance - projected_object_radius_px,
                        )
                        mask_rows.append(
                            (index, center_distance, surface_distance)
                        )
                    mask_inliers = [
                        index for index, _center_distance, surface_distance
                        in mask_rows
                        if surface_distance
                        <= float(maximum_wrist_reprojection_error_px)
                    ]
                    required_mask_inliers = max(
                        int(minimum_wrist_anchors),
                        int(math.ceil(
                            float(minimum_inlier_fraction) * len(mask_rows)
                        )),
                    )
                    reprojection_p90 = (
                        float(np.percentile(
                            [
                                surface_distance
                                for _index, _center_distance, surface_distance
                                in mask_rows
                            ], 90
                        )) if mask_rows else math.inf
                    )
                    contact_report.update({
                        "projected_contact_center_wrist_px": projected.tolist(),
                        "projected_object_radius_px": round(
                            projected_object_radius_px, 3
                        ),
                        "wrist_mask_candidate_indices": [
                            index for index, _center_distance, _surface_distance
                            in mask_rows
                        ],
                        "wrist_mask_center_to_box_distance_px": {
                            str(index): round(center_distance, 3)
                            for index, center_distance, _surface_distance
                            in mask_rows
                        },
                        "wrist_mask_reprojection_error_px": {
                            str(index): round(surface_distance, 3)
                            for index, _center_distance, surface_distance
                            in mask_rows
                        },
                        "wrist_mask_reprojection_inlier_indices": mask_inliers,
                        "wrist_mask_reprojection_error_p90_px": (
                            round(reprojection_p90, 3)
                            if math.isfinite(reprojection_p90) else None
                        ),
                    })
                    if (
                        len(mask_inliers) < required_mask_inliers
                        or max(mask_inliers, default=0)
                        - min(mask_inliers, default=0) < 3
                    ):
                        contact_report["reason"] = (
                            "held_wrist_mask_contact_reprojection_insufficient"
                        )
                    else:
                        contact_offset = candidate_offset
                        contact_report.update({
                            "status": "passed",
                            "reason": (
                                "stationary_pregrasp_fixed_rgbd_contact_and_"
                                "held_wrist_mask_reprojection_verified"
                            ),
                            # The predicted centre is anchored by fixed RGB-D;
                            # the moving-view depth centre is not used.  Its
                            # visible-surface disagreement therefore cannot be
                            # counted as prediction uncertainty when exact
                            # identity is instead proven by the stricter 8 px
                            # held-mask reprojection.
                            "validation_uncertainty_p95_m": round(max(
                                0.005,
                                (
                                    pregrasp_p90
                                    if strict_pregrasp_identity else 0.0
                                ),
                                fixed_spread_p95,
                            ), 5),
                        })
                except (TypeError, ValueError, np.linalg.LinAlgError) as exc:
                    contact_report.update({
                        "reason": "wrist_contact_reprojection_unavailable",
                        "error": str(exc),
                    })
    report["pregrasp_contact_model"] = contact_report

    candidates = [
        index for index in range(grasp, release)
        if wrist_geometry[index].valid
        and wrist_geometry[index].source == WRIST_GEOMETRY_SOURCE
        and wrist_geometry[index].center_base is not None
        and np.isfinite(wrist_geometry[index].center_base).all()
    ]
    report["held_wrist_candidate_indices"] = candidates
    offsets = np.stack([
        base_from_eef[index, :3, :3].T @ (
            np.asarray(wrist_geometry[index].center_base, dtype=np.float64)
            - base_from_eef[index, :3, 3]
        )
        for index in candidates
    ]) if candidates else np.empty((0, 3), dtype=np.float64)

    use_contact_anchor = contact_offset is not None
    if use_contact_anchor:
        offset = np.asarray(contact_offset, dtype=np.float64)
        inliers = list(contact_report[
            "wrist_mask_reprojection_inlier_indices"
        ])
        inlier_rows = np.empty(0, dtype=np.int64)
        residual_p95 = float(contact_report["fixed_center_spread_p95_m"])
        validation_uncertainty = float(
            contact_report["validation_uncertainty_p95_m"]
        )
        report["held_wrist_inlier_indices"] = inliers
        report["held_wrist_inlier_fraction"] = round(
            len(inliers) / max(
                len(contact_report["wrist_mask_candidate_indices"]), 1
            ), 4,
        )
        report["geometry_anchor_mode"] = (
            "pregrasp_fixed_rgbd_contact_plus_wrist_mask_reprojection"
        )
        if len(offsets):
            depth_residuals = np.linalg.norm(offsets - offset, axis=1)
            report["held_wrist_depth_disagreement_m"] = {
                str(index): round(float(residual), 5)
                for index, residual in zip(candidates, depth_residuals)
            }
            report["held_wrist_depth_used_for_geometry"] = False
    else:
        # The authoritative exception above is deliberately scoped to the
        # fixed-contact + 8 px mask-reprojection path.  It must never unlock
        # the weaker wrist-depth self-consensus fallback.
        if not strict_pregrasp_identity:
            report.update({
                "reason": "pregrasp_fixed_wrist_target_identity_not_verified",
                "pregrasp_cross_view_overlap_frames": int(
                    pregrasp.get("overlap_frames") or 0
                ),
                "pregrasp_cross_view_error_p90_m": (
                    round(pregrasp_p90, 5)
                    if math.isfinite(pregrasp_p90) else None
                ),
                "authoritative_reprojection_attempted": True,
                "authoritative_reprojection_passed": False,
            })
            return result, report
        if (
            len(candidates) < max(3, int(minimum_wrist_anchors))
            or max(candidates, default=0) - min(candidates, default=0) < 4
        ):
            report["reason"] = "held_direct_wrist_metric_anchors_insufficient"
            return result, report
        offset = np.median(offsets, axis=0)
        residuals = np.linalg.norm(offsets - offset, axis=1)
        keep = residuals <= float(maximum_error_m)
        report["held_wrist_candidate_offset_residuals_m"] = {
            str(index): round(float(residual), 5)
            for index, residual in zip(candidates, residuals)
        }
        minimum_inliers = max(
            int(minimum_wrist_anchors),
            int(math.ceil(float(minimum_inlier_fraction) * len(candidates))),
        )
        if int(keep.sum()) >= minimum_inliers:
            offset = np.median(offsets[keep], axis=0)
            residuals = np.linalg.norm(offsets - offset, axis=1)
            keep = residuals <= float(maximum_error_m)
        inlier_rows = np.flatnonzero(keep)
        inliers = [candidates[int(row)] for row in inlier_rows]
        report["held_wrist_inlier_indices"] = inliers
        report["held_wrist_inlier_fraction"] = round(
            len(inliers) / max(len(candidates), 1), 4
        )
        if (
            len(inliers) < minimum_inliers
            or max(inliers, default=0) - min(inliers, default=0) < 3
        ):
            report["reason"] = "held_wrist_object_to_eef_consensus_insufficient"
            return result, report
        offset = np.median(offsets[inlier_rows], axis=0)
        inlier_residuals = np.linalg.norm(offsets[inlier_rows] - offset, axis=1)
        residual_p95 = float(np.percentile(inlier_residuals, 95))
        validation_uncertainty = max(0.005, pregrasp_p90, residual_p95)
        report["geometry_anchor_mode"] = "held_wrist_rgbd_rigid_consensus"

    offset_norm = float(np.linalg.norm(offset))
    object_to_tcp_offset = _object_to_tcp_offsets(offset)
    object_to_tcp_offset_norm = float(np.linalg.norm(object_to_tcp_offset))
    report.update({
        "pregrasp_cross_view_overlap_frames": int(
            pregrasp.get("overlap_frames") or 0
        ),
        "pregrasp_cross_view_error_p90_m": (
            round(pregrasp_p90, 5)
            if math.isfinite(pregrasp_p90) else None
        ),
        "object_to_eef_offset_m": offset.tolist(),
        "object_to_eef_offset_norm_m": round(offset_norm, 5),
        "tcp_from_eef_m": _DROID_TCP_FROM_GRIPPER_M.tolist(),
        "object_to_tcp_offset_m": object_to_tcp_offset.tolist(),
        "object_to_tcp_offset_norm_m": round(object_to_tcp_offset_norm, 5),
        "object_to_eef_offset_residual_p95_m": round(residual_p95, 5),
        "validation_uncertainty_p95_m": round(validation_uncertainty, 5),
        "maximum_error_m": float(maximum_error_m),
        "maximum_object_to_tcp_offset_m": float(
            maximum_object_to_tcp_offset_m
        ),
    })
    if residual_p95 > float(maximum_error_m):
        report["reason"] = "held_wrist_object_to_eef_residual_high"
        return result, report
    if object_to_tcp_offset_norm > float(maximum_object_to_tcp_offset_m):
        report["reason"] = "held_wrist_object_to_tcp_offset_implausible"
        return result, report
    if validation_uncertainty > float(maximum_error_m):
        report["reason"] = "wrist_carry_validation_uncertainty_high"
        return result, report

    extent_indices = (
        contact_report.get("fixed_inlier_indices", ())
        if use_contact_anchor else inliers
    )
    extent_timeline = result if use_contact_anchor else wrist_geometry
    extents_rows = [
        np.asarray(extent_timeline[index].extents_m, dtype=np.float64)
        for index in extent_indices
        if extent_timeline[index].extents_m is not None
        and np.isfinite(extent_timeline[index].extents_m).all()
    ]
    extents = np.median(np.stack(extents_rows), axis=0) if extents_rows else None
    confidence_rows = [
        float(extent_timeline[index].confidence) for index in extent_indices
        if extent_timeline[index].valid
    ]
    confidence = float(np.median(confidence_rows)) if confidence_rows else 0.5
    inlier_set = set() if use_contact_anchor else set(inliers)
    carry_start = grasp if use_contact_anchor else min(inliers)
    inserted_direct: list[int] = []
    transition_interpolated: list[int] = []
    predicted: list[int] = []
    overwritten: list[int] = []
    pregrasp_stationary_hold: list[int] = []

    # The fixed-contact path has already established all of the following:
    # a robust stationary centre immediately before closure, a plausible
    # object-to-TCP offset, and repeated held wrist masks whose projection is
    # within 8 px.  Under DROID's single-operated-object contract the object
    # occupies that same metric point before grasp.  Complete only genuinely
    # unobserved pregrasp geometry; never overwrite a direct measurement, a
    # cross-view conflict, or any mask pixel.  This handles targets hidden by
    # the arm/container at the beginning of a fixed-camera recording without
    # weakening the 3.2 cm metric gate.
    if use_contact_anchor:
        contact_center = np.asarray(
            contact_report["fixed_center_base"], dtype=np.float64,
        )
        for index in range(grasp):
            previous = result[index]
            if (
                previous.valid
                or previous.source != "droid_gt_depth_unobserved"
            ):
                continue
            result[index] = FrameGeometry(
                frame_idx=index,
                center_base=contact_center.copy(),
                extents_m=None if extents is None else extents.copy(),
                rotation_base=None,
                confidence=float(np.clip(0.55 * confidence, 0.10, 0.70)),
                valid=True,
                source="droid_metric_pregrasp_contact_hold",
                mask_area_px=previous.mask_area_px,
                mask_aspect_ratio=previous.mask_aspect_ratio,
                quality_flags=sorted(set([
                    *(previous.quality_flags or ()),
                    "stationary_pregrasp_fixed_rgbd_contact_anchor",
                    "held_direct_wrist_sam_mask_8px_reprojection_verified",
                    "droid_single_operated_object_pregrasp_prior",
                    "mask_pixels_not_synthesized",
                ])),
                uncertainty_m=validation_uncertainty,
            )
            pregrasp_stationary_hold.append(index)

    # Before the rigid offset becomes stable, retain existing fixed geometry
    # and insert exact direct wrist RGB-D observations from the same persistent
    # track.  A one/two-frame hole bracketed by two such observations is a
    # bounded metric interpolation, not an EEF carry assumption.
    transition_wrist = (
        [] if use_contact_anchor
        else [index for index in candidates if index < carry_start]
    )
    for index in transition_wrist:
        previous = result[index]
        if previous.valid and previous.source in direct_sources:
            continue
        if previous.valid:
            overwritten.append(index)
        result[index] = wrist_geometry[index]
        inserted_direct.append(index)
    for left, right in zip(transition_wrist, transition_wrist[1:]):
        if right - left > 3:
            continue
        for index in range(left + 1, right):
            if result[index].valid:
                continue
            alpha = float(index - left) / float(right - left)
            left_item, right_item = wrist_geometry[left], wrist_geometry[right]
            center_base = (
                (1.0 - alpha) * np.asarray(left_item.center_base)
                + alpha * np.asarray(right_item.center_base)
            )
            endpoint_uncertainties = []
            for item in (left_item, right_item):
                try:
                    endpoint_uncertainties.append(float(item.uncertainty_m))
                except (TypeError, ValueError):
                    endpoint_uncertainties.append(float(maximum_error_m))
            interpolation_uncertainty = max(
                pregrasp_p90, *endpoint_uncertainties
            )
            if interpolation_uncertainty > float(maximum_error_m):
                continue
            result[index] = FrameGeometry(
                frame_idx=index,
                center_base=center_base,
                extents_m=None if extents is None else extents.copy(),
                rotation_base=None,
                confidence=float(np.clip(0.55 * confidence, 0.10, 0.70)),
                valid=True,
                source="droid_metric_wrist_transition_interpolation",
                mask_area_px=result[index].mask_area_px,
                mask_aspect_ratio=result[index].mask_aspect_ratio,
                quality_flags=sorted(set([
                    *(result[index].quality_flags or ()),
                    "same_persistent_wrist_target_track",
                    "bilateral_direct_wrist_rgbd_metric_interpolation",
                ])),
                uncertainty_m=interpolation_uncertainty,
            )
            transition_interpolated.append(index)

    for index in range(carry_start, release):
        previous = result[index]
        if previous.valid and previous.source in direct_sources:
            continue
        if previous.valid:
            overwritten.append(index)
        if index in inlier_set:
            result[index] = wrist_geometry[index]
            inserted_direct.append(index)
            continue
        center_base = (
            base_from_eef[index, :3, 3]
            + base_from_eef[index, :3, :3] @ offset
        )
        carry_quality_flags = (
            [
                "stationary_pregrasp_fixed_rgbd_contact_anchor",
                "held_direct_wrist_sam_mask_8px_reprojection_verified",
                "held_wrist_depth_not_used_for_geometry",
            ]
            if use_contact_anchor else
            [
                "pregrasp_fixed_wrist_rgbd_identity_verified",
                "held_direct_wrist_rgbd_object_to_eef_consensus",
            ]
        )
        result[index] = FrameGeometry(
            frame_idx=index,
            center_base=center_base,
            extents_m=None if extents is None else extents.copy(),
            rotation_base=None,
            confidence=float(np.clip(0.60 * confidence, 0.10, 0.75)),
            valid=True,
            source="droid_metric_wrist_rigid_carry_eef_prediction",
            mask_area_px=previous.mask_area_px,
            mask_aspect_ratio=previous.mask_aspect_ratio,
            quality_flags=sorted(set([
                *(previous.quality_flags or ()),
                *carry_quality_flags,
                "rigid_object_to_eef_transport",
            ])),
            uncertainty_m=validation_uncertainty,
        )
        predicted.append(index)
    carry_start_center = (
        base_from_eef[carry_start, :3, 3]
        + base_from_eef[carry_start, :3, :3] @ offset
    )
    terminal_index = release - 1 if open_ended_hold else release
    terminal_center = (
        base_from_eef[terminal_index, :3, 3]
        + base_from_eef[terminal_index, :3, :3] @ offset
    )
    report.update({
        "status": "passed",
        "reason": (
            "pregrasp_fixed_contact_and_wrist_mask_rigid_carry_verified"
            if use_contact_anchor else
            "pregrasp_identity_and_held_wrist_rigid_carry_verified"
        ),
        "direct_wrist_inserted_frame_indices": inserted_direct,
        "transition_interpolated_frame_indices": transition_interpolated,
        "eef_prediction_frame_indices": predicted,
        "pregrasp_stationary_hold_frame_indices": pregrasp_stationary_hold,
        "overwritten_non_direct_frame_indices": overwritten,
        "metric_geometry_inferred": bool(
            predicted or pregrasp_stationary_hold
        ),
        "carry_start_frame": int(carry_start),
        "carry_start_center_base": carry_start_center.tolist(),
        # An open-ended hold has no observed release.  Keep its terminal held
        # centre separate so no caller can mistake it for a placement point.
        "release_center_base": (
            None if open_ended_hold else terminal_center.tolist()
        ),
        "terminal_held_frame": (
            int(terminal_index) if open_ended_hold else None
        ),
        "terminal_held_center_base": (
            terminal_center.tolist() if open_ended_hold else None
        ),
        "transport_displacement_m": round(float(np.linalg.norm(
            terminal_center - carry_start_center
        )), 5),
        "complete_held_metric_timeline": bool(all(
            result[index].valid
            and result[index].center_base is not None
            and np.isfinite(result[index].center_base).all()
            for index in range(grasp, release)
        )),
        "complete_pregrasp_metric_timeline": bool(all(
            result[index].valid
            and result[index].center_base is not None
            and np.isfinite(result[index].center_base).all()
            for index in range(grasp)
        )),
    })

    # The release frame is no longer constrained to the held object-to-EEF
    # pose: the object may already be resting on a support while the gripper
    # moves away.  When the fixed camera and the calibrated wrist camera both
    # directly segment the exact same target at that timestamp, their two GT
    # depth centres form an independent endpoint measurement.  Mark it only
    # under the unchanged 3.2 cm cross-view/uncertainty gates.  This neither
    # extrapolates the carry model nor creates a mask or metric point.
    if open_ended_hold:
        report.update({
            "release_direct_fixed_wrist_error_m": None,
            "release_direct_fixed_uncertainty_m": None,
            "release_direct_wrist_uncertainty_m": None,
            "release_direct_fixed_wrist_consensus_verified": False,
            "release_endpoint_published": False,
        })
        return result, report

    fixed_release = result[release]
    wrist_release = wrist_geometry[release]
    release_cross_view_error = math.inf
    try:
        fixed_release_uncertainty = float(fixed_release.uncertainty_m)
        wrist_release_uncertainty = float(wrist_release.uncertainty_m)
    except (TypeError, ValueError):
        fixed_release_uncertainty = math.inf
        wrist_release_uncertainty = math.inf
    if (
        fixed_release.valid
        and fixed_release.source in direct_sources
        and fixed_release.center_base is not None
        and np.isfinite(fixed_release.center_base).all()
        and wrist_release.valid
        and wrist_release.source == WRIST_GEOMETRY_SOURCE
        and wrist_release.center_base is not None
        and np.isfinite(wrist_release.center_base).all()
    ):
        release_cross_view_error = float(np.linalg.norm(
            np.asarray(fixed_release.center_base, dtype=np.float64)
            - np.asarray(wrist_release.center_base, dtype=np.float64)
        ))
    release_cross_view_verified = bool(
        release_cross_view_error <= float(maximum_error_m)
        and fixed_release_uncertainty <= float(maximum_error_m)
        and wrist_release_uncertainty <= float(maximum_error_m)
    )
    report.update({
        "release_direct_fixed_wrist_error_m": (
            round(release_cross_view_error, 5)
            if math.isfinite(release_cross_view_error) else None
        ),
        "release_direct_fixed_uncertainty_m": (
            round(fixed_release_uncertainty, 5)
            if math.isfinite(fixed_release_uncertainty) else None
        ),
        "release_direct_wrist_uncertainty_m": (
            round(wrist_release_uncertainty, 5)
            if math.isfinite(wrist_release_uncertainty) else None
        ),
        "release_direct_fixed_wrist_consensus_verified": (
            release_cross_view_verified
        ),
    })
    if release_cross_view_verified:
        result[release] = replace(
            fixed_release,
            quality_flags=sorted(set([
                *(fixed_release.quality_flags or ()),
                "direct_fixed_wrist_gt_depth_release_consensus_verified",
            ])),
        )
    return result, report


def complete_droid_named_destination_endpoint_geometry(
    geometry: Sequence[FrameGeometry],
    *,
    release_frame: Optional[int],
    release_center_base: Optional[Sequence[float]],
    validation_uncertainty_m: Optional[float],
    destination_report: Mapping[str, Any],
    maximum_error_m: float = 0.032,
) -> tuple[list[FrameGeometry], dict[str, Any]]:
    """Fill missing post-release geometry at a verified named destination."""

    result = list(geometry)
    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "droid_metric_named_destination_endpoint_hold_v1",
        "release_frame": release_frame,
        "filled_frame_indices": [],
        "mask_pixels_synthesized": False,
        "metric_geometry_inferred": False,
        "maximum_error_m": float(maximum_error_m),
    }
    relation = str(destination_report.get("relation") or "").lower()
    destination_label = str(
        destination_report.get("matched_destination_label") or ""
    ).lower()
    container_destination = bool(
        relation == "in"
        and any(hint in destination_label for hint in (
            "bowl", "cup", "mug", "pot", "pan", "box", "basket",
            "bin", "tray", "container", "sink", "basin", "drawer",
            "dishwasher",
        ))
    )
    support_destination = bool(
        relation == "on"
        and any(hint in destination_label for hint in (
            "table", "tabletop", "counter", "countertop", "desk",
            "stove", "workbench", "shelf", "rack", "board", "plate",
            "tray", "surface",
        ))
    )
    if (
        destination_report.get("status") != "passed"
        or not (container_destination or support_destination)
    ):
        report["reason"] = "named_destination_metric_contract_not_passed"
        return result, report
    if release_frame is None or not (0 <= int(release_frame) < len(result)):
        report["reason"] = "release_frame_missing_or_invalid"
        return result, report
    center = np.asarray(release_center_base, dtype=np.float64).reshape(-1)
    try:
        uncertainty = float(validation_uncertainty_m)
        gap = float(
            destination_report.get("endpoint_to_destination_obb_gap_m")
        )
    except (TypeError, ValueError):
        uncertainty, gap = math.inf, math.inf
    if (
        center.shape != (3,)
        or not np.isfinite(center).all()
        or not math.isfinite(uncertainty)
        or uncertainty > float(maximum_error_m)
        or not math.isfinite(gap)
        or gap > float(maximum_error_m)
    ):
        report.update({
            "reason": "named_destination_endpoint_uncertainty_high",
            "validation_uncertainty_m": (
                round(uncertainty, 5) if math.isfinite(uncertainty) else None
            ),
            "endpoint_to_destination_obb_gap_m": (
                round(gap, 5) if math.isfinite(gap) else None
            ),
        })
        return result, report
    valid_confidence = [
        item.confidence for item in result if item.valid
    ]
    confidence = float(np.median(valid_confidence)) if valid_confidence else 0.5
    extents_rows = [
        np.asarray(item.extents_m, dtype=np.float64)
        for item in result
        if item.valid and item.extents_m is not None
        and np.isfinite(item.extents_m).all()
    ]
    extents = np.median(np.stack(extents_rows), axis=0) if extents_rows else None
    filled = []
    for index in range(int(release_frame), len(result)):
        if result[index].valid and result[index].center_base is not None:
            continue
        previous = result[index]
        result[index] = FrameGeometry(
            frame_idx=index,
            center_base=center.copy(),
            extents_m=None if extents is None else extents.copy(),
            rotation_base=None,
            confidence=float(np.clip(0.55 * confidence, 0.10, 0.70)),
            valid=True,
            source="droid_metric_named_destination_endpoint_hold",
            mask_area_px=previous.mask_area_px,
            mask_aspect_ratio=previous.mask_aspect_ratio,
            quality_flags=sorted(set([
                *(previous.quality_flags or ()),
                "held_wrist_rigid_carry_endpoint",
                "explicit_named_destination_relation",
                "destination_direct_gt_depth_obb_verified",
                (
                    "named_container_destination"
                    if container_destination else
                    "named_support_surface_destination"
                ),
            ])),
            uncertainty_m=uncertainty,
        )
        filled.append(index)
    report.update({
        "status": "passed" if filled else "validated_no_fill",
        "reason": (
            "named_destination_endpoint_geometry_completed"
            if filled else "named_destination_endpoint_already_complete"
        ),
        "filled_frame_indices": filled,
        "metric_geometry_inferred": bool(filled),
        "release_center_base": center.tolist(),
        "validation_uncertainty_m": round(uncertainty, 5),
        "endpoint_to_destination_obb_gap_m": round(gap, 5),
        "destination_instance_id": destination_report.get(
            "matched_destination_instance_id"
        ),
        "complete_postrelease_metric_timeline": bool(all(
            item.valid and item.center_base is not None
            and np.isfinite(item.center_base).all()
            for item in result[int(release_frame):]
        )),
    })
    return result, report


def complete_droid_bracketed_release_transition_geometry(
    geometry: Sequence[FrameGeometry],
    *,
    release_frame: Optional[int],
    next_grasp_frame: Optional[int] = None,
    maximum_gap_frames: int = 4,
    maximum_error_m: float = 0.032,
) -> tuple[list[FrameGeometry], dict[str, Any]]:
    """Fill one short release-occlusion gap between metric observations.

    This is deliberately narrower than an endpoint hold.  The left endpoint
    must be a direct fixed-view or validated wrist RGB-D observation, the
    right endpoint must be fixed-view GT RGB-D, and their centres/extents must
    agree within the metric error budget.  No gap crossing a later gripper
    closure is eligible.  The function creates no mask pixels.
    """

    result = list(geometry)
    report: dict[str, Any] = {
        "status": "not_applied",
        "policy": "droid_bracketed_release_transition_geometry_v1",
        "release_frame": release_frame,
        "next_grasp_frame": next_grasp_frame,
        "maximum_gap_frames": int(maximum_gap_frames),
        "maximum_error_m": float(maximum_error_m),
        "filled_frame_indices": [],
        "mask_pixels_synthesized": False,
        "metric_geometry_inferred": False,
    }
    if release_frame is None:
        report["reason"] = "release_frame_missing"
        return result, report
    release = int(release_frame)
    if not (1 <= release < len(result)):
        report["reason"] = "release_frame_out_of_range"
        return result, report
    if result[release].valid:
        report.update({
            "status": "validated_no_fill",
            "reason": "release_geometry_already_available",
        })
        return result, report

    left = release - 1
    right = next((
        index for index in range(
            release + 1,
            min(len(result), release + int(maximum_gap_frames) + 1),
        )
        if result[index].valid
    ), None)
    if right is None:
        report["reason"] = "bounded_postrelease_metric_anchor_missing"
        return result, report
    if any(result[index].valid for index in range(release, right)):
        report["reason"] = "release_gap_not_contiguous"
        return result, report
    if next_grasp_frame is not None and int(next_grasp_frame) <= right:
        report["reason"] = "release_gap_crosses_next_grasp"
        return result, report

    fixed_sources = {
        "droid_gt_depth_fused_fixed_views",
        "droid_gt_depth_single_fixed_view",
    }
    left_sources = {*fixed_sources, WRIST_GEOMETRY_SOURCE}
    left_item, right_item = result[left], result[right]
    if (
        not left_item.valid
        or left_item.source not in left_sources
        or right_item.source not in fixed_sources
        or left_item.center_base is None
        or right_item.center_base is None
    ):
        report["reason"] = "release_anchor_provenance_invalid"
        return result, report
    left_center = np.asarray(left_item.center_base, dtype=np.float64)
    right_center = np.asarray(right_item.center_base, dtype=np.float64)
    if (
        left_center.shape != (3,)
        or right_center.shape != (3,)
        or not np.isfinite(left_center).all()
        or not np.isfinite(right_center).all()
    ):
        report["reason"] = "release_anchor_center_invalid"
        return result, report
    center_disagreement = float(np.linalg.norm(right_center - left_center))

    extent_disagreement = 0.0
    interpolate_extents = False
    left_extents = right_extents = None
    if left_item.extents_m is not None and right_item.extents_m is not None:
        left_extents = np.asarray(left_item.extents_m, dtype=np.float64)
        right_extents = np.asarray(right_item.extents_m, dtype=np.float64)
        if (
            left_extents.shape == (3,)
            and right_extents.shape == (3,)
            and np.isfinite(left_extents).all()
            and np.isfinite(right_extents).all()
        ):
            extent_disagreement = float(np.max(np.abs(
                right_extents - left_extents
            )))
            interpolate_extents = True
    uncertainties = []
    for item in (left_item, right_item):
        try:
            value = float(item.uncertainty_m)
        except (TypeError, ValueError):
            value = math.inf
        uncertainties.append(value)
    uncertainty = max(center_disagreement, extent_disagreement, *uncertainties)
    report.update({
        "left_anchor_frame": left,
        "right_anchor_frame": right,
        "left_anchor_source": left_item.source,
        "right_anchor_source": right_item.source,
        "center_disagreement_m": round(center_disagreement, 5),
        "extent_disagreement_m": round(extent_disagreement, 5),
        "validation_uncertainty_m": (
            round(uncertainty, 5) if math.isfinite(uncertainty) else None
        ),
    })
    if not math.isfinite(uncertainty) or uncertainty > float(maximum_error_m):
        report["reason"] = "release_anchor_metric_disagreement"
        return result, report

    filled = []
    for index in range(release, right):
        alpha = float(index - left) / float(right - left)
        extents = (
            (1.0 - alpha) * left_extents + alpha * right_extents
            if interpolate_extents else None
        )
        previous = result[index]
        result[index] = FrameGeometry(
            frame_idx=index,
            center_base=(1.0 - alpha) * left_center + alpha * right_center,
            extents_m=extents,
            rotation_base=None,
            confidence=float(np.clip(
                0.50 * min(left_item.confidence, right_item.confidence),
                0.10, 0.65,
            )),
            valid=True,
            source="droid_metric_bracketed_release_transition",
            mask_area_px=previous.mask_area_px,
            mask_aspect_ratio=previous.mask_aspect_ratio,
            quality_flags=sorted(set([
                *(previous.quality_flags or ()),
                "release_occlusion_gap",
                "bilateral_metric_anchor_interpolation",
                "right_anchor_direct_fixed_gt_depth",
            ])),
            uncertainty_m=uncertainty,
        )
        filled.append(index)
    report.update({
        "status": "passed",
        "reason": "short_release_occlusion_bracketed_by_metric_anchors",
        "filled_frame_indices": filled,
        "metric_geometry_inferred": bool(filled),
    })
    return result, report
