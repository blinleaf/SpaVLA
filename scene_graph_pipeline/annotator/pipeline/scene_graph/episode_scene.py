"""Shared aligned 3D scene estimation for scene-graph visualizations.

This module contains model/pipeline work shared by the dynamic and static
scene-graph entry points.  Keeping it outside ``annotator.tests`` prevents
production utilities from depending on executable visualization scripts.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from annotator.pipeline.calibration.camera_calibrator import CameraCalibrator
from annotator.pipeline.calibration.eef_tracker import EEFTracker, EEFTrackResult
from annotator.pipeline.metric_3d.depth_corrector import Alignment3DResult, DepthCorrector
from annotator.pipeline.metric_3d.focal_estimator import (
    DATASET_FOCAL_TABLE,
    bridge_intrinsics_for_image,
)
from annotator.pipeline.metric_3d.gripper_consensus import (
    GripperConsensusCalibrator,
    MetricCalibrationResult,
)
from annotator.pipeline.metric_3d.geometry import unproject_pixels_to_cam
from annotator.pipeline.metric_3d.metric_estimator import MetricEstimator
from annotator.utils.object_list import (
    is_concave_surface_name,
    match_support_surface_label,
)


def _predict_anchor_camera_depths(calibration, reference_positions):
    """Derive metric camera-z from a trusted 2-D PnP extrinsic fit."""
    positions = np.asarray(reference_positions, dtype=np.float64)
    predicted = np.full(len(positions), np.nan, dtype=np.float64)
    quality = getattr(calibration, "quality_report", None)
    if quality is None or not bool(getattr(
        quality, "publishable", getattr(quality, "trusted", False),
    )):
        return predicted
    rotation = np.asarray(calibration.rotation, dtype=np.float64)
    translation = np.asarray(calibration.translation, dtype=np.float64)
    camera_points = (rotation.T @ (positions - translation).T).T
    predicted[:] = camera_points[:, 2]
    predicted[~np.isfinite(predicted) | (predicted <= 0.0)] = np.nan
    return predicted


def per_frame_center_base(mask, depth_metric, intrinsics, alignment):
    """Back-project a mask to a robust base-frame 3D center.

    Taking a mean image coordinate and an unrelated median depth does not in
    general produce the median 3D point. We instead back-project every valid
    interior sample and take the component-wise median in camera coordinates.
    """
    object_mask = np.asarray(mask).astype(bool)
    if object_mask.sum() < 10 or depth_metric is None:
        return None
    if object_mask.shape[:2] != np.asarray(depth_metric).shape[:2]:
        return None
    ys, xs = np.where(object_mask)
    depths = np.asarray(depth_metric)[ys, xs]
    valid = np.isfinite(depths) & (depths > 0.01) & (depths < 10.0)
    if not valid.any():
        return None

    z = depths[valid].astype(np.float64)
    points = unproject_pixels_to_cam(
        xs[valid].astype(np.float64),
        ys[valid].astype(np.float64),
        z,
        intrinsics,
        depth_scale=float(getattr(alignment, "scale", 1.0)),
        depth_bias=float(getattr(alignment, "depth_bias", 0.0)),
    )
    valid_points = np.isfinite(points).all(axis=1) & (points[:, 2] > 0.01)
    if not valid_points.any():
        return None
    point_camera = np.median(points[valid_points], axis=0)
    return alignment.R_cb @ point_camera + alignment.t_cb


def stabilize_temporal_depths(
    depth_maps: Sequence[Optional[np.ndarray]],
    *,
    minimum_frames: int = 4,
    minimum_stable_pixels: int = 512,
    maximum_scale_correction: float = 0.25,
    maximum_interpolation_gap: int = 3,
) -> Tuple[List[Optional[np.ndarray]], np.ndarray, Dict[str, Any]]:
    """Remove frame-wise global depth drift using the static scene majority.

    DA3 is allowed to be noisy on an individual frame.  For a fixed external
    camera, however, most pixels belong to static scene structure throughout an
    episode.  We use that majority as an independent temporal reference and
    robustly estimate one multiplicative correction per frame.  Moving robots,
    manipulated objects and occlusions are rejected by the temporal-MAD mask.

    The correction is deliberately conservative: it is applied only when a
    sizeable static support set remains and the corrected frame agrees with the
    temporal reference in both absolute and relative depth.  A moving camera or
    a scene cut therefore leaves the native metric depth untouched.
    """
    outputs: List[Optional[np.ndarray]] = [
        None if value is None else np.asarray(value, dtype=np.float32).copy()
        for value in depth_maps
    ]
    factors = np.ones(len(outputs), dtype=np.float64)
    valid_rows = [
        index for index, value in enumerate(outputs)
        if value is not None and value.ndim == 2
    ]
    diagnostics: Dict[str, Any] = {
        "version": "static_majority_scale_v2",
        "status": "insufficient_frames",
        "valid_frames": len(valid_rows),
        "accepted_frames": 0,
        "direct_accepted_frames": 0,
        "interpolated_frames": 0,
        "stable_pixels": 0,
        "stable_pixel_ratio": 0.0,
        "scale_factors": factors.tolist(),
        "residual_median_m": [],
        "residual_p95_m": [],
    }
    if len(valid_rows) < minimum_frames:
        return outputs, factors, diagnostics

    shapes = {outputs[index].shape for index in valid_rows}
    if len(shapes) != 1:
        diagnostics["status"] = "shape_mismatch"
        return outputs, factors, diagnostics

    stack = np.stack([
        np.where(
            np.isfinite(outputs[index])
            & (outputs[index] > 0.01)
            & (outputs[index] < 10.0),
            outputs[index],
            np.nan,
        )
        for index in valid_rows
    ]).astype(np.float64)

    # A coarse robust normalization prevents global scale jitter from being
    # mistaken for per-pixel scene motion by the temporal-MAD selector.
    frame_medians = np.nanmedian(stack.reshape(len(stack), -1), axis=1)
    finite_medians = np.isfinite(frame_medians) & (frame_medians > 0.01)
    if int(finite_medians.sum()) < minimum_frames:
        diagnostics["status"] = "insufficient_valid_depth"
        return outputs, factors, diagnostics
    target_median = float(np.median(frame_medians[finite_medians]))
    coarse = np.ones(len(stack), dtype=np.float64)
    coarse[finite_medians] = target_median / frame_medians[finite_medians]
    scale_lo = 1.0 - maximum_scale_correction
    scale_hi = 1.0 / scale_lo
    coarse = np.clip(coarse, scale_lo, scale_hi)
    normalized = stack * coarse[:, None, None]

    with np.errstate(all="ignore"):
        reference = np.nanmedian(normalized, axis=0)
        valid_counts = np.sum(np.isfinite(normalized), axis=0)
        temporal_mad = np.nanmedian(
            np.abs(normalized - reference[None, ...]), axis=0,
        )
    required_count = max(3, int(np.ceil(0.60 * len(stack))))
    stable = (
        np.isfinite(reference)
        & (reference > 0.01)
        & (reference < 10.0)
        & (valid_counts >= required_count)
        & np.isfinite(temporal_mad)
        & (temporal_mad <= (0.02 + 0.035 * reference))
    )
    stable_count = int(stable.sum())
    stable_ratio = stable_count / max(int(np.isfinite(reference).sum()), 1)
    diagnostics["stable_pixels"] = stable_count
    diagnostics["stable_pixel_ratio"] = round(float(stable_ratio), 6)
    if stable_count < minimum_stable_pixels or stable_ratio < 0.10:
        diagnostics["status"] = "insufficient_static_support"
        return outputs, factors, diagnostics

    residual_medians: List[Optional[float]] = [None] * len(outputs)
    residual_p95s: List[Optional[float]] = [None] * len(outputs)
    accepted = 0
    for stack_index, frame_index in enumerate(valid_rows):
        current = stack[stack_index]
        support = stable & np.isfinite(current)
        if int(support.sum()) < minimum_stable_pixels:
            continue
        current_values = current[support]
        reference_values = reference[support]
        ratios = reference_values / current_values
        ratios = ratios[np.isfinite(ratios) & (ratios > 0.0)]
        if len(ratios) < minimum_stable_pixels:
            continue

        # One refinement around the coarse estimate.  The log-domain median is
        # insensitive to foreground depths and treats reciprocal errors evenly.
        factor = float(np.exp(np.median(np.log(ratios))))
        if not scale_lo <= factor <= scale_hi:
            continue
        residual = np.abs(factor * current_values - reference_values)
        relative = residual / np.maximum(reference_values, 0.10)
        residual_median = float(np.median(residual))
        residual_p95 = float(np.percentile(residual, 95))
        relative_p95 = float(np.percentile(relative, 95))
        # Absolute and relative gates make this a fixed-camera test as well as
        # a denoiser.  Rejected frames keep their original metric prediction.
        if residual_median > 0.03 or (
            residual_p95 > 0.10 and relative_p95 > 0.10
        ):
            continue
        factors[frame_index] = factor
        outputs[frame_index] = (
            np.asarray(outputs[frame_index], dtype=np.float32) * factor
        ).astype(np.float32, copy=False)
        residual_medians[frame_index] = residual_median
        residual_p95s[frame_index] = residual_p95
        accepted += 1

    required_accepted = max(
        minimum_frames, int(np.ceil(0.80 * len(valid_rows))),
    )
    accepted_indices = [
        frame_index for frame_index in valid_rows
        if residual_medians[frame_index] is not None
    ]
    minimum_partial = max(
        minimum_frames, int(np.ceil(0.50 * len(valid_rows))),
    )
    interpolated_indices: List[int] = []
    if accepted >= minimum_partial:
        direct_factors = factors.copy()
        for frame_index in valid_rows:
            if frame_index in accepted_indices:
                continue
            nearest = min(
                accepted_indices,
                key=lambda value: abs(value - frame_index),
            )
            if abs(nearest - frame_index) > max(1, int(maximum_interpolation_gap)):
                continue
            before = [value for value in accepted_indices if value < frame_index]
            after = [value for value in accepted_indices if value > frame_index]
            if before and after:
                left, right = max(before), min(after)
                alpha = (frame_index - left) / max(right - left, 1)
                factor = float(np.exp(
                    (1.0 - alpha) * np.log(direct_factors[left])
                    + alpha * np.log(direct_factors[right])
                ))
            else:
                factor = float(direct_factors[nearest])
            factors[frame_index] = float(np.clip(factor, scale_lo, scale_hi))
            interpolated_indices.append(frame_index)
        # Rebuild from native maps so directly accepted frames are not scaled
        # twice, then apply only evidence-backed or short-gap factors.
        outputs = [
            None if value is None else np.asarray(value, dtype=np.float32).copy()
            for value in depth_maps
        ]
        for frame_index in accepted_indices + interpolated_indices:
            outputs[frame_index] = (
                np.asarray(outputs[frame_index], dtype=np.float32)
                * float(factors[frame_index])
            ).astype(np.float32, copy=False)
    diagnostics.update({
        "status": (
            "applied" if accepted >= required_accepted
            else "partial_applied" if accepted >= minimum_partial
            else "not_applied"
        ),
        "accepted_frames": accepted,
        "direct_accepted_frames": accepted,
        "interpolated_frames": len(interpolated_indices),
        "interpolated_frame_indices": interpolated_indices,
        "scale_factors": [round(float(value), 6) for value in factors],
        "residual_median_m": [
            None if value is None else round(float(value), 6)
            for value in residual_medians
        ],
        "residual_p95_m": [
            None if value is None else round(float(value), 6)
            for value in residual_p95s
        ],
    })
    if accepted < minimum_partial:
        # Too little direct evidence remains unsafe; isolated accepted frames
        # cannot change an otherwise native episode.
        outputs = [
            None if value is None else np.asarray(value, dtype=np.float32).copy()
            for value in depth_maps
        ]
        factors[:] = 1.0
        diagnostics["accepted_frames"] = 0
        diagnostics["direct_accepted_frames"] = 0
        diagnostics["scale_factors"] = factors.tolist()
    return outputs, factors, diagnostics


def track_episode_eef(
    logger,
    config,
    gsam2_client,
    cotracker_client,
    camera: str,
    images_np: Sequence[np.ndarray],
    eef_positions: np.ndarray,
) -> EEFTrackResult:
    """Track EEF once so calibration and temporal analysis share its masks."""
    dataset_name = getattr(
        getattr(config, "dataset", None), "name", "bridge",
    )
    config.calibration.eef_prompt = (
        config.calibration.eef_prompts_by_dataset.get(
            dataset_name, config.calibration.eef_prompt,
        )
    )
    eef_tracker = EEFTracker(
        config.calibration, gsam2_client, cotracker_client, logger,
    )
    return eef_tracker.track_camera(
        camera,
        images_np,
        eef_positions=eef_positions,
        use_multi_point=True,
    )


def estimate_aligned_scene(
    logger,
    config,
    gsam2_client,
    cotracker_client,
    depth_client,
    camera: str,
    images: Sequence,
    images_np: Sequence[np.ndarray],
    seed_image,
    seed_idx: int,
    seed_objects: dict,
    eef_positions: np.ndarray,
    eef_quaternions: np.ndarray,
    gripper_states: np.ndarray,
    image_height: int,
    image_width: int,
    support_surface_name: Optional[str],
    compute_frame_depths: bool = True,
    return_auxiliary: bool = False,
    eef_track_result: Optional[EEFTrackResult] = None,
):
    """Estimate calibration, base-frame OBBs, and optional per-frame depths.

    Returns ``(object_metrics, alignment, K, per_frame_depth)``. When
    ``return_auxiliary`` is true, an additional dictionary containing EEF masks
    and visibility is appended. Calibration
    failure is represented as ``({}, None, None, None)`` so batch visualization
    callers can skip the episode without terminating the entire run.
    """
    dataset_name = getattr(getattr(config, "dataset", None), "name", "bridge")
    track_result = eef_track_result or track_episode_eef(
        logger,
        config,
        gsam2_client,
        cotracker_client,
        camera,
        images_np,
        eef_positions,
    )
    auxiliary = {
        "eef_masks": track_result.masks,
        "eef_visibility": track_result.visibility,
        "eef_points_2d": track_result.points_2d,
    }

    bridge_info = DATASET_FOCAL_TABLE.get(dataset_name, {})
    intrinsics_fixed = None
    intrinsics_source = "camera_calibrator_estimated"
    if dataset_name == "bridge":
        intrinsics_fixed, intrinsics_source = bridge_intrinsics_for_image(
            image_width,
            image_height,
            profile=str(getattr(
                config.calibration,
                "metric_intrinsics_profile",
                "legacy_d435",
            )),
        )
    elif bridge_info and image_width == 256 and image_height == 256:
        intrinsics_fixed = np.array([
            [
                bridge_info["fx_256"], 0,
                bridge_info.get("cx_256", image_width / 2),
            ],
            [
                0, bridge_info["fy_256"],
                bridge_info.get("cy_256", image_height / 2),
            ],
            [0, 0, 1],
        ], dtype=np.float64)
        intrinsics_source = (
            f"dataset_focal_table:{dataset_name}:"
            f"{bridge_info.get('profile', 'default')}:"
            f"{bridge_info.get('camera', 'unknown')}"
        )

    points_for_calibration = (
        track_result.anchor_points_2d
        if track_result.anchor_points_2d is not None
        else track_result.points_2d
    )
    valid_for_calibration = (
        track_result.anchor_visibility
        if track_result.anchor_visibility is not None
        else track_result.visibility
    )
    # A coherent dual-tip track is preferable, but it is not allowed to hide a
    # denser stream of independently validated per-frame mask anchors.  Use the
    # fused single-anchor stream when the primary dual anchor is too sparse for
    # calibration and fusion recovered enough observations.
    if track_result.anchor_points_2d is not None:
        primary_count = int(np.asarray(
            track_result.anchor_visibility, dtype=bool,
        )[:, 0].sum())
        fused_count = int(np.asarray(track_result.visibility, dtype=bool).sum())
        minimum = int(getattr(
            config.calibration, "calibration_min_valid_frames", 10,
        ))
        if fused_count >= max(6, minimum) and (
            primary_count < minimum or fused_count >= primary_count + 5
        ):
            logger.info(
                "  Calibration anchor fallback: fused mask/flow %d frames "
                "replaces sparse dual primary %d frames",
                fused_count,
                primary_count,
            )
            points_for_calibration = track_result.points_2d
            valid_for_calibration = track_result.visibility
    depth_corrector = DepthCorrector(depth_client, logger)
    intrinsics_for_depth = (
        intrinsics_fixed
        if intrinsics_fixed is not None
        else np.array([
            [150.0, 0.0, image_width / 2],
            [0.0, 150.0, image_height / 2],
            [0.0, 0.0, 1.0],
        ])
    )
    try:
        depth_corrector.prefetch_depths(list(images), batch_size=4)
    except Exception as exc:
        logger.warning(
            "  batched DA3 prefetch incomplete; individual misses will be "
            "retried: %s", exc,
        )
    per_frame_depth = [None] * len(images)
    native_depths = [None] * len(images)
    native_confidences = [None] * len(images)
    for frame_idx, image in enumerate(images):
        try:
            depth_result = depth_corrector.correct_depth(
                image,
                intrinsics_for_depth,
                camera,
                return_intermediates=True,
                frame_idx=frame_idx,
            )
            per_frame_depth[frame_idx] = (
                depth_result.depth_metric
                if depth_result.depth_metric is not None
                else depth_result.depth_corrected
            )
            native_depths[frame_idx] = (
                depth_result.depth_metric_highres
                if depth_result.depth_metric_highres is not None
                else depth_result.depth_metric
            )
            native_confidences[frame_idx] = (
                depth_result.confidence_highres
                if depth_result.confidence_highres is not None
                else depth_result.confidence
            )
        except Exception as exc:
            logger.warning("  frame %d depth failed: %s", frame_idx, exc)

    per_frame_depth, temporal_depth_factors, depth_stabilization = (
        stabilize_temporal_depths(per_frame_depth)
    )
    if depth_stabilization.get("status") in {"applied", "partial_applied"}:
        for frame_idx, factor in enumerate(temporal_depth_factors):
            if native_depths[frame_idx] is not None:
                native_depths[frame_idx] = (
                    np.asarray(native_depths[frame_idx], dtype=np.float32)
                    * float(factor)
                ).astype(np.float32, copy=False)
        logger.info(
            "  temporal depth stabilization: %d/%d frames, "
            "scale range %.3f..%.3f",
            depth_stabilization["accepted_frames"],
            depth_stabilization["valid_frames"],
            float(np.min(temporal_depth_factors)),
            float(np.max(temporal_depth_factors)),
        )
    else:
        logger.info(
            "  temporal depth stabilization skipped: %s",
            depth_stabilization.get("status"),
        )
    auxiliary["depth_temporal_stabilization"] = depth_stabilization
    depth_metric = per_frame_depth[seed_idx]
    if depth_metric is None:
        logger.warning("  seed-frame metric depth unavailable")
        result = ({}, None, None, None)
        return result + (auxiliary,) if return_auxiliary else result

    semantic_labels = {
        key: str(data.get("label", key))
        for key, data in seed_objects.items()
    }
    support_label = match_support_surface_label(
        support_surface_name, semantic_labels.values(),
    )
    support_key = next(
        (
            key for key, label in semantic_labels.items()
            if support_label is not None and label == support_label
        ),
        None,
    )
    tabletop_key = next(
        (
            key for key, label in semantic_labels.items()
            if label.strip().lower() == "tabletop"
        ),
        None,
    )
    if support_key is not None and not is_concave_surface_name(support_label):
        table_mask = seed_objects[support_key]["mask"]
    elif tabletop_key is not None:
        table_mask = seed_objects[tabletop_key]["mask"]
    else:
        table_mask = None

    calibrator = CameraCalibrator(config.calibration, logger)
    try:
        calibration = calibrator.calibrate(
            points_2d=points_for_calibration,
            eef_positions=eef_positions,
            eef_quaternions=eef_quaternions,
            valid_mask=valid_for_calibration,
            image_shape=(image_height, image_width),
            fixed_intrinsics=intrinsics_fixed,
            # Camera extrinsics are a 2D calibration.  Metric scale is fitted
            # separately below from true per-frame depth observations.
            depth_map=None,
            table_mask=None,
            gripper_masks=track_result.masks,
            gripper_states=gripper_states,
            anchor_names=track_result.anchor_names,
        )
    except Exception as exc:
        logger.warning("  alignment calibration failed: %s", exc)
        result = ({}, None, None, None)
        return result + (auxiliary,) if return_auxiliary else result

    intrinsics = calibration.intrinsics
    alignment = Alignment3DResult.from_calibration(
        calibration,
        fallback_source=(
            "invalid_calibration_no_pnp"
            if calibration.quality_report.approximate else None
        ),
    )
    reference_positions = np.asarray(eef_positions, dtype=np.float64)
    if calibration.eef_visible_anchor_3d is not None:
        visible_anchor_3d = np.asarray(
            calibration.eef_visible_anchor_3d, dtype=np.float64,
        )
        if visible_anchor_3d.ndim == 3 and visible_anchor_3d.shape[1] > 0:
            reference_positions = visible_anchor_3d[:, 0, :]
    metric_calibrator = GripperConsensusCalibrator(
        config.calibration,
        dataset_name=dataset_name,
        logger=logger,
    )
    predicted_camera_depths = _predict_anchor_camera_depths(
        calibration, reference_positions,
    )
    try:
        metric_calibration = metric_calibrator.calibrate(
            depth_maps=native_depths,
            confidence_maps=native_confidences,
            eef_reference_positions=reference_positions,
            eef_points_2d=points_for_calibration,
            eef_visibility=valid_for_calibration,
            eef_masks=track_result.masks,
            intrinsics=calibration.intrinsics,
            image_shape=(image_height, image_width),
            gripper_openings=gripper_states,
            eef_predicted_camera_depths=predicted_camera_depths,
            intrinsics_source=intrinsics_source,
        )
    except Exception as exc:
        logger.exception("  metric scale consensus failed: %s", exc)
        metric_calibration = MetricCalibrationResult(
            status="failed",
            rejection_reason=f"{type(exc).__name__}:{exc}",
        )
    alignment.scale = float(metric_calibration.applied_scale)
    alignment.depth_scale = float(metric_calibration.applied_scale)
    alignment.depth_bias = float(metric_calibration.applied_bias_m)
    alignment.quality_report = dict(alignment.quality_report or {})
    alignment.quality_report["depth_scale"] = float(alignment.scale)
    alignment.quality_report["metric_scale_status"] = str(
        metric_calibration.status
    )
    alignment.quality_report["metric_verified"] = bool(
        metric_calibration.metric_verified
    )
    alignment.quality_report["metric_model_type"] = str(
        metric_calibration.model_type
    )
    alignment.quality_report["metric_depth_bias_m"] = float(
        metric_calibration.applied_bias_m
    )
    alignment.quality_report["intrinsics_source"] = intrinsics_source
    alignment.quality_report["metric_scale_cross_validated_weak"] = bool(
        metric_calibration.cross_validated_weak
    )
    alignment.quality_report["metric_validation_3d_p95_m"] = (
        metric_calibration.validation_3d_p95_m
    )
    alignment.quality_report["metric_validation_3d_raw_p95_m"] = (
        metric_calibration.validation_3d_raw_p95_m
    )
    alignment.quality_report["metric_validation_frames"] = int(
        metric_calibration.validation_frames
    )
    alignment.quality_report["metric_validation_inlier_frames"] = int(
        metric_calibration.validation_inlier_frames
    )
    alignment.quality_report["metric_validation_outlier_frames"] = int(
        metric_calibration.validation_outlier_frames
    )
    alignment.quality_report["depth_temporal_stabilization"] = (
        depth_stabilization
    )
    # Metric scale can only narrow the camera-calibration decision.  Never
    # overwrite a false report (for example too few robust PnP inliers) merely
    # because its coarse status string is ``weak``.
    alignment.quality_report["publishable"] = bool(
        alignment.quality_report.get("publishable", False)
        and np.isfinite(alignment.scale)
        and 0.5 <= float(alignment.scale) <= 2.0
    )
    alignment.quality_report["metric_calibration"] = (
        metric_calibration.to_dict()
    )
    auxiliary["metric_calibration"] = metric_calibration.to_dict()
    logger.info(
        "  calib: status=%s metric=%s scale=%.3f bias=%+.3fm "
        "reproj=%s %.1f/%.1fpx",
        calibration.quality_report.status.value,
        metric_calibration.model_type,
        alignment.scale,
        alignment.depth_bias,
        calibration.quality_report.reprojection_source,
        calibration.quality_report.reproj_median_px,
        calibration.quality_report.reproj_95p_px,
    )

    metric_estimator = MetricEstimator(logger)
    table_normal = None
    table_plane = None
    try:
        normal_result = metric_estimator.estimate_table_normal(
            depth_metric,
            intrinsics,
            object_masks=[data["mask"] for data in seed_objects.values()],
        )
        if normal_result is not None:
            table_normal = normal_result[0]
            table_plane = (normal_result[0], normal_result[1])
    except Exception as exc:
        logger.warning("  table normal failed: %s", exc)

    if table_mask is not None and (
        support_label is None or not is_concave_surface_name(support_label)
    ):
        try:
            support_plane = metric_estimator.estimate_support_plane(
                depth_metric, intrinsics, table_mask.astype(bool),
            )
        except Exception as exc:
            support_plane = None
            logger.warning("  support plane fit failed: %s", exc)
        if support_plane is not None:
            table_plane = (support_plane[0], support_plane[1])
            table_normal = support_plane[0]
            if bool(getattr(
                config.calibration, "support_plane_scale_enabled", False,
            )):
                reprojection_median = float(
                    getattr(calibration, "reproj_error_median", np.nan),
                )
                eef_reliable = (
                    np.isfinite(reprojection_median)
                    and reprojection_median <= 6.0
                    and metric_calibration.status in ("applied", "identity")
                )
                scale_before = float(alignment.scale)
                alignment = depth_corrector.calibrate_scale_from_support_plane(
                    alignment=alignment,
                    support_plane_cam=(support_plane[0], support_plane[1]),
                    eef_positions=eef_positions,
                    eef_reliable=eef_reliable,
                    depth_map=depth_metric,
                    intrinsics=intrinsics,
                    support_mask=table_mask.astype(bool),
                )
                alignment.depth_scale = float(alignment.scale)
                logger.info(
                    "  support-plane scale: %.3f -> %.3f",
                    scale_before,
                    alignment.scale,
                )

    object_metrics = {}
    for instance_id, data in seed_objects.items():
        semantic_label = str(data.get("label", instance_id))
        try:
            object_metrics[instance_id] = metric_estimator.estimate_single_frame(
                mask=data["mask"],
                depth=depth_metric,
                intrinsics=intrinsics,
                use_obb=True,
                enable_filtering=True,
                table_normal=table_normal,
                table_plane=table_plane,
                object_name=semantic_label,
                alignment_3d=alignment,
            )
        except Exception as exc:
            logger.warning("  metric failed for %s: %s", instance_id, exc)

    if not compute_frame_depths:
        result = (object_metrics, alignment, intrinsics, None)
        return result + (auxiliary,) if return_auxiliary else result

    result = (object_metrics, alignment, intrinsics, per_frame_depth)
    return result + (auxiliary,) if return_auxiliary else result
