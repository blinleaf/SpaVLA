"""Absolute DROID camera/base validation and Franka hand projection.

The official fixed-camera poses are sufficient to check the two external
views against one another, but a common error in the camera-to-base transform
is invisible to that relative check.  The formal DROID pipeline therefore
performs one small, fail-closed SAM3.1 audit before any object prompts: the
recorded EEF pose, expanded only by the physical Franka hand axis, must land
near the observed robot arm in at least one fixed view on several frames.

This module deliberately does not estimate or repair an extrinsic.  A failed
absolute check removes the episode from production instead of publishing a
plausible-looking scene graph in the wrong robot-base frame.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from annotator.datasets.droid.gt_loader import DROIDFixedCamera
from annotator.datasets.droid.gt_multiview import project_base_point
from annotator.pipeline.metric_3d.robot_cad import get_robot_cad_profile


# Franka's flange-to-hand-TCP displacement in the official description.  The
# DROID state is produced by Polymetis forward kinematics, while installations
# can expose either the flange or hand endpoint.  The *validation* anchors use
# both signs so this representation detail cannot reject a good calibration;
# the projected hand mask below uses the standard flange -> TCP direction.
_DROID_FRANKA_CAD = get_robot_cad_profile("droid")
if _DROID_FRANKA_CAD is None:  # pragma: no cover - import-time invariant
    raise RuntimeError("the pinned DROID Franka Hand CAD profile is missing")

FRANKA_HAND_TCP_OFFSET_M = float(
    _DROID_FRANKA_CAD.tcp_from_gripper_xyz_m[2]
)
FRANKA_FINGER_ROOT_OFFSET_M = _DROID_FRANKA_CAD.asset_parameter(
    "finger_root_offset_m"
)
FRANKA_FINGER_MAX_TRAVEL_M = _DROID_FRANKA_CAD.asset_parameter(
    "maximum_finger_travel_m"
)
FRANKA_PALM_HALF_WIDTH_M = _DROID_FRANKA_CAD.asset_parameter(
    "compact_palm_half_width_m"
)
FRANKA_PALM_HALF_THICKNESS_M = _DROID_FRANKA_CAD.asset_parameter(
    "compact_palm_half_thickness_m"
)
FRANKA_FINGER_HALF_THICKNESS_M = _DROID_FRANKA_CAD.asset_parameter(
    "compact_finger_half_thickness_m"
)


@dataclass(frozen=True)
class DROIDFrankaProjection:
    """Image-space Franka hand evidence for one fixed camera."""

    eef_points_2d: np.ndarray
    tcp_points_2d: np.ndarray
    visible: np.ndarray
    hand_masks: list[Optional[np.ndarray]]
    provenance: dict[str, Any]


def _rotation_matrices(quaternions_wxyz: np.ndarray) -> np.ndarray:
    values = np.asarray(quaternions_wxyz, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("DROID EEF quaternions must have shape (T, 4) wxyz")
    if not np.isfinite(values).all():
        raise ValueError("DROID EEF quaternions contain non-finite values")
    norms = np.linalg.norm(values, axis=1)
    if np.any(norms <= 1e-8):
        raise ValueError("DROID EEF quaternions contain zero-norm values")
    values = values / norms[:, None]
    return Rotation.from_quat(values[:, [1, 2, 3, 0]]).as_matrix()


def _project_points(
    points_base: np.ndarray,
    camera: DROIDFixedCamera,
) -> tuple[np.ndarray, np.ndarray]:
    pixels = np.full((len(points_base), 2), np.nan, dtype=np.float64)
    valid = np.zeros(len(points_base), dtype=bool)
    for index, point in enumerate(points_base):
        pixel, depth, finite = project_base_point(
            point, camera.K, camera.cam_to_base
        )
        pixels[index] = pixel
        valid[index] = bool(finite and depth > 0.0)
    return pixels, valid


def droid_cad_axis_pixels(
    position_base: np.ndarray,
    rotation_base: np.ndarray,
    camera: DROIDFixedCamera,
) -> np.ndarray:
    """Project conservative flange/hand-axis anchors for calibration audit."""

    position = np.asarray(position_base, dtype=np.float64)
    rotation = np.asarray(rotation_base, dtype=np.float64)
    if position.shape != (3,) or rotation.shape != (3, 3):
        raise ValueError("invalid DROID EEF pose shape")
    local_z = rotation[:, 2]
    points = np.stack([
        position - FRANKA_HAND_TCP_OFFSET_M * local_z,
        position,
        position + FRANKA_FINGER_ROOT_OFFSET_M * local_z,
        position + FRANKA_HAND_TCP_OFFSET_M * local_z,
    ])
    pixels, valid = _project_points(points, camera)
    return pixels[valid]


def project_droid_franka_hand(
    eef_positions_base: np.ndarray,
    eef_quaternions_wxyz: np.ndarray,
    gripper_open_fractions: np.ndarray,
    camera: DROIDFixedCamera,
    *,
    image_shape: tuple[int, int] = (180, 320),
) -> DROIDFrankaProjection:
    """Project a compact Franka-hand CAD envelope into one fixed view.

    The envelope is interaction/occlusion evidence, not a replacement for a
    visual segmentation mask and never changes the metric EEF trajectory.
    """

    positions = np.asarray(eef_positions_base, dtype=np.float64)
    openings = np.asarray(gripper_open_fractions, dtype=np.float64).reshape(-1)
    rotations = _rotation_matrices(eef_quaternions_wxyz)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("DROID EEF positions must have shape (T, 3)")
    if len(positions) != len(rotations) or len(openings) != len(positions):
        raise ValueError("DROID Franka projection timelines must have equal length")
    if not np.isfinite(positions).all() or not np.isfinite(openings).all():
        raise ValueError("DROID Franka projection inputs contain non-finite values")

    height, width = (int(image_shape[0]), int(image_shape[1]))
    eef_pixels = np.full((len(positions), 2), np.nan, dtype=np.float64)
    tcp_pixels = np.full((len(positions), 2), np.nan, dtype=np.float64)
    visible = np.zeros(len(positions), dtype=bool)
    masks: list[Optional[np.ndarray]] = []
    for frame_index, (position, rotation) in enumerate(zip(positions, rotations)):
        local_x, local_y, local_z = (
            rotation[:, 0], rotation[:, 1], rotation[:, 2]
        )
        tcp = position + FRANKA_HAND_TCP_OFFSET_M * local_z
        eef_pixel, eef_depth, eef_finite = project_base_point(
            position, camera.K, camera.cam_to_base
        )
        tcp_pixel, tcp_depth, tcp_finite = project_base_point(
            tcp, camera.K, camera.cam_to_base
        )
        eef_pixels[frame_index] = eef_pixel
        tcp_pixels[frame_index] = tcp_pixel
        visible[frame_index] = bool(
            (eef_finite and eef_depth > 0.0)
            or (tcp_finite and tcp_depth > 0.0)
        )

        opening = float(np.clip(openings[frame_index], 0.0, 1.0))
        finger_half_width = (
            0.012 + FRANKA_FINGER_MAX_TRAVEL_M * opening
        )
        local_corners = []
        for z_offset, half_x, half_y in (
            (0.0, FRANKA_PALM_HALF_THICKNESS_M,
             FRANKA_PALM_HALF_WIDTH_M),
            (FRANKA_FINGER_ROOT_OFFSET_M,
             FRANKA_FINGER_HALF_THICKNESS_M, finger_half_width),
            (FRANKA_HAND_TCP_OFFSET_M,
             FRANKA_FINGER_HALF_THICKNESS_M, finger_half_width),
        ):
            for x_sign in (-1.0, 1.0):
                for y_sign in (-1.0, 1.0):
                    local_corners.append(
                        position
                        + z_offset * local_z
                        + x_sign * half_x * local_x
                        + y_sign * half_y * local_y
                    )
        projected, finite = _project_points(np.stack(local_corners), camera)
        inside = finite & np.isfinite(projected).all(axis=1)
        if int(inside.sum()) < 3:
            masks.append(None)
            continue
        integer = np.rint(projected[inside]).astype(np.int32)
        # Clip only after projection.  A partly visible hand remains useful,
        # while a completely off-screen hull becomes empty below.
        integer[:, 0] = np.clip(integer[:, 0], 0, width - 1)
        integer[:, 1] = np.clip(integer[:, 1], 0, height - 1)
        hull = cv2.convexHull(integer)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull, 1)
        boolean = mask.astype(bool)
        masks.append(boolean if int(boolean.sum()) >= 20 else None)

    return DROIDFrankaProjection(
        eef_points_2d=eef_pixels,
        tcp_points_2d=tcp_pixels,
        visible=visible,
        hand_masks=masks,
        provenance={
            "model": "official_franka_hand_compact_envelope",
            "cad_profile": _DROID_FRANKA_CAD.provenance(),
            "flange_to_tcp_m": FRANKA_HAND_TCP_OFFSET_M,
            "finger_root_offset_m": FRANKA_FINGER_ROOT_OFFSET_M,
            "maximum_finger_travel_m": FRANKA_FINGER_MAX_TRAVEL_M,
            "role": "image_space_interaction_and_robot_track_validation",
            "metric_eef_trajectory_modified": False,
        },
    )


def _primary_segmentation_methods(segmentation_client):
    batch = getattr(
        segmentation_client, "detect_and_segment_batch_primary", None
    )
    item = getattr(segmentation_client, "detect_and_segment_primary", None)
    if callable(batch):
        return batch, item
    primary = getattr(segmentation_client, "primary", None)
    if primary is not None:
        primary_batch = getattr(primary, "detect_and_segment_batch", None)
        primary_item = getattr(primary, "detect_and_segment", None)
        if callable(primary_batch) or callable(primary_item):
            return primary_batch, primary_item
    return (
        getattr(segmentation_client, "detect_and_segment_batch", None),
        getattr(segmentation_client, "detect_and_segment", None),
    )


def _robot_masks(result: Optional[Mapping[str, Any]], shape: tuple[int, int]):
    if not result:
        return []
    raw = np.asarray(result.get("masks", []))
    if raw.ndim == 2:
        raw = raw[None, ...]
    image_area = int(shape[0] * shape[1])
    output = []
    for value in raw:
        mask = np.asarray(value, dtype=bool)
        area = int(mask.sum())
        if mask.shape == shape and 80 <= area <= int(0.70 * image_area):
            output.append(mask)
    return output


def _binding_candidate_report(
    *,
    references: Sequence[int],
    visual_camera_names: Sequence[str],
    calibration_assignment: Mapping[str, str],
    cameras: Mapping[str, DROIDFixedCamera],
    positions: np.ndarray,
    rotations: np.ndarray,
    detected_masks: Mapping[tuple[str, int, str], Sequence[np.ndarray]],
    prompt: str,
    image_shape: tuple[int, int],
    maximum_distance_px: float,
) -> dict[str, Any]:
    """Score one visual-view -> calibrated-serial bijection.

    DROID's converted ``exterior_image_1_left``/``_2_left`` order is not
    stable across recordings.  The calibration sidecars, depth NPZs and
    intrinsics are internally consistent by serial, so the only ambiguity is
    the two possible bijections between those serial bundles and the two RGB
    streams.  No object pixels or geometry are produced here.
    """

    height, width = (int(image_shape[0]), int(image_shape[1]))
    threshold = float(maximum_distance_px)
    frame_rows: list[dict[str, Any]] = []
    per_camera: dict[str, dict[str, Any]] = {}
    for visual_name in visual_camera_names:
        per_camera[visual_name] = {
            "visual_camera": str(visual_name),
            "calibration_camera": str(calibration_assignment[visual_name]),
            "serial": str(cameras[calibration_assignment[visual_name]].serial),
            "observable_frames": 0,
            "supported_frames": 0,
            "distances_px": [],
        }

    for frame_index in references:
        camera_rows = []
        best_distance = None
        for visual_name in visual_camera_names:
            calibration_name = str(calibration_assignment[visual_name])
            camera = cameras[calibration_name]
            anchors = droid_cad_axis_pixels(
                positions[frame_index], rotations[frame_index], camera,
            )
            distances = []
            for mask in detected_masks.get(
                (str(prompt), int(frame_index), str(visual_name)), ()
            ):
                distance_map = cv2.distanceTransform(
                    (~np.asarray(mask, dtype=bool)).astype(np.uint8),
                    cv2.DIST_L2,
                    3,
                )
                for point in anchors:
                    if not (
                        np.isfinite(point).all()
                        and 0 <= point[0] < width
                        and 0 <= point[1] < height
                    ):
                        continue
                    # A continuous projection can be inside the half-open
                    # image domain while rounding lands exactly on ``width``
                    # or ``height`` (for example x=319.6 in a 320 px image).
                    # Clamp the discrete lookup, not the geometric visibility
                    # test above, so border evidence remains valid without an
                    # out-of-bounds access.
                    column = int(np.clip(np.rint(point[0]), 0, width - 1))
                    row = int(np.clip(np.rint(point[1]), 0, height - 1))
                    distances.append(float(distance_map[row, column]))
            camera_distance = min(distances) if distances else None
            if camera_distance is not None:
                per_camera[visual_name]["observable_frames"] += 1
                per_camera[visual_name]["supported_frames"] += int(
                    camera_distance <= threshold
                )
                per_camera[visual_name]["distances_px"].append(
                    round(float(camera_distance), 3)
                )
                best_distance = (
                    camera_distance
                    if best_distance is None
                    else min(best_distance, camera_distance)
                )
            camera_rows.append({
                "visual_camera": str(visual_name),
                "calibration_camera": calibration_name,
                "serial": str(camera.serial),
                "robot_detection_count": len(detected_masks.get(
                    (str(prompt), int(frame_index), str(visual_name)), ()
                )),
                "projected_cad_anchor_count": int(len(anchors)),
                "minimum_distance_px": (
                    round(float(camera_distance), 3)
                    if camera_distance is not None else None
                ),
                "supported": bool(
                    camera_distance is not None
                    and camera_distance <= threshold
                ),
            })
        frame_rows.append({
            "frame_idx": int(frame_index),
            "observable": best_distance is not None,
            "supported": bool(
                best_distance is not None and best_distance <= threshold
            ),
            "best_distance_px": (
                round(float(best_distance), 3)
                if best_distance is not None else None
            ),
            "cameras": camera_rows,
        })

    observable_distances = [
        float(row["best_distance_px"])
        for row in frame_rows if row["best_distance_px"] is not None
    ]
    supported_distances = [
        value for value in observable_distances if value <= threshold
    ]
    observable = len(observable_distances)
    supported = len(supported_distances)
    for row in per_camera.values():
        row["support_ratio"] = round(
            float(row["supported_frames"] / max(row["observable_frames"], 1)),
            4,
        )
    return {
        "prompt": str(prompt),
        "assignment": {
            str(key): str(value)
            for key, value in calibration_assignment.items()
        },
        "observable_frames": int(observable),
        "supported_frames": int(supported),
        "support_ratio": round(float(supported / max(observable, 1)), 4),
        "observable_distance_median_px": (
            round(float(np.median(observable_distances)), 3)
            if observable_distances else None
        ),
        "observable_distance_p90_px": (
            round(float(np.percentile(observable_distances, 90)), 3)
            if observable_distances else None
        ),
        "supported_distance_median_px": (
            round(float(np.median(supported_distances)), 3)
            if supported_distances else None
        ),
        "per_camera": per_camera,
        "frames": frame_rows,
    }


def _rgb_depth_edge_frame_score(
    image: Any,
    depth_mm: np.ndarray,
) -> Optional[dict[str, Any]]:
    """Measure same-camera RGB/depth edge agreement without fitting a warp."""

    rgb = np.asarray(image)
    depth = np.asarray(depth_mm)
    if (
        rgb.ndim != 3
        or rgb.shape[2] < 3
        or depth.ndim != 2
        or tuple(rgb.shape[:2]) != tuple(depth.shape)
    ):
        return None
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    # LeRobot/PIL supplies RGB.  Channel-mean grayscale avoids silently
    # depending on RGB versus BGR ordering in diagnostic callers.
    gray = np.rint(rgb[..., :3].astype(np.float32).mean(axis=2)).astype(
        np.uint8
    )
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    rgb_edges = cv2.Canny(gray, 35, 100) > 0
    if int(rgb_edges.sum()) < 20:
        return None

    metric = depth.astype(np.float32)
    valid = np.isfinite(metric) & (metric > 100.0) & (metric < 5000.0)
    valid_interior = cv2.erode(
        valid.astype(np.uint8), np.ones((3, 3), dtype=np.uint8),
    ) > 0
    if int(valid_interior.sum()) < 100:
        return None
    filtered = cv2.medianBlur(metric, 5)
    gradient = np.hypot(
        cv2.Sobel(filtered, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(filtered, cv2.CV_32F, 0, 1, ksize=3),
    )
    valid_gradients = gradient[valid_interior]
    if len(valid_gradients) < 100:
        return None
    threshold = max(20.0, float(np.percentile(valid_gradients, 90)))
    depth_edges = valid_interior & (gradient >= threshold)
    # Sobel depth discontinuities are several pixels thick.  A small erosion
    # removes noisy fringe pixels while retaining the actual boundary.
    depth_edges = cv2.erode(
        depth_edges.astype(np.uint8), np.ones((2, 2), dtype=np.uint8),
    ) > 0
    if int(depth_edges.sum()) < 20:
        return None
    distance = cv2.distanceTransform(
        (~rgb_edges).astype(np.uint8), cv2.DIST_L2, 3,
    )[depth_edges]
    if len(distance) < 20 or not np.isfinite(distance).all():
        return None
    return {
        "depth_edge_points": int(len(distance)),
        "median_distance_px": round(float(np.median(distance)), 4),
        "clipped_mean_distance_px": round(
            float(np.mean(np.clip(distance, 0.0, 10.0))), 4,
        ),
        "within_3px_fraction": round(float(np.mean(distance <= 3.0)), 4),
    }


def _rgb_depth_binding_evidence(
    *,
    references: Sequence[int],
    visual_camera_names: Sequence[str],
    assignments: Mapping[str, Mapping[str, str]],
    images_by_camera: Mapping[str, Sequence[Any]],
    cameras: Mapping[str, DROIDFixedCamera],
) -> dict[str, Any]:
    """Resolve RGB-to-serial identity from exact same-frame depth edges.

    The test never optimizes an image transform.  It compares only the two
    known bijections and therefore cannot repair or conceal a bad calibration.
    A result is publishable only with support in both visual streams, >=65% of
    depth edges within 3 px of an RGB edge, and clear margins in three
    independent summaries.
    """

    candidates: dict[str, Any] = {}
    for binding_name, assignment in assignments.items():
        frames = []
        valid_by_visual = {str(name): 0 for name in visual_camera_names}
        for visual_name in visual_camera_names:
            camera_name = str(assignment[visual_name])
            camera = cameras[camera_name]
            for frame_index in references:
                depth_index = (
                    int(camera.source_frame_stride) * int(frame_index)
                    + int(camera.source_frame_phase)
                )
                score = None
                if 0 <= depth_index < len(camera.depth_mm):
                    score = _rgb_depth_edge_frame_score(
                        images_by_camera[visual_name][frame_index],
                        camera.depth_mm[depth_index],
                    )
                row = {
                    "frame_idx": int(frame_index),
                    "visual_camera": str(visual_name),
                    "calibration_camera": camera_name,
                    "serial": str(camera.serial),
                    "source_depth_frame_idx": int(depth_index),
                    "valid": score is not None,
                    **(score or {}),
                }
                frames.append(row)
                valid_by_visual[str(visual_name)] += int(score is not None)
        valid = [row for row in frames if row["valid"]]
        candidates[str(binding_name)] = {
            "assignment": {
                str(key): str(value) for key, value in assignment.items()
            },
            "valid_frame_pairs": len(valid),
            "valid_frame_pairs_by_visual_camera": valid_by_visual,
            "median_distance_px": (
                round(float(np.median([
                    row["median_distance_px"] for row in valid
                ])), 4) if valid else None
            ),
            "clipped_mean_distance_px": (
                round(float(np.mean([
                    row["clipped_mean_distance_px"] for row in valid
                ])), 4) if valid else None
            ),
            "within_3px_fraction": (
                round(float(np.mean([
                    row["within_3px_fraction"] for row in valid
                ])), 4) if valid else None
            ),
            "frames": frames,
        }

    names = list(assignments)
    first, second = candidates[names[0]], candidates[names[1]]
    minimum_total = max(6, len(references))
    minimum_per_visual = max(2, int(math.ceil(0.50 * len(references))))

    def sufficient(candidate: Mapping[str, Any]) -> bool:
        return bool(
            int(candidate.get("valid_frame_pairs", 0)) >= minimum_total
            and all(
                int(value) >= minimum_per_visual
                for value in candidate.get(
                    "valid_frame_pairs_by_visual_camera", {}
                ).values()
            )
            and candidate.get("within_3px_fraction") is not None
            and candidate.get("clipped_mean_distance_px") is not None
        )

    if not sufficient(first) or not sufficient(second):
        return {
            "status": "unavailable",
            "selected_binding": None,
            "policy": "same_frame_rgb_gt_depth_edges_two_bijections",
            "minimum_valid_frame_pairs": minimum_total,
            "minimum_valid_pairs_per_visual_camera": minimum_per_visual,
            "candidates": candidates,
            "rejection_reasons": ["rgb_depth_edge_evidence_insufficient"],
        }
    winner_name, alternate_name = sorted(
        names,
        key=lambda name: (
            float(candidates[name]["within_3px_fraction"]),
            -float(candidates[name]["clipped_mean_distance_px"]),
            -float(candidates[name]["median_distance_px"]),
        ),
        reverse=True,
    )
    winner, alternate = candidates[winner_name], candidates[alternate_name]
    fraction_margin = float(
        winner["within_3px_fraction"] - alternate["within_3px_fraction"]
    )
    mean_distance_margin = float(
        alternate["clipped_mean_distance_px"]
        - winner["clipped_mean_distance_px"]
    )
    comparable = wins = 0
    alternate_rows = {
        (row["frame_idx"], row["visual_camera"]): row
        for row in alternate["frames"] if row["valid"]
    }
    for row in winner["frames"]:
        other = alternate_rows.get((row["frame_idx"], row["visual_camera"]))
        if not row["valid"] or other is None:
            continue
        comparable += 1
        wins += int(
            float(row["clipped_mean_distance_px"]) + 0.25
            < float(other["clipped_mean_distance_px"])
        )
    win_fraction = wins / max(comparable, 1)
    passed = bool(
        float(winner["within_3px_fraction"]) >= 0.65
        and fraction_margin >= 0.10
        and mean_distance_margin >= 0.50
        and comparable >= minimum_total
        and win_fraction >= 0.65
    )
    reasons = [] if passed else ["rgb_depth_edge_binding_ambiguous"]
    return {
        "status": "passed" if passed else "rejected",
        "selected_binding": winner_name if passed else None,
        "policy": "same_frame_rgb_gt_depth_edges_two_bijections",
        "source_frame_mapping": "stride*i+phase_from_camera_bundle",
        "minimum_valid_frame_pairs": minimum_total,
        "minimum_valid_pairs_per_visual_camera": minimum_per_visual,
        "minimum_within_3px_fraction": 0.65,
        "minimum_within_3px_fraction_margin": 0.10,
        "minimum_clipped_mean_distance_margin_px": 0.50,
        "minimum_pairwise_win_fraction": 0.65,
        "within_3px_fraction_margin": round(fraction_margin, 4),
        "clipped_mean_distance_margin_px": round(mean_distance_margin, 4),
        "pairwise_comparable_frame_pairs": int(comparable),
        "pairwise_winner_frame_pairs": int(wins),
        "pairwise_win_fraction": round(float(win_fraction), 4),
        "candidates": candidates,
        "rejection_reasons": reasons,
    }


def resolve_droid_fixed_camera_binding(
    *,
    segmentation_client,
    images_by_camera: Mapping[str, Sequence[Any]],
    cameras: Mapping[str, DROIDFixedCamera],
    eef_positions_base: np.ndarray,
    eef_quaternions_wxyz: np.ndarray,
    reference_count: int = 6,
    maximum_distance_px: float = 8.0,
    minimum_observable_frames: int = 3,
    minimum_support_ratio: float = 0.60,
    minimum_score_margin: int = 2,
    batch_items: int = 128,
    logger=None,
) -> dict[str, Any]:
    """Resolve the two fixed RGB streams to calibrated serial bundles.

    Both possible bijections are tested against the same direct SAM3.1 robot
    masks.  ``robot hand`` is weighted twice because it is more spatially
    discriminative; ``robot arm`` supplies robust visibility when the hand is
    too small.  A winning assignment must itself satisfy the strict 8-pixel
    absolute-alignment gate and beat the alternative by a discrete evidence
    margin.  Ambiguous episodes fail closed instead of sampling a mask from
    another camera's depth map.
    """

    positions = np.asarray(eef_positions_base, dtype=np.float64)
    rotations = _rotation_matrices(eef_quaternions_wxyz)
    n_frames = len(positions)
    visual_names = tuple(sorted(set(images_by_camera) & set(cameras)))
    if set(visual_names) != {"ext1_cam", "ext2_cam"}:
        raise ValueError("DROID camera binding requires both fixed views")
    if n_frames < 1 or len(rotations) != n_frames:
        raise ValueError("invalid DROID camera-binding trajectory")
    if any(len(images_by_camera[name]) != n_frames for name in visual_names):
        raise ValueError("DROID camera-binding RGB length mismatch")
    if not math.isfinite(float(maximum_distance_px)) or maximum_distance_px <= 0:
        raise ValueError("DROID camera-binding distance gate must be positive")

    references = sorted(set(np.rint(np.linspace(
        0,
        n_frames - 1,
        min(max(1, int(reference_count)), n_frames),
    )).astype(np.int64).tolist()))
    prompts = ("robot hand", "robot arm")
    requests = []
    metadata = []
    for frame_index in references:
        for visual_name in visual_names:
            for prompt in prompts:
                requests.append({
                    "image": images_by_camera[visual_name][frame_index],
                    "text_prompt": prompt,
                    "box_threshold": 0.15,
                    "text_threshold": 0.10,
                    "max_detections": 4,
                    # Both prompts share one image session in the multiplex
                    # service, so the stricter binding check adds text work
                    # without a second image-backbone pass.
                    "group_key": (
                        f"droid_camera_binding:{frame_index}:{visual_name}"
                    ),
                })
                metadata.append((prompt, int(frame_index), str(visual_name)))

    batch_method, item_method = _primary_segmentation_methods(
        segmentation_client
    )
    results: list[Optional[Mapping[str, Any]]] = [None] * len(requests)
    chunk_size = max(1, int(batch_items))
    for start in range(0, len(requests), chunk_size):
        stop = min(start + chunk_size, len(requests))
        chunk = requests[start:stop]
        try:
            if not callable(batch_method):
                raise AttributeError("primary SAM3.1 batch method unavailable")
            values = list(batch_method(chunk))
            if len(values) != len(chunk):
                raise RuntimeError("primary SAM3.1 result count mismatch")
            results[start:stop] = values
        except Exception as exc:
            if logger is not None:
                logger.warning(
                    "DROID camera-binding batch %d:%d failed: %s",
                    start, stop, exc,
                )
            if not callable(item_method):
                continue
            for offset, request in enumerate(chunk, start=start):
                try:
                    results[offset] = item_method(
                        image=request["image"],
                        text_prompt=request["text_prompt"],
                        box_threshold=request["box_threshold"],
                        text_threshold=request["text_threshold"],
                        max_detections=request["max_detections"],
                    )
                except Exception as item_exc:
                    if logger is not None:
                        logger.warning(
                            "DROID camera-binding item %d failed: %s",
                            offset, item_exc,
                        )

    first_image = np.asarray(images_by_camera[visual_names[0]][0])
    image_shape = tuple(int(value) for value in first_image.shape[:2])
    detected = {
        key: _robot_masks(result, image_shape)
        for key, result in zip(metadata, results)
    }
    assignments = {
        "identity": {"ext1_cam": "ext1_cam", "ext2_cam": "ext2_cam"},
        "swapped": {"ext1_cam": "ext2_cam", "ext2_cam": "ext1_cam"},
    }
    candidates: dict[str, Any] = {}
    for binding_name, assignment in assignments.items():
        evidence = {
            prompt: _binding_candidate_report(
                references=references,
                visual_camera_names=visual_names,
                calibration_assignment=assignment,
                cameras=cameras,
                positions=positions,
                rotations=rotations,
                detected_masks=detected,
                prompt=prompt,
                image_shape=image_shape,
                maximum_distance_px=maximum_distance_px,
            )
            for prompt in prompts
        }
        score = int(
            2 * evidence["robot hand"]["supported_frames"]
            + evidence["robot arm"]["supported_frames"]
        )
        candidates[binding_name] = {
            "assignment": dict(assignment),
            "discrete_evidence_score": score,
            "prompts": evidence,
        }

    rgb_depth_evidence = _rgb_depth_binding_evidence(
        references=references,
        visual_camera_names=visual_names,
        assignments=assignments,
        images_by_camera=images_by_camera,
        cameras=cameras,
    )
    ranked = sorted(
        candidates,
        key=lambda name: (
            candidates[name]["discrete_evidence_score"],
            candidates[name]["prompts"]["robot arm"]["supported_frames"],
            candidates[name]["prompts"]["robot hand"]["supported_frames"],
            # Manifest identity is only a deterministic final tie-breaker; a
            # tie remains formally ambiguous below and is never published.
            name == "identity",
        ),
        reverse=True,
    )
    sam_winner_name, sam_alternate_name = ranked[0], ranked[1]
    sam_winner = candidates[sam_winner_name]
    sam_alternate = candidates[sam_alternate_name]
    score_margin = int(
        sam_winner["discrete_evidence_score"]
        - sam_alternate["discrete_evidence_score"]
    )
    sam_decisive = score_margin >= max(1, int(minimum_score_margin))
    edge_winner_name = rgb_depth_evidence.get("selected_binding")
    edge_decisive = bool(
        rgb_depth_evidence.get("status") == "passed"
        and edge_winner_name in candidates
    )
    evidence_conflict = bool(
        sam_decisive and edge_decisive
        and sam_winner_name != edge_winner_name
    )
    winner_name = (
        str(edge_winner_name) if edge_decisive else sam_winner_name
    )
    winner = candidates[winner_name]
    arm = winner["prompts"]["robot arm"]
    minimum_observable = min(
        len(references), max(1, int(minimum_observable_frames))
    )
    standard_absolute_support = bool(
        arm["observable_frames"] >= minimum_observable
        and arm["supported_frames"] >= 2
        and arm["support_ratio"] >= float(minimum_support_ratio)
    )
    per_camera_arm = arm.get("per_camera") or {}
    sparse_dual_camera_support = bool(
        sam_decisive
        and len(per_camera_arm) == len(visual_names)
        and all(
            int((per_camera_arm.get(name) or {}).get(
                "observable_frames", 0,
            )) >= 2
            and int((per_camera_arm.get(name) or {}).get(
                "supported_frames", 0,
            )) >= 2
            and float((per_camera_arm.get(name) or {}).get(
                "support_ratio", 0.0,
            )) >= float(minimum_support_ratio)
            for name in visual_names
        )
    )
    sparse_edge_backed_support = bool(
        edge_decisive
        and arm["observable_frames"] >= 2
        and arm["supported_frames"] >= 2
        and arm["support_ratio"] >= float(minimum_support_ratio)
    )
    # The offline cohort has already passed full-trajectory gripper/depth
    # validation in both fixed views. Here we resolve which converted RGB
    # stream belongs to which internally consistent serial bundle. When the
    # robot is visible in only two sampled moments, either a decisive
    # same-frame RGB/depth-edge binding or two <=8 px observations in *each*
    # camera supplies the missing sample-count evidence. The 8 px distance
    # gate itself is unchanged.
    absolute_supported = bool(
        standard_absolute_support
        or sparse_dual_camera_support
        or sparse_edge_backed_support
    )
    reasons = []
    if not absolute_supported:
        reasons.append("eef_robot_visual_alignment_failed")
    if evidence_conflict:
        reasons.append("fixed_camera_rgb_depth_binding_evidence_conflict")
    elif not sam_decisive and not edge_decisive:
        reasons.append("fixed_camera_rgb_depth_binding_ambiguous")
    status = "passed" if not reasons else "rejected"
    report = {
        "status": status,
        "publishable": status == "passed",
        "stage": "visual_absolute_calibration_and_camera_binding",
        "model_inference_started": True,
        "backend_requirement": "sam3.1_primary_only",
        "reference_frame_indices": references,
        "visual_camera_names": list(visual_names),
        "distance_threshold_policy": "fixed_pixels_at_320x180",
        "distance_threshold_px": round(float(maximum_distance_px), 3),
        "minimum_observable_frames": int(minimum_observable),
        "minimum_support_ratio": float(minimum_support_ratio),
        "absolute_support_mode": (
            "standard_robot_cad"
            if standard_absolute_support else
            "sparse_dual_camera_robot_cad"
            if sparse_dual_camera_support else
            "sparse_robot_cad_plus_rgb_depth_edges"
            if sparse_edge_backed_support else
            "insufficient"
        ),
        "minimum_discrete_evidence_margin": int(minimum_score_margin),
        "binding_evidence_source": (
            "sam_robot_cad+rgb_depth_edges"
            if sam_decisive and edge_decisive else
            "rgb_depth_edges_tiebreak"
            if edge_decisive else
            "sam_robot_cad"
            if sam_decisive else
            "insufficient"
        ),
        "selected_binding": winner_name if status == "passed" else None,
        "visual_to_calibration_camera": (
            dict(winner["assignment"]) if status == "passed" else None
        ),
        "selected_serials": (
            {
                visual_name: str(cameras[source_name].serial)
                for visual_name, source_name in winner["assignment"].items()
            }
            if status == "passed" else None
        ),
        "discrete_evidence_score_margin": score_margin,
        "sam_selected_binding": sam_winner_name if sam_decisive else None,
        "rgb_depth_edge_evidence": rgb_depth_evidence,
        "candidates": candidates,
        "rejection_reasons": reasons,
    }
    if logger is not None:
        logger.info(
            "DROID fixed-camera binding: status=%s selected=%s margin=%d "
            "source=%s scores=%s",
            status,
            report["selected_binding"],
            score_margin,
            report["binding_evidence_source"],
            {
                name: value["discrete_evidence_score"]
                for name, value in candidates.items()
            },
        )
    return report


def validate_droid_visual_calibration(
    *,
    segmentation_client,
    images_by_camera: Mapping[str, Sequence[Any]],
    cameras: Mapping[str, DROIDFixedCamera],
    eef_positions_base: np.ndarray,
    eef_quaternions_wxyz: np.ndarray,
    reference_count: int = 6,
    maximum_distance_px: float = 8.0,
    minimum_observable_frames: int = 3,
    minimum_support_ratio: float = 0.60,
    batch_items: int = 128,
    logger=None,
) -> dict[str, Any]:
    """Fail closed unless EEF/base projection agrees with visible robot masks."""

    positions = np.asarray(eef_positions_base, dtype=np.float64)
    rotations = _rotation_matrices(eef_quaternions_wxyz)
    n_frames = len(positions)
    if n_frames < 1 or len(rotations) != n_frames:
        raise ValueError("invalid DROID visual calibration trajectory")
    camera_names = tuple(sorted(set(images_by_camera) & set(cameras)))
    if not camera_names:
        raise ValueError("DROID visual calibration has no fixed cameras")
    if any(len(images_by_camera[name]) != n_frames for name in camera_names):
        raise ValueError("DROID visual calibration RGB length mismatch")

    references = sorted(set(
        np.rint(np.linspace(
            0, n_frames - 1, min(max(1, int(reference_count)), n_frames)
        )).astype(np.int64).tolist()
    ))
    requests = []
    metadata = []
    for frame_index in references:
        for camera_name in camera_names:
            requests.append({
                "image": images_by_camera[camera_name][frame_index],
                "text_prompt": "robot arm",
                "box_threshold": 0.15,
                "text_threshold": 0.10,
                "max_detections": 4,
                "group_key": (
                    f"droid_absolute_calibration:{frame_index}:{camera_name}"
                ),
            })
            metadata.append((int(frame_index), camera_name))

    batch_method, item_method = _primary_segmentation_methods(
        segmentation_client
    )
    results: list[Optional[Mapping[str, Any]]] = [None] * len(requests)
    chunk_size = max(1, int(batch_items))
    for start in range(0, len(requests), chunk_size):
        stop = min(start + chunk_size, len(requests))
        chunk = requests[start:stop]
        try:
            if not callable(batch_method):
                raise AttributeError("primary SAM3.1 batch method unavailable")
            values = list(batch_method(chunk))
            if len(values) != len(chunk):
                raise RuntimeError("primary SAM3.1 result count mismatch")
            results[start:stop] = values
        except Exception as exc:
            if logger is not None:
                logger.warning(
                    "DROID visual calibration batch %d:%d failed: %s",
                    start, stop, exc,
                )
            if not callable(item_method):
                continue
            for offset, request in enumerate(chunk, start=start):
                try:
                    results[offset] = item_method(
                        image=request["image"],
                        text_prompt=request["text_prompt"],
                        box_threshold=request["box_threshold"],
                        text_threshold=request["text_threshold"],
                        max_detections=request["max_detections"],
                    )
                except Exception as item_exc:
                    if logger is not None:
                        logger.warning(
                            "DROID visual calibration item %d failed: %s",
                            offset, item_exc,
                        )

    first_image = np.asarray(images_by_camera[camera_names[0]][0])
    height, width = first_image.shape[:2]
    diagonal = max(float(math.hypot(width, height)), 1.0)
    threshold_px = float(maximum_distance_px)
    if not math.isfinite(threshold_px) or threshold_px <= 0.0:
        raise ValueError("DROID visual calibration distance gate must be positive")
    frame_rows: dict[int, list[dict[str, Any]]] = {
        frame_index: [] for frame_index in references
    }
    for result, (frame_index, camera_name) in zip(results, metadata):
        camera = cameras[camera_name]
        masks = _robot_masks(result, (height, width))
        anchors = droid_cad_axis_pixels(
            positions[frame_index], rotations[frame_index], camera
        )
        in_bounds = [
            point for point in anchors
            if np.isfinite(point).all()
            and 0 <= point[0] < width and 0 <= point[1] < height
        ]
        minimum_distance = None
        for mask in masks:
            distance = cv2.distanceTransform(
                (~mask).astype(np.uint8), cv2.DIST_L2, 3
            )
            for point in in_bounds:
                column = int(np.clip(np.rint(point[0]), 0, width - 1))
                row = int(np.clip(np.rint(point[1]), 0, height - 1))
                value = float(distance[row, column])
                minimum_distance = (
                    value if minimum_distance is None
                    else min(minimum_distance, value)
                )
        frame_rows[frame_index].append({
            "camera": camera_name,
            "robot_detection_count": len(masks),
            "projected_cad_anchor_count": len(in_bounds),
            "minimum_distance_px": (
                round(float(minimum_distance), 3)
                if minimum_distance is not None else None
            ),
            "supported": bool(
                minimum_distance is not None
                and minimum_distance <= threshold_px
            ),
        })

    per_frame = []
    observable = supported = 0
    supported_distances = []
    for frame_index in references:
        cameras_at_frame = frame_rows[frame_index]
        distances = [
            float(row["minimum_distance_px"])
            for row in cameras_at_frame
            if row["minimum_distance_px"] is not None
        ]
        best_distance = min(distances) if distances else None
        frame_observable = best_distance is not None
        frame_supported = bool(
            frame_observable and best_distance <= threshold_px
        )
        observable += int(frame_observable)
        supported += int(frame_supported)
        if frame_supported:
            supported_distances.append(float(best_distance))
        per_frame.append({
            "frame_idx": int(frame_index),
            "observable": frame_observable,
            "supported": frame_supported,
            "best_distance_px": (
                round(float(best_distance), 3)
                if best_distance is not None else None
            ),
            "cameras": cameras_at_frame,
        })

    minimum_observable = min(
        len(references), max(1, int(minimum_observable_frames))
    )
    ratio = supported / max(observable, 1)
    reasons = []
    if observable < minimum_observable:
        reasons.append("eef_robot_visual_alignment_unverifiable")
    elif supported < 2 or ratio < float(minimum_support_ratio):
        reasons.append("eef_robot_visual_alignment_failed")
    status = "passed" if not reasons else "rejected"
    report = {
        "status": status,
        "publishable": status == "passed",
        "stage": "visual_absolute_calibration_preflight",
        "model_inference_started": True,
        "backend_requirement": "sam3.1_primary_only",
        "prompt": "robot arm",
        "reference_frame_indices": references,
        "camera_names": list(camera_names),
        "distance_threshold_policy": "fixed_pixels_at_320x180",
        "distance_threshold_diagonal_ratio": round(
            threshold_px / diagonal, 6
        ),
        "distance_threshold_px": round(threshold_px, 3),
        "minimum_observable_frames": int(minimum_observable),
        "minimum_support_ratio": float(minimum_support_ratio),
        "observable_frames": int(observable),
        "supported_frames": int(supported),
        "support_ratio": round(float(ratio), 4),
        "supported_distance_median_px": (
            round(float(np.median(supported_distances)), 3)
            if supported_distances else None
        ),
        "cad_axis_offsets_m": [
            -FRANKA_HAND_TCP_OFFSET_M,
            0.0,
            FRANKA_FINGER_ROOT_OFFSET_M,
            FRANKA_HAND_TCP_OFFSET_M,
        ],
        "frames": per_frame,
        "rejection_reasons": reasons,
    }
    if logger is not None:
        logger.info(
            "DROID absolute calibration preflight: status=%s support=%d/%d "
            "observable=%d threshold=%.1fpx",
            status, supported, len(references), observable, threshold_px,
        )
    return report
