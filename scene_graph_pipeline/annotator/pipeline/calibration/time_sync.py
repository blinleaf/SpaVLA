"""Time-synchronization helpers for calibration."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp


def _clip_query_times(query_times: np.ndarray, frame_times: np.ndarray) -> np.ndarray:
    return np.clip(query_times, frame_times[0], frame_times[-1])


def interpolate_eef_poses(
    eef_positions: np.ndarray,
    eef_quaternions_wxyz: np.ndarray,
    frame_times: np.ndarray,
    query_times: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate EEF poses at query times.

    Args:
        eef_positions: (T, 3)
        eef_quaternions_wxyz: (T, 4)
        frame_times: (T,)
        query_times: (N,)

    Returns:
        positions: (N, 3)
        quaternions_wxyz: (N, 4)
    """
    frame_times = np.asarray(frame_times, dtype=np.float64)
    query_times = _clip_query_times(np.asarray(query_times, dtype=np.float64), frame_times)

    cs_x = CubicSpline(frame_times, eef_positions[:, 0])
    cs_y = CubicSpline(frame_times, eef_positions[:, 1])
    cs_z = CubicSpline(frame_times, eef_positions[:, 2])
    positions = np.column_stack([cs_x(query_times), cs_y(query_times), cs_z(query_times)])

    rotations = Rotation.from_quat(eef_quaternions_wxyz[:, [1, 2, 3, 0]])
    slerp = Slerp(frame_times, rotations)
    quats_xyzw = slerp(query_times).as_quat()
    quats_wxyz = quats_xyzw[:, [3, 0, 1, 2]]
    return positions, quats_wxyz


def estimate_time_offset_grid_search(
    points_2d: np.ndarray,
    valid_mask: np.ndarray,
    intrinsics: np.ndarray,
    eef_positions: np.ndarray,
    eef_quaternions_wxyz: np.ndarray,
    init_rotation_cb: np.ndarray,
    init_translation_cb: np.ndarray,
    init_offsets: np.ndarray,
    tau_range: Tuple[float, float] = (-0.2, 0.2),
    tau_step: float = 0.04,
    fps: float = 5.0,
) -> float:
    """Grid-search time offset minimizing 2D reprojection error."""
    points_2d = np.asarray(points_2d, dtype=np.float64)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if points_2d.ndim == 2:
        points_2d = points_2d[:, None, :]
    if valid_mask.ndim == 1:
        valid_mask = valid_mask[:, None]
    if init_offsets.ndim == 1:
        init_offsets = init_offsets[None, :]

    frame_times = np.arange(points_2d.shape[0], dtype=np.float64) / float(fps)
    tau_candidates = np.arange(tau_range[0], tau_range[1] + 1e-9, tau_step)
    fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    r_bc = init_rotation_cb.T

    best_tau = 0.0
    best_error = float("inf")

    for tau in tau_candidates:
        query_times = frame_times + tau
        pos_interp, quat_interp = interpolate_eef_poses(
            eef_positions, eef_quaternions_wxyz, frame_times, query_times
        )
        error_sum = 0.0
        count = 0
        for t in range(points_2d.shape[0]):
            quat_xyzw = quat_interp[t, [1, 2, 3, 0]]
            r_eef = Rotation.from_quat(quat_xyzw).as_matrix()
            for anchor_idx in range(points_2d.shape[1]):
                if not valid_mask[t, anchor_idx]:
                    continue
                anchor_base = pos_interp[t] + r_eef @ init_offsets[anchor_idx]
                anchor_cam = r_bc @ (anchor_base - init_translation_cb)
                if anchor_cam[2] <= 1e-5:
                    continue
                u_proj = fx * anchor_cam[0] / anchor_cam[2] + cx
                v_proj = fy * anchor_cam[1] / anchor_cam[2] + cy
                du = points_2d[t, anchor_idx, 0] - u_proj
                dv = points_2d[t, anchor_idx, 1] - v_proj
                error_sum += du * du + dv * dv
                count += 1
        if count == 0:
            continue
        rmse = float(np.sqrt(error_sum / count))
        if rmse < best_error:
            best_error = rmse
            best_tau = float(tau)

    return best_tau
