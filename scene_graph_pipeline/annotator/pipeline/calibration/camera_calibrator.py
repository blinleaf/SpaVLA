"""Camera calibrator with multi-anchor, time-sync, and tabletop constraints."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from annotator.configs.pipeline_config import CalibrationParams
from annotator.pipeline.calibration.quality import (
    CalibrationQualityReport,
    evaluate_calibration_quality,
)
from annotator.pipeline.calibration.time_sync import (
    estimate_time_offset_grid_search,
    interpolate_eef_poses,
)
from annotator.pipeline.metric_3d.geometry import unproject_pixel_to_cam


@dataclass
class CalibrationResult:
    """Camera calibration result."""

    intrinsics: np.ndarray  # (3, 3)
    rotation: np.ndarray    # (3, 3) cam→base
    translation: np.ndarray  # (3,)
    offset: np.ndarray       # (3,) compatibility alias for primary anchor

    reproj_error_median: float
    reproj_error_95p: float
    reproj_error_per_frame: np.ndarray  # (T,) primary anchor
    num_inliers: int  # Deprecated compatibility alias for n_fit_observations.

    projection_matrix: Optional[np.ndarray] = None
    optimization_success: bool = True

    offsets: Optional[np.ndarray] = None            # (M, 3)
    anchor_names: Optional[List[str]] = None
    reproj_error_per_anchor: Optional[np.ndarray] = None  # (M,)
    num_anchors: int = 1
    tau: float = 0.0
    depth_scale: float = 1.0
    table_height: Optional[float] = None
    eef_visible_anchor_3d: Optional[np.ndarray] = None    # (T, M, 3)
    eef_origin_3d: Optional[np.ndarray] = None            # (T, 3)
    eef_origin_2d_proj: Optional[np.ndarray] = None       # (T, 2)
    quality_report: Optional[CalibrationQualityReport] = None
    n_valid_frames: int = 0
    n_fit_frames: int = 0
    n_holdout_frames: int = 0
    n_anchor_observations: int = 0
    n_fit_observations: int = 0
    n_robust_inliers: int = 0
    holdout_reproj_error_median: float = float("nan")
    holdout_reproj_error_95p: float = float("nan")
    holdout_frame_mask: Optional[np.ndarray] = None
    fit_frame_mask: Optional[np.ndarray] = None


class CameraCalibrator:
    """Jointly calibrates camera extrinsics, visible-anchor offsets, and depth scale."""

    def __init__(
        self,
        config: CalibrationParams,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

    @staticmethod
    def _normalize_anchor_inputs(
        points_2d: np.ndarray,
        valid_mask: np.ndarray,
        anchor_names: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        points_2d = np.asarray(points_2d, dtype=np.float64)
        valid_mask = np.asarray(valid_mask, dtype=bool)

        if points_2d.ndim == 2:
            points_2d = points_2d[:, None, :]
        if valid_mask.ndim == 1:
            valid_mask = valid_mask[:, None]
        if points_2d.shape[:2] != valid_mask.shape:
            raise ValueError(
                f"points_2d shape {points_2d.shape} incompatible with valid_mask {valid_mask.shape}"
            )
        if points_2d.shape[2] != 2:
            raise ValueError(f"expected points_2d[...,2], got {points_2d.shape}")

        n_anchors = points_2d.shape[1]
        if anchor_names is None:
            if n_anchors == 2:
                anchor_names = ["upper", "lower"]
            else:
                anchor_names = [f"anchor_{i}" for i in range(n_anchors)]
        return points_2d, valid_mask, anchor_names

    @staticmethod
    def _rotation_matrix_from_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
        return Rotation.from_quat(quat_wxyz[[1, 2, 3, 0]]).as_matrix()

    def _select_calibration_frames(
        self,
        eef_positions: np.ndarray,
        valid_mask: np.ndarray,
        points_2d: Optional[np.ndarray] = None,
        image_shape: Optional[Tuple[int, int]] = None,
        num_frames: int = 7,
        edge_margin: int = 20,
    ) -> np.ndarray:
        valid_indices = np.where(valid_mask)[0]
        if points_2d is not None and image_shape is not None and len(valid_indices) > 0:
            h, w = image_shape
            keep = np.ones(len(valid_indices), dtype=bool)
            for i, idx in enumerate(valid_indices):
                pt = points_2d[idx]
                if np.isnan(pt).any():
                    keep[i] = False
                    continue
                if (
                    pt[0] < edge_margin or pt[0] > w - edge_margin
                    or pt[1] < edge_margin or pt[1] > h - edge_margin
                ):
                    keep[i] = False
            valid_indices = valid_indices[keep]
        if len(valid_indices) <= num_frames:
            return valid_indices

        z_values = eef_positions[valid_indices, 2]
        bin_edges = np.linspace(z_values.min(), z_values.max() + 1e-6, num_frames + 1)
        selected = []
        for i in range(num_frames):
            in_bin = (z_values >= bin_edges[i]) & (z_values < bin_edges[i + 1])
            bin_indices = valid_indices[in_bin]
            if len(bin_indices) == 0:
                continue
            center = 0.5 * (bin_edges[i] + bin_edges[i + 1])
            chosen = bin_indices[np.argmin(np.abs(eef_positions[bin_indices, 2] - center))]
            selected.append(chosen)
        if len(selected) < num_frames:
            remaining = [idx for idx in valid_indices if idx not in selected]
            selected.extend(remaining[: num_frames - len(selected)])
        return np.array(selected[:num_frames], dtype=int)

    def _compute_visual_points(
        self,
        eef_positions: np.ndarray,
        eef_quaternions: np.ndarray,
        offsets: np.ndarray,
    ) -> np.ndarray:
        t_len = len(eef_positions)
        n_anchors = offsets.shape[0]
        points = np.zeros((t_len, n_anchors, 3), dtype=np.float64)
        for t in range(t_len):
            r_eef = self._rotation_matrix_from_wxyz(eef_quaternions[t])
            points[t] = eef_positions[t][None, :] + (r_eef @ offsets.T).T
        return points

    def _build_holdout_mask(self, observation_mask: np.ndarray) -> np.ndarray:
        """Select deterministic, temporally distributed validation frames."""
        holdout = np.zeros_like(observation_mask, dtype=bool)
        if not bool(getattr(self.config, "calibration_holdout_enabled", True)):
            return holdout

        primary_indices = np.flatnonzero(observation_mask[:, 0])
        min_for_holdout = int(
            getattr(self.config, "calibration_holdout_min_frames", 15)
        )
        min_fit = int(getattr(self.config, "calibration_min_valid_frames", 10))
        if len(primary_indices) < min_for_holdout:
            publishable_min = int(getattr(
                self.config, "calibration_publishable_min_frames", 6,
            ))
            if len(primary_indices) < publishable_min:
                return holdout
            # Small episodes use a deterministic temporal leave-out.  Keeping
            # at least four fit frames is sufficient for PnP; quality.py marks
            # the result weak rather than trusted.
            min_fit = 4
            requested = int(getattr(
                self.config, "calibration_small_holdout_frames", 1,
            ))
            n_holdout = min(
                max(1, requested), len(primary_indices) - min_fit,
            )
            if n_holdout <= 0:
                return holdout
            positions = np.linspace(
                0, len(primary_indices) - 1, n_holdout + 2, dtype=int,
            )[1:-1]
            frame_indices = np.unique(primary_indices[positions])
            holdout[frame_indices] = observation_mask[frame_indices]
            return holdout
        if len(primary_indices) <= min_fit:
            return holdout

        fraction = float(getattr(self.config, "calibration_holdout_fraction", 0.20))
        requested = max(2, int(round(len(primary_indices) * fraction)))
        n_holdout = min(requested, len(primary_indices) - min_fit)
        if n_holdout <= 0:
            return holdout

        # Avoid taking only the trajectory endpoints; evenly spaced interior
        # samples exercise the fitted model across the whole episode.
        positions = np.linspace(
            0, len(primary_indices) - 1, n_holdout + 2, dtype=int,
        )[1:-1]
        frame_indices = np.unique(primary_indices[positions])
        holdout[frame_indices] = observation_mask[frame_indices]
        return holdout

    @staticmethod
    def _trajectory_observability(
        eef_positions: np.ndarray,
        eef_quaternions: np.ndarray,
        frame_mask: np.ndarray,
    ) -> Tuple[float, float]:
        """Return maximum translation and rotation baselines."""
        indices = np.flatnonzero(frame_mask)
        if len(indices) < 2:
            return 0.0, 0.0

        positions = np.asarray(eef_positions, dtype=np.float64)[indices]
        translation_span = float(
            np.max(np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2))
        )

        quaternions_wxyz = np.asarray(eef_quaternions, dtype=np.float64)[indices]
        rotations = Rotation.from_quat(quaternions_wxyz[:, [1, 2, 3, 0]])
        matrices = rotations.as_matrix()
        rotation_span = 0.0
        for i in range(len(matrices)):
            relative = matrices[i].T @ matrices
            cos_angles = np.clip((np.trace(relative, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
            rotation_span = max(rotation_span, float(np.max(np.degrees(np.arccos(cos_angles)))))
        return translation_span, rotation_span

    def _pnp_init_single_anchor(
        self,
        points_2d: np.ndarray,
        eef_positions: np.ndarray,
        eef_quaternions: np.ndarray,
        image_shape: Tuple[int, int],
        initial_focal: Optional[float] = None,
        fixed_intrinsics: Optional[np.ndarray] = None,
        init_offset: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h, w = image_shape
        if fixed_intrinsics is not None:
            intrinsics_to_try = [fixed_intrinsics.astype(np.float64)]
        else:
            focal_estimates = [initial_focal] if initial_focal is not None else [100, 128, 150, 180, 220, 280]
            intrinsics_to_try = [
                np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
                for f in focal_estimates
            ]

        offsets_to_try = [
            np.zeros(3, dtype=np.float64),
            np.array([0.05, 0.0, 0.0]), np.array([-0.05, 0.0, 0.0]),
            np.array([0.0, 0.05, 0.0]), np.array([0.0, -0.05, 0.0]),
            np.array([0.0, 0.0, 0.05]), np.array([0.0, 0.0, -0.05]),
        ]
        if init_offset is not None:
            offsets_to_try.insert(0, np.asarray(init_offset, dtype=np.float64))

        best = None
        best_err = float("inf")
        pnp_flags = []
        for flag_name in (
            "SOLVEPNP_SQPNP",
            "SOLVEPNP_EPNP",
            "SOLVEPNP_ITERATIVE",
        ):
            flag = getattr(cv2, flag_name, None)
            if flag is not None and flag not in pnp_flags:
                pnp_flags.append(flag)
        for k_init in intrinsics_to_try:
            for offset in offsets_to_try:
                visual = self._compute_visual_points(eef_positions, eef_quaternions, offset[None, :])[:, 0, :]
                for flag in pnp_flags:
                    candidates = []
                    try:
                        generic = cv2.solvePnPGeneric(
                            visual.astype(np.float32),
                            points_2d.astype(np.float32),
                            k_init.astype(np.float32),
                            None,
                            flags=flag,
                        )
                        if generic and bool(generic[0]):
                            candidates.extend(zip(generic[1], generic[2]))
                    except Exception:
                        try:
                            ok, rvec, tvec = cv2.solvePnP(
                                visual.astype(np.float32),
                                points_2d.astype(np.float32),
                                k_init.astype(np.float32),
                                None,
                                flags=flag,
                            )
                            if ok:
                                candidates.append((rvec, tvec))
                        except Exception:
                            continue

                    for rvec, tvec in candidates:
                        r_bc, _ = cv2.Rodrigues(rvec)
                        t_bc = np.asarray(tvec).ravel()
                        r_cb = r_bc.T
                        t_cb = -r_bc.T @ t_bc

                        pts_cam = (r_cb.T @ (visual - t_cb).T).T
                        # Cheirality is a hard invariant for every fit point,
                        # not merely for the median point.
                        if not np.isfinite(pts_cam).all() or np.any(
                            pts_cam[:, 2] <= 1e-4
                        ):
                            continue
                        u_proj = (
                            k_init[0, 0] * pts_cam[:, 0] / pts_cam[:, 2]
                            + k_init[0, 2]
                        )
                        v_proj = (
                            k_init[1, 1] * pts_cam[:, 1] / pts_cam[:, 2]
                            + k_init[1, 2]
                        )
                        errors = np.linalg.norm(
                            points_2d - np.column_stack([u_proj, v_proj]),
                            axis=1,
                        )
                        err = float(
                            np.median(errors)
                            + 0.25 * np.percentile(errors, 95)
                        )
                        if err < best_err:
                            best_err = err
                            best = (
                                k_init.copy(), r_cb.copy(), t_cb.copy(),
                                offset.copy(),
                            )

        if best is None:
            k_default = fixed_intrinsics.astype(np.float64) if fixed_intrinsics is not None else np.array(
                [[150.0, 0.0, w / 2], [0.0, 150.0, h / 2], [0.0, 0.0, 1.0]], dtype=np.float64
            )
            return k_default, np.eye(3), np.array([0.0, 0.0, 1.0]), np.zeros(3)
        return best

    @staticmethod
    def _robust_depth_at_anchor(
        depth_map: np.ndarray,
        u: float,
        v: float,
        gripper_mask: Optional[np.ndarray],
        radius: int = 5,
    ) -> float:
        ui = int(round(u))
        vi = int(round(v))
        h, w = depth_map.shape[:2]
        ui = int(np.clip(ui, 0, w - 1))
        vi = int(np.clip(vi, 0, h - 1))
        y0, y1 = max(0, vi - radius), min(h, vi + radius + 1)
        x0, x1 = max(0, ui - radius), min(w, ui + radius + 1)
        patch_depth = depth_map[y0:y1, x0:x1]
        if gripper_mask is not None and gripper_mask.shape[:2] == depth_map.shape[:2]:
            patch_mask = gripper_mask[y0:y1, x0:x1].astype(np.uint8)
            patch_mask = cv2.erode(patch_mask, np.ones((3, 3), np.uint8), iterations=1)
            valid = patch_depth[patch_mask > 0]
            if len(valid) >= 3:
                return float(np.median(valid))
        return float(depth_map[vi, ui])

    @staticmethod
    def _detect_and_backproject_table(
        depth_map: np.ndarray,
        table_mask: Optional[np.ndarray],
        intrinsics: np.ndarray,
        max_points: int = 2000,
        min_points: int = 50,
    ) -> Optional[np.ndarray]:
        if table_mask is None:
            return None
        ys, xs = np.where(table_mask.astype(bool))
        if len(xs) < min_points:
            return None
        if len(xs) > max_points:
            choose = np.linspace(0, len(xs) - 1, max_points, dtype=int)
            xs, ys = xs[choose], ys[choose]
        depths = depth_map[ys, xs]
        valid = (depths > 0.01) & (depths < 5.0)
        if valid.sum() < min_points:
            return None
        xs, ys, depths = xs[valid], ys[valid], depths[valid]
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        x_cam = (xs - cx) * depths / fx
        y_cam = (ys - cy) * depths / fy
        z_cam = depths
        return np.column_stack([x_cam, y_cam, z_cam]).astype(np.float64)

    def calibrate(
        self,
        points_2d: np.ndarray,
        eef_positions: np.ndarray,
        eef_quaternions: np.ndarray,
        valid_mask: np.ndarray,
        image_shape: Tuple[int, int],
        initial_focal: Optional[float] = None,
        depth_at_eef: Optional[np.ndarray] = None,
        fixed_intrinsics: Optional[np.ndarray] = None,
        depth_map: Optional[np.ndarray] = None,
        table_mask: Optional[np.ndarray] = None,
        gripper_masks: Optional[List[np.ndarray]] = None,
        gripper_states: Optional[np.ndarray] = None,
        anchor_names: Optional[List[str]] = None,
        fps: float = 5.0,
        init_offsets: Optional[np.ndarray] = None,
        optimize_offsets: bool = True,
        optimize_intrinsics: Optional[bool] = None,
    ) -> CalibrationResult:
        """Run single-episode calibration.

        Supports both legacy single-anchor inputs `(T,2)` and multi-anchor inputs `(T,M,2)`.

        gripper_states: optional `(T,)` normalized gripper open/close signal in
        [0,1]. Frames where the gripper is actively opening/closing are excluded
        from calibration, because a tracked point sitting on a moving finger no
        longer rigidly follows the EEF and would corrupt the rigid-body fit.
        """
        h, w = image_shape
        points_2d, valid_mask, anchor_names = self._normalize_anchor_inputs(points_2d, valid_mask, anchor_names)
        # 复制一份以便后续 reproj 离群剔除可安全地原地修改，不影响调用方数组
        valid_mask = valid_mask.copy()
        t_len, n_anchors, _ = points_2d.shape

        # 夹爪开合帧门控：追踪点若落在可动 finger 上，开合时会相对 TCP 额外位移，
        # 破坏 anchor=eef_pos+R_eef@offset 的刚性假设。用已有 gripper 开合信号，
        # 把开合变化大的帧从标定中排除（保留足够帧时才排除，避免误删过多）。
        if gripper_states is not None:
            gs = np.asarray(gripper_states, dtype=np.float64).ravel()
            if gs.shape[0] == t_len and t_len >= 3:
                # 每帧的开合活动度：与前后帧的最大变化量
                d_prev = np.abs(np.diff(gs, prepend=gs[0]))
                d_next = np.abs(np.diff(gs, append=gs[-1]))
                gripper_motion = np.maximum(d_prev, d_next)
                thresh = float(getattr(self.config, 'gripper_motion_gate', 0.05))
                min_valid_frames = int(
                    getattr(self.config, 'calibration_min_valid_frames', 10)
                )
                moving = gripper_motion > thresh
                n_remaining = int((valid_mask[:, 0] & ~moving).sum())
                if moving.any() and n_remaining >= min_valid_frames:
                    valid_mask[moving, :] = False
                    self.logger.info(
                        f"  Gripper-motion gate: excluded {int(moving.sum())} opening/closing "
                        f"frames (thresh={thresh:.2f}, {n_remaining} valid frames remain)"
                    )
                elif moving.any():
                    self.logger.info(
                        f"  Gripper-motion gate: {int(moving.sum())} frames moving but only "
                        f"{n_remaining} would remain (<{min_valid_frames}); keeping all"
                    )

        # Keep the post-gate observations separate from the fit mask.  A
        # deterministic temporal subset is held out only when enough frames
        # remain to satisfy the normal minimum-frame requirement.
        observation_mask = valid_mask.copy()
        holdout_mask = self._build_holdout_mask(observation_mask)
        if holdout_mask.any():
            valid_mask[holdout_mask.any(axis=1), :] = False
            self.logger.info(
                "  Calibration holdout: %d frames / %d anchor observations",
                int(holdout_mask.any(axis=1).sum()),
                int(holdout_mask.sum()),
            )

        primary_points = points_2d[:, 0, :]
        primary_valid = valid_mask[:, 0]

        if optimize_intrinsics is None:
            optimize_intrinsics = fixed_intrinsics is None

        selected_indices = self._select_calibration_frames(
            eef_positions,
            primary_valid,
            points_2d=primary_points,
            image_shape=image_shape,
            num_frames=min(7, max(4, int(primary_valid.sum()))),
            edge_margin=int(getattr(
                self.config, "calibration_edge_margin_px", 8,
            )),
        )
        if len(selected_indices) < 4:
            raise ValueError(f"Not enough valid samples for calibration: {len(selected_indices)} < 4")

        selected_mask = np.zeros(t_len, dtype=bool)
        selected_mask[selected_indices] = True
        selected_mask &= primary_valid

        k_init, r_init, t_init, offset0 = self._pnp_init_single_anchor(
            primary_points[selected_mask],
            eef_positions[selected_mask],
            eef_quaternions[selected_mask],
            image_shape=image_shape,
            initial_focal=initial_focal,
            fixed_intrinsics=fixed_intrinsics,
            init_offset=init_offsets[0] if init_offsets is not None and np.asarray(init_offsets).ndim > 1 else init_offsets,
        )

        if init_offsets is None:
            offsets_init = np.repeat(offset0[None, :], n_anchors, axis=0)
        else:
            offsets_init = np.asarray(init_offsets, dtype=np.float64)
            if offsets_init.ndim == 1:
                offsets_init = np.repeat(offsets_init[None, :], n_anchors, axis=0)
        tau_init = estimate_time_offset_grid_search(
            points_2d=points_2d,
            valid_mask=valid_mask,
            intrinsics=fixed_intrinsics if fixed_intrinsics is not None else k_init,
            eef_positions=eef_positions,
            eef_quaternions_wxyz=eef_quaternions,
            init_rotation_cb=r_init,
            init_translation_cb=t_init,
            init_offsets=offsets_init,
            fps=fps,
        )

        table_points_cam = None
        if depth_map is not None:
            depth_map = np.asarray(depth_map, dtype=np.float64)
            table_points_cam = self._detect_and_backproject_table(
                depth_map=depth_map,
                table_mask=table_mask,
                intrinsics=fixed_intrinsics if fixed_intrinsics is not None else k_init,
            )

        # Do not put unobservable variables in the BA state.  The production
        # scene pipeline intentionally performs this stage without a depth map
        # and estimates metric scale later with GripperConsensusCalibrator.  A
        # free ``log_s`` in a 2-D-only objective has a zero Jacobian and used to
        # drift to arbitrary values (observed range: 1e-3 .. 5e2).  The same is
        # true for table height when no table points are present.
        optimize_depth_scale = depth_map is not None
        optimize_table_height = (
            table_points_cam is not None and len(table_points_cam) > 0
        )

        x0 = []
        if optimize_intrinsics:
            x0.extend([k_init[0, 0], k_init[1, 1], k_init[0, 2], k_init[1, 2]])
        rvec_init, _ = cv2.Rodrigues(r_init)
        x0.extend(rvec_init.ravel().tolist())
        x0.extend(t_init.tolist())
        if optimize_offsets:
            x0.extend(offsets_init.ravel().tolist())
        if optimize_depth_scale:
            x0.append(0.0)
        x0.append(tau_init)

        if table_points_cam is not None and len(table_points_cam) > 0:
            pts_base0 = (r_init @ table_points_cam.T).T + t_init
            h_table_init = float(np.median(pts_base0[:, 2]))
        else:
            h_table_init = float(np.median(eef_positions[:, 2]) - 0.05)
        if optimize_table_height:
            x0.append(h_table_init)
        x0 = np.array(x0, dtype=np.float64)

        def unpack_params(x: np.ndarray):
            idx = 0
            if optimize_intrinsics:
                k = np.array([[x[0], 0.0, x[2]], [0.0, x[1], x[3]], [0.0, 0.0, 1.0]], dtype=np.float64)
                idx = 4
            else:
                k = fixed_intrinsics.astype(np.float64) if fixed_intrinsics is not None else k_init.astype(np.float64)
            rvec = x[idx:idx + 3]
            idx += 3
            t_cb = x[idx:idx + 3]
            idx += 3
            if optimize_offsets:
                offsets = x[idx:idx + 3 * n_anchors].reshape(n_anchors, 3)
                idx += 3 * n_anchors
            else:
                offsets = offsets_init.copy()
            if optimize_depth_scale:
                log_s = x[idx]
                idx += 1
                s_depth = float(np.exp(log_s))
            else:
                s_depth = 1.0
            tau = x[idx]
            idx += 1
            if optimize_table_height:
                h_table = x[idx]
            else:
                h_table = h_table_init
            r_cb, _ = cv2.Rodrigues(rvec)
            return k, r_cb, t_cb, offsets, s_depth, float(tau), float(h_table)

        frame_times = np.arange(t_len, dtype=np.float64) / float(fps)
        lambda_3d = 1.0 if depth_map is not None else 0.0
        lambda_table = 0.5 if table_points_cam is not None and len(table_points_cam) > 0 else 0.0
        # 仅在有 3D 深度项(会驱动 scale)时启用 scale 软先验
        lambda_scale_prior = float(getattr(self.config, 'ba_scale_prior_weight', 0.3)) if lambda_3d > 0.0 else 0.0

        # 预计算每个 (t, a) 的 DA3 深度(只依赖深度图/掩码，与优化变量无关)，
        # 这样 3D 残差的"是否存在"在所有迭代中固定，残差向量长度恒定。
        # 这一点至关重要：scipy 的 huber loss 要求残差维度在迭代间不变，
        # 否则会抛 "boolean index did not match" 维度错误。
        depth_at_anchor = np.full((t_len, n_anchors), -1.0, dtype=np.float64)
        if lambda_3d > 0.0:
            for t in range(t_len):
                for a in range(n_anchors):
                    if not valid_mask[t, a]:
                        continue
                    mask_t = gripper_masks[t] if (gripper_masks is not None and t < len(gripper_masks)) else None
                    depth_at_anchor[t, a] = self._robust_depth_at_anchor(
                        depth_map, points_2d[t, a, 0], points_2d[t, a, 1], mask_t
                    )

        # Differentiable cheirality barrier.  A constant behind-camera penalty
        # has zero gradient and can trap BA after it crosses the camera plane.
        MIN_CAMERA_DEPTH = 0.02

        def residuals(x: np.ndarray) -> np.ndarray:
            k, r_cb, t_cb, offsets, s_depth, tau, h_table = unpack_params(x)
            r_bc = r_cb.T
            query_times = frame_times + tau
            pos_interp, quat_interp = interpolate_eef_poses(
                eef_positions, eef_quaternions, frame_times, query_times
            )

            res: List[float] = []
            for t in range(t_len):
                r_eef = self._rotation_matrix_from_wxyz(quat_interp[t])
                for a in range(n_anchors):
                    if not valid_mask[t, a]:
                        continue
                    anchor_base = pos_interp[t] + r_eef @ offsets[a]
                    anchor_cam_pred = r_bc @ (anchor_base - t_cb)
                    z_project = max(
                        float(anchor_cam_pred[2]), MIN_CAMERA_DEPTH,
                    )
                    u_proj = k[0, 0] * anchor_cam_pred[0] / z_project + k[0, 2]
                    v_proj = k[1, 1] * anchor_cam_pred[1] / z_project + k[1, 2]
                    res.extend([
                        (points_2d[t, a, 0] - u_proj) / max(k[0, 0], 1e-6),
                        (points_2d[t, a, 1] - v_proj) / max(k[1, 1], 1e-6),
                    ])
                    # Always append this term so residual dimensionality stays
                    # fixed throughout least-squares iterations.
                    res.append(20.0 * max(
                        0.0,
                        MIN_CAMERA_DEPTH - float(anchor_cam_pred[2]),
                    ))

                    if lambda_3d > 0.0 and depth_at_anchor[t, a] > 0.01:
                        x_cam = s_depth * unproject_pixel_to_cam(
                            points_2d[t, a, 0], points_2d[t, a, 1], depth_at_anchor[t, a], k
                        )
                        diff = x_cam - anchor_cam_pred
                        res.extend((np.sqrt(lambda_3d) * diff).tolist())

            if lambda_table > 0.0:
                table_points_base = (r_cb @ (s_depth * table_points_cam).T).T + t_cb
                z_residuals = table_points_base[:, 2] - h_table
                huber_delta = 0.01
                abs_res = np.abs(z_residuals)
                loss = np.where(
                    abs_res > huber_delta,
                    huber_delta * (abs_res - 0.5 * huber_delta),
                    0.5 * z_residuals ** 2,
                )
                res.extend((np.sqrt(lambda_table) * np.sqrt(loss)).tolist())

            if optimize_offsets:
                for a in range(n_anchors):
                    over = max(0.0, np.linalg.norm(offsets[a]) - self.config.max_offset_norm)
                    res.append(10.0 * over)
            else:
                for a in range(n_anchors):
                    over = max(0.0, np.linalg.norm(offsets[a]) - self.config.max_offset_norm)
                    res.append(10.0 * over)

            if optimize_intrinsics:
                res.extend([
                    0.01 * (k[0, 2] - w / 2.0),
                    0.01 * (k[1, 2] - h / 2.0),
                ])
            res.append(0.1 * tau)
            # scale 软先验：偏好 depth_scale≈1.0(log_s≈0)，防止 3D 深度项把 scale
            # 单方向拉飞(ep5 教训：scale 被压到 0.45)。权重适中，真实尺度差异仍可表达。
            if optimize_depth_scale:
                res.append(
                    float(lambda_scale_prior)
                    * float(np.log(max(s_depth, 1e-6)))
                )
            return np.asarray(res, dtype=np.float64)

        def _solve_and_reproject(x_start: np.ndarray):
            result_local = least_squares(
                residuals,
                x_start,
                loss='huber',
                f_scale=self.config.ba_huber_delta,
                max_nfev=max(1000, self.config.ba_max_iterations * 20),
                verbose=0,
            )
            params_local = unpack_params(result_local.x)
            k_l, r_cb_l, t_cb_l, offsets_l, _s_l, tau_l, _h_l = params_local
            r_bc_l = r_cb_l.T
            pos_l, quat_l = interpolate_eef_poses(
                eef_positions, eef_quaternions, frame_times, frame_times + tau_l
            )
            reproj_l = np.full((t_len, n_anchors), np.nan, dtype=np.float64)
            for tt in range(t_len):
                r_eef_l = self._rotation_matrix_from_wxyz(quat_l[tt])
                for aa in range(n_anchors):
                    if not valid_mask[tt, aa]:
                        continue
                    anchor_base_l = pos_l[tt] + r_eef_l @ offsets_l[aa]
                    anchor_cam_l = r_bc_l @ (anchor_base_l - t_cb_l)
                    if anchor_cam_l[2] <= 1e-5:
                        continue
                    u_l = k_l[0, 0] * anchor_cam_l[0] / anchor_cam_l[2] + k_l[0, 2]
                    v_l = k_l[1, 1] * anchor_cam_l[1] / anchor_cam_l[2] + k_l[1, 2]
                    reproj_l[tt, aa] = np.linalg.norm(points_2d[tt, aa] - np.array([u_l, v_l]))
            return result_local, reproj_l

        result_opt, reproj_first = _solve_and_reproject(x0)

        # reproj 离群帧剔除：第一轮收敛后，去掉 primary anchor 重投影误差离群的帧
        # (robust MAD 阈值)，用清洗后的 valid_mask 重估一次。带回退保护：仅当重估后
        # primary reproj 仍有效且 median 不变差时才采纳，否则完全回退到第一轮结果。
        primary_first = reproj_first[:, 0]
        finite_first = np.isfinite(primary_first)
        # 保守门槛：至少 10 个有效帧才敢剔除，剔除后至少保留 8 帧
        if finite_first.sum() >= 10:
            med = float(np.median(primary_first[finite_first]))
            mad = float(np.median(np.abs(primary_first[finite_first] - med))) + 1e-6
            # 离群判据：误差 > med + 3.5*1.4826*MAD 且绝对超过 10px(更保守)
            outlier_thresh = max(med + 3.5 * 1.4826 * mad, 10.0)
            outlier_frames = finite_first & (primary_first > outlier_thresh)
            n_remaining = int((finite_first & ~outlier_frames).sum())
            if outlier_frames.any() and n_remaining >= 8:
                valid_mask_backup = valid_mask.copy()
                result_backup = result_opt
                valid_mask[outlier_frames, 0] = False
                result_refit, reproj_refit = _solve_and_reproject(result_opt.x)
                primary_refit = reproj_refit[:, 0]
                finite_refit = np.isfinite(primary_refit)
                med_refit = float(np.median(primary_refit[finite_refit])) if finite_refit.any() else float('inf')
                # 采纳条件：refit 后仍有足够有效帧 且 median 不显著变差
                if finite_refit.sum() >= 8 and med_refit <= med + 1.0:
                    result_opt = result_refit
                    self.logger.info(
                        f"  Reproj outlier rejection: dropped {int(outlier_frames.sum())} frames "
                        f"(thresh={outlier_thresh:.1f}px); median {med:.2f}->{med_refit:.2f}px"
                    )
                else:
                    valid_mask = valid_mask_backup
                    result_opt = result_backup
                    self.logger.info(
                        f"  Reproj outlier rejection reverted "
                        f"(refit median {med_refit:.2f} worse than {med:.2f} or too few frames)"
                    )

        k_opt, r_cb_opt, t_cb_opt, offsets_opt, s_depth_opt, tau_opt, h_table_opt = unpack_params(result_opt.x)
        r_bc_opt = r_cb_opt.T
        pos_interp, quat_interp = interpolate_eef_poses(
            eef_positions, eef_quaternions, frame_times, frame_times + tau_opt
        )

        reproj_errors = np.full((t_len, n_anchors), np.nan, dtype=np.float64)
        visible_anchor_3d = np.full((t_len, n_anchors, 3), np.nan, dtype=np.float64)
        origin_proj = np.full((t_len, 2), np.nan, dtype=np.float64)
        for t in range(t_len):
            r_eef = self._rotation_matrix_from_wxyz(quat_interp[t])
            origin_cam = r_bc_opt @ (pos_interp[t] - t_cb_opt)
            if origin_cam[2] > 1e-5:
                origin_proj[t, 0] = k_opt[0, 0] * origin_cam[0] / origin_cam[2] + k_opt[0, 2]
                origin_proj[t, 1] = k_opt[1, 1] * origin_cam[1] / origin_cam[2] + k_opt[1, 2]
            for a in range(n_anchors):
                anchor_base = pos_interp[t] + r_eef @ offsets_opt[a]
                visible_anchor_3d[t, a] = anchor_base
                if not observation_mask[t, a]:
                    continue
                anchor_cam = r_bc_opt @ (anchor_base - t_cb_opt)
                if anchor_cam[2] <= 1e-5:
                    continue
                u_proj = k_opt[0, 0] * anchor_cam[0] / anchor_cam[2] + k_opt[0, 2]
                v_proj = k_opt[1, 1] * anchor_cam[1] / anchor_cam[2] + k_opt[1, 2]
                reproj_errors[t, a] = np.linalg.norm(points_2d[t, a] - np.array([u_proj, v_proj]))

        primary_errors = reproj_errors[:, 0]
        fit_primary = valid_mask[:, 0] & np.isfinite(primary_errors)
        holdout_primary = holdout_mask[:, 0] & np.isfinite(primary_errors)
        if not fit_primary.any():
            # 退化解兜底：BA 收敛到所有 anchor 投影到相机后方(常见于近平面 EEF 轨迹)。
            # 不抛硬错误(否则该 episode 直接 failed)，而是返回 reproj=inf 的结果，
            # 让下游按 calibration_invalid 处理(reproj_median_high)，便于显式标记与分桶。
            self.logger.warning(
                "Calibration degenerate: no anchor projects in front of camera; "
                "returning invalid calibration (reproj=inf)"
            )
            reproj_median = float('inf')
            reproj_95p = float('inf')
            per_anchor = [float('inf')] * n_anchors
        else:
            reproj_median = float(np.median(primary_errors[fit_primary]))
            reproj_95p = float(np.percentile(primary_errors[fit_primary], 95))
            per_anchor = []
            for a in range(n_anchors):
                finite = valid_mask[:, a] & np.isfinite(reproj_errors[:, a])
                per_anchor.append(float(np.median(reproj_errors[finite, a])) if finite.any() else float('nan'))

        if holdout_primary.any():
            holdout_values = primary_errors[holdout_primary]
            holdout_median = float(np.median(holdout_values))
            holdout_95p = float(np.percentile(holdout_values, 95))
            holdout_inlier_limit = float(getattr(
                self.config, "quality_weak_reproj_95p_px", 40.0,
            ))
            holdout_inlier_mask = holdout_values <= holdout_inlier_limit
            n_holdout_inlier_frames = int(holdout_inlier_mask.sum())
            holdout_inlier_fraction = float(
                n_holdout_inlier_frames / max(len(holdout_values), 1)
            )
            holdout_robust_95p = (
                float(np.percentile(holdout_values[holdout_inlier_mask], 95))
                if n_holdout_inlier_frames else float("inf")
            )
        elif holdout_mask.any():
            holdout_median = float("inf")
            holdout_95p = float("inf")
            holdout_robust_95p = float("inf")
            holdout_inlier_fraction = 0.0
            n_holdout_inlier_frames = 0
        else:
            holdout_median = float("nan")
            holdout_95p = float("nan")
            holdout_robust_95p = float("nan")
            holdout_inlier_fraction = 0.0
            n_holdout_inlier_frames = 0

        observed_frames = observation_mask.any(axis=1)
        fit_frames = valid_mask.any(axis=1)
        n_valid_frames = int(observed_frames.sum())
        n_fit_frames = int(fit_frames.sum())
        n_holdout_frames = int(holdout_mask.any(axis=1).sum())
        n_anchor_observations = int(observation_mask.sum())
        n_fit_observations = int(valid_mask.sum())
        # The old 5px threshold is useful as a strict diagnostic, but using it
        # as the publication evidence count contradicts the shared 12px OK
        # reprojection envelope.  Count quality inliers at the explicit OK
        # threshold; weak fits still remain weak and must pass temporal
        # holdout validation.
        robust_threshold = float(getattr(
            self.config,
            "quality_robust_reproj_threshold_px",
            getattr(self.config, "reproj_error_threshold", 5.0),
        ))
        robust_mask = valid_mask & np.isfinite(reproj_errors) & (reproj_errors <= robust_threshold)
        n_robust_inliers = int(robust_mask.sum())
        frame_coverage = float(n_valid_frames / max(t_len, 1))
        observed_indices = np.flatnonzero(observed_frames)
        temporal_span = (
            float((observed_indices[-1] - observed_indices[0] + 1) / max(t_len, 1))
            if len(observed_indices) > 0 else 0.0
        )
        dual_coverage = (
            float(observation_mask.all(axis=1).mean()) if n_anchors > 1 else frame_coverage
        )
        try:
            translation_span, rotation_span = self._trajectory_observability(
                eef_positions, eef_quaternions, observed_frames,
            )
        except (ValueError, FloatingPointError):
            translation_span, rotation_span = 0.0, 0.0

        quality_report = evaluate_calibration_quality(
            config=self.config,
            fit_reproj_median_px=reproj_median,
            fit_reproj_95p_px=reproj_95p,
            holdout_reproj_median_px=holdout_median,
            holdout_reproj_95p_px=holdout_95p,
            holdout_robust_reproj_95p_px=holdout_robust_95p,
            holdout_inlier_fraction=holdout_inlier_fraction,
            n_holdout_inlier_frames=n_holdout_inlier_frames,
            n_total_frames=t_len,
            n_valid_frames=n_valid_frames,
            n_fit_frames=n_fit_frames,
            n_holdout_frames=n_holdout_frames,
            n_anchor_observations=n_anchor_observations,
            n_fit_observations=n_fit_observations,
            n_robust_inliers=n_robust_inliers,
            frame_coverage_ratio=frame_coverage,
            temporal_span_ratio=temporal_span,
            dual_anchor_coverage_ratio=dual_coverage,
            translation_span_m=translation_span,
            rotation_span_deg=rotation_span,
            depth_scale=s_depth_opt,
            time_offset_s=tau_opt,
            optimization_success=bool(result_opt.success),
            robust_inlier_threshold_px=robust_threshold,
        )
        self.logger.info(
            "  Calibration quality: %s (%s reproj %.2f/%.2fpx, "
            "frames=%d fit=%d holdout=%d observations=%d robust=%d@%.1fpx)",
            quality_report.status.value,
            quality_report.reprojection_source,
            quality_report.reproj_median_px,
            quality_report.reproj_95p_px,
            n_valid_frames,
            n_fit_frames,
            n_holdout_frames,
            n_anchor_observations,
            n_robust_inliers,
            robust_threshold,
        )
        if quality_report.reasons:
            self.logger.warning("  Calibration quality reasons: %s", quality_report.reasons)

        return CalibrationResult(
            intrinsics=k_opt,
            rotation=r_cb_opt,
            translation=t_cb_opt,
            offset=offsets_opt[0].copy(),
            reproj_error_median=reproj_median,
            reproj_error_95p=reproj_95p,
            reproj_error_per_frame=primary_errors,
            num_inliers=n_fit_observations,
            optimization_success=bool(result_opt.success),
            offsets=offsets_opt,
            anchor_names=anchor_names,
            reproj_error_per_anchor=np.asarray(per_anchor, dtype=np.float64),
            num_anchors=n_anchors,
            tau=tau_opt,
            depth_scale=s_depth_opt,
            table_height=h_table_opt,
            eef_visible_anchor_3d=visible_anchor_3d,
            eef_origin_3d=pos_interp,
            eef_origin_2d_proj=origin_proj,
            quality_report=quality_report,
            n_valid_frames=n_valid_frames,
            n_fit_frames=n_fit_frames,
            n_holdout_frames=n_holdout_frames,
            n_anchor_observations=n_anchor_observations,
            n_fit_observations=n_fit_observations,
            n_robust_inliers=n_robust_inliers,
            holdout_reproj_error_median=holdout_median,
            holdout_reproj_error_95p=holdout_95p,
            holdout_frame_mask=holdout_mask.any(axis=1),
            fit_frame_mask=valid_mask.any(axis=1),
        )
