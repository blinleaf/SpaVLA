"""3D Scene Graph Builder

三层场景图：
  Static 3D  — 参考帧物体几何（base frame）
  Dynamic 3D — gripper + 被操作物体逐帧轨迹
  Interaction — 接触点 / 抬升高度 / 放置点等交互摘要

用法:
    from annotator.pipeline.scene_graph.scene_3d_builder import SceneGraphBuilder3D
    builder = SceneGraphBuilder3D(cam_to_base=transform)
    static  = builder.build_static_3d(pipeline_result, test_frame_idx)
    dynamic = builder.build_dynamic_3d(eef_positions, gripper_states, ...)
    interaction = builder.build_interaction_3d(static, dynamic)
"""

from __future__ import annotations

import logging
import numpy as np
import cv2
import scipy.sparse
import scipy.sparse.linalg
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Transform dataclass
# ---------------------------------------------------------------------------

@dataclass
class CamToBaseTransform:
    """Camera → base frame similarity transform.

    P_base = R @ (scale * P_cam) + t

    For Bridge dataset (no cam2base file) we use the simplified model:
        R = diag(1, -1, -1)
        t = [0, 0, camera_distance]
    which maps the camera optical frame to a base frame where
    +X = forward, +Y = left, +Z = up (robot convention).
    """
    R: np.ndarray           # (3, 3)
    t: np.ndarray           # (3,)
    camera_distance: float  # metres, estimated from depth corrector
    method: str             # 'simplified' | 'eef_validated' | 'pnp' | 'similarity_3d'
    scale: float = 1.0      # depth scale factor (similarity transform)
    eef_validation_rmse: Optional[float] = None  # metres

    def transform(self, pts_cam: np.ndarray) -> np.ndarray:
        """Transform (N, 3) points from camera to base frame."""
        return (self.R @ (self.scale * pts_cam).T).T + self.t

    def to_dict(self) -> Dict[str, Any]:
        return {
            "R": self.R.tolist(),
            "t": self.t.tolist(),
            "camera_distance": float(self.camera_distance),
            "method": self.method,
            "scale": float(self.scale),
            "eef_validation_rmse": (
                float(self.eef_validation_rmse)
                if self.eef_validation_rmse is not None else None
            ),
        }


# ---------------------------------------------------------------------------
# Static 3D dataclasses
# ---------------------------------------------------------------------------

@dataclass
class Object3D:
    """Single object in static 3D scene."""
    label: str
    center_camera: np.ndarray    # (3,) camera frame
    center_base: np.ndarray      # (3,) base frame
    extent_table: np.ndarray     # (3,) [L, W, H] metres
    height_above_table: float    # metres
    yaw_table: float             # radians, PCA principal axis in table plane
    confidence: float
    support_type: str
    shape_family: str
    quality_flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "center_camera": [round(float(v), 4) for v in self.center_camera],
            "center_base": [round(float(v), 4) for v in self.center_base],
            "extent_table_m": [round(float(v), 4) for v in self.extent_table],
            "height_above_table_m": round(float(self.height_above_table), 4),
            "yaw_table_rad": round(float(self.yaw_table), 4),
            "confidence": round(float(self.confidence), 4),
            "support_type": self.support_type,
            "shape_family": self.shape_family,
            "quality_flags": self.quality_flags,
        }


@dataclass
class Static3DScene:
    """Static scene geometry at reference frame."""
    reference_frame_idx: int
    objects: List[Object3D]
    table_plane_base: Optional[Dict[str, Any]]
    cam_to_base: CamToBaseTransform

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reference_frame_idx": self.reference_frame_idx,
            "objects": [o.to_dict() for o in self.objects],
            "table_plane_base": self.table_plane_base,
            "cam_to_base": self.cam_to_base.to_dict(),
        }


# ---------------------------------------------------------------------------
# Dynamic 3D dataclasses
# ---------------------------------------------------------------------------

@dataclass
class GripperTrajectory:
    """Per-frame gripper state in base frame."""
    positions_base: np.ndarray       # (T, 3)
    heights_above_table: np.ndarray  # (T,)
    openings: Optional[np.ndarray]   # (T,) normalised [0, 1] or None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "positions_base": [[round(float(v), 4) for v in row]
                               for row in self.positions_base],
            "heights_above_table": [round(float(v), 4)
                                    for v in self.heights_above_table],
            "openings": (
                [round(float(v), 4) for v in self.openings]
                if self.openings is not None else None
            ),
        }


@dataclass
class ObjectTrajectory:
    """Per-frame manipulated-object state in base frame."""
    label: str
    centers_base: np.ndarray          # (T, 3)
    heights_above_table: np.ndarray   # (T,)
    distances_to_gripper: np.ndarray  # (T,)
    observed_centers_base: Optional[np.ndarray] = None   # (T, 3)
    smoothed_centers_base: Optional[np.ndarray] = None   # (T, 3)
    relative_positions_to_gripper: Optional[np.ndarray] = None  # (T, 3)
    trajectory_valid_mask: Optional[np.ndarray] = None   # (T,)
    trajectory_confidence: Optional[np.ndarray] = None   # (T,)
    refinement_source: str = "raw"   # raw / stage1 / stage2
    refinement_window: Optional[List[int]] = None

    def to_dict(self) -> Dict[str, Any]:
        def _coordinate(value):
            # A frame with no usable mask/depth has NaN coordinates in memory.
            # Keep its slot and validity flag so later frames stay aligned.
            return None if np.isnan(value) else round(float(value), 4)

        def _rows(arr):
            return [[_coordinate(v) for v in row] for row in arr] if arr is not None else None

        def _vals(arr):
            return [_coordinate(v) for v in arr] if arr is not None else None

        def _bools(arr):
            return ([bool(v) for v in arr] if arr is not None else None)
        return {
            "label": self.label,
            "centers_base": _rows(self.centers_base),
            "observed_centers_base": _rows(self.observed_centers_base),
            "smoothed_centers_base": _rows(self.smoothed_centers_base),
            "relative_positions_to_gripper": _rows(self.relative_positions_to_gripper),
            "heights_above_table": _vals(self.heights_above_table),
            "distances_to_gripper": _vals(self.distances_to_gripper),
            "trajectory_valid_mask": _bools(self.trajectory_valid_mask),
            "trajectory_confidence": _vals(self.trajectory_confidence),
            "refinement_source": self.refinement_source,
            "refinement_window": self.refinement_window,
        }


@dataclass
class Dynamic3DScene:
    """Per-frame dynamic trajectories."""
    n_frames: int
    gripper_trajectory: GripperTrajectory
    object_trajectory: Optional[ObjectTrajectory]
    keyframes: Dict[str, int]   # event_name → frame_index
    # 逐帧"全物体"轨迹 {label: ObjectTrajectory}。object_trajectory 仍指向被操作
    # 物体（兼容旧字段）；此字典覆盖场景里所有检出物体，供逐帧场景重建/校验。
    object_trajectories: Optional[Dict[str, ObjectTrajectory]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_frames": self.n_frames,
            "gripper_trajectory": self.gripper_trajectory.to_dict(),
            "object_trajectory": (
                self.object_trajectory.to_dict()
                if self.object_trajectory is not None else None
            ),
            "object_trajectories": (
                {lbl: traj.to_dict() for lbl, traj in self.object_trajectories.items()}
                if self.object_trajectories else None
            ),
            "keyframes": self.keyframes,
        }


# ---------------------------------------------------------------------------
# Interaction layer dataclass
# ---------------------------------------------------------------------------

@dataclass
class Interaction3D:
    """Interaction summary derived from static + dynamic scenes."""
    manipulated_object_id: Optional[str]
    manipulated_object_source: str  # 'vlm' | 'subtask_text' | 'geometric' | 'unknown'
    contact_frame: Optional[int]
    contact_point_base: Optional[np.ndarray]  # (3,)
    contact_height_above_table: Optional[float]
    lift_height_max: Optional[float]
    place_frame: Optional[int]
    place_point_base: Optional[np.ndarray]    # (3,)
    place_height_above_table: Optional[float]
    gripper_to_object_min_dist: Optional[float]
    trajectory_length_base: Optional[float]
    contact_interval: Optional[List[int]] = None
    min_relative_distance: Optional[float] = None
    relative_motion_stability: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        def _v3(arr):
            return [round(float(v), 4) for v in arr] if arr is not None else None
        def _f(v):
            return round(float(v), 4) if v is not None else None
        return {
            "manipulated_object_id": self.manipulated_object_id,
            "manipulated_object_source": self.manipulated_object_source,
            "contact_frame": self.contact_frame,
            "contact_point_base": _v3(self.contact_point_base),
            "contact_height_above_table": _f(self.contact_height_above_table),
            "lift_height_max": _f(self.lift_height_max),
            "place_frame": self.place_frame,
            "place_point_base": _v3(self.place_point_base),
            "place_height_above_table": _f(self.place_height_above_table),
            "gripper_to_object_min_dist": _f(self.gripper_to_object_min_dist),
            "trajectory_length_base": _f(self.trajectory_length_base),
            "contact_interval": self.contact_interval,
            "min_relative_distance": _f(self.min_relative_distance),
            "relative_motion_stability": _f(self.relative_motion_stability),
        }


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

class Scene3DBuilder:
    """Builds static / dynamic / interaction 3D layers."""

    def __init__(self, log: Optional[logging.Logger] = None):
        self.log = log or logger

    # ---- cam → base transform ------------------------------------------------

    @staticmethod
    def _svd_procrustes(
        P_src: np.ndarray, P_tgt: np.ndarray,
    ) -> tuple:
        """SVD rigid-body alignment: find R, t s.t. P_tgt ≈ R @ P_src + t.

        Args:
            P_src: (N, 3) source points (camera frame).
            P_tgt: (N, 3) target points (base frame).

        Returns:
            (R, t, rmse) — (3,3) rotation, (3,) translation, scalar RMSE.
        """
        centroid_src = P_src.mean(axis=0)
        centroid_tgt = P_tgt.mean(axis=0)
        Ps = P_src - centroid_src
        Pt = P_tgt - centroid_tgt
        H = Ps.T @ Pt                       # (3, 3)
        U, S, Vt = np.linalg.svd(H)
        # Ensure proper rotation (det = +1)
        d = np.linalg.det(Vt.T @ U.T)
        sign_diag = np.diag([1.0, 1.0, d])
        R = Vt.T @ sign_diag @ U.T
        t = centroid_tgt - R @ centroid_src
        residuals = (R @ P_src.T).T + t - P_tgt
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        return R, t, rmse

    def estimate_cam_to_base(
        self,
        camera_distance: float,
        eef_positions: Optional[np.ndarray] = None,
        eef_2d_points: Optional[np.ndarray] = None,
        eef_visibility: Optional[np.ndarray] = None,
        depth_corrected: Optional[np.ndarray] = None,
        K: Optional[np.ndarray] = None,
    ) -> CamToBaseTransform:
        """Build cam→base transform, preferring PnP when data allows.

        Uses cv2.solvePnPRansac with 2D pixel points + 3D base coordinates
        to solve for the camera extrinsics directly — no depth map needed.
        """
        # Simplified (fallback) model
        R_simple = np.diag([1.0, -1.0, -1.0])
        t_simple = np.array([0.0, 0.0, camera_distance])
        R, t = R_simple, t_simple
        rmse = None
        method = "simplified"

        # Try PnP with EEF 2D-3D correspondences
        if (eef_positions is not None and eef_2d_points is not None
                and eef_visibility is not None and K is not None):
            valid = eef_visibility.astype(bool)
            n_valid = int(valid.sum())
            if n_valid >= 4:
                fx, fy = K[0, 0], K[1, 1]

                # --- Action-consistency filter (no depth needed) ---
                valid_indices = np.where(valid)[0]
                action_ok_mask = np.ones(len(valid_indices), dtype=bool)

                # Use a fixed z_mean from camera_distance for approximate
                # 3D→2D projection direction check
                z_mean = camera_distance

                for ii in range(len(valid_indices)):
                    ti = valid_indices[ii]
                    if ti == 0:
                        continue
                    if not valid[ti - 1]:
                        continue
                    delta_base_3d = eef_positions[ti] - eef_positions[ti - 1]
                    delta_2d = eef_2d_points[ti] - eef_2d_points[ti - 1]
                    norm_2d = np.linalg.norm(delta_2d)
                    if norm_2d < 1.0:
                        continue  # sub-pixel movement, skip

                    # Project 3D displacement to approximate 2D displacement
                    delta_cam = R_simple.T @ delta_base_3d
                    expected_du = fx * delta_cam[0] / z_mean
                    expected_dv = fy * delta_cam[1] / z_mean
                    expected_2d = np.array([expected_du, expected_dv])
                    norm_exp = np.linalg.norm(expected_2d)
                    if norm_exp < 0.5:
                        continue

                    cos_val = np.dot(delta_2d, expected_2d) / (norm_2d * norm_exp)
                    mag_ratio = norm_2d / norm_exp if norm_exp > 0 else 999.0

                    if cos_val < 0.3 or mag_ratio > 5.0:
                        action_ok_mask[ii] = False

                n_action_filtered = int((~action_ok_mask).sum())
                if n_action_filtered > 0:
                    self.log.info(
                        f"  action filter: removed {n_action_filtered}"
                        f"/{len(action_ok_mask)} drift frames"
                    )

                # Filtered 2D-3D correspondences
                ok_indices = valid_indices[action_ok_mask]
                pts_2d = eef_2d_points[ok_indices].astype(np.float64)
                pts_3d = eef_positions[ok_indices].astype(np.float64)
                n_ok = len(pts_2d)

                if n_ok >= 4:
                    # PnP: solve for world(base)→camera transform
                    dist_coeffs = np.zeros(4)
                    success, rvec, tvec, inliers = cv2.solvePnPRansac(
                        pts_3d, pts_2d, K.astype(np.float64), dist_coeffs,
                        iterationsCount=200,
                        reprojectionError=8.0,
                        flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                    if success and inliers is not None and len(inliers) >= 4:
                        R_pnp, _ = cv2.Rodrigues(rvec)
                        t_pnp = tvec.ravel()
                        # PnP gives base→cam: p_cam = R_pnp @ p_base + t_pnp
                        # We need cam→base: p_base = R_cb @ p_cam + t_cb
                        R_cb = R_pnp.T
                        t_cb = -R_pnp.T @ t_pnp

                        # Compute reprojection RMSE in pixels
                        proj_2d, _ = cv2.projectPoints(
                            pts_3d, rvec, tvec,
                            K.astype(np.float64), dist_coeffs,
                        )
                        proj_2d = proj_2d.reshape(-1, 2)
                        reproj_err = np.sqrt(np.mean(
                            (proj_2d - pts_2d) ** 2
                        ))

                        n_inliers = len(inliers)
                        self.log.info(
                            f"  cam→base PnP: reproj={reproj_err:.1f}px, "
                            f"inliers={n_inliers}/{n_ok}"
                        )

                        R, t = R_cb, t_cb
                        # Store pixel reprojection error (not metres)
                        rmse = float(reproj_err)
                        method = "pnp"
                    else:
                        n_inl = len(inliers) if inliers is not None else 0
                        self.log.info(
                            f"  cam→base PnP failed: success={success}, "
                            f"inliers={n_inl}/{n_ok} — using simplified"
                        )
                else:
                    self.log.info(
                        f"  cam→base: only {n_ok} pts after action filter "
                        f"(need ≥4) — using simplified"
                    )

        return CamToBaseTransform(
            R=R, t=t,
            camera_distance=camera_distance,
            method=method,
            eef_validation_rmse=rmse,
        )

    # ---- static 3D -----------------------------------------------------------

    def build_static_3d(
        self,
        object_metrics: Dict,
        cam_to_base: CamToBaseTransform,
        test_frame_idx: int,
        table_plane: Optional[tuple] = None,
        alignment_3d=None,
    ) -> Static3DScene:
        """Build static 3D scene from per-object metrics (camera frame).

        When ``alignment_3d`` (Alignment3DResult) is provided we use the
        well-calibrated similarity transform X_base = R_cb @ (scale*X_cam)+t_cb
        — the same recipe the reprojection eval uses — instead of the older
        PnP/fallback ``cam_to_base``. Object metrics are in the camera frame
        (gravity mode), so the depth ``scale`` MUST be applied here; doing it in
        a single place avoids double-scaling.
        """
        if alignment_3d is not None:
            R = alignment_3d.R_cb
            t = alignment_3d.t_cb
            scale = float(alignment_3d.scale)
            # Keep cam_to_base in the result for provenance, but tag the method.
            cam_to_base = CamToBaseTransform(
                R=R, t=t,
                camera_distance=cam_to_base.camera_distance,
                method="similarity_3d",
                scale=scale,
                eef_validation_rmse=cam_to_base.eef_validation_rmse,
            )
        else:
            R = cam_to_base.R
            t = cam_to_base.t
            scale = float(cam_to_base.scale)

        # Table plane → base frame (normal rotates; the supporting point is the
        # plane origin in cam, similarity-transformed to base).
        table_plane_base = None
        if table_plane is not None:
            normal_cam, d_cam = table_plane
            normal_base = R @ normal_cam
            nb = np.linalg.norm(normal_base)
            if nb > 1e-9:
                normal_base = normal_base / nb
            origin_cam = normal_cam * d_cam
            origin_base = R @ (scale * origin_cam) + t
            table_plane_base = {
                "normal": [round(float(v), 4) for v in normal_base],
                "d": round(float(d_cam), 4),
                "origin_base": [round(float(v), 4) for v in origin_base],
            }

        objects: List[Object3D] = []
        for label, m in object_metrics.items():
            center_cam = np.asarray(m.center, dtype=np.float64)
            center_base = R @ (scale * center_cam) + t

            h_above = float(
                m.protrusion_height
                if m.protrusion_height and m.protrusion_height > 0.005
                else m.height
            )

            # Yaw from OBB first principal axis projected onto base XY plane.
            # OBB rotation is in the camera frame, so rotate the axis into base
            # frame first (scale is irrelevant for a direction vector).
            yaw = 0.0
            if m.obb_rotation is not None:
                axis_base = R @ m.obb_rotation[:, 0]
                yaw = float(np.arctan2(axis_base[1], axis_base[0]))

            objects.append(Object3D(
                label=label,
                center_camera=center_cam,
                center_base=center_base,
                extent_table=np.array([m.length, m.width, m.height]),
                height_above_table=h_above,
                yaw_table=yaw,
                confidence=float(m.confidence),
                support_type=m.support_type,
                shape_family=m.shape_family,
                quality_flags=sorted(m.quality_flags),
            ))

        return Static3DScene(
            reference_frame_idx=test_frame_idx,
            objects=objects,
            table_plane_base=table_plane_base,
            cam_to_base=cam_to_base,
        )

    # ---- dynamic 3D ----------------------------------------------------------

    def build_dynamic_3d(
        self,
        eef_positions: np.ndarray,
        gripper_states: Optional[np.ndarray],
        seg_result,
        images,
        depth_corrected: Optional[np.ndarray],
        K: np.ndarray,
        cam_to_base: CamToBaseTransform,
        table_z_base: float = 0.0,
        manipulated_object_label: Optional[str] = None,
        subtasks: Optional[list] = None,
        alignment_3d=None,
        object_metrics: Optional[Dict[str, Any]] = None,
        eef_semantics: str = "eef_kin",
    ) -> Dynamic3DScene:
        """Build per-frame dynamic trajectories."""
        T = len(eef_positions)
        if alignment_3d is not None:
            R = alignment_3d.R_cb
            t_vec = alignment_3d.t_cb
            scale = alignment_3d.scale
        else:
            R = cam_to_base.R
            t_vec = cam_to_base.t
            scale = cam_to_base.scale

        # -- Gripper trajectory (already in base frame) --
        heights = eef_positions[:, 2] - table_z_base
        gripper_traj = GripperTrajectory(
            positions_base=eef_positions.copy(),
            heights_above_table=heights,
            openings=gripper_states.copy() if gripper_states is not None else None,
        )

        # -- Identify manipulated object --
        manip_label = manipulated_object_label
        if manip_label is None and subtasks is not None:
            manip_label = self._find_manip_from_subtasks(subtasks, seg_result)
        if manip_label is None and seg_result is not None:
            manip_label = self._find_manip_geometric(
                seg_result, eef_positions, depth_corrected, K, R, t_vec, table_z_base,
            )

        # -- Object trajectory (manipulated object, kept for compatibility) --
        obj_traj = None
        if manip_label is not None and seg_result is not None:
            obj_traj = self._build_object_trajectory(
                manip_label, seg_result, depth_corrected, K, R, t_vec,
                eef_positions, table_z_base, T, scale=scale,
                object_metrics=object_metrics,
            )

        # -- All-object per-frame trajectories --
        # 对每个检出物体逐帧反投影出 base 系中心，形成完整逐帧场景。被操作物体
        # 复用上面已建的轨迹（含 stage-2 精修），避免重复计算。
        object_trajectories: Dict[str, ObjectTrajectory] = {}
        if seg_result is not None:
            for tr in seg_result.tracks:
                lbl = tr.text_label
                if not lbl:
                    continue
                # 跳过夹爪（不是场景物体）
                if "gripper" in lbl.lower():
                    continue
                if lbl == manip_label and obj_traj is not None:
                    object_trajectories[lbl] = obj_traj
                    continue
                traj = self._build_object_trajectory(
                    lbl, seg_result, depth_corrected, K, R, t_vec,
                    eef_positions, table_z_base, T, scale=scale,
                    object_metrics=object_metrics,
                )
                if traj is not None:
                    object_trajectories[lbl] = traj

        # -- Keyframes --
        keyframes: Dict[str, int] = {}
        if subtasks:
            for i, st in enumerate(subtasks):
                if isinstance(st, dict):
                    if 'start_frame' in st:
                        keyframes[f"subtask_{i}_start"] = int(st['start_frame'])
                    if 'end_frame' in st:
                        keyframes[f"subtask_{i}_end"] = int(st['end_frame'])

        if obj_traj is not None:
            dists = obj_traj.distances_to_gripper
            finite_mask = np.isfinite(dists)
            if finite_mask.any():
                keyframes["contact_frame"] = int(np.argmin(
                    np.where(finite_mask, dists, np.inf)
                ))
            h = obj_traj.heights_above_table
            finite_h = np.isfinite(h)
            if finite_h.any():
                keyframes["lift_frame"] = int(np.argmax(
                    np.where(finite_h, h, -np.inf)
                ))
        else:
            # Fallback: use gripper height
            keyframes["lift_frame"] = int(np.argmax(heights))

        return Dynamic3DScene(
            n_frames=T,
            gripper_trajectory=gripper_traj,
            object_trajectory=obj_traj,
            keyframes=keyframes,
            object_trajectories=object_trajectories or None,
        )

    # ---- interaction layer ---------------------------------------------------

    def build_interaction_3d(
        self,
        dynamic: Dynamic3DScene,
        eef_positions: np.ndarray,
    ) -> Interaction3D:
        """Derive interaction summary from dynamic scene."""
        gt = dynamic.gripper_trajectory
        ot = dynamic.object_trajectory
        kf = dynamic.keyframes

        manip_label = ot.label if ot is not None else None
        manip_src = "geometric" if ot is not None else "unknown"

        contact_frame = kf.get("contact_frame")
        contact_pt = eef_positions[contact_frame] if contact_frame is not None else None
        contact_h = (
            float(gt.heights_above_table[contact_frame])
            if contact_frame is not None else None
        )

        lift_h_max = float(gt.heights_above_table.max())

        # Place detection: last subtask end, or last frame
        place_frame = None
        place_pt = None
        place_h = None
        for k in sorted(kf.keys()):
            if "end" in k:
                place_frame = kf[k]
        if place_frame is not None:
            place_pt = eef_positions[min(place_frame, len(eef_positions) - 1)]
            place_h = float(gt.heights_above_table[
                min(place_frame, len(gt.heights_above_table) - 1)
            ])

        gripper_obj_min = None
        contact_interval = None
        relative_motion_stability = None
        if ot is not None:
            finite = np.isfinite(ot.distances_to_gripper)
            if finite.any():
                gripper_obj_min = float(ot.distances_to_gripper[finite].min())
                near = np.where(np.where(finite, ot.distances_to_gripper, np.inf) <= (gripper_obj_min + 0.03))[0]
                if len(near) > 0:
                    contact_interval = [int(near[0]), int(near[-1])]
            if ot.relative_positions_to_gripper is not None and len(ot.relative_positions_to_gripper) >= 2:
                rel = ot.relative_positions_to_gripper
                rel_valid = np.isfinite(rel).all(axis=1)
                if rel_valid.sum() >= 2:
                    rel_diffs = np.diff(rel[rel_valid], axis=0)
                    relative_motion_stability = float(np.mean(np.linalg.norm(rel_diffs, axis=1)))

        # Trajectory arc length
        diffs = np.diff(eef_positions, axis=0)
        traj_len = float(np.sum(np.linalg.norm(diffs, axis=1)))

        return Interaction3D(
            manipulated_object_id=manip_label,
            manipulated_object_source=manip_src,
            contact_frame=contact_frame,
            contact_point_base=contact_pt,
            contact_height_above_table=contact_h,
            lift_height_max=lift_h_max,
            place_frame=place_frame,
            place_point_base=place_pt,
            place_height_above_table=place_h,
            gripper_to_object_min_dist=gripper_obj_min,
            trajectory_length_base=traj_len,
            contact_interval=contact_interval,
            min_relative_distance=gripper_obj_min,
            relative_motion_stability=relative_motion_stability,
        )

    # ---- private helpers -----------------------------------------------------

    @staticmethod
    def _smooth_trajectory(
        centers: np.ndarray,  # (T, 3), NaN for invalid frames
        valid: np.ndarray,    # (T,) bool
        lam_vel: float = 1.0,
        lam_acc: float = 0.1,
    ) -> np.ndarray:
        """Smooth trajectory with constant-velocity prior via sparse linear solve.

        min Σ_t w_t ||x_t - z_t||² + λ_vel Σ ||x_{t+1}-x_t||² + λ_acc Σ ||x_{t+2}-2x_{t+1}+x_t||²
        """
        T = len(centers)
        w = valid.astype(float)

        # Build system: (W + λ_vel L_vel + λ_acc L_acc) x = W z
        # Velocity: first-difference matrix D1 (T-1, T)
        # Acceleration: second-difference matrix D2 (T-2, T)
        diags_vel = [-np.ones(T - 1), np.ones(T - 1)]
        D1 = scipy.sparse.diags(diags_vel, [0, 1], shape=(T - 1, T), format='csr')
        L_vel = D1.T @ D1

        diags_acc = [np.ones(T - 2), -2 * np.ones(T - 2), np.ones(T - 2)]
        D2 = scipy.sparse.diags(diags_acc, [0, 1, 2], shape=(T - 2, T), format='csr')
        L_acc = D2.T @ D2

        W = scipy.sparse.diags(w, 0, format='csr')
        A = W + lam_vel * L_vel + lam_acc * L_acc

        result = centers.copy()
        for dim in range(3):
            z = np.where(valid, centers[:, dim], 0.0)
            b = W @ z
            x_smooth = scipy.sparse.linalg.spsolve(A, b)
            result[:, dim] = x_smooth

        return result

    def _find_manip_from_subtasks(self, subtasks, seg_result) -> Optional[str]:
        """Parse subtask text to find manipulated object label."""
        if seg_result is None:
            return None
        track_labels = {t.text_label.lower(): t.text_label for t in seg_result.tracks}
        for st in subtasks:
            text = st.get('description', '') if isinstance(st, dict) else str(st)
            text_lower = text.lower()
            for key, label in track_labels.items():
                if key in text_lower:
                    return label
        return None

    def _find_manip_geometric(
        self, seg_result, eef_positions, depth_corrected, K, R, t_vec, table_z_base,
    ) -> Optional[str]:
        """Select object whose gripper distance varies the most."""
        if depth_corrected is None:
            return None
        best_label = None
        best_range = -1.0
        test_idx = len(eef_positions) // 2

        for track in seg_result.tracks:
            label = track.text_label
            if label.lower() in ('tabletop', 'table', 'tray'):
                continue
            if test_idx >= len(track.masks):
                continue
            mask = track.masks[test_idx]
            if mask.sum() < 50:
                continue

            ys, xs = np.where(mask.astype(bool))
            H_d, W_d = depth_corrected.shape[:2]
            vi = np.clip(ys, 0, H_d - 1)
            ui = np.clip(xs, 0, W_d - 1)
            z_vals = depth_corrected[vi, ui]
            z_med = float(np.median(z_vals[z_vals > 0.01])) if (z_vals > 0.01).any() else 0.0
            if z_med < 0.01:
                continue

            cu, cv = float(np.mean(xs)), float(np.mean(ys))
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            p_cam = np.array([(cu - cx) * z_med / fx, (cv - cy) * z_med / fy, z_med])
            p_base = R @ p_cam + t_vec

            dists = np.linalg.norm(eef_positions - p_base, axis=1)
            d_range = float(dists.max() - dists.min())
            if d_range > best_range:
                best_range = d_range
                best_label = label

        return best_label

    def _build_object_trajectory(
        self, label, seg_result, depth_corrected, K, R, t_vec,
        eef_positions, table_z_base, T, scale: float = 1.0,
        object_metrics: Optional[Dict[str, Any]] = None,
    ) -> Optional[ObjectTrajectory]:
        """Build per-frame trajectory for the manipulated object."""
        track = None
        for tr in seg_result.tracks:
            if tr.text_label == label:
                track = tr
                break
        if track is None:
            return None

        metrics = object_metrics.get(label) if object_metrics is not None else None
        observed_centers = None
        smoothed_centers = None
        valid_mask = None
        relative_positions = None
        trajectory_confidence = None
        refinement_source = "raw"
        refinement_window = None

        centers_base = np.full((T, 3), np.nan)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        for ti in range(min(T, len(track.masks))):
            mask = track.masks[ti]
            if mask.sum() < 10:
                continue
            ys, xs = np.where(mask.astype(bool))

            if depth_corrected is not None:
                H_d, W_d = depth_corrected.shape[:2]
                vi = np.clip(ys, 0, H_d - 1)
                ui = np.clip(xs, 0, W_d - 1)
                z_vals = depth_corrected[vi, ui]
                good = z_vals > 0.01
                if not good.any():
                    continue
                z_med = float(np.median(z_vals[good]))
            else:
                z_med = 0.8  # fallback

            cu, cv = float(np.mean(xs)), float(np.mean(ys))
            p_cam = np.array([(cu - cx) * z_med / fx, (cv - cy) * z_med / fy, z_med])
            centers_base[ti] = R @ (scale * p_cam) + t_vec

        # --- Temporal smoothing via sparse linear system ---
        valid = np.isfinite(centers_base[:, 0])
        observed_centers = centers_base.copy()
        if valid.sum() >= 3:
            centers_base = self._smooth_trajectory(centers_base, valid)
        smoothed_centers = centers_base.copy()

        if metrics is not None:
            if getattr(metrics, "trajectory_observed_centers", None) is not None:
                observed_centers = metrics.trajectory_observed_centers.copy()
            if getattr(metrics, "trajectory_smoothed_centers", None) is not None:
                centers_base = metrics.trajectory_smoothed_centers.copy()
                smoothed_centers = metrics.trajectory_smoothed_centers.copy()
            if getattr(metrics, "trajectory_valid_mask", None) is not None:
                valid = metrics.trajectory_valid_mask.astype(bool).copy()
            if getattr(metrics, "trajectory_relative_positions_to_eef", None) is not None:
                relative_positions = metrics.trajectory_relative_positions_to_eef.copy()
            if getattr(metrics, "trajectory_confidence", None) is not None:
                trajectory_confidence = metrics.trajectory_confidence.copy()
            refinement_source = getattr(metrics, "refinement_source", "raw") or "raw"
            if getattr(metrics, "trajectory_refinement_window", None) is not None:
                refinement_window = list(metrics.trajectory_refinement_window)

        if relative_positions is None:
            relative_positions = centers_base - eef_positions
        if trajectory_confidence is None:
            trajectory_confidence = valid.astype(np.float32)
        valid_mask = valid.astype(bool)

        heights = centers_base[:, 2] - table_z_base
        dists = np.linalg.norm(centers_base - eef_positions, axis=1)

        return ObjectTrajectory(
            label=label,
            centers_base=centers_base,
            heights_above_table=heights,
            distances_to_gripper=dists,
            observed_centers_base=observed_centers,
            smoothed_centers_base=smoothed_centers,
            relative_positions_to_gripper=relative_positions,
            trajectory_valid_mask=valid_mask,
            trajectory_confidence=trajectory_confidence,
            refinement_source=refinement_source,
            refinement_window=refinement_window,
        )
