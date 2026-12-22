"""
Multi-view depth → unified point cloud fusion.

Takes metric depth (uint16 mm, 180×320) from ext1_cam / ext2_cam,
back-projects into camera frame, transforms to a common reference frame
(robot base or left_cam), and outputs a fused coloured point cloud.

Calibration assembly supports three tiers:
  Tier1 – cam2base_extrinsic_superset (both ext cameras have cam→base)
  Tier2 – cam2base + cam2cam  (one ext has cam→base, derive the other)
  Tier3 – cam2cam only        (left_cam = identity)
"""

from __future__ import annotations

import json
import logging
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class CameraView:
    """One camera's data for a single frame."""
    name: str                        # "ext1_cam" / "ext2_cam"
    depth: np.ndarray                # (H, W) uint16 mm
    rgb: Optional[np.ndarray]        # (H, W, 3) uint8, may be None
    K: np.ndarray                    # (3, 3) scaled to depth resolution
    T_cam2ref: np.ndarray            # (4, 4) cam → unified reference


@dataclass
class FusedPointCloud:
    """Fused point cloud from multiple camera views."""
    xyz: np.ndarray                  # (N, 3) float32
    rgb: np.ndarray                  # (N, 3) uint8
    camera_ids: np.ndarray           # (N,) int – source camera index
    ref_frame: str                   # "base" or "left_cam"


# ---------------------------------------------------------------------------
# Projector
# ---------------------------------------------------------------------------

class MultiViewProjector:
    """Back-project multi-view depth maps and fuse into a single point cloud."""

    def __init__(
        self,
        min_depth: float = 0.05,
        max_depth: float = 5.0,
        downsample_stride: int = 1,
    ):
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.downsample_stride = downsample_stride

    # ---- core ----

    def unproject_depth(
        self,
        depth_uint16: np.ndarray,
        K: np.ndarray,
        rgb: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Back-project depth image to camera-frame 3-D points.

        Args:
            depth_uint16: (H, W) uint16 depth in millimetres.
            K: (3, 3) intrinsic matrix (scaled to depth resolution).
            rgb: optional (H, W, 3) uint8 colour image.

        Returns:
            pts_cam: (N, 3) float32 points in camera frame (metres).
            colors:  (N, 3) uint8 colours (grey if *rgb* is None).
        """
        H, W = depth_uint16.shape[:2]
        stride = self.downsample_stride

        # Sub-sample pixel grid
        vs, us = np.mgrid[0:H:stride, 0:W:stride]  # (Hs, Ws)
        depth_sub = depth_uint16[0:H:stride, 0:W:stride].astype(np.float32) / 1000.0

        # Valid depth mask
        valid = (depth_sub > self.min_depth) & (depth_sub < self.max_depth)
        u_valid = us[valid].astype(np.float32)
        v_valid = vs[valid].astype(np.float32)
        d_valid = depth_sub[valid]

        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        x = (u_valid - cx) * d_valid / fx
        y = (v_valid - cy) * d_valid / fy
        z = d_valid

        pts_cam = np.stack([x, y, z], axis=-1).astype(np.float32)

        # Colours
        if rgb is not None:
            rgb_sub = rgb[0:H:stride, 0:W:stride]
            colors = rgb_sub[valid].astype(np.uint8)
        else:
            # Colour by normalised depth (turbo-ish grey)
            d_norm = np.clip((d_valid - self.min_depth) / (self.max_depth - self.min_depth), 0, 1)
            grey = (d_norm * 255).astype(np.uint8)
            colors = np.stack([grey, grey, grey], axis=-1)

        return pts_cam, colors

    def transform_points(
        self, pts_cam: np.ndarray, T_cam2ref: np.ndarray
    ) -> np.ndarray:
        """Transform (N, 3) points from camera frame to reference frame."""
        R_mat = T_cam2ref[:3, :3]
        t_vec = T_cam2ref[:3, 3]
        return (R_mat @ pts_cam.T + t_vec[:, None]).T.astype(np.float32)

    def fuse_views(self, views: List[CameraView]) -> FusedPointCloud:
        """Back-project and fuse multiple camera views."""
        all_xyz: List[np.ndarray] = []
        all_rgb: List[np.ndarray] = []
        all_ids: List[np.ndarray] = []
        ref_frame = "base"  # will be overridden below if needed

        for cam_idx, view in enumerate(views):
            pts_cam, colors = self.unproject_depth(view.depth, view.K, view.rgb)
            if len(pts_cam) == 0:
                continue
            pts_ref = self.transform_points(pts_cam, view.T_cam2ref)
            all_xyz.append(pts_ref)
            all_rgb.append(colors)
            all_ids.append(np.full(len(pts_ref), cam_idx, dtype=np.int32))

        if all_xyz:
            xyz = np.concatenate(all_xyz, axis=0)
            rgb = np.concatenate(all_rgb, axis=0)
            ids = np.concatenate(all_ids, axis=0)
        else:
            xyz = np.zeros((0, 3), dtype=np.float32)
            rgb = np.zeros((0, 3), dtype=np.uint8)
            ids = np.zeros((0,), dtype=np.int32)

        return FusedPointCloud(xyz=xyz, rgb=rgb, camera_ids=ids, ref_frame=ref_frame)

    # ---- PLY export ----

    @staticmethod
    def export_ply(cloud: FusedPointCloud, path: str | Path) -> None:
        """Write binary PLY with xyz + rgb."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        N = len(cloud.xyz)
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {N}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )
        with open(path, "wb") as f:
            f.write(header.encode("ascii"))
            for i in range(N):
                f.write(struct.pack("<fff", *cloud.xyz[i]))
                f.write(struct.pack("<BBB", *cloud.rgb[i]))
        logger.info(f"Exported PLY ({N} pts) → {path}")

    # ------------------------------------------------------------------
    # Calibration assembly helpers (static / class methods)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_K(fx: float, cx: float, fy: float, cy: float) -> np.ndarray:
        """Build 3×3 intrinsic matrix from DROID [fx, cx, fy, cy]."""
        return np.array([[fx, 0, cx],
                         [0, fy, cy],
                         [0,  0,  1]], dtype=np.float64)

    @staticmethod
    def _scale_K(K: np.ndarray, orig_size: Tuple[int, int] = (1280, 720),
                 target_size: Tuple[int, int] = (320, 180)) -> np.ndarray:
        """Scale intrinsic matrix from *orig_size* to *target_size*."""
        sx = target_size[0] / orig_size[0]
        sy = target_size[1] / orig_size[1]
        K_s = K.copy()
        K_s[0, 0] *= sx
        K_s[0, 2] *= sx
        K_s[1, 1] *= sy
        K_s[1, 2] *= sy
        return K_s

    @staticmethod
    def _6dof_to_T(dof6: List[float]) -> np.ndarray:
        """Convert [tx, ty, tz, rx, ry, rz] (xyz-euler rad) → 4×4 matrix.

        Follows the same convention as DROIDLoader._get_calibration_for_episode.
        """
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = dof6[:3]
        T[:3, :3] = Rotation.from_euler("xyz", dof6[3:6]).as_matrix()
        return T

    # ---- Tier 1: superset (both ext cameras have cam→base) ----

    @staticmethod
    def build_views_superset(
        episode_id: str,
        depth_frames: dict[str, np.ndarray],
        rgb_frames: Optional[dict[str, np.ndarray]],
        intrinsics: dict,
        superset: dict,
        serials: dict,
    ) -> List[CameraView]:
        """Build CameraViews using cam2base_extrinsic_superset.

        Args:
            depth_frames: {"ext1_cam": (H,W) uint16, "ext2_cam": …}
            rgb_frames:   {"ext1_cam": (H,W,3) uint8, …} or None
            intrinsics:   episode entry from intrinsics.json  {serial: {cameraMatrix, …}}
            superset:     episode entry from cam2base_extrinsic_superset.json
            serials:      episode entry from camera_serials.json {ext1_cam_serial: "…", …}
        """
        proj = MultiViewProjector
        views: List[CameraView] = []

        for cam_name in ("ext1_cam", "ext2_cam"):
            serial_key = f"{cam_name}_serial"
            serial = serials.get(serial_key)
            if serial is None or serial not in superset:
                continue
            if cam_name not in depth_frames:
                continue

            dof6 = superset[serial]
            T_cam2base = proj._6dof_to_T(dof6)

            intr = intrinsics.get(serial)
            if intr is None:
                continue
            fx, cx, fy, cy = intr["cameraMatrix"]
            K_full = proj._build_K(fx, cx, fy, cy)
            K = proj._scale_K(K_full)

            rgb = None
            if rgb_frames and cam_name in rgb_frames:
                rgb = rgb_frames[cam_name]

            views.append(CameraView(
                name=cam_name,
                depth=depth_frames[cam_name],
                rgb=rgb,
                K=K,
                T_cam2ref=T_cam2base,
            ))

        return views

    # ---- Tier 2: cam2base + cam2cam ----

    @staticmethod
    def build_views_cam2base_cam2cam(
        episode_id: str,
        depth_frames: dict[str, np.ndarray],
        rgb_frames: Optional[dict[str, np.ndarray]],
        intrinsics: dict,
        cam2base: dict,
        cam2cam_calib,  # DROIDCam2CamCalibration (scaled to 1280×720)
        serials: dict,
    ) -> List[CameraView]:
        """Build CameraViews when only one ext has cam2base; derive the
        other via cam2cam relative pose.

        cam2cam_calib.left/right refer to exterior_image_1_left /
        exterior_image_2_left respectively.  We match them to ext1/ext2
        using focal length from intrinsics.
        """
        proj = MultiViewProjector

        serial_to_cam = {v: k.replace("_serial", "") for k, v in serials.items()}

        # Find which serial has cam2base
        known_serial = None
        for key in cam2base:
            if key.isdigit() and key in serial_to_cam:
                cam_name = serial_to_cam[key]
                if cam_name in ("ext1_cam", "ext2_cam"):
                    known_serial = key
                    break

        if known_serial is None:
            return []

        known_cam = serial_to_cam[known_serial]
        other_cam = "ext2_cam" if known_cam == "ext1_cam" else "ext1_cam"
        other_serial = serials.get(f"{other_cam}_serial")
        if other_serial is None:
            return []

        # T_known → base
        T_known2base = proj._6dof_to_T(cam2base[known_serial])

        # Determine which cam2cam side (left/right) corresponds to known/other.
        # cam2cam_calib left_focal ≈ intrinsics[serial_of_left_cam].focal
        known_intr = intrinsics.get(known_serial)
        other_intr = intrinsics.get(other_serial)
        if known_intr is None or other_intr is None:
            return []

        known_fx = known_intr["cameraMatrix"][0]

        # Decide: is known_cam the "left" or "right" in cam2cam_calib?
        # Compare focal lengths.
        diff_left = abs(known_fx - cam2cam_calib.left_focal)
        diff_right = abs(known_fx - cam2cam_calib.right_focal)

        if diff_left < diff_right:
            # known = left in cam2cam
            # T_right_left moves left→right; right = other
            # T_other2base = T_known2base @ inv(T_right_left)  ?
            # Actually: P_right = T_right_left @ P_left
            # P_base = T_known2base @ P_left (known=left)
            # We want T_other2base such that P_base = T_other2base @ P_other
            # P_other = T_right_left @ P_left  =>  P_left = inv(T_right_left) @ P_other
            # P_base = T_known2base @ inv(T_right_left) @ P_other
            T_other2base = T_known2base @ np.linalg.inv(cam2cam_calib.T_right_left)
        else:
            # known = right in cam2cam
            # P_right = T_right_left @ P_left;  known=right, other=left
            # P_base = T_known2base @ P_right = T_known2base @ T_right_left @ P_left
            T_other2base = T_known2base @ cam2cam_calib.T_right_left

        views: List[CameraView] = []
        for cam_name, serial, T_cam2base in [
            (known_cam, known_serial, T_known2base),
            (other_cam, other_serial, T_other2base),
        ]:
            if cam_name not in depth_frames:
                continue
            intr = intrinsics.get(serial)
            if intr is None:
                continue
            fx, cx, fy, cy = intr["cameraMatrix"]
            K = proj._scale_K(proj._build_K(fx, cx, fy, cy))

            rgb = None
            if rgb_frames and cam_name in rgb_frames:
                rgb = rgb_frames[cam_name]

            views.append(CameraView(
                name=cam_name,
                depth=depth_frames[cam_name],
                rgb=rgb,
                K=K,
                T_cam2ref=T_cam2base,
            ))

        return views

    # ---- Tier 3: cam2cam only ----

    @staticmethod
    def build_views_cam2cam_only(
        depth_frames: dict[str, np.ndarray],
        rgb_frames: Optional[dict[str, np.ndarray]],
        cam2cam_calib,  # DROIDCam2CamCalibration (1280×720)
        serials: dict,
        intrinsics: dict,
    ) -> List[CameraView]:
        """Build CameraViews using cam2cam only (left_cam = identity)."""
        proj = MultiViewProjector

        ext1_serial = serials.get("ext1_cam_serial")
        ext2_serial = serials.get("ext2_cam_serial")
        if ext1_serial is None or ext2_serial is None:
            return []

        # Match ext1/ext2 to cam2cam left/right via focal
        ext1_intr = intrinsics.get(ext1_serial)
        ext2_intr = intrinsics.get(ext2_serial)
        if ext1_intr is None or ext2_intr is None:
            return []

        ext1_fx = ext1_intr["cameraMatrix"][0]
        diff_left = abs(ext1_fx - cam2cam_calib.left_focal)
        diff_right = abs(ext1_fx - cam2cam_calib.right_focal)

        if diff_left < diff_right:
            # ext1 = left (ref), ext2 = right
            T_ext1 = np.eye(4, dtype=np.float64)
            T_ext2 = np.linalg.inv(cam2cam_calib.T_right_left)
            # T_right_left: P_right = T @ P_left
            # We want T_ext2_to_left such that P_left = T @ P_ext2
            # P_ext2 = T_right_left @ P_left => P_left = inv(T_right_left) @ P_ext2
            # So T_ext2_to_ref = inv(T_right_left)  — already set above
        else:
            # ext1 = right, ext2 = left (ref)
            T_ext2 = np.eye(4, dtype=np.float64)
            # P_right = T_right_left @ P_left
            # ext1=right, ext2=left: P_ext1 = T_right_left @ P_ext2
            # P_ref(=ext2) = inv(T_right_left) @ P_ext1? No.
            # ref = ext2 = left.  T_ext1_to_ref: P_ref = ? @ P_ext1
            # P_ext1 = T_right_left @ P_ext2 => P_ext2 = inv(T_right_left) @ P_ext1
            T_ext1 = np.linalg.inv(cam2cam_calib.T_right_left)

        views: List[CameraView] = []
        for cam_name, serial, T_cam2ref in [
            ("ext1_cam", ext1_serial, T_ext1),
            ("ext2_cam", ext2_serial, T_ext2),
        ]:
            if cam_name not in depth_frames:
                continue
            intr = intrinsics.get(serial)
            if intr is None:
                continue
            fx, cx, fy, cy = intr["cameraMatrix"]
            K = proj._scale_K(proj._build_K(fx, cx, fy, cy))

            rgb = None
            if rgb_frames and cam_name in rgb_frames:
                rgb = rgb_frames[cam_name]

            views.append(CameraView(
                name=cam_name,
                depth=depth_frames[cam_name],
                rgb=rgb,
                K=K,
                T_cam2ref=T_cam2ref,
            ))

        return views

    # ---- auto tier selection ----

    @staticmethod
    def build_views_auto(
        episode_id: str,
        depth_frames: dict[str, np.ndarray],
        rgb_frames: Optional[dict[str, np.ndarray]],
        calib_dir: str | Path = "data/droid_calibration",
        *,
        _cache: dict | None = None,
    ) -> Tuple[List[CameraView], str]:
        """Cascade through calibration tiers and return views + tier name.

        Args:
            _cache: optional dict holding pre-loaded calibration JSONs to
                avoid re-reading from disk each call.  Keys:
                ``superset``, ``cam2base``, ``cam2cam``, ``intrinsics``,
                ``serials``, ``e2p``.

        Returns:
            (views, tier_name)  where tier_name ∈ {"superset", "cam2base_cam2cam", "cam2cam_only", "none"}
        """
        calib_dir = Path(calib_dir)

        # Load or re-use cached calibration data
        if _cache is not None and "superset" in _cache:
            superset = _cache["superset"]
            cam2base = _cache["cam2base"]
            cam2cam_raw = _cache["cam2cam"]
            intrinsics = _cache["intrinsics"]
            serials_all = _cache["serials"]
        else:
            with open(calib_dir / "cam2base_extrinsic_superset.json") as f:
                superset = json.load(f)
            with open(calib_dir / "cam2base_extrinsics.json") as f:
                cam2base = json.load(f)
            with open(calib_dir / "cam2cam_extrinsics.json") as f:
                cam2cam_raw = json.load(f)
            with open(calib_dir / "intrinsics.json") as f:
                intrinsics = json.load(f)
            with open(calib_dir / "camera_serials.json") as f:
                serials_all = json.load(f)
            if _cache is not None:
                _cache.update(superset=superset, cam2base=cam2base,
                              cam2cam=cam2cam_raw, intrinsics=intrinsics,
                              serials=serials_all)

        ep_serials = serials_all.get(episode_id)
        ep_intrinsics = intrinsics.get(episode_id)
        if ep_serials is None or ep_intrinsics is None:
            return [], "none"

        # Tier 1 – superset
        if episode_id in superset:
            views = MultiViewProjector.build_views_superset(
                episode_id, depth_frames, rgb_frames,
                ep_intrinsics, superset[episode_id], ep_serials,
            )
            if len(views) >= 2:
                for v in views:
                    v  # ref_frame already base via T_cam2base
                return views, "superset"

        # Tier 2 – cam2base + cam2cam
        if episode_id in cam2base and episode_id in cam2cam_raw:
            from annotator.pipeline.cross_view.droid_calibration_loader import (
                DROIDCalibrationLoader,
            )
            _loader = DROIDCalibrationLoader(str(calib_dir))
            _loader.load()
            c2c_calib = _loader.get_calibration(episode_id=episode_id)
            if c2c_calib is not None:
                views = MultiViewProjector.build_views_cam2base_cam2cam(
                    episode_id, depth_frames, rgb_frames,
                    ep_intrinsics, cam2base[episode_id], c2c_calib, ep_serials,
                )
                if len(views) >= 2:
                    return views, "cam2base_cam2cam"

        # Tier 3 – cam2cam only
        if episode_id in cam2cam_raw:
            from annotator.pipeline.cross_view.droid_calibration_loader import (
                DROIDCalibrationLoader,
            )
            _loader = DROIDCalibrationLoader(str(calib_dir))
            _loader.load()
            c2c_calib = _loader.get_calibration(episode_id=episode_id)
            if c2c_calib is not None:
                views = MultiViewProjector.build_views_cam2cam_only(
                    depth_frames, rgb_frames, c2c_calib, ep_serials, ep_intrinsics,
                )
                if len(views) >= 2:
                    cloud_dummy = None  # just tag ref_frame
                    return views, "cam2cam_only"

        return [], "none"
