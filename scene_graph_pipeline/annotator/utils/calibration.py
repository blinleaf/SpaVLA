"""
Camera Calibration Utilities
相机标定文件加载和处理工具
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class CalibrationLoader:
    """相机标定数据加载器"""

    def __init__(self, calibration_dir: str):
        """
        Args:
            calibration_dir: 标定文件目录 (包含 extrinsics.json, intrinsics.json等)
        """
        self.calib_dir = Path(calibration_dir)
        self.extrinsics = {}
        self.intrinsics = {}
        self.episode_map = {}

        self._load_all()

    def _load_all(self):
        """加载所有标定文件"""
        # Load extrinsics
        ext_file = self.calib_dir / "cam2base_extrinsics.json"
        if ext_file.exists():
            with open(ext_file, 'r') as f:
                self.extrinsics = json.load(f)
            logger.info(f"Loaded {len(self.extrinsics)} extrinsics entries")

        # Load intrinsics
        int_file = self.calib_dir / "intrinsics.json"
        if int_file.exists():
            with open(int_file, 'r') as f:
                self.intrinsics = json.load(f)
            logger.info(f"Loaded {len(self.intrinsics)} intrinsics entries")

        # Load episode mapping
        ep_file = self.calib_dir / "episode_id_to_path.json"
        if ep_file.exists():
            with open(ep_file, 'r') as f:
                self.episode_map = json.load(f)
            logger.info(f"Loaded {len(self.episode_map)} episode mappings")

    def get_calibration(
        self,
        episode_idx: int,
        frame_idx: int = 0,
        camera: str = "exterior_image_1_left"
    ) -> Optional[Tuple[np.ndarray, Dict]]:
        """
        获取指定帧的标定参数

        Args:
            episode_idx: Episode 索引
            frame_idx: 帧索引
            camera: 相机名称

        Returns:
            (extrinsics_4x4, intrinsics_dict) 或 None
        """
        # Try different key formats
        ep_str = f"{episode_idx:06d}"

        # Search for extrinsics
        possible_keys = [
            f"{ep_str}_frame_{frame_idx}_{camera}",
            f"{ep_str}_{camera}",
            f"{ep_str}",
        ]

        ext_data = None
        for key in possible_keys:
            if key in self.extrinsics:
                ext_data = self.extrinsics[key]
                break

        if ext_data is None:
            return None

        # Parse extrinsics
        if isinstance(ext_data, list):
            extrinsics = np.array(ext_data).reshape(4, 4)
        elif isinstance(ext_data, dict) and 'matrix' in ext_data:
            extrinsics = np.array(ext_data['matrix']).reshape(4, 4)
        else:
            return None

        # Search for intrinsics
        int_keys = [f"{ep_str}_{camera}", camera, f"{ep_str}"]
        int_data = None
        for key in int_keys:
            if key in self.intrinsics:
                int_data = self.intrinsics[key]
                break

        if int_data is None:
            return None

        return extrinsics, int_data


def project_3d_to_2d(
    point_3d: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: Dict[str, float],
    image_size: Tuple[int, int] = (320, 180)
) -> Optional[Tuple[float, float]]:
    """
    将3D点投影到2D像素坐标

    Args:
        point_3d: 3D点在base坐标系下 (x, y, z)
        extrinsics: 4x4 相机到base的外参矩阵
        intrinsics: 相机内参 {fx, fy, cx, cy, width, height}
        image_size: 目标图像尺寸 (width, height)

    Returns:
        (u, v) 像素坐标，失败返回 None
    """
    # Convert to homogeneous coordinates
    p_base = np.append(point_3d, 1.0)

    # Transform: Base -> Camera
    T_cam_to_base = extrinsics
    T_base_to_cam = np.linalg.inv(T_cam_to_base)
    p_cam = T_base_to_cam @ p_base

    X, Y, Z = p_cam[:3]

    # Check if point is in front of camera
    if Z <= 0:
        return None

    # Scale intrinsics to target resolution
    orig_w = intrinsics.get('width', image_size[0])
    orig_h = intrinsics.get('height', image_size[1])

    scale_x = image_size[0] / orig_w
    scale_y = image_size[1] / orig_h

    fx = intrinsics['fx'] * scale_x
    fy = intrinsics['fy'] * scale_y
    cx = intrinsics['cx'] * scale_x
    cy = intrinsics['cy'] * scale_y

    # Project to pixel coordinates
    u = fx * X / Z + cx
    v = fy * Y / Z + cy

    # Check if within image bounds
    if 0 <= u < image_size[0] and 0 <= v < image_size[1]:
        return (u, v)

    return None
