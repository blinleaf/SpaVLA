"""
DROID数据集cam2cam标定加载器

DROID数据集提供了cam2cam_extrinsics.json（91k episodes），包含：
- 两个外部相机(exterior_image_1_left, exterior_image_2_left)的相对位姿
- 内参(focal, principal_point)
- 质量指标(num_matches)

使用方式：
    from annotator.pipeline.cross_view.droid_calibration_loader import DROIDCalibrationLoader

    loader = DROIDCalibrationLoader()
    loader.load()

    # 获取episode的标定
    calib = loader.get_calibration(episode_id)  # 或 episode_path

    # 获取转换为CrossViewMatcher格式的cameras dict
    cameras = loader.get_cameras_for_matcher(episode_id, image_size=(320, 180))
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
from dataclasses import dataclass
import logging


@dataclass
class DROIDCam2CamCalibration:
    """DROID cam2cam标定数据"""
    episode_id: str
    relative_path: str

    # left camera (通常作为参考坐标系)
    left_pose: np.ndarray  # (4, 4) 4x4变换矩阵
    left_focal: float  # 焦距（像素，原始1280x720尺寸）
    left_principal_point: np.ndarray  # (2,) 主点 [cx, cy]
    left_K: np.ndarray  # (3, 3) 内参矩阵

    # right camera
    right_pose: np.ndarray  # (4, 4) 4x4变换矩阵
    right_focal: float
    right_principal_point: np.ndarray  # (2,)
    right_K: np.ndarray  # (3, 3) 内参矩阵

    # 相对位姿 (left到right的变换，即 P_right = T @ P_left)
    T_right_left: np.ndarray  # (4, 4)
    R: np.ndarray  # (3, 3) 旋转
    t: np.ndarray  # (3,) 平移

    # Fundamental Matrix
    F: np.ndarray  # (3, 3)

    # 质量指标
    quality_metric: int  # num_matches (越高越好)

    # 原始图像尺寸
    original_size: Tuple[int, int] = (1280, 720)


class DROIDCalibrationLoader:
    """
    DROID cam2cam标定加载器

    支持：
    - 加载cam2cam_extrinsics.json
    - 根据episode_id或episode_path查询标定
    - 缩放标定到实际图像尺寸
    - 转换为CrossViewMatcher格式
    """

    # 相机名称映射
    CAMERA_MAP = {
        'left': 'exterior_image_1_left',
        'right': 'exterior_image_2_left',
    }

    # 原始图像尺寸（cam2cam标定基于此尺寸）
    ORIGINAL_SIZE = (1280, 720)

    def __init__(
        self,
        calibration_dir: str = "data/droid_calibration",
        logger: Optional[logging.Logger] = None
    ):
        """
        Args:
            calibration_dir: 标定文件目录
            logger: Logger实例
        """
        self.calibration_dir = Path(calibration_dir)
        self.logger = logger or logging.getLogger(__name__)

        # 数据
        self.cam2cam_data: Dict[str, Dict] = {}
        self.ep_path_to_id: Dict[str, str] = {}
        self.ep_id_to_path: Dict[str, str] = {}

        self._loaded = False

    def load(self) -> bool:
        """
        加载标定数据

        Returns:
            是否加载成功
        """
        try:
            # 加载cam2cam_extrinsics.json
            cam2cam_path = self.calibration_dir / "cam2cam_extrinsics.json"
            if not cam2cam_path.exists():
                self.logger.error(f"cam2cam_extrinsics.json not found: {cam2cam_path}")
                return False

            with open(cam2cam_path) as f:
                self.cam2cam_data = json.load(f)

            # 加载episode_id_to_path映射
            mapping_path = self.calibration_dir / "episode_id_to_path.json"
            if mapping_path.exists():
                with open(mapping_path) as f:
                    self.ep_id_to_path = json.load(f)
                self.ep_path_to_id = {v: k for k, v in self.ep_id_to_path.items()}

            self.logger.info(f"Loaded DROID cam2cam calibration:")
            self.logger.info(f"  cam2cam entries: {len(self.cam2cam_data)}")
            self.logger.info(f"  episode mappings: {len(self.ep_id_to_path)}")

            self._loaded = True
            return True

        except Exception as e:
            self.logger.error(f"Failed to load calibration: {e}")
            return False

    def has_calibration(self, episode_id: str = None, episode_path: str = None) -> bool:
        """
        检查episode是否有cam2cam标定

        Args:
            episode_id: episode ID (如 "TRI+52ca9b6a+2024-02-08-16h-38m-30s")
            episode_path: episode路径 (如 "TRI/success/...")

        Returns:
            是否有标定
        """
        if not self._loaded:
            self.load()

        if episode_id:
            return episode_id in self.cam2cam_data

        if episode_path:
            ep_id = self.ep_path_to_id.get(episode_path)
            return ep_id is not None and ep_id in self.cam2cam_data

        return False

    def get_calibration(
        self,
        episode_id: str = None,
        episode_path: str = None
    ) -> Optional[DROIDCam2CamCalibration]:
        """
        获取episode的cam2cam标定

        Args:
            episode_id: episode ID
            episode_path: episode路径

        Returns:
            DROIDCam2CamCalibration对象，如果不存在返回None
        """
        if not self._loaded:
            self.load()

        # 解析episode_id
        if episode_path and not episode_id:
            episode_id = self.ep_path_to_id.get(episode_path)

        if not episode_id or episode_id not in self.cam2cam_data:
            return None

        ep_data = self.cam2cam_data[episode_id]

        # 解析标定数据
        left = ep_data['left_cam']
        right = ep_data['right_cam']

        # 构建内参矩阵
        left_K = np.array([
            [left['focal'], 0, left['principal_point'][0]],
            [0, left['focal'], left['principal_point'][1]],
            [0, 0, 1]
        ])
        right_K = np.array([
            [right['focal'], 0, right['principal_point'][0]],
            [0, right['focal'], right['principal_point'][1]],
            [0, 0, 1]
        ])

        # 位姿 - pose是T_world_cam (相机在世界坐标系中的位姿)
        left_pose = np.array(left['pose'])  # T_world_left
        right_pose = np.array(right['pose'])  # T_world_right

        # 计算相对位姿: 从left相机坐标系到right相机坐标系
        # P_right = T_right_world @ T_world_left @ P_left
        # T_right_left = T_right_world @ T_world_left = inv(T_world_right) @ T_world_left
        T_right_world = np.linalg.inv(right_pose)
        T_right_left = T_right_world @ left_pose
        R = T_right_left[:3, :3]
        t = T_right_left[:3, 3]

        # 计算Fundamental Matrix: F = K_right^-T @ E @ K_left^-1
        # E = [t]_x @ R，其中t是从left到right的平移向量
        # 满足约束: x_right^T @ F @ x_left = 0
        t_skew = np.array([
            [0, -t[2], t[1]],
            [t[2], 0, -t[0]],
            [-t[1], t[0], 0]
        ])
        E = t_skew @ R
        F = np.linalg.inv(right_K).T @ E @ np.linalg.inv(left_K)

        return DROIDCam2CamCalibration(
            episode_id=episode_id,
            relative_path=ep_data['relative_path'],
            left_pose=left_pose,
            left_focal=left['focal'],
            left_principal_point=np.array(left['principal_point']),
            left_K=left_K,
            right_pose=right_pose,
            right_focal=right['focal'],
            right_principal_point=np.array(right['principal_point']),
            right_K=right_K,
            T_right_left=T_right_left,
            R=R,
            t=t,
            F=F,
            quality_metric=ep_data.get('quality_metric', 0),
            original_size=self.ORIGINAL_SIZE
        )

    def scale_calibration(
        self,
        calib: DROIDCam2CamCalibration,
        target_size: Tuple[int, int]
    ) -> DROIDCam2CamCalibration:
        """
        将标定缩放到目标图像尺寸

        DROID RLDS存储的图像是320x180，但cam2cam标定是针对1280x720的

        Args:
            calib: 原始标定
            target_size: 目标尺寸 (width, height)

        Returns:
            缩放后的标定
        """
        orig_w, orig_h = calib.original_size
        target_w, target_h = target_size

        scale_x = target_w / orig_w
        scale_y = target_h / orig_h

        # 缩放内参
        # K' = S @ K，其中 S = diag(scale_x, scale_y, 1)
        def scale_K(K: np.ndarray) -> np.ndarray:
            K_scaled = K.copy()
            K_scaled[0, 0] *= scale_x  # fx
            K_scaled[1, 1] *= scale_y  # fy
            K_scaled[0, 2] *= scale_x  # cx
            K_scaled[1, 2] *= scale_y  # cy
            return K_scaled

        left_K_scaled = scale_K(calib.left_K)
        right_K_scaled = scale_K(calib.right_K)

        # 重新计算F矩阵
        t_skew = np.array([
            [0, -calib.t[2], calib.t[1]],
            [calib.t[2], 0, -calib.t[0]],
            [-calib.t[1], calib.t[0], 0]
        ])
        E = t_skew @ calib.R
        F_scaled = np.linalg.inv(right_K_scaled).T @ E @ np.linalg.inv(left_K_scaled)

        return DROIDCam2CamCalibration(
            episode_id=calib.episode_id,
            relative_path=calib.relative_path,
            left_pose=calib.left_pose,
            left_focal=calib.left_focal * scale_x,
            left_principal_point=calib.left_principal_point * np.array([scale_x, scale_y]),
            left_K=left_K_scaled,
            right_pose=calib.right_pose,
            right_focal=calib.right_focal * scale_x,
            right_principal_point=calib.right_principal_point * np.array([scale_x, scale_y]),
            right_K=right_K_scaled,
            T_right_left=calib.T_right_left,
            R=calib.R,
            t=calib.t,
            F=F_scaled,
            quality_metric=calib.quality_metric,
            original_size=target_size
        )

    def get_cameras_for_matcher(
        self,
        episode_id: str = None,
        episode_path: str = None,
        image_size: Tuple[int, int] = (320, 180)
    ) -> Optional[Dict[str, Dict]]:
        """
        获取CrossViewMatcher需要的cameras字典格式

        CrossViewMatcher需要：
        {
            cam_id: {
                'K': np.ndarray (3,3),
                'R': np.ndarray (3,3),
                't': np.ndarray (3,)
            }
        }

        注意：cam2cam只提供相对位姿，所以设left为参考系(R=I, t=0)

        Args:
            episode_id: episode ID
            episode_path: episode路径
            image_size: 图像尺寸 (width, height)，DROID RLDS默认(320, 180)

        Returns:
            cameras字典
        """
        calib = self.get_calibration(episode_id=episode_id, episode_path=episode_path)
        if calib is None:
            return None

        # 缩放到实际图像尺寸
        if image_size != calib.original_size:
            calib = self.scale_calibration(calib, image_size)

        # 构建cameras dict
        # left camera作为参考坐标系
        cameras = {
            self.CAMERA_MAP['left']: {
                'K': calib.left_K,
                'R': np.eye(3),
                't': np.zeros(3),
            },
            self.CAMERA_MAP['right']: {
                'K': calib.right_K,
                'R': calib.R,
                't': calib.t,
            }
        }

        return cameras

    def get_fundamental_matrix(
        self,
        episode_id: str = None,
        episode_path: str = None,
        image_size: Tuple[int, int] = (320, 180)
    ) -> Optional[np.ndarray]:
        """
        获取Fundamental Matrix

        Args:
            episode_id: episode ID
            episode_path: episode路径
            image_size: 图像尺寸

        Returns:
            F矩阵 (3, 3)
        """
        calib = self.get_calibration(episode_id=episode_id, episode_path=episode_path)
        if calib is None:
            return None

        if image_size != calib.original_size:
            calib = self.scale_calibration(calib, image_size)

        return calib.F

    def extract_episode_path_from_file_path(self, file_path: str) -> str:
        """
        从RLDS的file_path提取episode_path用于查询标定

        Args:
            file_path: RLDS episode的file_path字段

        Returns:
            episode_path
        """
        if 'r2d2-data-full/' in file_path:
            return file_path.split('r2d2-data-full/')[1].split('/trajectory')[0]
        return file_path

    def get_high_quality_episode_ids(
        self,
        min_quality: int = 10000,
        max_count: int = 100
    ) -> list:
        """
        获取高质量的episode列表

        Args:
            min_quality: 最低质量阈值
            max_count: 最多返回数量

        Returns:
            [(episode_id, quality_metric), ...]
        """
        if not self._loaded:
            self.load()

        episodes = [
            (ep_id, data['quality_metric'])
            for ep_id, data in self.cam2cam_data.items()
            if data.get('quality_metric', 0) >= min_quality
        ]
        episodes.sort(key=lambda x: -x[1])

        return episodes[:max_count]

    def __len__(self) -> int:
        """返回有cam2cam标定的episode数量"""
        if not self._loaded:
            self.load()
        return len(self.cam2cam_data)
