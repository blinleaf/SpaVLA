"""
DROID数据集加载器（RLDS格式 + 标定数据）

Features:
- 加载DROID RLDS格式数据集
- 自动匹配相机标定数据
- 支持多视角图像提取
- 支持EEF位置到图像的投影

Usage:
    loader = DROIDLoader(
        rlds_data_dir="data/OXE_RLDS",
        calibration_dir="data/droid_calibration"
    )
    loader.load()

    # 遍历有标定的episode
    for ep in loader.iter_calibrated_episodes(max_episodes=10):
        images = ep['images']  # {camera_name: [PIL.Image, ...]}
        calib = ep['calibration']  # EpisodeCalibration
        cartesian_positions = ep['cartesian_positions']  # (T, 6)
"""

import json
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Iterator, Tuple, Any
from scipy.spatial.transform import Rotation as R
import logging

# Disable GPU for TensorFlow
tf.config.set_visible_devices([], 'GPU')


@dataclass
class CameraCalibration:
    """单个相机的标定数据"""
    camera_serial: str
    camera_name: str  # ext1_cam, ext2_cam, wrist_cam
    image_key: str    # exterior_image_1_left, exterior_image_2_left, wrist_image_left

    # 内参
    fx: float
    fy: float
    cx: float
    cy: float
    intrinsic_matrix: np.ndarray  # (3, 3)

    # 外参 (cam to base)
    translation: np.ndarray  # (3,)
    rotation_euler: np.ndarray  # (3,) xyz euler angles
    rotation_matrix: np.ndarray  # (3, 3)
    extrinsic_matrix: np.ndarray  # (4, 4) homogeneous

    # 质量指标
    quality_metric: Optional[float] = None
    source: Optional[str] = None


@dataclass
class EpisodeCalibration:
    """一个episode的所有相机标定"""
    episode_id: str
    episode_path: str
    cameras: Dict[str, CameraCalibration]

    def get_camera(self, camera_name: str) -> Optional[CameraCalibration]:
        return self.cameras.get(camera_name)

    def get_available_cameras(self) -> List[str]:
        return list(self.cameras.keys())


class DROIDLoader:
    """DROID数据集加载器"""

    CAMERA_NAME_TO_IMAGE_KEY = {
        "ext1_cam_serial": "exterior_image_1_left",
        "ext2_cam_serial": "exterior_image_2_left",
        "wrist_cam_serial": "wrist_image_left",
    }

    IMAGE_KEY_TO_CAMERA_NAME = {v: k for k, v in CAMERA_NAME_TO_IMAGE_KEY.items()}

    # 原始图像尺寸
    ORIGINAL_IMAGE_SIZE = (1280, 720)  # width, height
    # 存储的图像尺寸
    STORED_IMAGE_SIZE = (320, 180)

    def __init__(
        self,
        rlds_data_dir: str = "data/OXE_RLDS",
        calibration_dir: str = "data/droid_calibration",
        depth_dir: str = "data/droid_depth",
        logger: Optional[logging.Logger] = None
    ):
        self.rlds_data_dir = Path(rlds_data_dir)
        self.calibration_dir = Path(calibration_dir)
        self.depth_dir = Path(depth_dir)
        self.logger = logger or logging.getLogger(__name__)

        # 数据存储
        self.dataset = None
        self.intrinsics: Dict = {}
        self.cam2base_extrinsics: Dict = {}
        self.camera_serials: Dict = {}
        self.episode_id_to_path: Dict = {}
        self.episode_path_to_id: Dict = {}

        self._loaded = False

    def load(self):
        """加载数据集和标定数据"""
        self.logger.info("Loading DROID dataset...")

        # 加载RLDS数据集
        self.logger.info(f"  RLDS data dir: {self.rlds_data_dir}")
        self.dataset = tfds.load('droid', data_dir=str(self.rlds_data_dir), split='train')
        self.logger.info("  ✓ RLDS dataset loaded")

        # 加载标定数据
        self.logger.info(f"  Calibration dir: {self.calibration_dir}")

        with open(self.calibration_dir / "intrinsics.json") as f:
            self.intrinsics = json.load(f)
        self.logger.info(f"    Intrinsics: {len(self.intrinsics)} episodes")

        with open(self.calibration_dir / "cam2base_extrinsics.json") as f:
            self.cam2base_extrinsics = json.load(f)
        self.logger.info(f"    Extrinsics: {len(self.cam2base_extrinsics)} episodes")

        with open(self.calibration_dir / "camera_serials.json") as f:
            self.camera_serials = json.load(f)
        self.logger.info(f"    Camera serials: {len(self.camera_serials)} episodes")

        with open(self.calibration_dir / "episode_id_to_path.json") as f:
            self.episode_id_to_path = json.load(f)
        self.episode_path_to_id = {v: k for k, v in self.episode_id_to_path.items()}
        self.logger.info(f"    Episode paths: {len(self.episode_id_to_path)} episodes")

        self._loaded = True
        self.logger.info("✓ DROID dataset loaded")

    def _extract_episode_path(self, file_path: str) -> str:
        """从file_path中提取episode_path"""
        # file_path格式: gs://xembodiment_data/r2d2/r2d2-data-full/TRI/success/2024-02-08/...
        # episode_path格式: TRI/success/2024-02-08/Thu_Feb__8_16:38:30_2024
        if "r2d2-data-full/" in file_path:
            path_after = file_path.split("r2d2-data-full/")[1]
            # 移除trajectory.h5后缀
            if "/trajectory" in path_after:
                path_after = path_after.split("/trajectory")[0]
            return path_after
        return file_path

    def _get_calibration_for_episode(self, file_path: str) -> Optional[EpisodeCalibration]:
        """获取episode的标定数据"""
        episode_path = self._extract_episode_path(file_path)
        episode_id = self.episode_path_to_id.get(episode_path)

        if episode_id is None or episode_id not in self.cam2base_extrinsics:
            return None

        extrinsics_data = self.cam2base_extrinsics[episode_id]
        cameras = {}

        if episode_id not in self.camera_serials:
            return None

        serial_mapping = self.camera_serials[episode_id]
        serial_to_name = {v: k for k, v in serial_mapping.items()}

        for key, value in extrinsics_data.items():
            if not key.isdigit():
                continue

            camera_serial = key
            extrinsics_6dof = value

            if camera_serial not in serial_to_name:
                continue
            camera_name = serial_to_name[camera_serial]
            image_key = self.CAMERA_NAME_TO_IMAGE_KEY.get(camera_name, camera_name)

            if episode_id not in self.intrinsics:
                continue
            if camera_serial not in self.intrinsics[episode_id]:
                continue

            intrinsics_data = self.intrinsics[episode_id][camera_serial]
            fx, cx, fy, cy = intrinsics_data["cameraMatrix"]

            intrinsic_matrix = np.array([
                [fx, 0, cx],
                [0, fy, cy],
                [0, 0, 1]
            ])

            translation = np.array(extrinsics_6dof[:3])
            rotation_euler = np.array(extrinsics_6dof[3:6])
            rotation_matrix = R.from_euler("xyz", rotation_euler).as_matrix()

            extrinsic_matrix = np.eye(4)
            extrinsic_matrix[:3, :3] = rotation_matrix
            extrinsic_matrix[:3, 3] = translation

            calib = CameraCalibration(
                camera_serial=camera_serial,
                camera_name=camera_name.replace("_serial", ""),
                image_key=image_key,
                fx=fx, fy=fy, cx=cx, cy=cy,
                intrinsic_matrix=intrinsic_matrix,
                translation=translation,
                rotation_euler=rotation_euler,
                rotation_matrix=rotation_matrix,
                extrinsic_matrix=extrinsic_matrix,
                quality_metric=extrinsics_data.get("quality_metric"),
                source=extrinsics_data.get("source"),
            )

            cameras[calib.camera_name] = calib

        if not cameras:
            return None

        return EpisodeCalibration(
            episode_id=episode_id,
            episode_path=episode_path,
            cameras=cameras
        )

    def _load_episode_depth(self, episode_path: str, episode_id: str) -> Optional[Dict[str, Dict[str, np.ndarray]]]:
        """
        加载episode的多视角metric depth

        Args:
            episode_path: episode路径 (如 "AUTOLab/failure/2023-07-07/...")
            episode_id: episode ID，用于查找camera_serials映射

        Returns:
            {camera_name: {"depth": ndarray(T,H,W), "timestamps_ns": ndarray(T,)}}
            如果depth目录不存在则返回None
        """
        depth_episode_dir = self.depth_dir / episode_path
        if not depth_episode_dir.exists():
            return None

        # serial -> camera_name 映射
        serial_mapping = self.camera_serials.get(episode_id)
        if serial_mapping is None:
            return None
        serial_to_name = {v: k.replace("_serial", "") for k, v in serial_mapping.items()}

        result = {}
        for npz_file in depth_episode_dir.glob("*.npz"):
            camera_serial = npz_file.stem
            camera_name = serial_to_name.get(camera_serial)
            if camera_name is None:
                self.logger.warning(f"Unknown camera serial {camera_serial} in depth for {episode_path}")
                continue

            data = np.load(npz_file)
            result[camera_name] = {
                "depth": data["depth"],           # (T, H, W) uint16
                "timestamps_ns": data["timestamps_ns"],  # (T,) int64
            }

        return result if result else None

    def get_aligned_depth_frame(
        self,
        depth_data: Dict[str, Dict[str, np.ndarray]],
        frame_idx: int,
        anchor_camera: str = "ext1_cam"
    ) -> Dict[str, np.ndarray]:
        """
        取anchor_camera第frame_idx帧的timestamp，对其他camera找最近帧对齐

        Args:
            depth_data: _load_episode_depth返回的结构
            frame_idx: anchor camera的帧索引
            anchor_camera: 锚定相机名

        Returns:
            {camera_name: depth_frame_2d (H, W)}
        """
        anchor_ts = depth_data[anchor_camera]["timestamps_ns"][frame_idx]

        aligned = {}
        for cam_name, cam_data in depth_data.items():
            if cam_name == anchor_camera:
                aligned[cam_name] = cam_data["depth"][frame_idx]
            else:
                idx = np.argmin(np.abs(cam_data["timestamps_ns"] - anchor_ts))
                aligned[cam_name] = cam_data["depth"][idx]

        return aligned

    def iter_calibrated_episodes(
        self,
        max_episodes: Optional[int] = None,
        camera_keys: Optional[List[str]] = None
    ) -> Iterator[Dict[str, Any]]:
        """
        遍历有标定数据的episode

        Args:
            max_episodes: 最大episode数量
            camera_keys: 要提取的相机key列表，默认所有

        Yields:
            Dict with keys:
                - episode_id: str
                - episode_path: str
                - calibration: EpisodeCalibration
                - images: Dict[str, List[PIL.Image]]  # camera_name -> frames
                - cartesian_positions: np.ndarray (T, 6)
                - gripper_positions: np.ndarray (T,)
                - num_frames: int
                - depth: Optional[Dict[str, Dict[str, np.ndarray]]]  # camera_name -> {"depth": (T,H,W), "timestamps_ns": (T,)}
        """
        if not self._loaded:
            self.load()

        if camera_keys is None:
            camera_keys = ["exterior_image_1_left", "exterior_image_2_left", "wrist_image_left"]

        count = 0
        for episode in self.dataset:
            # 获取元数据
            file_path = episode["episode_metadata"]["file_path"].numpy().decode("utf-8")

            # 尝试获取标定数据
            calib = self._get_calibration_for_episode(file_path)
            if calib is None:
                continue

            # 加载depth数据
            depth_data = self._load_episode_depth(calib.episode_path, calib.episode_id)

            # 提取steps数据
            steps = list(episode["steps"].as_numpy_iterator())
            num_frames = len(steps)

            # 提取图像
            images = {key: [] for key in camera_keys}
            cartesian_positions = []
            gripper_positions = []

            for step in steps:
                obs = step["observation"]

                # 图像
                for key in camera_keys:
                    if key in obs:
                        img_array = obs[key]
                        images[key].append(Image.fromarray(img_array))

                # 位置
                if "cartesian_position" in obs:
                    cartesian_positions.append(obs["cartesian_position"])
                if "gripper_position" in obs:
                    gripper_positions.append(obs["gripper_position"])

            yield {
                "episode_id": calib.episode_id,
                "episode_path": calib.episode_path,
                "calibration": calib,
                "images": images,
                "cartesian_positions": np.array(cartesian_positions) if cartesian_positions else None,
                "gripper_positions": np.array(gripper_positions) if gripper_positions else None,
                "num_frames": num_frames,
                "depth": depth_data,
            }

            count += 1
            if max_episodes and count >= max_episodes:
                break

    def project_eef_to_image(
        self,
        cartesian_position: np.ndarray,
        calib: CameraCalibration,
        scale_to_stored: bool = True
    ) -> Tuple[np.ndarray, bool]:
        """
        将EEF位置投影到图像

        Args:
            cartesian_position: EEF位置 (6,) [x, y, z, rx, ry, rz]
            calib: 相机标定
            scale_to_stored: 是否缩放到存储的图像尺寸(320x180)

        Returns:
            pixel: (2,) [u, v]
            visible: bool
        """
        # 只使用位置部分
        pos_base = cartesian_position[:3]

        # 添加齐次坐标
        pos_homo = np.append(pos_base, 1.0)

        # base to cam
        base_to_cam = np.linalg.inv(calib.extrinsic_matrix)
        pos_cam = (base_to_cam @ pos_homo)[:3]

        # 投影到像素
        pos_pixel_homo = calib.intrinsic_matrix @ pos_cam
        pixel = pos_pixel_homo[:2] / pos_pixel_homo[2]

        # 检查可见性（使用原始图像尺寸）
        w, h = self.ORIGINAL_IMAGE_SIZE
        visible = (
            pixel[0] >= 0 and pixel[0] < w and
            pixel[1] >= 0 and pixel[1] < h and
            pos_cam[2] > 0
        )

        # 缩放到存储的图像尺寸
        if scale_to_stored:
            scale_x = self.STORED_IMAGE_SIZE[0] / self.ORIGINAL_IMAGE_SIZE[0]
            scale_y = self.STORED_IMAGE_SIZE[1] / self.ORIGINAL_IMAGE_SIZE[1]
            pixel = np.array([pixel[0] * scale_x, pixel[1] * scale_y])

        return pixel, visible

    def get_statistics(self) -> Dict:
        """获取数据集统计信息"""
        if not self._loaded:
            self.load()

        return {
            "total_episodes_with_intrinsics": len(self.intrinsics),
            "total_episodes_with_extrinsics": len(self.cam2base_extrinsics),
            "total_episodes_with_serials": len(self.camera_serials),
            "total_episode_paths": len(self.episode_id_to_path),
        }


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    loader = DROIDLoader()
    loader.load()

    # 统计
    stats = loader.get_statistics()
    print("\nStatistics:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # 测试遍历
    print("\nTesting calibrated episodes...")
    for i, ep in enumerate(loader.iter_calibrated_episodes(max_episodes=3)):
        print(f"\nEpisode {i}: {ep['episode_id']}")
        print(f"  Path: {ep['episode_path']}")
        print(f"  Frames: {ep['num_frames']}")
        print(f"  Cameras: {ep['calibration'].get_available_cameras()}")

        # 测试depth加载
        depth = ep["depth"]
        if depth is not None:
            print(f"  Depth cameras: {list(depth.keys())}")
            for cam_name, cam_depth in depth.items():
                print(f"    {cam_name}: depth {cam_depth['depth'].shape} {cam_depth['depth'].dtype}, "
                      f"ts {cam_depth['timestamps_ns'].shape}")

            # 测试帧对齐
            anchor = list(depth.keys())[0]
            aligned = loader.get_aligned_depth_frame(depth, 0, anchor_camera=anchor)
            print(f"  Aligned frame 0 (anchor={anchor}):")
            for cam_name, frame in aligned.items():
                print(f"    {cam_name}: {frame.shape}")
        else:
            print("  Depth: not available")

        # 测试EEF投影
        if ep['cartesian_positions'] is not None and len(ep['cartesian_positions']) > 0:
            eef_pos = ep['cartesian_positions'][0]
            for cam_name, cam in ep['calibration'].cameras.items():
                pixel, visible = loader.project_eef_to_image(eef_pos, cam)
                print(f"    {cam_name}: EEF at pixel {pixel.astype(int)}, visible={visible}")
