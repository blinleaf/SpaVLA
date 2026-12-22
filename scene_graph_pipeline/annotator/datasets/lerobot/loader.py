"""
LeRobot Dataset 加载工具类
提供统一接口加载和处理 LeRobot 格式数据集

Usage:
    from datasets.lerobot import LeRobotDatasetLoader

    loader = LeRobotDatasetLoader("/path/to/dataset")
    loader.load()

    # 遍历 episodes
    for ep_idx in range(loader.num_episodes):
        for frame_idx, sample in enumerate(loader.iter_episode(ep_idx)):
            image = sample['image']  # PIL.Image
            # 处理...
"""

import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Iterator, Dict, Any, Optional, List
from PIL import Image

# 尝试导入 lerobot 源码
LEROBOT_PATH = Path(__file__).parent.parent.parent / "lerobot" / "src"
if LEROBOT_PATH.exists():
    sys.path.insert(0, str(LEROBOT_PATH))
    print(f"[INFO] Using local lerobot from: {LEROBOT_PATH}")

try:
    # Patch 版本检查
    import lerobot.datasets.utils as lerobot_utils
    original_check = getattr(
        lerobot_utils, "check_version_compatibility", None,
    )

    def bypass_version_check(*args, **kwargs):
        pass

    if original_check is not None:
        lerobot_utils.check_version_compatibility = bypass_version_check

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    LEROBOT_AVAILABLE = True
except (ImportError, AttributeError):
    LEROBOT_AVAILABLE = False
    print("[WARN] lerobot not available, using fallback mode")


class LeRobotLoader:
    """
    LeRobot 数据集加载器

    支持两种模式：
    1. lerobot API（推荐）- 自动处理视频解码
    2. 直接读取（fallback）- 读取 parquet + 视频文件
    """

    def __init__(
        self,
        dataset_path: str,
        image_key: str = "observation.images.image_0",
        verbose: bool = True,
        prefer_direct: Optional[bool] = None,
    ):
        """
        Args:
            dataset_path: 数据集路径
            image_key: 图像观测键（默认：observation.images.image_0）
            verbose: 是否打印详细信息
            prefer_direct: ``True`` 强制本地直读，``False`` 强制优先使用
                LeRobot API；默认自动检测完整本地布局并直读，避免联网探测。
        """
        self.dataset_path = Path(dataset_path)
        self.image_key = image_key
        self.verbose = verbose
        self.prefer_direct = prefer_direct

        self.dataset = None
        self.info = None
        self.num_episodes = 0
        self.num_samples = 0
        self.fps = 0

        self._mode = None  # 'lerobot' or 'direct'
        self._episode_metadata_cache = None
        self._task_metadata_cache = None

    def load(self):
        """加载数据集"""
        local_layout = self._has_local_direct_layout()
        if self.prefer_direct is True or (
            self.prefer_direct is None and local_layout
        ):
            self._load_direct()
        elif LEROBOT_AVAILABLE:
            self._load_with_lerobot()
        else:
            self._load_direct()

    def _has_local_direct_layout(self) -> bool:
        """Return whether the local v2/v3 files are sufficient for direct I/O.

        ``LeRobotDataset`` may contact the Hub even when ``root`` already holds
        every byte needed by annotation.  Production workers use immutable
        local mirrors, so prefer the deterministic parquet/video path whenever
        its metadata and roots are present.  An incomplete checkout still falls
        back to the official API, which can download the missing files.
        """
        info_path = self.dataset_path / "meta" / "info.json"
        if not info_path.is_file():
            return False
        try:
            with open(info_path, "r", encoding="utf-8") as stream:
                info = json.load(stream)
        except (OSError, ValueError, TypeError):
            return False

        if not isinstance(info.get("data_path"), str):
            return False
        if not isinstance(info.get("video_path"), str):
            return False
        # All supported OXE LeRobot layouts keep these roots local even though
        # their chunk/file templates differ between dataset versions.
        return (
            (self.dataset_path / "data").is_dir()
            and (self.dataset_path / "videos").is_dir()
        )

    def _load_with_lerobot(self):
        """使用 lerobot API 加载"""
        try:
            if self.verbose:
                print(f"[INFO] Loading dataset with lerobot API...")

            # 转换 v2.0 格式
            self._convert_v2_to_v3()

            # 加载数据集
            self.dataset = LeRobotDataset(
                repo_id=self.dataset_path.name,
                root=str(self.dataset_path.parent),
            )

            self.num_episodes = self.dataset.num_episodes
            self.num_samples = len(self.dataset)
            self.fps = self.dataset.fps
            self._mode = 'lerobot'

            if self.verbose:
                print(f"[OK] Dataset loaded with lerobot!")
                print(f"  Episodes: {self.num_episodes}")
                print(f"  Samples:  {self.num_samples}")
                print(f"  FPS:      {self.fps}")

        except Exception as e:
            if self.verbose:
                print(f"[WARN] Failed to load with lerobot: {e}")
                print(f"[INFO] Falling back to direct mode...")
            self._load_direct()

    def _load_direct(self):
        """直接读取 parquet 和视频文件"""
        if self.verbose:
            print(f"[INFO] Loading dataset in direct mode...")

        # 读取 info.json
        with open(self.dataset_path / "meta" / "info.json") as f:
            self.info = json.load(f)

        self.num_episodes = self.info['total_episodes']
        self.num_samples = self.info['total_frames']
        self.fps = self.info.get('fps', 5)
        self._mode = 'direct'

        if self.verbose:
            print(f"[OK] Dataset loaded in direct mode!")
            print(f"  Episodes: {self.num_episodes}")
            print(f"  Samples:  {self.num_samples}")
            print(f"  FPS:      {self.fps}")

    def _convert_v2_to_v3(self):
        """转换 v2.0 格式到 v3.0 格式"""
        meta_dir = self.dataset_path / "meta"
        tasks_parquet = meta_dir / "tasks.parquet"
        tasks_jsonl = meta_dir / "tasks.jsonl"

        if not tasks_parquet.exists() and tasks_jsonl.exists():
            if self.verbose:
                print(f"[INFO] Converting tasks.jsonl to tasks.parquet...")

            tasks_data = []
            with open(tasks_jsonl, 'r') as f:
                for line in f:
                    if line.strip():
                        tasks_data.append(json.loads(line))

            df = pd.DataFrame(tasks_data)
            df.to_parquet(tasks_parquet, index=False)

    def iter_episode(self, episode_index: int) -> Iterator[Dict[str, Any]]:
        """
        遍历指定 episode 的所有帧

        Args:
            episode_index: Episode 索引

        Yields:
            dict: {
                'image': PIL.Image,
                'frame_index': int,
                'timestamp': float,
                'episode_index': int,
                'action': np.ndarray (optional),
                'state': np.ndarray (optional),
            }
        """
        if self._mode == 'lerobot':
            yield from self._iter_episode_lerobot(episode_index)
        else:
            yield from self._iter_episode_direct(episode_index)

    @staticmethod
    def _read_indexed_jsonl(path: Path, key: str) -> Dict[int, Dict[str, Any]]:
        records: Dict[int, Dict[str, Any]] = {}
        if not path.exists():
            return records
        with open(path, "r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if key in record:
                    records[int(record[key])] = record
        return records

    def get_episode_metadata(self, episode_index: int) -> Dict[str, Any]:
        """Return LeRobot episode metadata without decoding any video."""
        if self._episode_metadata_cache is None:
            self._episode_metadata_cache = self._read_indexed_jsonl(
                self.dataset_path / "meta" / "episodes.jsonl",
                "episode_index",
            )
        return dict(self._episode_metadata_cache.get(int(episode_index), {}))

    def get_episode_instruction(self, episode_index: int) -> tuple[str, str]:
        """Resolve an instruction from episode tasks, then the task table."""
        metadata = self.get_episode_metadata(episode_index)
        tasks = metadata.get("tasks")
        if isinstance(tasks, str) and tasks.strip():
            return tasks.strip(), "episodes.jsonl:tasks"
        if isinstance(tasks, (list, tuple)):
            for task in tasks:
                if str(task).strip():
                    return str(task).strip(), "episodes.jsonl:tasks"

        task_indices = metadata.get("task_index", metadata.get("task_indices"))
        if task_indices is None:
            return "", "unavailable"
        if not isinstance(task_indices, (list, tuple)):
            task_indices = [task_indices]
        if self._task_metadata_cache is None:
            self._task_metadata_cache = self._read_indexed_jsonl(
                self.dataset_path / "meta" / "tasks.jsonl",
                "task_index",
            )
        for task_index in task_indices:
            record = self._task_metadata_cache.get(int(task_index), {})
            task = record.get("task")
            if str(task or "").strip():
                return str(task).strip(), "tasks.jsonl:task_index"
        return "", "unavailable"

    def _iter_episode_lerobot(self, episode_index: int) -> Iterator[Dict[str, Any]]:
        """使用 lerobot API 遍历 episode"""
        from_idx = self.dataset.episode_data_index["from"][episode_index].item()
        to_idx = self.dataset.episode_data_index["to"][episode_index].item()

        for frame_idx in range(to_idx - from_idx):
            global_idx = from_idx + frame_idx
            sample = self.dataset[global_idx]

            # 提取图像
            image = self._get_image_from_obs(sample)

            # 提取其他数据
            result = {
                'image': image,
                'frame_index': frame_idx,
                'episode_index': episode_index,
                'global_index': global_idx,
            }

            # 可选字段
            if 'timestamp' in sample:
                result['timestamp'] = self._to_scalar(sample['timestamp'])

            if 'action' in sample:
                result['action'] = self._to_numpy(sample['action'])

            if 'observation.state' in sample:
                result['state'] = self._to_numpy(sample['observation.state'])

            yield result

    def _iter_episode_direct(self, episode_index: int) -> Iterator[Dict[str, Any]]:
        """直接读取 parquet 和视频文件"""
        # 加载 episode 数据
        chunk_idx = episode_index // self.info.get("chunks_size", 1000)
        data_path = self.dataset_path / self.info["data_path"].format(
            episode_chunk=chunk_idx,
            episode_index=episode_index
        )

        if not data_path.exists():
            return

        df = pd.read_parquet(data_path)

        # 视频路径
        video_key_parts = self.image_key.split('.')
        video_key_str = '.'.join(video_key_parts)

        video_path = self.dataset_path / self.info["video_path"].format(
            episode_chunk=chunk_idx,
            video_key=video_key_str,
            episode_index=episode_index
        )

        if not video_path.exists():
            return

        # 顺序解码一次视频。按帧 ``imread(index=...)`` 会为每一帧重新打开
        # 容器，在短 episode 上也会造成可观的 CPU/IO 空档。
        import imageio.v3 as iio

        decoded_frames = 0
        try:
            frame_iterator = iio.imiter(str(video_path), plugin='pyav')
            for frame_idx, frame_np in enumerate(frame_iterator):
                if frame_idx >= len(df):
                    break
                decoded_frames += 1

                # 确保是 RGB uint8 格式
                if frame_np.dtype != np.uint8:
                    frame_np = (frame_np * 255).astype(np.uint8)

                image = Image.fromarray(frame_np)

                result = {
                    'image': image,
                    'frame_index': frame_idx,
                    'episode_index': episode_index,
                }

                # 添加其他数据
                if 'timestamp' in df.columns:
                    result['timestamp'] = float(df.iloc[frame_idx]['timestamp'])

                if 'action' in df.columns:
                    result['action'] = np.array(df.iloc[frame_idx]['action'])

                if 'observation.state' in df.columns:
                    result['state'] = np.array(df.iloc[frame_idx]['observation.state'])

                yield result
        except Exception as exc:
            if self.verbose:
                print(f"[WARN] Failed to decode {video_path}: {exc}")

        if self.verbose and decoded_frames < len(df):
            print(
                f"[WARN] Video/parquet length mismatch for episode "
                f"{episode_index}: decoded={decoded_frames}, rows={len(df)}"
            )

    def _get_image_from_obs(self, obs_dict: Dict) -> Image.Image:
        """从观测字典中提取图像"""
        keys = self.image_key.split('.')
        data = obs_dict

        for key in keys:
            if key in data:
                data = data[key]
            else:
                raise KeyError(f"Key '{key}' not found. Available: {list(data.keys())}")

        # 转换为 PIL Image
        if hasattr(data, 'cpu'):  # torch.Tensor
            img_np = data.cpu().numpy()
            if img_np.shape[0] == 3:
                img_np = np.transpose(img_np, (1, 2, 0))
            if img_np.max() <= 1.0:
                img_np = (img_np * 255).astype(np.uint8)
            else:
                img_np = img_np.astype(np.uint8)
            return Image.fromarray(img_np)
        elif isinstance(data, np.ndarray):
            if data.shape[0] == 3:
                data = np.transpose(data, (1, 2, 0))
            return Image.fromarray(data.astype(np.uint8))
        elif isinstance(data, Image.Image):
            return data
        else:
            raise ValueError(f"Unknown image format: {type(data)}")

    @staticmethod
    def _to_scalar(value):
        """转换为标量"""
        if hasattr(value, 'item'):
            return value.item()
        return value

    @staticmethod
    def _to_numpy(value):
        """转换为 numpy 数组"""
        if hasattr(value, 'cpu'):
            return value.cpu().numpy()
        return np.array(value)

    def get_episode_length(self, episode_index: int) -> int:
        """获取 episode 长度"""
        if self._mode == 'lerobot':
            from_idx = self.dataset.episode_data_index["from"][episode_index].item()
            to_idx = self.dataset.episode_data_index["to"][episode_index].item()
            return to_idx - from_idx
        else:
            # 读取 parquet 获取长度
            chunk_idx = episode_index // self.info.get("chunks_size", 1000)
            data_path = self.dataset_path / self.info["data_path"].format(
                episode_chunk=chunk_idx,
                episode_index=episode_index
            )
            if data_path.exists():
                df = pd.read_parquet(data_path)
                return len(df)
            return 0

    def __repr__(self):
        return (
            f"LeRobotLoader(\n"
            f"  path={self.dataset_path},\n"
            f"  mode={self._mode},\n"
            f"  episodes={self.num_episodes},\n"
            f"  samples={self.num_samples},\n"
            f"  fps={self.fps}\n"
            f")"
        )
