"""Unified episode loader.

DROID uses a rate-explicit three-view LeRobot conversion plus its verified
GT-depth manifest and visual object-list contract. Bridge/Fractal keep the
existing single-view loader.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np
from PIL import Image
import logging

# 使用现有loader
from annotator.datasets.lerobot.loader import LeRobotLoader
from annotator.configs.pipeline_config import PipelineConfig, DatasetConfig
from annotator.utils.state_extractor import (
    CanonicalGripperState,
    extract_eef_data,
    get_gripper_states,
    normalize_gripper_values,
)
from annotator.utils.object_list import load_episode_objects


@dataclass
class FrameData:
    """单帧数据"""
    frame_idx: int
    timestamp: float
    images: Dict[str, Image.Image] = field(default_factory=dict)
    eef_position: Optional[np.ndarray] = None
    eef_quaternion: Optional[np.ndarray] = None
    gripper_state: Optional[float] = None
    action: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeData:
    """单个Episode的完整数据"""
    episode_idx: int
    dataset_name: str
    instruction: str
    frames: List[FrameData] = field(default_factory=list)
    camera_names: List[str] = field(default_factory=list)
    has_calibration: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.frames)

    def get_frame(self, idx: int) -> FrameData:
        return self.frames[idx]

    def get_image_sequence(self, camera_name: str) -> List[Image.Image]:
        return [frame.images[camera_name] for frame in self.frames if camera_name in frame.images]

    def get_eef_trajectory(self) -> Optional[np.ndarray]:
        """Return a complete finite ``(T, 3)`` trajectory, or ``None``."""
        return self._stack_frame_vectors("eef_position", width=3)

    def get_eef_quaternions(self) -> Optional[np.ndarray]:
        """Return normalized finite ``(T, 4)`` wxyz quaternions, or ``None``."""
        return self._stack_frame_vectors("eef_quaternion", width=4, normalize=True)

    def get_gripper_states(self) -> Optional[np.ndarray]:
        """Return complete finite *raw* dataset gripper states."""
        if not self.frames:
            return None
        values = []
        for frame in self.frames:
            if frame.gripper_state is None:
                return None
            values.append(float(frame.gripper_state))
        result = np.asarray(values, dtype=np.float64)
        return result if np.isfinite(result).all() else None

    def get_canonical_gripper_state(self) -> Optional[CanonicalGripperState]:
        raw = self.get_gripper_states()
        if raw is None:
            return None
        return normalize_gripper_values(raw, self.dataset_name)

    def get_gripper_open_fractions(self) -> Optional[np.ndarray]:
        state = self.get_canonical_gripper_state()
        return None if state is None else state.open_fraction

    def get_gripper_closed_fractions(self) -> Optional[np.ndarray]:
        state = self.get_canonical_gripper_state()
        return None if state is None else state.closed_fraction

    def _stack_frame_vectors(
        self,
        attribute: str,
        width: int,
        normalize: bool = False,
    ) -> Optional[np.ndarray]:
        if not self.frames:
            return None
        values = []
        for frame in self.frames:
            value = getattr(frame, attribute, None)
            if value is None:
                return None
            array = np.asarray(value, dtype=np.float64)
            if array.shape != (width,) or not np.isfinite(array).all():
                return None
            values.append(array)
        result = np.stack(values, axis=0)
        if normalize:
            norms = np.linalg.norm(result, axis=1)
            if np.any(norms <= 1e-8):
                return None
            result = result / norms[:, None]
        return result


class UnifiedDatasetLoader:
    """统一数据加载器 - minimal wrapper over existing loaders"""

    def __init__(
        self,
        dataset_config: DatasetConfig,
        logger: Optional[logging.Logger] = None,
        episode_indices: Optional[List[int]] = None
    ):
        self.config = dataset_config
        self.logger = logger or logging.getLogger(__name__)
        self.dataset_name = dataset_config.name
        self.data_dir = dataset_config.data_dir
        self.camera_names = dataset_config.camera_names
        self.has_calibration = dataset_config.has_calibration
        self.episode_indices = episode_indices

        # 选择合适的loader
        if self.dataset_name.lower() == "droid":
            from annotator.datasets.droid.gt_loader import (
                DROIDGTMultiViewLoader,
            )

            self.loader = DROIDGTMultiViewLoader(
                dataset_path=self.data_dir,
                candidate_manifest=dataset_config.droid_candidate_manifest,
                robointer_index=dataset_config.droid_robointer_index,
                robointer_lmdb=dataset_config.droid_robointer_lmdb,
                robointer_segmentation_mapping=(
                    dataset_config.droid_robointer_segmentation_mapping
                ),
                robointer_segmentation_root=(
                    dataset_config.droid_robointer_segmentation_root
                ),
                require_robointer=dataset_config.droid_require_robointer,
                runtime_preflight=dataset_config.droid_runtime_preflight,
                preflight_frame_samples=(
                    dataset_config.droid_preflight_frame_samples
                ),
                preflight_sample_stride=(
                    dataset_config.droid_preflight_sample_stride
                ),
                cross_view_diagnostic=(
                    dataset_config.droid_runtime_cross_view_diagnostic
                ),
                verbose=True,
            ).load()
            self.droid_object_list_path = str(
                dataset_config.droid_object_list
            )
            self.loader_type = "droid_gt_multiview"
        else:
            image_key = (
                "observation.images.image"
                if self.dataset_name.lower() == "fractal"
                else "observation.images.image_0"
            )
            self.loader = LeRobotLoader(
                dataset_path=self.data_dir,
                image_key=image_key,
                verbose=True
            )
            self.loader.load()
            self.loader_type = "lerobot"

        self.logger.info(f"✓ Loaded {self.dataset_name} using {self.loader_type} loader")

    def load_episode(self, episode_idx: int) -> EpisodeData:
        """加载单个episode"""
        self.logger.info(f"Loading episode {episode_idx}...")

        episode = EpisodeData(
            episode_idx=episode_idx,
            dataset_name=self.dataset_name,
            instruction="",
            camera_names=self.camera_names,
            has_calibration=self.has_calibration
        )

        if self.loader_type == "droid_gt_multiview":
            # Resolve and validate the semantic contract before decoding three
            # videos.  The subset episode index is intentionally different from
            # the original 15 Hz identity, so both sides must agree on the
            # explicit source_episode_index mapping.
            object_info = load_episode_objects(
                episode_idx,
                self.droid_object_list_path,
                dataset_name="droid",
            )
            manifest_preview = self.loader.get_episode_metadata(episode_idx)
            object_failures = []
            if object_info is None:
                object_failures.append("missing_droid_object_list_entry")
            else:
                manifest_source = manifest_preview.get("source_episode_index")
                if (
                    manifest_source is None
                    or object_info.source_episode_index is None
                    or int(manifest_source) != int(object_info.source_episode_index)
                ):
                    object_failures.append(
                        "droid_object_list_source_episode_mismatch"
                    )
                if not object_info.interaction_object:
                    object_failures.append(
                        "droid_object_list_missing_interaction_object"
                    )
                if not object_info.graph_objects:
                    object_failures.append("droid_object_list_empty_objects")
                object_contract = object_info.downsample_contract
                manifest_contract = (
                    manifest_preview.get("downsample_contract") or {}
                )
                for key in (
                    "source_frame_stride", "source_frame_phase",
                    "annotation_fps",
                ):
                    if str(object_contract.get(key)) != str(
                        manifest_contract.get(key)
                    ):
                        object_failures.append(
                            f"droid_object_list_{key}_mismatch"
                        )
            if object_failures:
                from annotator.datasets.droid.gt_loader import (
                    DROIDPreflightRejected,
                )

                raise DROIDPreflightRejected(episode_idx, {
                    "status": "rejected",
                    "stage": "object_list_contract",
                    "episode_index": int(episode_idx),
                    "source_episode_index": manifest_preview.get(
                        "source_episode_index"
                    ),
                    "model_inference_started": False,
                    "rejection_reasons": list(dict.fromkeys(object_failures)),
                    "quality_warnings": [],
                })
            loaded = self.loader.load_episode(episode_idx)
            episode.instruction = loaded.instruction
            episode.metadata.update({
                "instruction_source": "verified_droid_manifest",
                "gripper_state_semantics": "closed_fraction",
                "droid_manifest": loaded.record,
                "droid_preflight": loaded.preflight,
                "droid_fixed_cameras": loaded.fixed_cameras,
                "droid_wrist_camera": loaded.wrist_camera,
                "droid_robointer": loaded.robointer_evidence,
                "droid_object_list": object_info,
                "droid_object_list_path": self.droid_object_list_path,
                "metric_geometry_provider": "droid_gt_depth_multiview",
            })
            for row_index, (_, row) in enumerate(loaded.table.iterrows()):
                frame = self._extract_frame_droid(
                    row,
                    row_index,
                    {
                        camera: frames[row_index]
                        for camera, frames in loaded.images.items()
                    },
                )
                episode.frames.append(frame)
        elif self.loader_type == "rlds":
            # 使用RLDS loader - 直接迭代TensorFlow Dataset
            ep_data = self.loader.get_episode(episode_idx)

            # 提取instruction
            if 'language_instruction' in ep_data:
                instruction = ep_data['language_instruction']
                if isinstance(instruction, bytes):
                    instruction = instruction.decode('utf-8')
                elif hasattr(instruction, 'numpy'):
                    instruction = instruction.numpy()
                    if isinstance(instruction, bytes):
                        instruction = instruction.decode('utf-8')
                episode.instruction = str(instruction).strip()

            # 提取steps（steps是TensorFlow Dataset）
            if 'steps' in ep_data:
                steps_dataset = ep_data['steps']
                # 转换TensorFlow Dataset为numpy迭代器
                for i, step in enumerate(steps_dataset.as_numpy_iterator()):
                    frame = self._extract_frame_rlds(step, i)
                    episode.frames.append(frame)

        else:
            # 使用LeRobot loader
            metadata = self.loader.get_episode_metadata(episode_idx)
            instruction, instruction_source = (
                self.loader.get_episode_instruction(episode_idx)
            )
            episode.instruction = instruction
            episode.metadata.update(metadata)
            episode.metadata["instruction_source"] = instruction_source
            episode.metadata["gripper_state_semantics"] = (
                "closed_fraction"
                if self.dataset_name.lower() == "fractal"
                else "open_fraction"
            )
            for step_data in self.loader.iter_episode(episode_idx):
                frame_idx = step_data['frame_index']
                frame = self._extract_frame_lerobot(step_data, frame_idx)
                episode.frames.append(frame)

        self.logger.info(f"✓ Episode {episode_idx} loaded: {len(episode.frames)} frames")
        return episode

    def _extract_frame_rlds(self, step_data: Dict, frame_idx: int) -> FrameData:
        """从RLDS格式提取frame data"""
        frame = FrameData(
            frame_idx=frame_idx,
            timestamp=float(frame_idx / 30.0)
        )

        # 提取图像
        if 'images' in step_data:
            for cam_name in self.camera_names:
                if cam_name in step_data['images']:
                    img = step_data['images'][cam_name]
                    if isinstance(img, np.ndarray):
                        frame.images[cam_name] = Image.fromarray(img)

        # 提取state
        if 'observation' in step_data and 'state' in step_data['observation']:
            state = step_data['observation']['state']
            if self.config.eef_key in state:
                frame.eef_position = np.array(state[self.config.eef_key][:3], dtype=np.float32)

        return frame

    def _extract_frame_droid(
        self,
        row,
        frame_idx: int,
        images: Dict[str, Image.Image],
    ) -> FrameData:
        """Extract one verified downsampled DROID frame without TensorFlow."""

        timestamp = float(row.get(
            "timestamp", frame_idx / max(float(self.loader.fps), 1.0)
        ))
        source_stride = int(self.loader.info.get("source_frame_stride", 1))
        source_phase = int(self.loader.info.get("source_frame_phase", 0))
        source_frame_index = int(row.get(
            "source_frame_index", frame_idx * source_stride + source_phase,
        ))
        frame = FrameData(
            frame_idx=int(row.get("frame_index", frame_idx)),
            timestamp=timestamp,
            images=dict(images),
            metadata={
                "source_frame_index": source_frame_index,
                "source_episode_index": int(row.get(
                    "source_episode_index", -1,
                )),
            },
        )
        if "action" in row:
            frame.action = np.asarray(row["action"], dtype=np.float64)
        if "observation.state" in row:
            state = np.asarray(
                row["observation.state"], dtype=np.float64
            ).reshape(-1)
            positions, quaternions = extract_eef_data(
                state[None, :], "droid"
            )
            gripper = get_gripper_states(state[None, :], "droid")
            frame.eef_position = positions[0]
            frame.eef_quaternion = quaternions[0]
            frame.gripper_state = float(gripper[0])
        return frame

    def _extract_frame_lerobot(self, step_data: Dict, frame_idx: int) -> FrameData:
        """从LeRobot格式提取frame data"""
        frame = FrameData(
            frame_idx=frame_idx,
            timestamp=step_data.get(
                'timestamp',
                frame_idx / max(float(getattr(
                    getattr(self, "loader", None), "fps", 0,
                ) or 30), 1.0),
            )
        )

        # 图像已经是PIL Image
        if 'image' in step_data:
            frame.images[self.camera_names[0]] = step_data['image']

        if 'action' in step_data:
            frame.action = np.asarray(step_data['action'])

        # Dataset-specific state conversion. Both Bridge and Fractal use an
        # 8-D state, but encode orientation differently.
        if 'state' in step_data:
            state = np.asarray(step_data['state'], dtype=np.float64).reshape(-1)
            try:
                positions, quaternions = extract_eef_data(
                    state[None, :], self.dataset_name
                )
                gripper = get_gripper_states(
                    state[None, :], self.dataset_name
                )
                frame.eef_position = positions[0]
                frame.eef_quaternion = quaternions[0]
                frame.gripper_state = float(gripper[0])
            except (ValueError, IndexError, TypeError, NotImplementedError) as exc:
                self.logger.warning(
                    "Invalid %s state at frame %s (shape=%s): %s",
                    self.dataset_name,
                    frame_idx,
                    state.shape,
                    exc,
                )

        return frame

    @classmethod
    def from_config(cls, config: PipelineConfig, logger: Optional[logging.Logger] = None):
        return cls(config.dataset, logger=logger)

    def __len__(self) -> int:
        if self.loader_type == "rlds":
            return self.loader.info.splits['train'].num_examples if self.loader.info else 0
        return self.loader.num_episodes
