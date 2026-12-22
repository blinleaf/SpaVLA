"""Robot data configurations for LeRobot datasets in SpaVLA.

Each config defines the modality keys, delta indices, and transforms
for a specific robot embodiment. Configs can also be loaded from YAML.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from qwenvl.data.lerobot.datasets import ModalityConfig
from qwenvl.data.lerobot.transform.base import ComposedModalityTransform, ModalityTransform
from qwenvl.data.lerobot.transform.state_action import StateActionToTensor, StateActionTransform


class BaseDataConfig(ABC):
    """Base class for robot data configurations."""

    video_keys: list[str]
    state_keys: list[str]
    action_keys: list[str]
    language_keys: list[str]

    observation_indices: list[int] = [0]
    action_indices: list[int] = list(range(16))
    state_indices: list[int] = [0]

    @abstractmethod
    def modality_config(self) -> dict[str, ModalityConfig]:
        pass

    @abstractmethod
    def transform(self) -> ModalityTransform:
        pass


# ─── Libero (Franka) ───────────────────────────────────────────────

class LiberoDataConfig(BaseDataConfig):
    """Config for Libero datasets (Franka Emika Panda, 7-DOF + gripper)."""

    video_keys = [
        "video.primary_image",
        "video.wrist_image",
    ]
    state_keys = [
        "state.x",
        "state.y",
        "state.z",
        "state.roll",
        "state.pitch",
        "state.yaw",
        "state.pad",
        "state.gripper",
    ]
    action_keys = [
        "action.x",
        "action.y",
        "action.z",
        "action.roll",
        "action.pitch",
        "action.yaw",
        "action.gripper",
    ]
    language_keys = ["annotation.human.action.task_description"]

    observation_indices = [0]
    action_indices = list(range(16))
    state_indices = [0]

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.state_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }

    def transform(self) -> ComposedModalityTransform:
        return ComposedModalityTransform(transforms=[
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={
                    "action.x": "min_max",
                    "action.y": "min_max",
                    "action.z": "min_max",
                    "action.roll": "min_max",
                    "action.pitch": "min_max",
                    "action.yaw": "min_max",
                },
            ),
        ])


# ─── ALOHA (Dual-arm bimanual) ─────────────────────────────────────

class AlohaDataConfig(BaseDataConfig):
    """Config for ALOHA bimanual datasets (14-DOF)."""

    video_keys = [
        "video.top",
    ]
    state_keys = [
        "state.left_arm",
        "state.right_arm",
    ]
    action_keys = [
        "action.left_arm",
        "action.right_arm",
    ]
    language_keys = ["annotation.human.action.task_description"]

    observation_indices = [0]
    action_indices = list(range(16))
    state_indices = [0]

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.state_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }

    def transform(self) -> ComposedModalityTransform:
        return ComposedModalityTransform(transforms=[
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={
                    "action.left_arm": "min_max",
                    "action.right_arm": "min_max",
                },
            ),
        ])


# ─── Generic single-arm ────────────────────────────────────────────

class GenericSingleArmConfig(BaseDataConfig):
    """Fallback config for generic single-arm robots.
    Override video_keys/state_keys/action_keys as needed."""

    video_keys = ["video.observation.image"]
    state_keys = ["state.joint_positions"]
    action_keys = ["action.joint_positions"]
    language_keys = ["annotation.human.action.task_description"]

    observation_indices = [0]
    action_indices = list(range(16))
    state_indices = [0]

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.state_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }

    def transform(self) -> ComposedModalityTransform:
        return ComposedModalityTransform(transforms=[
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={k: "min_max" for k in self.action_keys},
            ),
        ])


# ─── Registry ──────────────────────────────────────────────────────

ROBOT_TYPE_CONFIG_MAP: dict[str, BaseDataConfig] = {
    "libero_franka": LiberoDataConfig(),
    "aloha": AlohaDataConfig(),
    "generic": GenericSingleArmConfig(),
}


def get_data_config(robot_type: str) -> BaseDataConfig:
    """Get a data config by robot type name."""
    if robot_type not in ROBOT_TYPE_CONFIG_MAP:
        raise ValueError(
            f"Unknown robot_type '{robot_type}'. "
            f"Available: {list(ROBOT_TYPE_CONFIG_MAP.keys())}. "
            f"Use 'generic' or define a custom config in YAML."
        )
    return ROBOT_TYPE_CONFIG_MAP[robot_type]


def make_data_config_from_yaml(cfg: dict) -> BaseDataConfig:
    """Create a BaseDataConfig dynamically from a YAML dict.

    Expected keys: video_keys, state_keys, action_keys, language_keys,
    observation_indices, action_indices, state_indices, normalization_modes.
    """
    normalization_modes = cfg.get("normalization_modes", {})
    # Default: min_max for all action keys
    if not normalization_modes:
        normalization_modes = {k: "min_max" for k in cfg["action_keys"]}

    class _DynamicConfig(BaseDataConfig):
        video_keys = cfg["video_keys"]
        state_keys = cfg["state_keys"]
        action_keys = cfg["action_keys"]
        language_keys = cfg.get("language_keys", ["annotation.human.action.task_description"])
        observation_indices = cfg.get("observation_indices", [0])
        action_indices = cfg.get("action_indices", list(range(16)))
        state_indices = cfg.get("state_indices", [0])

        def modality_config(self) -> dict[str, ModalityConfig]:
            return {
                "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
                "state": ModalityConfig(delta_indices=self.state_indices, modality_keys=self.state_keys),
                "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
                "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
            }

        def transform(self) -> ComposedModalityTransform:
            return ComposedModalityTransform(transforms=[
                StateActionToTensor(apply_to=self.action_keys),
                StateActionTransform(
                    apply_to=self.action_keys,
                    normalization_modes=normalization_modes,
                ),
            ])

    return _DynamicConfig()
