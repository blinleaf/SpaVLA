"""
Datasets Module - Data Loaders for Different Formats

Provides unified interface for loading robot manipulation datasets in different formats:
- rlds: TensorFlow RLDS format (e.g., DROID original)
- lerobot: LeRobot format (converted datasets)
- robointer: RoboInter LMDB annotations (subtask, primitive_skill, etc.)
"""

from .lerobot import LeRobotDatasetLoader
from .robointer import RoboInterLMDBReader

# 可选导入 RLDS（需要 tensorflow）
try:
    from .rlds import RLDSDatasetLoader
    __all__ = [
        'LeRobotDatasetLoader',
        'RLDSDatasetLoader',
        'RoboInterLMDBReader',
    ]
except ImportError:
    __all__ = [
        'LeRobotDatasetLoader',
        'RoboInterLMDBReader',
    ]
