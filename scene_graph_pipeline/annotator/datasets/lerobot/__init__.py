"""
LeRobot Format Dataset Loader

Provides interface for loading LeRobot format datasets (parquet + video).
"""

from .loader import LeRobotLoader as LeRobotDatasetLoader

__all__ = ['LeRobotDatasetLoader']
