"""
Cross-View ID Association Module

Modules:
- cross_view_matcher: Epipolar constraint + triangulation + appearance matching
- global_id_manager: 3D Kalman Filter based global ID tracking
- droid_calibration_loader: DROID dataset cam2cam calibration loader
"""

from .cross_view_matcher import (
    CrossViewMatcher,
    ViewObject,
    ViewMatch,
    MatchResult,
    create_clip_appearance_fn,
    create_siglip_appearance_fn,
    create_siglip_batch_appearance_fn,
)
from .global_id_manager import GlobalIDManager, GlobalObject, IDAssignment
from .droid_calibration_loader import DROIDCalibrationLoader, DROIDCam2CamCalibration
from .multi_view_projector import MultiViewProjector, CameraView, FusedPointCloud

__all__ = [
    'CrossViewMatcher',
    'ViewObject',
    'ViewMatch',
    'MatchResult',
    'create_clip_appearance_fn',
    'create_siglip_appearance_fn',
    'create_siglip_batch_appearance_fn',
    'GlobalIDManager',
    'GlobalObject',
    'IDAssignment',
    'DROIDCalibrationLoader',
    'DROIDCam2CamCalibration',
    'MultiViewProjector',
    'CameraView',
    'FusedPointCloud',
]
