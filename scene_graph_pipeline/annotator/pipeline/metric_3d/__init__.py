"""
3D Metric Estimation Module

Modules:
- depth_corrector: Depth scale correction with EEF anchor
- object_segmenter: Object segmentation and tracking
- metric_estimator: 3D metric estimation (length, width, height)
- temporal_depth_aggregator: Multi-frame depth aggregation
- focal_estimator: Focal length auto-calibration
- gripper_calibrator: Gripper-based scale calibration (Phase 6)
"""

from .depth_corrector import DepthCorrector, DepthCorrectionResult
from .object_segmenter import ObjectSegmenter, SegmentationResult, MaskTrack
from .metric_estimator import MetricEstimator, ObjectMetrics
from .temporal_depth_aggregator import TemporalDepthAggregator, AggregatedDepthResult
from .focal_estimator import FocalEstimator, FocalEstimateResult
from .gripper_calibrator import GripperScaleCalibrator

__all__ = [
    'DepthCorrector',
    'DepthCorrectionResult',
    'ObjectSegmenter',
    'SegmentationResult',
    'MaskTrack',
    'MetricEstimator',
    'ObjectMetrics',
    'TemporalDepthAggregator',
    'AggregatedDepthResult',
    'FocalEstimator',
    'FocalEstimateResult',
    'GripperScaleCalibrator',
]
