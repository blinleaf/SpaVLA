"""
DROID数据集3D度量估计Pipeline — 利用真实相机标定

与 SingleViewMetricPipeline 的关键区别：
- 使用真实标定 K/R/t，不需要 SimplifiedCameraParams.from_image_size()
- 支持 ext1/ext2 多相机
- a 值期望在 [0.9, 1.1]（有真实标定后偏差更小）
- 支持多相机融合交叉验证

Usage:
    from annotator.pipeline.metric_3d_droid import DROIDMetricPipeline

    pipeline = DROIDMetricPipeline(depth_client, gsam2_client)
    result = pipeline.run(images, text_prompts, calibration, camera_name="ext1_cam")
"""

import numpy as np
from typing import List, Optional, Dict, TYPE_CHECKING
from dataclasses import dataclass
from pathlib import Path
import logging
from PIL import Image

if TYPE_CHECKING:
    from annotator.services.pool.service_pool_manager import ServicePoolManager

from annotator.utils.depth_client import DepthClient
from annotator.utils.grounded_sam2_client import GroundedSAM2Client
from annotator.pipeline.metric_3d.object_segmenter import ObjectSegmenter, SegmentationResult
from annotator.pipeline.metric_3d.metric_estimator import MetricEstimator, ObjectMetrics
from annotator.pipeline.metric_3d.depth_corrector import DepthCorrector
from annotator.pipeline.metric_3d.temporal_depth_aggregator import TemporalDepthAggregator
from annotator.pipeline.metric_3d.gripper_calibrator import GripperScaleCalibrator


@dataclass
class DROIDMetricResult:
    """DROID度量估计结果"""
    segmentation: SegmentationResult
    object_metrics: Dict[str, ObjectMetrics]
    depth_corrected: Optional[np.ndarray] = None
    depth_scale_a: float = 1.0
    depth_bias_b: float = 0.0
    has_depth_correction: bool = False
    n_objects_detected: int = 0
    n_objects_with_metrics: int = 0
    gripper_scale_factor: float = 1.0
    depth_fallback: bool = False
    camera_name: str = "ext1_cam"
    calibration_quality: str = "unknown"


class DROIDMetricPipeline:
    """
    DROID数据集3D度量估计Pipeline

    利用真实相机标定参数进行精确的度量估计。
    """

    def __init__(
        self,
        depth_client: DepthClient,
        gsam2_client: GroundedSAM2Client,
        logger: Optional[logging.Logger] = None,
        use_multi_frame: bool = True,
        multi_frame_n: int = 5,
        multi_frame_method: str = "trimmed_mean",
        gripper_calibration_enabled: bool = True,
        pool_manager: Optional['ServicePoolManager'] = None,
        cotracker_client=None,
    ):
        self.depth_client = depth_client
        self.gsam2_client = gsam2_client
        self.logger = logger or logging.getLogger(__name__)
        self.use_multi_frame = use_multi_frame

        self.depth_corrector = DepthCorrector(depth_client, logger)
        self.object_segmenter = ObjectSegmenter(
            gsam2_client, logger,
            cotracker_client=cotracker_client,
        )
        self.metric_estimator = MetricEstimator(logger)
        self.pool_manager = pool_manager
        self.temporal_aggregator = TemporalDepthAggregator(
            self.depth_corrector,
            n_frames=multi_frame_n,
            aggregation_method=multi_frame_method,
            logger=logger,
            pool_manager=pool_manager,
        )
        self.gripper_calibrator = GripperScaleCalibrator(
            dataset_name="droid" if gripper_calibration_enabled else None,
            logger=logger,
        )

    def run(
        self,
        images: List[Image.Image],
        text_prompts: List[str],
        calibration,  # EpisodeCalibration from droid_calibration_loader
        camera_name: str = "ext1_cam",
        eef_positions: Optional[np.ndarray] = None,
        eef_2d_points: Optional[np.ndarray] = None,
        eef_visibility: Optional[np.ndarray] = None,
        eef_masks: Optional[List[np.ndarray]] = None,
        test_frame_idx: Optional[int] = None,
        enable_depth_correction: bool = True,
        segmentation_params: Optional[Dict] = None,
        metric_params: Optional[Dict] = None,
        gripper_states: Optional[np.ndarray] = None,
        object_types: Optional[Dict[str, str]] = None,
    ) -> DROIDMetricResult:
        """
        Run DROID metric estimation pipeline.

        Key difference from SingleViewMetricPipeline:
        - Uses real calibration K/R/t instead of SimplifiedCameraParams
        - Scales intrinsics from 1280x720 to actual image size
        """
        self.logger.info("=" * 80)
        self.logger.info("DROID Metric Estimation Pipeline")
        self.logger.info("=" * 80)
        self.logger.info(f"  Camera: {camera_name}")
        self.logger.info(f"  Frames: {len(images)}")
        self.logger.info(f"  Objects: {text_prompts}")

        # Step 1: Get camera parameters from calibration
        cam_calib = calibration.cameras[camera_name]
        K = cam_calib.intrinsic_matrix.copy()
        R = cam_calib.rotation_matrix
        t_vec = cam_calib.translation

        # Scale K from 1280x720 to actual image size
        h, w = np.array(images[0]).shape[:2]
        K[0, :] *= w / 1280.0
        K[1, :] *= h / 720.0

        self.logger.info(
            f"  K (scaled): fx={K[0,0]:.1f}, fy={K[1,1]:.1f}, "
            f"cx={K[0,2]:.1f}, cy={K[1,2]:.1f}"
        )
        self.logger.info(f"  Image size: {w}x{h} (original: 1280x720)")

        # Step 2: Depth correction with EEF anchors (if available)
        depth_scale_a, depth_bias_b = 1.0, 0.0
        has_depth_correction = False
        depth_fallback = False

        has_eef = (
            enable_depth_correction
            and eef_positions is not None
            and eef_2d_points is not None
            and eef_visibility is not None
        )

        if has_eef:
            self.logger.info(f"\n{'='*80}")
            self.logger.info("Step 1: Depth Scale Correction (EEF Anchors)")
            self.logger.info("=" * 80)

            try:
                cam_dist, depth_scale_a, joint_info = (
                    self.depth_corrector.estimate_camera_distance(
                        images=images,
                        eef_positions=eef_positions,
                        eef_2d_points=eef_2d_points,
                        eef_visibility=eef_visibility,
                        intrinsics=K,
                    )
                )
                depth_bias_b = joint_info.get('bias_b', 0.0)
                depth_fallback = joint_info.get('fallback', False)
                self.depth_corrector.load_correction_params(
                    camera_name, depth_scale_a, depth_bias_b
                )
                has_depth_correction = True
                self.logger.info(
                    f"  depth scale a: {depth_scale_a:.4f} "
                    f"(expected [0.9, 1.1] with real calibration)"
                )
            except Exception as e:
                self.logger.warning(f"  Depth correction failed: {e}")

        # Step 3: Object segmentation
        self.logger.info(f"\n{'='*80}")
        self.logger.info("Step 2: Object Segmentation")
        self.logger.info("=" * 80)

        seg_params = segmentation_params or {
            'box_threshold': 0.25,
            'text_threshold': 0.20,
            'track_confidence': 0.5,
        }
        seg_result = self.object_segmenter.segment_objects(
            images=images,
            text_prompts=text_prompts,
            camera_name=camera_name,
            **seg_params,
        )
        self.logger.info(f"  Segmented {len(seg_result.tracks)} objects")

        # Step 4: 3D metric estimation
        self.logger.info(f"\n{'='*80}")
        self.logger.info("Step 3: 3D Metric Estimation")
        self.logger.info("=" * 80)

        if test_frame_idx is None:
            test_frame_idx = len(images) // 2

        depth_result = self.depth_corrector.correct_depth(
            images[test_frame_idx], K, camera_name,
            return_intermediates=True,
        )
        depth_corrected = depth_result.depth_corrected

        # Table normal estimation
        table_plane = None
        gravity_rotation = None
        try:
            table_normal_result = self.metric_estimator.estimate_table_normal(
                depth_corrected, K
            )
            if table_normal_result is not None:
                table_normal, table_d, inlier_ratio, depth_noise_sigma = (
                    table_normal_result
                )
                table_plane = (table_normal, table_d)
                gravity_rotation = (
                    self.metric_estimator.compute_gravity_rotation(table_normal)
                )
        except Exception as e:
            self.logger.warning(f"  Table normal failed: {e}")

        object_metrics = {}
        metric_est_params = metric_params or {
            'use_obb': True,
            'enable_filtering': True,
        }

        for track in seg_result.tracks:
            self.logger.info(f"\n  Estimating metrics for '{track.text_label}'...")
            try:
                if test_frame_idx < len(track.masks):
                    mask = track.masks[test_frame_idx]
                    if mask.sum() > 0:
                        metrics = self.metric_estimator.estimate_single_frame(
                            mask=mask,
                            depth=depth_corrected,
                            intrinsics=K,
                            rotation=R,
                            translation=t_vec,
                            table_normal=table_plane[0] if table_plane else None,
                            gravity_rotation=gravity_rotation,
                            depth_highres=depth_result.depth_corrected_highres,
                            table_plane=table_plane,
                            object_name=track.text_label,
                            **metric_est_params,
                        )
                        if metrics is not None:
                            object_metrics[track.text_label] = metrics
            except Exception as e:
                self.logger.error(f"    Failed: {e}")

        # Step 5: Rejection rules
        if object_types:
            for label in list(object_metrics.keys()):
                if object_types.get(label) == "support_surface":
                    m = object_metrics[label]
                    m.quality_flags.add("support_surface_skip")
                    del object_metrics[label]

        # Step 6: Gripper validation (not correction)
        gripper_scale_factor = 1.0

        result = DROIDMetricResult(
            segmentation=seg_result,
            object_metrics=object_metrics,
            depth_corrected=depth_corrected,
            depth_scale_a=depth_scale_a,
            depth_bias_b=depth_bias_b,
            has_depth_correction=has_depth_correction,
            n_objects_detected=len(seg_result.tracks),
            n_objects_with_metrics=len(object_metrics),
            gripper_scale_factor=gripper_scale_factor,
            depth_fallback=depth_fallback,
            camera_name=camera_name,
        )

        self.logger.info(f"\n{'='*80}")
        self.logger.info("Pipeline Completed!")
        self.logger.info("=" * 80)
        self.logger.info(f"  Objects with metrics: {len(object_metrics)}")

        return result

    def fuse_multi_camera(
        self,
        metrics_ext1: Dict[str, ObjectMetrics],
        metrics_ext2: Dict[str, ObjectMetrics],
        T_right_left: np.ndarray,
    ):
        """Compare L/W/H from two cameras, flag inconsistencies."""
        for label in set(metrics_ext1) & set(metrics_ext2):
            m1, m2 = metrics_ext1[label], metrics_ext2[label]
            lwh_diff = max(
                abs(m1.length - m2.length) / max(m1.length, 0.01),
                abs(m1.width - m2.width) / max(m1.width, 0.01),
                abs(m1.height - m2.height) / max(m1.height, 0.01),
            )
            if lwh_diff > 0.3:  # >30% disagreement
                m1.quality_flags.add("multi_cam_inconsistent")
                m2.quality_flags.add("multi_cam_inconsistent")
                self.logger.warning(
                    f"  '{label}': multi-cam L/W/H diff={lwh_diff:.0%}"
                )
            else:
                m1.confidence = min(m1.confidence * 1.2, 1.0)
                m2.confidence = min(m2.confidence * 1.2, 1.0)
                self.logger.info(
                    f"  '{label}': multi-cam consistent (diff={lwh_diff:.0%})"
                )
