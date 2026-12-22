"""
单视角3D度量估计Pipeline（无相机标定依赖）

适用数据集：
- Fractal: 单视角，无标定数据
- Bridge: 单/多视角，可选标定数据（优先使用简化模型）

Pipeline流程：
1. DA3深度估计（metric-large模型）
2. 可选：EEF anchor深度尺度校正（如果有robot states）
3. Grounded SAM2物体分割
4. 3D度量估计（使用简化相机模型）

特点：
- 不依赖精确的相机标定参数
- 使用估计的相机内参（基于图像尺寸）
- 提供相对度量（适合对比分析）
- 支持有/无robot states两种模式

Reference:
- Pipeline doc: ./task_doc/annotation_pipeline_obj_3d_metric.md
"""

import numpy as np
from typing import List, Optional, Dict, Tuple, TYPE_CHECKING
from dataclasses import dataclass, field
from pathlib import Path
import logging
from PIL import Image

if TYPE_CHECKING:
    from annotator.services.pool.service_pool_manager import ServicePoolManager

from annotator.utils.depth_client import DepthClient
from annotator.utils.grounded_sam2_client import GroundedSAM2Client
from annotator.pipeline.metric_3d.object_segmenter import ObjectSegmenter, SegmentationResult
from annotator.pipeline.metric_3d.metric_estimator import MetricEstimator, ObjectMetrics
from annotator.pipeline.metric_3d.depth_corrector import DepthCorrector, Alignment3DResult
from annotator.pipeline.metric_3d.temporal_depth_aggregator import TemporalDepthAggregator
from annotator.pipeline.metric_3d.focal_estimator import FocalEstimator, get_native_focal
from annotator.pipeline.metric_3d.gripper_calibrator import GripperScaleCalibrator
from annotator.pipeline.metric_3d.gripper_consensus import (
    GripperConsensusCalibrator,
    MetricCalibrationResult,
)
from annotator.pipeline.calibration.camera_calibrator import CameraCalibrator
from annotator.pipeline.calibration.quality import CalibrationQualityReport
from annotator.configs.pipeline_config import CalibrationParams


@dataclass
class SimplifiedCameraParams:
    """简化相机参数（估计值）"""
    intrinsics: np.ndarray  # (3, 3) K矩阵
    rotation: np.ndarray    # (3, 3) R矩阵（通常为identity）
    translation: np.ndarray  # (3,) t向量（通常为简单估计）

    @classmethod
    def from_image_size(cls, width: int, height: int,
                       focal_scale: float = 0.8,
                       camera_distance: float = 0.8):
        """
        从图像尺寸估计相机参数

        Args:
            width: 图像宽度
            height: 图像高度
            focal_scale: 焦距比例（相对于图像宽度）
            camera_distance: 估计的相机距离（米）

        Returns:
            SimplifiedCameraParams对象
        """
        # 估计内参：假设主点在图像中心，焦距为宽度的0.8倍
        fx = fy = width * focal_scale
        cx = width / 2.0
        cy = height / 2.0

        K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ])

        # 简化外参：相机从上方俯视工作台
        # R = diag(1,-1,-1) 表示相机z轴朝下（与机器人base z轴相反）
        # t = [0, 0, camera_distance] 使得 z_cam = -z_base + camera_distance
        R = np.diag([1.0, -1.0, -1.0])
        t = np.array([0.0, 0.0, camera_distance])

        return cls(intrinsics=K, rotation=R, translation=t)


@dataclass
class SingleViewMetricResult:
    """单视角度量估计结果"""
    # 分割结果
    segmentation: SegmentationResult

    # 物体度量列表
    object_metrics: Dict[str, ObjectMetrics]  # {object_label: metrics}

    # 深度信息
    depth_corrected: Optional[np.ndarray] = None  # (H, W) 校正后深度
    depth_scale_a: float = 1.0  # 深度校正系数
    depth_bias_b: float = 0.0   # 深度校正偏移

    # 质量指标
    has_depth_correction: bool = False  # 是否应用了深度校正
    n_objects_detected: int = 0  # 检测到的物体数
    n_objects_with_metrics: int = 0  # 成功估计度量的物体数

    # 夹爪标尺校准（Phase 6）
    gripper_scale_factor: float = 1.0  # 夹爪校准 scale factor

    # 深度校正回退标志
    depth_fallback: bool = False  # True when a was outside [0.5, 1.5] and reset to a=1.0, b=0.0

    # 相机到机器人base的距离（camera_params.translation[2]，用于坐标系变换）
    camera_distance: float = 0.8

    # 内参矩阵（pipeline 估计的，含 dataset-specific 焦距）
    K: Optional[np.ndarray] = None  # (3, 3)

    # PnP 质量指标
    reproj_rmse: float = 0.0   # EEF 重投影 RMSE (px)
    pnp_quality: str = 'simplified'  # 'pnp' | 'simplified'

    # Refinement observability
    refinement_summary: Dict[str, Dict[str, object]] = field(default_factory=dict)

    # ── 好对齐路径（与 eval object_reproj_experiment_mask_iou 同一配方）──
    # cam→base 相似变换：X_base = R_cb @ (scale * X_cam) + t_cb。
    # 由 CameraCalibrator.calibrate(+支撑面 scale 锚定) 得到，供 scene graph /
    # static_3d / dynamic_3d 复用，替代旧的 estimate_cam_to_base PnP 路径。
    alignment_3d: Optional[Alignment3DResult] = None
    # 相机系支撑面 (normal_cam, d)，命名平面拟合结果，用于校验/复用。
    support_plane_cam: Optional[Tuple[np.ndarray, float]] = None
    # 标定是否有效（reproj 中位/95p、内点数、scale 范围都达标）。
    calibration_valid: bool = False
    calibration_quality: Optional[CalibrationQualityReport] = None
    calib_reproj_median: float = float('nan')
    calib_reproj_95p: float = float('nan')
    # 支撑面尺度锚定前后对比（调试可观测）。
    support_scale_info: Optional[Dict[str, float]] = None
    # 逐帧 DA3 + 夹爪轨迹/CAD 双证据尺度决策。
    metric_calibration: Optional[MetricCalibrationResult] = None


class SingleViewMetricPipeline:
    """
    单视角3D度量估计Pipeline

    不依赖精确相机标定，使用简化模型提供相对度量
    """

    def __init__(
        self,
        depth_client: DepthClient,
        gsam2_client: GroundedSAM2Client,
        logger: Optional[logging.Logger] = None,
        dataset_name: Optional[str] = None,
        use_multi_frame: bool = True,
        multi_frame_n: int = 5,
        multi_frame_method: str = "trimmed_mean",
        use_video_propagation: bool = False,
        focal_auto_estimate: bool = True,
        gripper_calibration_enabled: bool = True,
        gripper_scale_factor_min: float = 0.3,
        gripper_scale_factor_max: float = 5.0,
        use_pnp: bool = False,
        pool_manager: Optional['ServicePoolManager'] = None,
        cotracker_client=None,
        geometry_provider: str = "da3",
        calibration_params: Optional[CalibrationParams] = None,
    ):
        """
        Args:
            depth_client: DA3深度服务客户端
            gsam2_client: Grounded SAM2客户端
            logger: Logger实例
            dataset_name: 数据集名称（用于焦距查找表）
            use_multi_frame: 是否启用多帧深度聚合
            multi_frame_n: 多帧聚合帧数
            multi_frame_method: 聚合方法
            use_video_propagation: 是否使用SAM2视频传播
            focal_auto_estimate: 是否自动估计焦距
            gripper_calibration_enabled: 是否启用夹爪标尺校准
            gripper_scale_factor_min: 夹爪校准允许的最小 scale factor
            gripper_scale_factor_max: 夹爪校准允许的最大 scale factor
            use_pnp: 是否启用PnP相机位姿估计（需要eef_quaternions）
                      默认关闭：简化模型在无精确EEF-2D对应时更稳定
            pool_manager: 服务池管理器（启用并发 socket 深度推理）
            cotracker_client: CoTracker客户端（用于物体追踪稳定化）
            geometry_provider: 几何估计后端，"da3" / "vggt" / "pi3"
        """
        self.depth_client = depth_client
        self.gsam2_client = gsam2_client
        self.logger = logger or logging.getLogger(__name__)
        self.dataset_name = dataset_name
        self.use_multi_frame = use_multi_frame
        self.focal_auto_estimate = focal_auto_estimate
        self.use_pnp = use_pnp
        self.calibration_params = calibration_params or CalibrationParams()

        self.geometry_provider = geometry_provider
        if geometry_provider == "vggt":
            from annotator.utils.vggt_client import VGGTClient
            self.vggt_client = VGGTClient()
        elif geometry_provider == "pi3":
            from annotator.utils.pi3_client import Pi3Client
            self.pi3_client = Pi3Client()

        # 初始化子模块
        self.depth_corrector = DepthCorrector(depth_client, logger)
        self.object_segmenter = ObjectSegmenter(
            gsam2_client, logger,
            use_video_propagation=use_video_propagation,
            cotracker_client=cotracker_client
        )
        self.metric_estimator = MetricEstimator(logger)
        self.pool_manager = pool_manager
        self.temporal_aggregator = TemporalDepthAggregator(
            self.depth_corrector,
            n_frames=multi_frame_n,
            aggregation_method=multi_frame_method,
            logger=logger,
            pool_manager=pool_manager
        )
        self.focal_estimator = FocalEstimator(logger)
        self.gripper_calibrator = GripperScaleCalibrator(
            dataset_name=dataset_name if gripper_calibration_enabled else None,
            logger=logger,
            scale_min=gripper_scale_factor_min,
            scale_max=gripper_scale_factor_max,
        )
        self.camera_calibrator = CameraCalibrator(self.calibration_params, logger)
        self.metric_calibrator = GripperConsensusCalibrator(
            self.calibration_params,
            dataset_name=dataset_name,
            logger=logger,
        )

    def estimate_simplified_camera_params(
        self,
        image: Image.Image,
        focal_scale: float = 0.8,
        camera_distance: float = 0.8,
        eef_data: Optional[Dict] = None
    ) -> SimplifiedCameraParams:
        """
        估计简化相机参数

        如果启用了焦距自动估计，使用三级策略替代固定 focal_scale。

        Args:
            image: 输入图像
            focal_scale: 焦距比例（fallback值）
            camera_distance: 估计相机距离
            eef_data: EEF数据（用于焦距重投影优化）

        Returns:
            SimplifiedCameraParams对象
        """
        width, height = image.size

        if self.focal_auto_estimate:
            focal_result = self.focal_estimator.estimate_focal(
                image_width=width,
                image_height=height,
                dataset_name=self.dataset_name,
                eef_data=eef_data,
                fallback_scale=focal_scale
            )
            actual_scale = focal_result.focal_scale
            # 非等比缩放时用 fx/fy
            fx = focal_result.fx or (width * actual_scale)
            fy = focal_result.fy or (height * actual_scale)
            self.logger.info(
                f"  Focal: fx={fx:.1f}, fy={fy:.1f} "
                f"(method={focal_result.method})"
            )
        else:
            actual_scale = focal_scale
            fx = fy = width * actual_scale

        cx = width / 2.0
        cy = height / 2.0
        K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ])

        # 简化外参：相机从上方俯视工作台
        R = np.diag([1.0, -1.0, -1.0])
        t = np.array([0.0, 0.0, camera_distance])

        return SimplifiedCameraParams(intrinsics=K, rotation=R, translation=t)

    def _find_support_mask(self, seg_result, support_surface_name, frame_idx):
        """在分割结果里找命名支撑面对应的 mask（用于专用平面拟合）。

        匹配是模糊的：检测标签可能是支撑面名的简写。凹陷面（sink/basin）不作为
        平面锚定面，返回 None 让其回退到全局桌面估计。
        """
        if not support_surface_name or seg_result is None:
            return None
        try:
            from annotator.utils.object_list import is_concave_surface_name
        except Exception:
            is_concave_surface_name = lambda n: False  # noqa: E731
        if is_concave_surface_name(support_surface_name):
            return None

        sname = support_surface_name.strip().lower()
        s_tokens = [tk for tk in sname.split() if len(tk) > 2]
        head = s_tokens[-1] if s_tokens else sname
        if not head:
            return None

        best_track, best_score = None, 0
        for track in seg_result.tracks:
            label = (track.text_label or "").lower()
            if label == sname:
                best_track, best_score = track, 100
                break
            # Only the head noun qualifies a track as the support surface, to
            # avoid matching generic adjectives ('metal'/'wooden') to objects.
            if head in label:
                score = 1 + sum(1 for tk in s_tokens if tk in label)
                if score > best_score:
                    best_track, best_score = track, score
        if best_track is None or best_score <= 0:
            return None
        if frame_idx >= len(best_track.masks):
            return None
        mask = best_track.masks[frame_idx]
        return mask.astype(bool) if mask is not None else None

    def _compute_alignment_3d(
        self,
        eef_positions,
        eef_quaternions,
        eef_2d_points,
        eef_visibility,
        K,
        image_shape,
        depth_metric,
        support_mask,
        support_plane_cam,
        eef_masks=None,
        gripper_cad_masks=None,
        gripper_states=None,
        depth_maps=None,
        confidence_maps=None,
    ):
        """计算 cam→base 外参和保守的 metric-depth 尺度。

        外参只由逐帧 2D anchor 与机器人状态拟合；绝不把一张参考帧深度复用到
        整段轨迹。尺度由 :class:`GripperConsensusCalibrator` 使用逐帧原生 DA3
        深度独立估计，轨迹距离与夹爪 CAD 两路证据不一致时保持 identity。

        Returns:
            (alignment, quality_report, reproj_median, reproj_95p,
             support_scale_info, metric_calibration)
            alignment 为 None 表示标定数据不足。
        """
        metric_calibration = MetricCalibrationResult(
            status="unavailable",
            rejection_reason="alignment_inputs_unavailable",
        )
        if (eef_positions is None or eef_2d_points is None
                or eef_visibility is None or eef_quaternions is None):
            return (
                None, None, float('nan'), float('nan'), None,
                metric_calibration,
            )

        h, w = image_shape

        try:
            calib = self.camera_calibrator.calibrate(
                points_2d=eef_2d_points,
                eef_positions=eef_positions,
                eef_quaternions=eef_quaternions,
                valid_mask=eef_visibility,
                image_shape=(h, w),
                fixed_intrinsics=K,
                # Important: this stage is deliberately 2D-only.  A single
                # depth map cannot supply observations for multiple frames.
                depth_map=None,
                table_mask=None,
                gripper_masks=eef_masks,
                gripper_states=gripper_states,
            )
        except Exception as exc:
            self.logger.exception("  Alignment calibration failed: %s", exc)
            metric_calibration.rejection_reason = (
                f"alignment_failed:{type(exc).__name__}"
            )
            return (
                None, None, float('nan'), float('nan'), None,
                metric_calibration,
            )

        alignment = Alignment3DResult.from_calibration(calib)

        quality_report = calib.quality_report
        reproj_median = float(quality_report.reproj_median_px)
        reproj_95p = float(quality_report.reproj_95p_px)
        if not quality_report.trusted:
            self.logger.warning(
                "  Alignment quality %s: %s",
                quality_report.status.value,
                ", ".join(quality_report.reasons) or "no_reason",
            )

        reference_positions = np.asarray(eef_positions, dtype=np.float64)
        visible_anchor_3d = getattr(calib, "eef_visible_anchor_3d", None)
        if visible_anchor_3d is not None:
            visible_anchor_3d = np.asarray(visible_anchor_3d, dtype=np.float64)
            if visible_anchor_3d.ndim == 3 and visible_anchor_3d.shape[1] > 0:
                reference_positions = visible_anchor_3d[:, 0, :]

        # The 2D-only PnP fit supplies metric camera-space anchor depth without
        # consuming DA3.  It is therefore a well-conditioned independent
        # scale observation when the held-out reprojection checks pass.  Pass
        # an explicit all-NaN array on an untrusted fit so production never
        # falls back to noisy short-baseline trajectory ratios.
        predicted_camera_depths = np.full(
            len(reference_positions), np.nan, dtype=np.float64,
        )
        if quality_report.trusted:
            reference_camera = (
                calib.rotation.T
                @ (reference_positions - calib.translation).T
            ).T
            predicted_camera_depths = reference_camera[:, 2]

        try:
            metric_calibration = self.metric_calibrator.calibrate(
                depth_maps=depth_maps or [],
                confidence_maps=confidence_maps,
                eef_reference_positions=reference_positions,
                eef_points_2d=eef_2d_points,
                eef_visibility=eef_visibility,
                eef_masks=eef_masks,
                intrinsics=calib.intrinsics,
                image_shape=(h, w),
                gripper_cad_masks=gripper_cad_masks,
                gripper_openings=gripper_states,
                eef_predicted_camera_depths=predicted_camera_depths,
                eef_quaternions=eef_quaternions,
                camera_to_base_rotation=calib.rotation,
            )
        except Exception as exc:
            self.logger.exception("  Metric scale consensus failed: %s", exc)
            metric_calibration = MetricCalibrationResult(
                status="failed",
                rejection_reason=f"{type(exc).__name__}:{exc}",
            )

        alignment.scale = float(metric_calibration.applied_scale)
        alignment.depth_scale = float(metric_calibration.applied_scale)
        alignment.depth_bias = float(metric_calibration.applied_bias_m)
        alignment.quality_report = dict(alignment.quality_report or {})
        alignment.quality_report["metric_calibration"] = (
            metric_calibration.to_dict()
        )
        self.logger.info(
            "  Metric calibration: status=%s scale=%.4f pose_depth=%s "
            "trajectory=%s size=%s confidence=%.3f",
            metric_calibration.status,
            metric_calibration.applied_scale,
            metric_calibration.pose_depth.scale,
            metric_calibration.trajectory.scale,
            metric_calibration.gripper_size.scale,
            metric_calibration.confidence,
        )

        # Legacy support-plane scale estimation is disabled by default: a
        # plane constrains planarity, not absolute metric scale.  Keep the
        # opt-in switch only for controlled A/B compatibility runs.
        support_scale_info = None
        support_scale_enabled = bool(getattr(
            self.calibration_params, "support_plane_scale_enabled", False,
        ))
        if (support_scale_enabled and support_plane_cam is not None
                and support_mask is not None and depth_metric is not None):
            try:
                sp_normal, sp_d = support_plane_cam
                eef_reliable = (
                    quality_report.trusted
                    and np.isfinite(reproj_median)
                    and reproj_median <= 6.0
                    and metric_calibration.status in ("applied", "identity")
                )
                scale_before = float(alignment.scale)
                alignment = self.depth_corrector.calibrate_scale_from_support_plane(
                    alignment=alignment,
                    support_plane_cam=(sp_normal, sp_d),
                    eef_positions=eef_positions,
                    eef_reliable=eef_reliable,
                    depth_map=depth_metric,
                    intrinsics=K,
                    support_mask=support_mask.astype(bool),
                )
                alignment.depth_scale = float(alignment.scale)
                support_scale_info = {
                    'scale_before': scale_before,
                    'scale_after': float(alignment.scale),
                    'eef_reliable': bool(eef_reliable),
                }
                if alignment.quality_report and "support_scale" in alignment.quality_report:
                    support_scale_info = dict(alignment.quality_report["support_scale"])
                self.logger.info(
                    f"  Support-plane scale anchor: {scale_before:.3f} -> "
                    f"{alignment.scale:.3f} (eef_reliable={eef_reliable})"
                )
            except Exception as exc:
                self.logger.warning(f"  Support-plane scale anchor failed: {exc}")

        return (
            alignment, quality_report, reproj_median, reproj_95p,
            support_scale_info, metric_calibration,
        )

    def run(
        self,
        images: List[Image.Image],
        text_prompts: List[str],
        camera_name: str = "camera",
        eef_positions: Optional[np.ndarray] = None,
        eef_quaternions: Optional[np.ndarray] = None,
        eef_2d_points: Optional[np.ndarray] = None,
        eef_visibility: Optional[np.ndarray] = None,
        eef_masks: Optional[List[np.ndarray]] = None,
        gripper_cad_masks: Optional[List[Optional[np.ndarray]]] = None,
        camera_params: Optional[SimplifiedCameraParams] = None,
        test_frame_idx: Optional[int] = None,
        enable_depth_correction: bool = True,
        segmentation_params: Optional[Dict] = None,
        metric_params: Optional[Dict] = None,
        gripper_states: Optional[np.ndarray] = None,
        object_types: Optional[Dict[str, str]] = None,
        support_surface_name: Optional[str] = None,
        precomputed_segmentation: Optional[SegmentationResult] = None,
    ) -> SingleViewMetricResult:
        """
        运行单视角度量估计pipeline

        Args:
            images: 图像序列 (T张)
            text_prompts: 物体文本提示词列表
            camera_name: 相机名称
            eef_positions: EEF位置 (T, 3)，可选
            eef_2d_points: EEF 2D点 (T, 2)，可选
            eef_visibility: EEF可见性 (T,)，可选
            gripper_cad_masks: 仅包含夹爪本体的逐帧掩码。相机位姿和
                遮挡继续使用 ``eef_masks``，CAD 尺寸证据只使用本参数，
                避免把整条机械臂误当作夹爪尺寸。
            camera_params: 相机参数（可选，自动估计）
            test_frame_idx: 度量估计的测试帧索引（默认：中间帧）
            enable_depth_correction: 是否启用深度校正（需要EEF数据）
            segmentation_params: 分割参数字典
            metric_params: 度量估计参数字典
            gripper_states: (T,) 归一化 gripper 开合度 [0,1]，可选，用于结构化校准
            object_types: {label: type_str} 字典，type_str 如 "support_surface"，用于拒绝规则
            support_surface_name: object_list 命名的支撑面物体名（如 'wooden countertop'）。
                提供时优先在该支撑面 mask 内单独 RANSAC 拟合桌面平面（更干净，凹陷/凸起
                作为 outlier 剔除），用于 L/W/H 的平面距离与投影 PCA。

        Returns:
            SingleViewMetricResult对象
        """
        self.logger.info("="*80)
        self.logger.info("Single-View Metric Estimation Pipeline")
        self.logger.info("="*80)
        self.logger.info(f"  Camera: {camera_name}")
        self.logger.info(f"  Frames: {len(images)}")
        self.logger.info(f"  Objects: {text_prompts}")

        # Step 1: 相机标定
        depth_scale_a, depth_bias_b = 1.0, 0.0
        has_depth_correction = False
        calibration_result = None
        joint_info = {}
        metric_calibration = MetricCalibrationResult(
            status="not_run", rejection_reason="alignment_not_run",
        )
        consensus_mode = (
            str(getattr(
                self.calibration_params, "metric_calibration_mode", "off",
            )) == "gripper_consensus"
        )

        # 深度校正只需要 positions + 2d_points + visibility
        has_eef_for_depth = (
            enable_depth_correction and
            eef_positions is not None and
            eef_2d_points is not None and
            eef_visibility is not None
        )

        # 估计相机参数（焦距查找表 + 简化 R, t）
        if camera_params is None:
            self.logger.info(f"\nEstimating camera parameters...")
            camera_params = self.estimate_simplified_camera_params(images[0])

        K = camera_params.intrinsics
        R = camera_params.rotation
        t = camera_params.translation
        self.logger.info(f"  K: fx={K[0,0]:.1f}, fy={K[1,1]:.1f}, cx={K[0,2]:.1f}, cy={K[1,2]:.1f}")

        # Step 1.5: PnP 相机位姿估计（需要显式启用 use_pnp=True）
        pnp_quality = 'simplified'
        reproj_rmse = 0.0
        has_eef_for_pnp = (
            self.use_pnp and
            has_eef_for_depth and
            eef_quaternions is not None
        )
        if has_eef_for_pnp:
            self.logger.info(f"\n{'='*80}")
            self.logger.info("Step 1.5: PnP Camera Pose Estimation")
            self.logger.info("="*80)
            try:
                import cv2
                # 用 EEF 3D-2D 对应直接解 R, t（固定 K，不优化焦距和 offset）
                valid = eef_visibility.astype(bool)
                pts_3d = eef_positions[valid].astype(np.float64)
                pts_2d = eef_2d_points[valid].astype(np.float64)

                self.logger.info(f"  PnP input: {len(pts_3d)} valid points")
                self.logger.info(f"  3D range: X=[{pts_3d[:,0].min():.3f},{pts_3d[:,0].max():.3f}], "
                                 f"Y=[{pts_3d[:,1].min():.3f},{pts_3d[:,1].max():.3f}], "
                                 f"Z=[{pts_3d[:,2].min():.3f},{pts_3d[:,2].max():.3f}]")

                success, rvec, tvec, inliers = cv2.solvePnPRansac(
                    pts_3d, pts_2d, K, distCoeffs=None,
                    iterationsCount=1000,
                    reprojectionError=5.0,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )

                if success and inliers is not None and len(inliers) >= 4:
                    R_pnp = cv2.Rodrigues(rvec)[0]
                    t_pnp = tvec.flatten()

                    # 计算重投影误差
                    pts_cam = (R_pnp @ pts_3d.T + t_pnp[:, None]).T
                    u_proj = K[0,0] * pts_cam[:,0] / pts_cam[:,2] + K[0,2]
                    v_proj = K[1,1] * pts_cam[:,1] / pts_cam[:,2] + K[1,2]
                    reproj_err = np.sqrt((pts_2d[:,0] - u_proj)**2 + (pts_2d[:,1] - v_proj)**2)

                    self.logger.info(f"  PnP solved: {len(inliers)}/{len(pts_3d)} inliers")
                    self.logger.info(f"  Reproj error: median={np.median(reproj_err):.2f}px, "
                                     f"mean={reproj_err.mean():.2f}px")
                    self.logger.info(f"  R:\n{R_pnp}")
                    self.logger.info(f"  t: {t_pnp}")

                    # 检查 z_cam 是否合理（大部分点应该在相机前方，z>0）
                    z_cam = pts_cam[:, 2]
                    rmse = float(np.sqrt(np.mean(reproj_err**2)))
                    inlier_ratio = len(inliers) / max(len(pts_3d), 1)
                    self.logger.info(f"  Reproj RMSE={rmse:.2f}px, inlier_ratio={inlier_ratio:.2f}")
                    if np.median(z_cam) > 0 and rmse < 8.0:
                        R = R_pnp
                        t = t_pnp
                        camera_params = SimplifiedCameraParams(
                            intrinsics=K, rotation=R, translation=t
                        )
                        pnp_quality = 'pnp'
                        reproj_rmse = rmse
                        self.logger.info(f"  Camera depth range: [{z_cam.min():.3f}, {z_cam.max():.3f}]m")
                    else:
                        self.logger.warning(f"  PnP z_cam median < 0 or RMSE too high ({rmse:.1f}px). Using fallback.")
                else:
                    self.logger.warning(f"  PnP failed (success={success}, "
                                        f"inliers={len(inliers) if inliers is not None else 0})")
            except Exception as e:
                self.logger.warning(f"  PnP failed: {e}, using simplified camera model")

        # Step 2: 估计 camera_distance + depth scale（DA3 center depth + EEF anchor）
        # 设置 native focal（原始相机焦距）用于 DA3 metric depth 转换
        native_focal = get_native_focal(
            self.dataset_name, images[0].size[0], images[0].size[1]
        )
        if native_focal is not None:
            self.depth_corrector.native_focal = native_focal
            self.logger.info(f"  Native focal for DA3: {native_focal:.1f} "
                             f"(K avg: {(K[0,0]+K[1,1])/2:.1f})")

        # VGGT/Pi3 depth prefetch: batch-predict all frames and cache in DepthCorrector
        if self.geometry_provider in ("vggt", "pi3"):
            client = self.vggt_client if self.geometry_provider == "vggt" else self.pi3_client
            self.logger.info(f"\n  Prefetching depth from {self.geometry_provider.upper()}...")
            try:
                geo = client.predict_geometry(images)
                preloaded = {}
                for i, depth in enumerate(geo.depths):
                    preloaded[i] = {
                        'depth': depth.astype(np.float32),
                        'is_metric': True,  # VGGT/Pi3 output metric depth
                        'confidence': (
                            geo.confidences[i].astype(np.float32)
                            if geo.confidences is not None and i < len(geo.confidences)
                            else None
                        ),
                    }
                self.depth_corrector.preload_depths(preloaded)
                # Also override intrinsics if VGGT provides them
                if geo.intrinsics and len(geo.intrinsics) > 0:
                    K_vggt = geo.intrinsics[0].astype(np.float64)
                    self.logger.info(f"  VGGT intrinsics: fx={K_vggt[0,0]:.1f}, fy={K_vggt[1,1]:.1f}")
            except Exception as e:
                self.logger.warning(f"  {self.geometry_provider.upper()} prefetch failed: {e}, falling back to DA3")

        # One episode, one set of model forwards.  All later calibration,
        # object metrics, and V3 consumers hit this episode-scoped cache.
        self.logger.info("\n  Prefetching per-frame metric depth...")
        try:
            self.depth_corrector.prefetch_depths(
                list(images), batch_size=4,
            )
        except Exception as exc:
            # Successfully completed chunks remain cached.  Individual misses
            # transparently fall back through correct_depth().
            self.logger.warning(
                "  Batched depth prefetch incomplete; using per-frame fallback "
                "for misses: %s", exc,
            )

        # Remove any camera-level affine parameters left by legacy callers.
        # Absolute correction is now scale-only and episode-scoped; a bias can
        # distort object shape and makes provenance/double-application unclear.
        self.depth_corrector.correction_params.pop(camera_name, None)
        self.logger.info(f"\n{'='*80}")
        self.logger.info("Step 1: Conservative Per-Frame Metric Calibration")
        self.logger.info("="*80)
        if has_eef_for_depth and eef_quaternions is not None:
            self.logger.info(
                "  Deferred until 2D cam->base alignment; using PnP "
                "pose-depth + gripper CAD consensus"
            )
        else:
            self.logger.info(
                "  EEF pose/track unavailable; DA3 metric depth remains unchanged"
            )

        # Step 3: 夹爪校准 prompt 注入
        # 如果有 eef_masks，用 EEF tracker 方式校准，不需要注入夹爪 prompt 到分割
        gripper_injected = False
        use_eef_calibration = (
            self.gripper_calibrator.enabled
            and eef_masks is not None
            and eef_2d_points is not None
            and eef_visibility is not None
        )
        if (
            self.gripper_calibrator.enabled
            and not use_eef_calibration
            and not consensus_mode
        ):
            gripper_prompt = self.gripper_calibrator.prompt
            has_gripper = any("gripper" in p.lower() for p in text_prompts)

            if not has_gripper:
                # 自动注入夹爪 prompt 到首位
                all_prompts = [gripper_prompt] + list(text_prompts)
                gripper_injected = True
                self.logger.info(f"  Gripper calibration: injected prompt '{gripper_prompt}'")
            else:
                # 替换泛化的 "gripper" 为 dataset-specific prompt
                all_prompts = [
                    gripper_prompt if "gripper" in p.lower() else p
                    for p in text_prompts
                ]
                self.logger.info(f"  Gripper calibration: replaced gripper prompt with '{gripper_prompt}'")
        else:
            all_prompts = list(text_prompts)

        # Step 4: 物体分割
        self.logger.info(f"\n{'='*80}")
        self.logger.info("Step 2: Object Segmentation")
        self.logger.info("="*80)

        seg_params = segmentation_params or {
            'box_threshold': 0.25,
            'text_threshold': 0.20,
            'track_confidence': 0.5
        }

        try:
            if precomputed_segmentation is not None:
                seg_result = precomputed_segmentation
                self.logger.info(
                    "  Reusing canonical multi-reference masks; "
                    "legacy per-frame segmentation skipped"
                )
            else:
                seg_result = self.object_segmenter.segment_objects(
                    images=images,
                    text_prompts=all_prompts,
                    camera_name=camera_name,
                    **seg_params
                )

            self.logger.info(f"✓ Segmented {len(seg_result.tracks)} objects")

        except Exception as e:
            self.logger.error(f"❌ Segmentation failed: {e}")
            raise

        # Step 4: 3D度量估计（多帧聚合 or 单帧）
        self.logger.info(f"\n{'='*80}")
        self.logger.info("Step 3: 3D Metric Estimation")
        self.logger.info("="*80)

        # 选择测试帧（单帧fallback用）
        if test_frame_idx is None:
            test_frame_idx = len(images) // 2

        # 估计每个物体的度量
        object_metrics = {}
        metric_est_params = metric_params or {
            'use_obb': True,
            'enable_filtering': True
        }

        # 获取参考帧深度（用于结果中的 depth_corrected）
        depth_result = self.depth_corrector.correct_depth(
            images[test_frame_idx], K, camera_name,
            return_intermediates=True, frame_idx=test_frame_idx
        )
        depth_corrected = depth_result.depth_corrected
        metric_depth_frames = [None] * len(images)
        confidence_frames = [None] * len(images)
        if has_eef_for_depth and eef_quaternions is not None:
            for frame_idx, frame_image in enumerate(images):
                try:
                    frame_depth = (
                        depth_result if frame_idx == test_frame_idx
                        else self.depth_corrector.correct_depth(
                            frame_image,
                            K,
                            camera_name,
                            return_intermediates=True,
                            frame_idx=frame_idx,
                        )
                    )
                    metric_depth_frames[frame_idx] = (
                        frame_depth.depth_metric_highres
                        if frame_depth.depth_metric_highres is not None
                        else frame_depth.depth_metric
                    )
                    confidence_frames[frame_idx] = (
                        frame_depth.confidence_highres
                        if frame_depth.confidence_highres is not None
                        else frame_depth.confidence
                    )
                except Exception as exc:
                    self.logger.warning(
                        "  Native depth unavailable at frame %d: %s",
                        frame_idx, exc,
                    )

        # Step 3.5: 估计桌面法向量（用于重力对齐 L/W/H）
        table_normal = None
        gravity_rotation = None
        depth_noise_sigma = None
        table_plane = None
        # 命名平的支撑面（相机系）拟合结果，仅在 3.5a 成功时填，用于尺度锚定/暴露。
        support_plane_cam = None

        # 3.5a: 若有 object_list 命名的支撑面，优先在该面 mask 内单独拟合平面。
        # 比"全部非物体像素"更干净：水池凹陷/物体凸起被 RANSAC 当 outlier 剔除。
        support_mask = self._find_support_mask(
            seg_result, support_surface_name, test_frame_idx
        )
        if support_mask is not None:
            try:
                sp = self.metric_estimator.estimate_support_plane(
                    depth_corrected, K, support_mask
                )
                if sp is not None:
                    table_normal, table_d, sp_inlier, depth_noise_sigma = sp
                    table_plane = (table_normal, table_d)
                    support_plane_cam = (table_normal, table_d)
                    gravity_rotation = self.metric_estimator.compute_gravity_rotation(table_normal)
                    self.logger.info(
                        f"  Support plane from named surface "
                        f"'{support_surface_name}': inlier={sp_inlier:.2f}"
                    )
            except Exception as e:
                self.logger.warning(f"  Support plane fit failed: {e}")

        # 3.5b: 回退到全局桌面法向量估计（无命名支撑面或拟合失败时）。
        # 传入所有检出物体 mask（含 sink）以排除，避免平面被物体/盆体拖歪；
        # estimate_table_normal 内部还有主峰深度滤波进一步抗长尾。
        if table_plane is None:
            object_masks_for_plane = []
            for track in seg_result.tracks:
                if test_frame_idx < len(track.masks):
                    m = track.masks[test_frame_idx]
                    if m is not None:
                        object_masks_for_plane.append(m.astype(bool))
            try:
                table_normal_result = self.metric_estimator.estimate_table_normal(
                    depth_corrected, K,
                    object_masks=object_masks_for_plane or None,
                )
                if table_normal_result is not None:
                    table_normal, table_d, inlier_ratio, depth_noise_sigma = table_normal_result
                    table_plane = (table_normal, table_d)
                    tilt_deg = np.degrees(np.arccos(min(abs(table_normal[2]), 1.0)))
                    gravity_rotation = self.metric_estimator.compute_gravity_rotation(table_normal)
                    self.logger.info(
                        f"  Table normal: [{table_normal[0]:.3f}, {table_normal[1]:.3f}, "
                        f"{table_normal[2]:.3f}], tilt={tilt_deg:.1f} deg, "
                        f"inlier={inlier_ratio:.2f}, depth_noise={depth_noise_sigma*100:.2f}cm"
                    )
                else:
                    self.logger.info("  Table normal: estimation failed, using fallback (no tilt correction)")
            except Exception as e:
                self.logger.warning(f"  Table normal estimation failed: {e}")

        # Step 3.55: 计算"好对齐"路径的 cam→base 相似变换（供 scene graph 复用）。
        # 与 eval object_reproj_experiment_mask_iou 同一配方：CameraCalibrator
        # 标定 + 命名支撑面 scale 锚定。物体度量本身仍在相机系（gravity 模式），
        # 由下游 scene builder 用本 alignment 统一变换到 base 系，避免双重变换。
        alignment_3d = None
        calibration_valid = False
        calibration_quality = None
        calib_reproj_median = float('nan')
        calib_reproj_95p = float('nan')
        support_scale_info = None
        if has_eef_for_depth and eef_quaternions is not None:
            self.logger.info(f"\n{'='*80}")
            self.logger.info("Step 3.55: cam->base Alignment (good path for scene graph)")
            self.logger.info("="*80)
            depth_metric_for_align = (
                depth_result.depth_metric
                if depth_result.depth_metric is not None
                else depth_corrected
            )
            (alignment_3d, calibration_quality, calib_reproj_median,
             calib_reproj_95p, support_scale_info,
             metric_calibration) = self._compute_alignment_3d(
                eef_positions=eef_positions,
                eef_quaternions=eef_quaternions,
                eef_2d_points=eef_2d_points,
                eef_visibility=eef_visibility,
                K=K,
                image_shape=(images[test_frame_idx].size[1], images[test_frame_idx].size[0]),
                depth_metric=depth_metric_for_align,
                support_mask=support_mask,
                support_plane_cam=support_plane_cam,
                eef_masks=eef_masks,
                gripper_cad_masks=gripper_cad_masks,
                gripper_states=gripper_states,
                depth_maps=metric_depth_frames,
                confidence_maps=confidence_frames,
            )
            depth_scale_a = float(metric_calibration.applied_scale)
            depth_bias_b = float(metric_calibration.applied_bias_m)
            has_depth_correction = bool(metric_calibration.correction_applied)
            calibration_valid = bool(
                calibration_quality is not None and calibration_quality.trusted
            )
            if alignment_3d is not None:
                self.logger.info(
                    f"  Alignment: scale={alignment_3d.scale:.3f}, "
                    f"reproj_median={calib_reproj_median:.2f}px, "
                    f"reproj_95p={calib_reproj_95p:.2f}px, "
                    f"inliers={alignment_3d.n_inliers}, "
                    f"valid={calibration_valid}"
                )

        for track in seg_result.tracks:
            self.logger.info(f"\n  Estimating metrics for '{track.text_label}'...")

            try:
                if self.use_multi_frame and len(images) > 1:
                    metrics = self._estimate_multi_frame_for_track(
                        track, images, K, R, t, camera_name,
                        metric_est_params,
                        table_normal=table_normal,
                        gravity_rotation=gravity_rotation,
                        depth_noise_sigma=depth_noise_sigma,
                        table_plane=table_plane,
                        eef_positions=eef_positions,
                        table_z_base=0.0,
                        eef_masks=eef_masks,
                    )
                else:
                    metrics = self._estimate_single_frame_for_track(
                        track, test_frame_idx, depth_corrected,
                        K, R, t, metric_est_params,
                        table_normal=table_normal,
                        gravity_rotation=gravity_rotation,
                        depth_highres=depth_result.depth_corrected_highres,
                        depth_noise_sigma=depth_noise_sigma,
                        table_plane=table_plane
                    )

                if metrics is not None:
                    self.logger.info(f"    -> {metrics}")
                    object_metrics[track.text_label] = metrics

            except Exception as e:
                self.logger.error(f"    Failed: {e}")

        # Step 3.5: 计算 2D-3D consistency（在过滤前需要）
        for track in seg_result.tracks:
            label = track.text_label
            if label not in object_metrics:
                continue
            m = object_metrics[label]
            if test_frame_idx < len(track.masks):
                mask_for_consist = track.masks[test_frame_idx]
                # 用物体 center 的 z 坐标作为 depth_mean
                depth_mean = float(m.center[2]) if m.center[2] > 0.01 else 0.8
                score = self.metric_estimator.validate_2d_3d_consistency(
                    m, mask_for_consist, K, depth_mean
                )
                m.consistency_2d3d = score
                self.logger.info(f"    {label}: 2D-3D consistency={score:.2f}")

        # Step 3.6: 过滤大面积平面物体（可能是桌面/地面误分割）
        for label in list(object_metrics.keys()):
            m = object_metrics[label]
            track = next((t for t in seg_result.tracks if t.text_label == label), None)
            if track is None:
                continue

            # 计算 mask 面积占比
            test_mask = track.masks[test_frame_idx] if test_frame_idx < len(track.masks) else None
            if test_mask is None:
                continue

            img_area = test_mask.shape[0] * test_mask.shape[1]
            mask_ratio = test_mask.sum() / img_area

            # 条件: mask 面积 > 15% 图像 + 高度很低 (<3cm) + 低 consistency
            is_surface = (
                mask_ratio > 0.15 and
                m.height < 0.03 and
                m.consistency_2d3d < 0.3
            )
            # 也检查: 非常大的物体 (L或W > 30cm) + 低 consistency
            is_large_surface = (
                max(m.length, m.width) > 0.30 and
                m.consistency_2d3d < 0.25
            )

            if is_surface or is_large_surface:
                self.logger.info(
                    f"  Filtered '{label}': likely surface "
                    f"(mask_ratio={mask_ratio:.2f}, L={m.length*100:.1f}cm, "
                    f"H={m.height*100:.1f}cm, consist={m.consistency_2d3d:.2f})"
                )
                del object_metrics[label]

        # Step 3.65: tabletop / tray mutual suppression
        tabletop_track = next((t for t in seg_result.tracks if t.text_label.lower() == 'tabletop'), None)
        tabletop_mask = None
        if tabletop_track is not None and test_frame_idx < len(tabletop_track.masks):
            tabletop_mask = tabletop_track.masks[test_frame_idx].astype(bool)

        if tabletop_mask is not None and 'tabletop' in object_metrics:
            for label in list(object_metrics.keys()):
                if label == 'tabletop':
                    continue
                track = next((t for t in seg_result.tracks if t.text_label == label), None)
                if track is None or test_frame_idx >= len(track.masks):
                    continue
                mask = track.masks[test_frame_idx].astype(bool)
                if mask.sum() == 0:
                    continue
                overlap = (mask & tabletop_mask).sum() / max(int(mask.sum()), 1)
                m = object_metrics[label]
                if label.lower() == 'tray' and overlap > 0.7 and m.consistency_2d3d <= object_metrics['tabletop'].consistency_2d3d + 0.05:
                    m.quality_flags.add('tabletop_overlap_suppressed')
                    self.logger.info(
                        f"  Filtered '{label}': overlapped by tabletop (overlap={overlap:.2f})"
                    )
                    del object_metrics[label]

        # Step 3.7: Rejection rules + quality flags
        for label in list(object_metrics.keys()):
            m = object_metrics[label]
            track = next((t for t in seg_result.tracks if t.text_label == label), None)

            # Rule 1: support_surface type skip
            if object_types and object_types.get(label) == "support_surface":
                m.quality_flags.add("support_surface_skip")
                self.logger.info(f"  Rejected '{label}': support_surface type")
                del object_metrics[label]
                continue

            # Rule 2: 2D-3D consistency too low
            if m.consistency_2d3d < 0.15:
                m.quality_flags.add("low_consistency")
                self.logger.info(f"  Rejected '{label}': consistency={m.consistency_2d3d:.2f} < 0.15")
                del object_metrics[label]
                continue

            # Rule 3: mask touches border too much → object truncated
            if track is not None and test_frame_idx < len(track.masks):
                mask = track.masks[test_frame_idx]
                h, w = mask.shape
                border_pixels = int(
                    mask[0, :].sum() + mask[-1, :].sum()
                    + mask[:, 0].sum() + mask[:, -1].sum()
                )
                border_ratio = border_pixels / max(int(mask.sum()), 1)
                if border_ratio > 0.3:
                    m.quality_flags.add("mask_border_truncated")

            # Rule 4: gripper occlusion
            if (eef_masks is not None and track is not None
                    and test_frame_idx < len(track.masks)
                    and test_frame_idx < len(eef_masks)
                    and eef_masks[test_frame_idx] is not None):
                obj_mask = track.masks[test_frame_idx].astype(bool)
                eef_mask = eef_masks[test_frame_idx].astype(bool)
                overlap = (obj_mask & eef_mask).sum() / max(int(obj_mask.sum()), 1)
                if overlap > 0.4:
                    m.quality_flags.add("gripper_occlusion")

            # Rule 5: shape fitter IoU too low
            if m.shape_fit_iou < 0.2 and m.shape_family != "generic":
                m.quality_flags.add("poor_shape_fit")

            # Rule 5.5: width-specific QC signals
            if m.visible_extent is not None:
                visible_width = float(m.visible_extent[1])
                final_width = float(m.width)
                if final_width < visible_width * 0.95:
                    m.quality_flags.add("width_below_visible_extent")
                if m.full_extent_source == "shape_prior" and final_width > visible_width * 1.05:
                    m.quality_flags.add("width_recovered_by_shape_prior")

            # Rule 6: physically implausible dimensions
            if m.protrusion_height is not None and m.protrusion_height > 0.005:
                protrusion_ratio = m.height / max(m.protrusion_height, 1e-6)
                if protrusion_ratio > 2.5:
                    m.quality_flags.add('height_protrusion_mismatch')
                    self.logger.info(
                        f"  Height corrected for '{label}': gravity={m.height*100:.1f}cm, protrusion={m.protrusion_height*100:.1f}cm"
                    )
                    m.height = max(m.protrusion_height, min(m.height, m.protrusion_height * 1.5))

            if label.lower() == 'tabletop' and m.protrusion_height is not None and m.protrusion_height > 0.005:
                m.height = min(m.height, max(m.protrusion_height, 0.06))

            if m.height > 1.0 or max(m.length, m.width) > 1.0:
                m.quality_flags.add("physically_implausible")
            if m.height < 0.003 and not m.is_flat:
                m.quality_flags.add("height_too_small")

        # Step 5: 夹爪标尺校准
        gripper_scale_factor = (
            float(metric_calibration.applied_scale) if consensus_mode else 1.0
        )
        if self.gripper_calibrator.enabled and not consensus_mode:
            self.logger.info(f"\n{'='*80}")
            self.logger.info("Step 4: Gripper Scale Calibration")
            self.logger.info("="*80)

            if use_eef_calibration:
                # ── EEF tracker 方式：多帧 mask + depth → 3D → 测量壳体尺寸 ──
                self.logger.info("  Method: EEF tracker mask + depth backprojection (multi-frame)")

                # 收集所有可见帧的 (mask, depth, keypoint)
                frame_data_list = []
                # 选取均匀分布的帧（避免都集中在一个时刻）
                n_total = len(images)
                candidate_indices = list(range(0, n_total, max(1, n_total // 10)))
                # 始终包含 test_frame_idx
                if test_frame_idx not in candidate_indices:
                    candidate_indices.append(test_frame_idx)
                candidate_indices.sort()

                for fi in candidate_indices:
                    if not eef_visibility[fi]:
                        continue
                    if eef_masks[fi] is None or eef_masks[fi].sum() < 50:
                        continue
                    # 获取该帧深度
                    try:
                        fi_depth_result = self.depth_corrector.correct_depth(
                            images[fi], K, camera_name, frame_idx=fi
                        )
                        gripper_opening = (
                            float(gripper_states[fi])
                            if gripper_states is not None and fi < len(gripper_states)
                            else None
                        )
                        frame_data_list.append((
                            eef_masks[fi],
                            fi_depth_result.depth_corrected,
                            eef_2d_points[fi],
                            gripper_opening,
                        ))
                    except Exception as e:
                        self.logger.warning(f"  Frame {fi} depth failed: {e}")

                if len(frame_data_list) >= 2:
                    self.logger.info(
                        f"  Collected {len(frame_data_list)} frames for multi-frame calibration"
                    )
                    gripper_scale_factor = self.gripper_calibrator.compute_scale_multi_frame(
                        frame_data_list=frame_data_list,
                        intrinsics=K,
                        gravity_rotation=gravity_rotation,
                    )
                elif len(frame_data_list) == 1:
                    # 只有一帧可用，退回单帧
                    self.logger.info("  Only 1 frame available, using single-frame calibration")
                    mask, dep, kpt = frame_data_list[0][:3]
                    go = frame_data_list[0][3] if len(frame_data_list[0]) >= 4 else None
                    gripper_scale_factor = self.gripper_calibrator.compute_scale_from_eef_region(
                        eef_mask=mask,
                        eef_keypoint=kpt,
                        depth=dep,
                        intrinsics=K,
                        gravity_rotation=gravity_rotation,
                        gripper_opening=go,
                    )
                else:
                    # 无可用帧，尝试 test_frame_idx 单帧
                    if eef_visibility[test_frame_idx]:
                        self.logger.info("  No multi-frame data, fallback to test frame")
                        go = (
                            float(gripper_states[test_frame_idx])
                            if gripper_states is not None and test_frame_idx < len(gripper_states)
                            else None
                        )
                        gripper_scale_factor = self.gripper_calibrator.compute_scale_from_eef_region(
                            eef_mask=eef_masks[test_frame_idx],
                            eef_keypoint=eef_2d_points[test_frame_idx],
                            depth=depth_corrected,
                            intrinsics=K,
                            gravity_rotation=gravity_rotation,
                            gripper_opening=go,
                        )
                    else:
                        self.logger.warning(
                            f"  EEF not visible at any candidate frame, skip calibration"
                        )
            else:
                # ── SAM2 分割方式（回退兼容） ──
                self.logger.info("  Method: SAM2 segmentation (fallback)")

                # 找到夹爪的度量结果
                gripper_metrics = None
                gripper_label = None
                for label, m in object_metrics.items():
                    if "gripper" in label.lower():
                        gripper_metrics = m
                        gripper_label = label
                        break

                if gripper_metrics is not None:
                    gripper_scale_factor = self.gripper_calibrator.compute_scale_factor(
                        gripper_metrics
                    )
                    self.logger.info(
                        f"  Gripper '{gripper_label}': "
                        f"measured L={gripper_metrics.length*100:.1f}cm, "
                        f"W={gripper_metrics.width*100:.1f}cm, "
                        f"H={gripper_metrics.height*100:.1f}cm"
                    )
                    self.logger.info(
                        f"  Scale factor: {gripper_scale_factor:.3f}"
                    )
                else:
                    self.logger.warning(
                        "  Gripper not found in metrics, skipping calibration"
                    )

            # Gripper scale as validator (not blind corrector)
            if abs(gripper_scale_factor - 1.0) > 0.01:
                scale_deviation = abs(gripper_scale_factor - 1.0)

                if scale_deviation <= 0.3:
                    # ≤30% deviation: reasonable, apply correction
                    for label, m in object_metrics.items():
                        self.gripper_calibrator.apply_scale(m, gripper_scale_factor)
                    self.logger.info(
                        f"  Applied scale correction ({gripper_scale_factor:.3f}) "
                        f"to {len(object_metrics)} objects"
                    )
                else:
                    # >30% deviation: outlier, flag but don't apply
                    for label, m in object_metrics.items():
                        m.quality_flags.add("gripper_scale_outlier")
                    self.logger.warning(
                        f"  Gripper scale={gripper_scale_factor:.2f} "
                        f"(deviation {scale_deviation:.0%}) — flagged as outlier, not applied"
                    )
            else:
                self.logger.info("  Scale factor ~1.0, no correction needed")

            # 如果夹爪是自动注入的，从结果中移除
            if gripper_injected:
                gripper_label = None
                for label in list(object_metrics.keys()):
                    if "gripper" in label.lower():
                        gripper_label = label
                        break
                if gripper_label is not None:
                    del object_metrics[gripper_label]
                    self.logger.info(
                        f"  Removed injected gripper '{gripper_label}' from results"
                    )
        elif self.gripper_calibrator.enabled and consensus_mode:
            # The CAD measurement has already participated in the dual-evidence
            # decision.  Reapplying the legacy object-metric correction here
            # would double-scale scene-graph geometry and would bypass a
            # rejected consensus result.
            self.logger.info(
                "  Legacy gripper rescaling skipped; consensus status=%s, "
                "alignment scale=%.4f",
                metric_calibration.status,
                metric_calibration.applied_scale,
            )

        refinement_summary = self._build_refinement_summary(object_metrics)
        if refinement_summary:
            self.logger.info(f"  Refinement summary: {refinement_summary}")

        # Step 5.5: Post-gripper quality flags
        depth_fallback = False
        if has_eef_for_depth:
            try:
                depth_fallback = joint_info.get('fallback', False)
            except Exception:
                pass

        for label in list(object_metrics.keys()):
            m = object_metrics[label]
            # Rule 7: uncalibrated depth
            if depth_fallback and abs(gripper_scale_factor - 1.0) < 0.01:
                m.quality_flags.add("uncalibrated_depth")

            # Hard rejection
            HARD_REJECT_FLAGS = {"support_surface_skip", "physically_implausible"}
            if m.quality_flags & HARD_REJECT_FLAGS:
                self.logger.info(
                    f"  Hard rejected '{label}': flags={m.quality_flags & HARD_REJECT_FLAGS}"
                )
                del object_metrics[label]

        # 汇总结果
        result = SingleViewMetricResult(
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
            camera_distance=float(camera_params.translation[2]),
            K=camera_params.intrinsics.copy(),
            reproj_rmse=reproj_rmse,
            pnp_quality=pnp_quality,
            refinement_summary=refinement_summary,
            alignment_3d=alignment_3d,
            support_plane_cam=support_plane_cam,
            calibration_valid=calibration_valid,
            calibration_quality=calibration_quality,
            calib_reproj_median=calib_reproj_median,
            calib_reproj_95p=calib_reproj_95p,
            support_scale_info=support_scale_info,
            metric_calibration=metric_calibration,
        )

        self.logger.info(f"\n{'='*80}")
        self.logger.info("✓ Pipeline Completed!")
        self.logger.info("="*80)
        self.logger.info(f"  Objects detected: {result.n_objects_detected}")
        self.logger.info(f"  Objects with metrics: {result.n_objects_with_metrics}")
        self.logger.info(f"  Depth correction: {'✓' if has_depth_correction else '✗'}")
        if self.gripper_calibrator.enabled:
            self.logger.info(f"  Gripper scale factor: {gripper_scale_factor:.3f}")

        return result

    def _estimate_multi_frame_for_track(
        self,
        track,
        images: List[Image.Image],
        K: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        camera_name: str,
        metric_est_params: Dict,
        table_normal: Optional[np.ndarray] = None,
        gravity_rotation: Optional[np.ndarray] = None,
        depth_noise_sigma: Optional[float] = None,
        table_plane=None,
        eef_positions: Optional[np.ndarray] = None,
        table_z_base: float = 0.0,
        eef_masks: Optional[List[np.ndarray]] = None,
    ) -> Optional[ObjectMetrics]:
        """
        多帧度量估计（单个物体）

        选取质量最高的N帧，获取校正深度，合并点云估计。
        """
        # 获取质量分数，选取最佳帧
        quality_scores = track.get_quality_scores()
        frame_indices = self.temporal_aggregator.select_frames(
            len(images), quality_scores
        )

        self.logger.info(
            f"    Multi-frame: selected {len(frame_indices)} frames "
            f"{frame_indices}"
        )

        # 收集每帧的 (mask, depth, weight) 和高分辨率深度
        frame_data = []
        depth_highres_list = []
        trajectory_frame_data = []
        for idx in frame_indices:
            if idx >= len(track.masks):
                continue

            mask = track.masks[idx]
            score = track.scores[idx]
            if mask.sum() == 0 or score < 0.3:
                continue

            # 获取校正深度
            depth_result = self.depth_corrector.correct_depth(
                images[idx], K, camera_name, frame_idx=idx
            )

            depth_mask = track.get_masks_for_depth(
                boundary_filter_mode='none'
            )
            mask_for_depth = depth_mask[idx]

            frame_data.append((
                mask_for_depth,
                depth_result.depth_corrected,
                float(score)
            ))
            depth_highres_list.append(depth_result.depth_corrected_highres)

            quality_flags = []
            h, w = mask_for_depth.shape
            border_pixels = int(
                mask_for_depth[0, :].sum() + mask_for_depth[-1, :].sum()
                + mask_for_depth[:, 0].sum() + mask_for_depth[:, -1].sum()
            )
            border_ratio = border_pixels / max(int(mask_for_depth.sum()), 1)
            if border_ratio > 0.3:
                quality_flags.append("mask_border_truncated")
            if eef_masks is not None and idx < len(eef_masks) and eef_masks[idx] is not None:
                eef_mask = eef_masks[idx].astype(bool)
                overlap = (mask_for_depth.astype(bool) & eef_mask).sum() / max(int(mask_for_depth.sum()), 1)
                if overlap > 0.4:
                    quality_flags.append("gripper_occlusion")

            trajectory_frame_data.append({
                'frame_idx': int(idx),
                'mask': mask_for_depth.astype(bool),
                'depth': depth_result.depth_corrected,
                'rotation': R,
                'translation': t,
                'quality_flags': quality_flags,
            })

        if len(frame_data) == 0:
            self.logger.warning(
                f"    No valid frames for '{track.text_label}'"
            )
            return None

        # 多帧估计
        metrics = self.metric_estimator.estimate_multi_frame(
            frame_data=frame_data,
            intrinsics=K,
            rotation=R,
            translation=t,
            table_normal=table_normal,
            gravity_rotation=gravity_rotation,
            depth_highres_list=depth_highres_list,
            depth_noise_sigma=depth_noise_sigma,
            table_plane=table_plane,
            object_name=track.text_label,
            representative_mask=frame_data[0][0] if frame_data else None,
            trajectory_frame_data=trajectory_frame_data,
            eef_positions_base=eef_positions,
            table_z_base=table_z_base,
            **metric_est_params
        )
        return metrics

    def _estimate_single_frame_for_track(
        self,
        track,
        test_frame_idx: int,
        depth_corrected: np.ndarray,
        K: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        metric_est_params: Dict,
        table_normal: Optional[np.ndarray] = None,
        gravity_rotation: Optional[np.ndarray] = None,
        depth_highres: Optional[np.ndarray] = None,
        depth_noise_sigma: Optional[float] = None,
        table_plane=None
    ) -> Optional[ObjectMetrics]:
        """
        单帧度量估计（单个物体，fallback）
        """
        if test_frame_idx >= len(track.masks):
            self.logger.warning(
                f"    Skipping {track.text_label}: "
                f"frame out of range"
            )
            return None

        mask = track.masks[test_frame_idx]
        score = track.scores[test_frame_idx]

        if mask.sum() == 0 or score < 0.3:
            self.logger.warning(
                f"    Skipping {track.text_label}: "
                f"low quality (score={score:.2f})"
            )
            return None

        depth_mask = track.get_masks_for_depth(
            boundary_filter_mode='none'
        )
        mask_for_depth = depth_mask[test_frame_idx]

        self.logger.info(
            f"    Single-frame: idx={test_frame_idx}, "
            f"mask={mask_for_depth.sum()} pixels"
        )

        metrics = self.metric_estimator.estimate_single_frame(
            mask=mask_for_depth,
            depth=depth_corrected,
            intrinsics=K,
            rotation=R,
            translation=t,
            table_normal=table_normal,
            gravity_rotation=gravity_rotation,
            depth_highres=depth_highres,
            depth_noise_sigma=depth_noise_sigma,
            table_plane=table_plane,
            object_name=track.text_label,
            **metric_est_params
        )
        return metrics

    def _build_refinement_summary(self, object_metrics: Dict[str, ObjectMetrics]) -> Dict[str, Dict[str, object]]:
        summary = {
            'stage1': {'attempted': 0, 'applied': 0, 'reject_breakdown': {}},
            'stage2': {'attempted': 0, 'applied': 0, 'reject_breakdown': {}},
        }
        for metrics in object_metrics.values():
            if getattr(metrics, 'refinement_stage1_attempted', False):
                summary['stage1']['attempted'] += 1
            if getattr(metrics, 'refinement_stage1_applied', False):
                summary['stage1']['applied'] += 1
            if getattr(metrics, 'refinement_stage2_attempted', False):
                summary['stage2']['attempted'] += 1
            if getattr(metrics, 'refinement_stage2_applied', False):
                summary['stage2']['applied'] += 1
            for reason in getattr(metrics, 'refinement_reject_reasons', []) or []:
                stage = 'stage2' if 'trajectory' in reason or 'temporal' in reason or 'proximity' in reason else 'stage1'
                summary[stage]['reject_breakdown'][reason] = summary[stage]['reject_breakdown'].get(reason, 0) + 1
        return summary

    def visualize_results(
        self,
        result: SingleViewMetricResult,
        images: List[Image.Image],
        output_dir: Path,
        test_frame_idx: Optional[int] = None,
        max_frames: int = 10
    ):
        """
        可视化pipeline结果

        Args:
            result: Pipeline结果
            images: 图像序列
            output_dir: 输出目录
            test_frame_idx: 测试帧索引
            max_frames: 最大可视化帧数
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # 可视化分割结果
        seg_vis_dir = output_dir / "segmentation"
        self.object_segmenter.visualize_segmentation(
            images, result.segmentation, seg_vis_dir, max_frames=max_frames
        )

        # 可视化深度图和度量（TODO: 实现详细可视化）
        self.logger.info(f"\nVisualization saved to: {output_dir}")

    def save_results(
        self,
        result: SingleViewMetricResult,
        output_path: Path
    ):
        """
        保存结果到文件

        Args:
            result: Pipeline结果
            output_path: 输出文件路径
        """
        import json

        # 构建可序列化的结果字典
        results_dict = {
            'n_objects_detected': result.n_objects_detected,
            'n_objects_with_metrics': result.n_objects_with_metrics,
            'has_depth_correction': result.has_depth_correction,
            'depth_scale_a': float(result.depth_scale_a),
            'depth_bias_b': float(result.depth_bias_b),
            'gripper_scale_factor': float(result.gripper_scale_factor),
            'object_metrics': {}
        }

        for obj_label, metrics in result.object_metrics.items():
            results_dict['object_metrics'][obj_label] = {
                'length_cm': float(metrics.length * 100),
                'width_cm': float(metrics.width * 100),
                'height_cm': float(metrics.height * 100),
                'visible_extent_cm': (
                    [float(v * 100) for v in metrics.visible_extent.tolist()]
                    if metrics.visible_extent is not None else None
                ),
                'full_extent_source': metrics.full_extent_source,
                'support_type': metrics.support_type,
                'shape_family': metrics.shape_family,
                'shape_fit_iou': float(metrics.shape_fit_iou),
                'shape_fit_residual': float(metrics.shape_fit_residual),
                'consistency_2d3d': float(metrics.consistency_2d3d),
                'center': metrics.center.tolist(),
                'obb_center': metrics.obb_center.tolist() if metrics.obb_center is not None else None,
                'obb_extents': metrics.obb_extents.tolist() if metrics.obb_extents is not None else None,
                'obb_rotation': metrics.obb_rotation.tolist() if metrics.obb_rotation is not None else None,
                'n_points': int(metrics.n_points_filtered),
                'confidence': float(metrics.confidence),
                'quality_flags': sorted(metrics.quality_flags),
                'refinement_attempted': bool(metrics.refinement_attempted),
                'refinement_applied': bool(metrics.refinement_applied),
                'refinement_stage1_attempted': bool(getattr(metrics, 'refinement_stage1_attempted', False)),
                'refinement_stage1_applied': bool(getattr(metrics, 'refinement_stage1_applied', False)),
                'refinement_stage2_attempted': bool(getattr(metrics, 'refinement_stage2_attempted', False)),
                'refinement_stage2_applied': bool(getattr(metrics, 'refinement_stage2_applied', False)),
                'refinement_source': getattr(metrics, 'refinement_source', 'raw'),
                'refinement_reject_reason': getattr(metrics, 'refinement_reject_reason', None),
                'refinement_reject_reasons': list(getattr(metrics, 'refinement_reject_reasons', []) or []),
                'refinement_diagnostics': dict(getattr(metrics, 'refinement_diagnostics', {}) or {}),
                'refinement_pre_mask_iou': metrics.refinement_pre_mask_iou,
                'refinement_post_mask_iou': metrics.refinement_post_mask_iou,
                'refinement_pre_support_ratio': metrics.refinement_pre_support_ratio,
                'refinement_post_support_ratio': metrics.refinement_post_support_ratio,
                'refinement_center_shift': metrics.refinement_center_shift,
                'refinement_seed_obb_center': metrics.refinement_seed_obb_center.tolist() if metrics.refinement_seed_obb_center is not None else None,
                'refinement_seed_obb_extents': metrics.refinement_seed_obb_extents.tolist() if metrics.refinement_seed_obb_extents is not None else None,
                'refinement_seed_obb_rotation': metrics.refinement_seed_obb_rotation.tolist() if metrics.refinement_seed_obb_rotation is not None else None,
                'trajectory_refinement_window': list(getattr(metrics, 'trajectory_refinement_window', []) or []),
                'trajectory_valid_mask': getattr(metrics, 'trajectory_valid_mask', None).tolist() if getattr(metrics, 'trajectory_valid_mask', None) is not None else None,
                'trajectory_confidence': getattr(metrics, 'trajectory_confidence', None).tolist() if getattr(metrics, 'trajectory_confidence', None) is not None else None,
            }

        results_dict['refinement_summary'] = result.refinement_summary

        with open(output_path, 'w') as f:
            json.dump(results_dict, f, indent=2)

        self.logger.info(f"Results saved to: {output_path}")
