"""
Pipeline统一配置管理

Features:
- 数据集配置（DROID/Bridge/Fractal）
- 服务端点配置（GroundingDINO, SAM2, DA3, CoTracker, CLIP, LLM）
- Pipeline参数配置（标定、检测、追踪、度量）
- 输出路径配置

Usage:
    from annotator.configs.pipeline_config import PipelineConfig

    config = PipelineConfig()
    config.load_dataset_config("droid")

    # 访问配置
    data_path = config.dataset.data_dir
    grounding_socket = config.services.grounded_sam2_socket
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from annotator.environment import graph_path
import yaml


# 数据根目录：优先使用环境变量，回退到默认路径
SPAVLA_DATA_ROOT = Path(graph_path(
    "DATA_ROOT",
    "data"
))

# 输出根目录
SPAVLA_OUTPUT_ROOT = Path(graph_path(
    "OUTPUT_ROOT",
    "outputs"
))


# 夹爪真实尺寸 (米) 和标定参考维度
# ref_dim: 用哪个维度做标定 ("W"=宽度/张开方向, "L"=长度, "H"=高度, "max"=最大维度)
# ref_value: 该维度的真实值 (米)
GRIPPER_GT_DIMENSIONS: Dict[str, Dict[str, Any]] = {
    "bridge": {
        # WidowX 250 多部件尺寸 (米)
        "servo": {"x": 0.028, "y": 0.045, "z": 0.046},
        "crossbar": {"x": 0.103488, "y": 0.028, "z": None},
        "finger": {"x": None, "y": 0.028, "z": 0.050},     # x=薄
        # 整体参考维度（PCA排序后: 大→小）
        # dim1=9.8cm(横轴x), dim2≈9.6cm(总高z), dim3≈4.5cm(舵机y)
        "ref_dims_sorted": [0.103488, 0.096, 0.045],
        # 各维度的置信度权重（dim2因为连接杆缺失可能不准）
        "ref_weights": [1.0, 0.5, 0.8],
        # 兼容旧接口
        "ref_dim": "max",
        "ref_value": 0.103488,
        # 结构化校准参数
        "joint_closed_m": 0.015,
        "joint_delta_m": 0.022,
        "inner_gap_closed_m": 0.008,
        "inner_gap_delta_m": 0.044,
        "finger_centroid_gap_closed_m": 0.022094,
        "finger_centroid_gap_delta_m": 0.044,
        "max_opening_m": 0.066094,
        "structure_order": ["finger", "crossbar", "servo"],  # z_grav从低到高
        "structure_z_gaps": [0.0, 0.028, 0.028],  # 各部件间的间距估计(m)
    },
    "droid": {
        # Franka Hand 官方外形: L=205mm, W=63mm, H=127mm
        "L": 0.205, "W": 0.063, "H": 0.127,
        "ref_dim": "max",
        "ref_value": 0.205,
    },
    "fractal": {
        # Google Robot gripper, derived from the pinned SimplerEnv URDF and
        # meshes. The articulation-dependent envelope lives in robot_cad.py;
        # the fixed 81.056 mm palm extent is the primary single-view scale axis.
        "ref_dims_sorted": [0.16761, 0.09809, 0.081056],
        "ref_weights": [0.0, 0.0, 1.0],
        "ref_dim": "stable_palm",
        "ref_value": 0.081056,
    },
}

# 夹爪检测 prompt（dataset-specific，替代泛化的 "gripper"）
GRIPPER_DETECTION_PROMPTS: Dict[str, str] = {
    "bridge": "robot gripper . parallel jaw gripper . gripper",
    "droid": "Franka gripper . robot hand . parallel gripper",
    "fractal": "Google robot gripper . white robot gripper . robot hand",
}


@dataclass
class DatasetConfig:
    """数据集配置"""
    name: str = "droid"  # droid, bridge, fractal
    data_dir: str = graph_path(
        "DROID_DATASET",
        "data/droid_object_list_8007ep_5hz_20260903",
    )
    split: str = "train"

    # 相机相关
    camera_names: List[str] = field(default_factory=lambda: ["exterior_image_1_left", "exterior_image_2_left", "wrist_image_left"])
    has_calibration: bool = True  # DROID有标定，Bridge/Fractal没有

    # EEF相关
    eef_key: str = "cartesian_position"  # 机器人状态中EEF位置的key
    eef_quat_key: str = "gripper_position"  # EEF姿态（四元数）

    # Instruction相关
    instruction_key: str = "language_instruction"

    # DROID production uses an identity- and dual-view-depth-verified sparse
    # episode manifest.
    # The loader fails closed when the manifest is absent or the requested
    # episode was rejected; this prevents SAM/GPU work on broken calibration.
    droid_candidate_manifest: str = graph_path(
        "DROID_CANDIDATE_MANIFEST",
        "data/droid_object_list_8007ep_5hz_20260903/"
        "meta/droid_extrinsic_validation/"
        "droid_backprojectable_manifest.jsonl",
    )
    droid_object_list: str = graph_path(
        "OBJECT_LIST_PATH",
        "data/droid_object_list_8007ep_5hz_20260903/"
        "meta/object_list.json",
    )
    # RoboInter is a formal, identity-bound DROID input.  The compact index
    # proves the 5 Hz subset -> original raw path -> two LMDB keys join; the
    # 35 GB LMDB remains lazy and contributes only the requested episode.
    droid_robointer_index: str = graph_path(
        "DROID_ROBOINTER_INDEX",
        "data/droid_object_list_8007ep_5hz_20260903/"
        "meta/droid_robointer_index.jsonl",
    )
    droid_robointer_lmdb: str = graph_path(
        "ROBOINTER_LMDB",
        "data/annotations_bridge_fractal_droid/"
        "robointer_lmdb/Annotation_pure/annotations",
    )
    droid_robointer_segmentation_mapping: str = graph_path(
        "ROBOINTER_SEGMENTATION_MAPPING",
        "data/annotations_bridge_fractal_droid/"
        "robointer_meta/VideoID_2_SegmentationNPZ.json",
    )
    droid_robointer_segmentation_root: str = graph_path(
        "ROBOINTER_SEGMENTATION_ROOT",
        "data/annotations_bridge_fractal_droid/"
        "robointer_segmentation_8007",
    )
    droid_require_robointer: bool = True
    droid_runtime_preflight: bool = True
    droid_preflight_frame_samples: int = 3
    droid_preflight_sample_stride: int = 8
    # The formal cohort is already selected by a full-trajectory, per-camera
    # gripper-depth check. A sparse whole-scene cross-view reprojection is
    # sensitive to occlusion/non-overlap and is diagnostic, not a second gate.
    droid_runtime_cross_view_diagnostic: bool = False
    # The depth-side serial bundles are verified offline, but DROID's converted
    # ``exterior_image_1_left``/``_2_left`` stream order can swap between
    # recordings.  Production therefore resolves the two possible RGB ->
    # serial/depth bijections with a bounded direct-SAM robot/CAD check and
    # requires <=8 px support before any object mask is backprojected.
    droid_visual_calibration_preflight: bool = True
    droid_visual_preflight_reference_frames: int = 6
    droid_visual_preflight_distance_px: float = 8.0
    droid_visual_preflight_min_observable_frames: int = 3
    droid_visual_preflight_min_support_ratio: float = 0.60


@dataclass
class ServiceEndpoints:
    """服务端点配置"""
    # Segmentation backend. ``sam3.1`` uses Object Multiplex. The fallback is
    # retained for legacy keyframe/debug callers; formal ``sam31_every_frame``
    # object masks explicitly request primary-only SAM3.1 inference.
    segmentation_backend: str = "sam3.1"
    segmentation_fallback_to_sam2: bool = True
    segmentation_min_video_coverage: float = 0.10
    # A propagation result that only echoes seed frames is unusable.  Open the
    # video-only circuit after the first such result so subsequent semantic
    # queries in the episode go straight to the proven SAM2 tracker.
    segmentation_quality_failure_threshold: int = 1
    # The range runner enables this only when depth has a physical scheduler
    # lane distinct from both segmentation and CoTracker. Direct/single-card
    # callers keep it off to prevent hidden CUDA overlap and OOM spikes.
    async_depth_prefetch: bool = False
    # The downloaded SAM3/SAM3.1 predictors were validated on Bridge ep002:
    # box detection is strong, but their public video API only echoed seed
    # frames.  Keep SAM3 for detection and route propagation directly to SAM2
    # until a checkpoint/API pair passes the coverage gate.
    sam3_video_propagation_enabled: bool = False

    # Grounded SAM2（Socket）
    grounded_sam2_socket: str = "/tmp/gsam2_hf.sock"
    grounded_sam2_host: Optional[str] = None
    grounded_sam2_port: Optional[int] = None

    # SAM 3 / SAM 3.1 (Grounded-SAM2-compatible socket contract)
    sam3_socket: str = "/tmp/sam3.sock"
    sam31_socket: str = "/tmp/sam3.1.sock"
    sam3_checkpoint: str = "weights/sam3/sam3.pt"
    sam31_checkpoint: str = (
        "weights/sam3.1/sam3.1_multiplex.pt"
    )

    # GroundingDINO（Socket - 备用）
    groundingdino_socket: Optional[str] = None
    groundingdino_host: str = "localhost"
    groundingdino_port: int = 5053

    # Depth Anything 3
    depth_host: str = "localhost"
    depth_port: int = 5050

    # CoTracker3
    cotracker_host: str = "localhost"
    cotracker_port: int = 5051

    # CLIP（用于验证和匹配）
    clip_host: str = "localhost"
    clip_port: int = 5055

    # LLM（Qwen-VL或其他，用于消歧）
    llm_socket: Optional[str] = None
    llm_host: str = "localhost"
    llm_port: int = 8000
    llm_api_key: Optional[str] = None

    # RAM++（多标签识别）
    rampp_host: Optional[str] = "localhost"
    rampp_port: Optional[int] = 5060


@dataclass
class CalibrationParams:
    """相机标定参数"""
    # EEF检测参数
    eef_box_threshold: float = 0.20
    eef_text_threshold: float = 0.15
    eef_prompt: str = "robot gripper . robot hand . end effector ."
    # ``multi_point`` retains dual/cluster tracking with held-out calibration
    # validation. ``distal_mask`` is an explicit diagnostic alternative for a
    # whole-arm mask: it tracks the interior point furthest from the image edge
    # through which the arm enters.  A Fractal canary found real scenes where
    # the cluster was accurate and the distal silhouette point was not, so the
    # diagnostic policy must never become the dataset default without an
    # episode-level quality selector.
    eef_anchor_policy: str = "multi_point"
    # Detect a handful of well-spaced anchors, then fill the episode with one
    # multi-seed video state.  This replaces T serialized detector calls.
    eef_detection_reference_frames: int = 6
    eef_propagation_min_coverage: float = 0.80
    eef_seed_area_outlier_ratio: float = 3.0

    # 数据集特定的EEF prompts (tested 2026-01-23)
    # Fractal (Google Robot): "robot arm" works best (score 0.5-0.7)
    # Bridge (WidowX): "robot arm" best - y=[30,87], corr=-0.96 (NOT "gripper" which detects y=0 edge)
    eef_prompts_by_dataset: Dict[str, str] = field(default_factory=lambda: {
        "fractal": "robot arm",           # Google Robot - 白色机械臂
        "bridge": "black robot gripper",   # WidowX - 黑色夹爪
        "droid": "robot gripper . gripper . robot hand",  # Franka
    })

    # RANSAC DLT参数
    ransac_iterations: int = 1000
    ransac_threshold: float = 5.0  # 像素
    min_inliers: int = 50

    # Bundle Adjustment参数
    ba_max_iterations: int = 100
    ba_tolerance: float = 1e-6
    ba_huber_delta: float = 2.0  # Huber loss delta
    ba_scale_prior_weight: float = 1.5  # depth_scale≈1.0 软先验权重。
    # 夹爪锚点处 DA3 深度不可靠,会把 scale 单向拉小(ep5: 0.45/0.70),系统性低估物体尺寸。
    # 权重 0.3 太弱压不住; 调到 1.5 后 10 集 scale 全部回到 0.95~1.01,且 reproj 不变差。
    gripper_motion_gate: float = 0.05  # 归一化夹爪开合活动度阈值，超过则该帧排除出标定

    # Offset参数约束
    max_offset_norm: float = 0.2  # 米（EEF offset不应超过20cm）

    # 深度尺度校正参数
    depth_scale_min_samples: int = 100
    depth_scale_ransac_thresh: float = 0.05  # 米

    # 质量检查阈值
    calibration_min_valid_frames: int = 10
    calibration_publishable_min_frames: int = 6
    calibration_edge_margin_px: int = 8
    eef_mask_anchor_border_px: int = 6
    eef_seed_max_area_ratio: float = 0.20
    # Legacy strict diagnostic threshold.  Publication uses the explicit
    # quality inlier threshold below so that it is consistent with the
    # 12px/25px OK reprojection envelope instead of silently requiring 5px.
    reproj_error_threshold: float = 5.0  # 像素
    reproj_error_percentile: float = 0.95
    mask_iou_threshold: float = 0.8

    # 统一标定质量分级（所有 pipeline / visualization 入口复用）
    quality_ok_reproj_median_px: float = 12.0
    quality_ok_reproj_95p_px: float = 25.0
    quality_robust_reproj_threshold_px: float = 12.0
    quality_weak_reproj_median_px: float = 20.0
    quality_weak_reproj_95p_px: float = 40.0
    quality_depth_scale_min: float = 0.5
    quality_depth_scale_max: float = 2.0
    # Three independently fitted robust observations plus a temporal holdout
    # are sufficient for a weak (never trusted) calibration.  Requiring four
    # discarded otherwise coherent episodes when one mask frame was noisy.
    quality_min_robust_inliers: int = 3
    quality_ok_min_robust_inliers: int = 4
    quality_holdout_min_inlier_fraction: float = 0.75
    quality_min_frame_coverage: float = 0.30
    quality_min_temporal_span: float = 0.50
    quality_min_translation_span_m: float = 0.015

    # 样本足够时留出时间上均匀分布的帧，只用于泛化误差诊断。
    calibration_holdout_enabled: bool = True
    calibration_holdout_min_frames: int = 15
    calibration_holdout_fraction: float = 0.20
    calibration_small_holdout_frames: int = 1

    # Conservative per-episode metric-depth calibration. Both trajectory and
    # CAD-size evidence must pass before a multiplicative correction is used.
    metric_calibration_mode: str = "gripper_consensus"
    # Camera identity was lost during Bridge conversion.  Profile changes must
    # be explicit and pass a paired canary before production.
    metric_intrinsics_profile: str = "legacy_d435"
    metric_identity_deadband: float = 0.08
    metric_evidence_agreement: float = 0.15
    metric_scale_min: float = 0.5
    metric_scale_max: float = 2.0
    metric_min_valid_frames: int = 8
    metric_min_pair_count: int = 12
    metric_min_pair_distance_m: float = 0.02
    # Pairwise scale becomes ill-conditioned when EEF displacement is of the
    # same order as DA3 depth jitter.  Denoise the 3D anchors and fit only the
    # longest independent baselines available in an episode.
    metric_trajectory_median_window: int = 5
    metric_pair_baseline_fraction: float = 0.45
    metric_pose_depth_min_frames: int = 8
    metric_min_inlier_ratio: float = 0.60
    metric_size_min_frames: int = 6
    metric_max_dispersion: float = 0.12
    # Marginally noisy evidence may be used only when a leave-one-frame-out
    # fused scale predicts unseen gripper camera depth within 3 cm p95.
    metric_cv_max_dispersion: float = 0.25
    # SAM often sees only part of the physical gripper, making CAD-size scale
    # a censored upper/lower check rather than an unbiased point estimate.  A
    # pose+trajectory fallback may use it only inside this wider sanity bound
    # and must still pass held-out 3-D validation.
    metric_partial_size_max_disagreement: float = 0.30
    metric_validation_min_frames: int = 6
    metric_validation_3d_p95_m: float = 0.03
    # DA3 may emit isolated bad frames.  Permit a modest raw-frame minority,
    # but require four of five contiguous temporal blocks to stay under 3 cm;
    # sustained drift therefore remains a hard failure.
    metric_validation_max_outlier_fraction: float = 0.40
    metric_validation_temporal_blocks: int = 5
    metric_validation_min_passing_blocks: int = 4
    # A non-identity correction must materially improve absolute pose-depth.
    metric_min_identity_improvement_fraction: float = 0.10
    metric_min_identity_improvement_m: float = 0.003
    # Affine z'=a*z+b is admitted only with genuine depth excitation and a
    # clear blocked-CV win over scale-only.  This avoids fitting DA3 noise.
    metric_affine_enabled: bool = True
    metric_affine_min_frames: int = 12
    metric_affine_min_depth_span_m: float = 0.08
    metric_affine_max_abs_bias_m: float = 0.05
    metric_affine_min_improvement_fraction: float = 0.20
    metric_affine_min_improvement_m: float = 0.005
    metric_affine_effective_scale_agreement: float = 0.15
    metric_confidence_keep_fraction: float = 0.70
    metric_mask_erode_px: int = 3
    support_plane_scale_enabled: bool = False


@dataclass
class DetectionParams:
    """物体检测和分割参数"""
    # Grounded SAM2参数
    box_threshold: float = 0.25
    text_threshold: float = 0.20
    max_detections: int = 50

    # SAM2 Video追踪参数
    sam2_conf_threshold: float = 0.5
    sam2_max_gap: int = 10  # 最大允许断轨帧数

    # CoTracker平滑参数
    cotracker_window_size: int = 5
    cotracker_backward: bool = True

    # Mask质量过滤
    min_mask_area: int = 100  # 像素
    max_mask_area_ratio: float = 0.5  # 相对图像大小
    min_mask_score: float = 0.7

    # Formal scene-graph annotation uses direct per-frame SAM3.1 observations.
    # Keyframe propagation remains an explicit compatibility/A-B mode.
    object_mask_mode: str = "sam31_every_frame"
    sam31_batch_items: int = 128
    # DROID's operated target is observed on every 5 Hz frame.  Other object-
    # list entries are static by dataset contract and need bounded direct
    # anchors plus temporal consistency, not one text decode on every frame.
    droid_static_context_direct_frames: int = 12
    # When RoboInter supplies one human-reviewed target track and target-owned
    # boxes, defer the redundant fixed-view target text queries.  Recovery
    # still has to pass DROID GT-depth/contact/cross-view gates; on any failure
    # the pipeline automatically restores the original every-frame SAM3.1
    # target path.  Keep an explicit kill switch for production rollback.
    droid_reviewed_mask_fast_path_enabled: bool = True
    # Wrist RGB never supplies metric geometry.  Its direct target detections
    # may reserve a few fixed-camera EEF-ROI recovery frames, which is vital
    # for tiny controls and objects emerging from containers.
    droid_wrist_recovery_keyframes: int = 4
    # After a grasped object is released, its fixed-camera image location stays
    # near the TCP release point while the arm departs.  Query a bounded set of
    # those frames at crop resolution when the full-frame target detector is
    # empty (crop scheduling only; no geometry fallback).
    droid_release_anchor_keyframes: int = 8
    # Failure-only requested-target recovery.  Successful episodes never enter
    # this lane; one bounded ROI pass may spend up to ten seconds before the
    # episode is rejected with structured diagnostics.
    target_recovery_enabled: bool = True
    target_recovery_aggregate_enabled: bool = True
    target_recovery_max_frames: int = 8
    target_recovery_max_seconds: float = 10.0
    target_recovery_box_threshold: float = 0.20
    target_recovery_text_threshold: float = 0.15
    target_recovery_min_direct_ratio: float = 0.08
    target_recovery_min_track_score: float = 0.55
    target_recovery_min_margin: float = 0.15
    # Whole-arm visibility evidence is isolated from the gripper/CAD masks.
    # On DROID, query ``robot arm`` together with the ordinary per-frame
    # prompts so SAM3.1 reuses the same image backbone.  The direct result must
    # satisfy the unchanged occluder acceptance gate; otherwise the bounded
    # 6 -> 10 anchor propagation remains the automatic fallback.
    robot_occluder_tracking_enabled: bool = True
    droid_robot_occluder_direct_fast_path_enabled: bool = True
    robot_occluder_initial_references: int = 6
    robot_occluder_max_references: int = 10
    robot_occluder_min_coverage: float = 0.80


@dataclass
class Metric3DParams:
    """3D度量参数"""
    # 深度处理
    depth_resolution: int = 504
    depth_erode_kernel: int = 5  # 腐蚀核大小（去边界）

    # 离群点过滤
    depth_mad_k: float = 3.0  # MAD阈值系数
    depth_connect_thresh: float = 0.03  # 深度连通域阈值（米）
    sor_k_neighbors: int = 20  # Statistical Outlier Removal
    sor_std_ratio: float = 2.0

    # 平面剔除
    plane_ransac_thresh: float = 0.005  # 米
    plane_margin: float = 0.002  # 保留平面上方2mm

    # 尺寸估计
    size_percentile_low: float = 0.05
    size_percentile_high: float = 0.95

    # 时序稳健化
    temporal_window: int = 10  # 帧

    # 多帧深度聚合（Phase 1）
    multi_frame_enabled: bool = True  # 是否启用多帧聚合
    multi_frame_n_frames: int = 5  # 聚合帧数
    multi_frame_method: str = "trimmed_mean"  # 聚合方法
    multi_frame_trim_ratio: float = 0.2  # trimmed_mean裁剪比例

    # 支撑平面剔除（Phase 4）
    plane_removal_enabled: bool = True  # 是否启用平面剔除
    plane_min_ratio: float = 0.3  # 主平面最少包含点比例
    plane_ransac_iterations: int = 200  # RANSAC迭代次数

    # 焦距估计（Phase 5）
    focal_auto_estimate: bool = True  # 是否自动估计焦距
    focal_fallback_scale: float = 0.8  # fallback焦距比例

    # SAM2视频传播（Phase 3）
    use_video_propagation: bool = False  # 是否使用SAM2视频传播

    # 夹爪标尺校准（Phase 6）
    gripper_calibration_enabled: bool = True
    gripper_scale_factor_min: float = 0.5   # 拒绝异常 scale
    gripper_scale_factor_max: float = 2.0
    gripper_calibration_dim: str = "max"    # 用最大维度做校准


@dataclass
class TrackingParams:
    """跨视角追踪参数"""
    # 几何门控
    epipolar_threshold: float = 5.0  # 像素
    reproj_error_threshold: float = 3.0  # 像素

    # 3D匹配
    match_3d_threshold: float = 0.05  # 米

    # 外观匹配
    appearance_similarity_threshold: float = 0.7  # CLIP余弦相似度
    appearance_weight: float = 0.3
    geometry_weight: float = 0.7

    # Kalman Filter
    kalman_process_noise: float = 0.01
    kalman_measurement_noise: float = 0.05

    # ID管理
    max_lost_frames: int = 30
    min_track_length: int = 5

    # Experimental model-call reduction. It remains opt-in until an A/B run
    # demonstrates >=10% model-phase speedup without reducing graph coverage.
    sam2_flow_gating: bool = False
    sam2_flow_refresh_gap: int = 10


@dataclass
class VerificationParams:
    """验证参数"""
    # CLIP验证
    clip_similarity_threshold: float = 0.6

    # VQA验证（可选）
    use_vqa: bool = False
    vqa_confidence_threshold: float = 0.7

    # 总体质量目标
    target_accuracy: float = 0.95


@dataclass
class OutputPaths:
    """输出路径配置"""
    root: Path = SPAVLA_OUTPUT_ROOT / "0_useful"
    logs: Path = SPAVLA_OUTPUT_ROOT / "a_logs"

    # 按数据集和模块组织
    def get_output_dir(self, dataset_name: str, module_name: str, timestamp: str) -> Path:
        """
        获取输出目录

        Args:
            dataset_name: 数据集名称（droid/bridge/fractal）
            module_name: 模块名称（calibration/metric_3d/tracking）
            timestamp: 时间戳（yyyymmdd_HHMM）

        Returns:
            输出目录路径
        """
        output_dir = self.root / f"{timestamp}_{dataset_name}_{module_name}"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir


class PipelineConfig:
    """Pipeline统一配置"""

    def __init__(self, config_file: Optional[str] = None):
        """
        初始化配置

        Args:
            config_file: YAML配置文件路径（可选）
        """
        # 默认配置
        self.dataset = DatasetConfig()
        self.services = ServiceEndpoints()
        self.calibration = CalibrationParams()
        self.detection = DetectionParams()
        self.metric_3d = Metric3DParams()
        self.tracking = TrackingParams()
        self.verification = VerificationParams()
        self.output = OutputPaths()

        # 从文件加载（如果提供）
        if config_file:
            self.load_from_yaml(config_file)

    def load_dataset_config(self, dataset_name: str):
        """
        加载预定义的数据集配置

        Args:
            dataset_name: "droid", "bridge", 或 "fractal"
        """
        if dataset_name.lower() == "droid":
            self.dataset.name = "droid"
            self.dataset.data_dir = graph_path(
                "DROID_DATASET",
                "data/droid_object_list_8007ep_5hz_20260903",
            )
            self.dataset.camera_names = [
                "exterior_image_1_left",
                "exterior_image_2_left",
                "wrist_image_left"
            ]
            self.dataset.has_calibration = True
            self.dataset.eef_key = "cartesian_position"
            self.calibration.eef_anchor_policy = "multi_point"

        elif dataset_name.lower() == "bridge":
            self.dataset.name = "bridge"
            self.dataset.data_dir = graph_path("BRIDGE_DATASET", str(SPAVLA_DATA_ROOT / "bridge_orig_1.0.0_lerobot"))
            self.dataset.camera_names = ["image"]  # Bridge只有单相机
            self.dataset.has_calibration = False
            self.dataset.eef_key = "cartesian_position"
            self.calibration.eef_anchor_policy = "multi_point"

        elif dataset_name.lower() == "fractal":
            self.dataset.name = "fractal"
            self.dataset.data_dir = graph_path("FRACTAL_DATASET", str(SPAVLA_DATA_ROOT / "fractal20220817_data_0.1.0_lerobot"))
            self.dataset.camera_names = ["image"]
            self.dataset.has_calibration = False
            self.dataset.eef_key = "cartesian_position"
            self.calibration.eef_anchor_policy = "multi_point"

        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

    def load_from_yaml(self, config_file: str):
        """
        从YAML文件加载配置

        Args:
            config_file: YAML文件路径
        """
        with open(config_file, 'r') as f:
            config_dict = yaml.safe_load(f)

        # 更新各个配置段
        if 'dataset' in config_dict:
            for key, value in config_dict['dataset'].items():
                setattr(self.dataset, key, value)

        if 'services' in config_dict:
            for key, value in config_dict['services'].items():
                setattr(self.services, key, value)

        # ... 其他配置段类似

    def save_to_yaml(self, config_file: str):
        """
        保存配置到YAML文件

        Args:
            config_file: 输出YAML文件路径
        """
        config_dict = {
            'dataset': self.dataset.__dict__,
            'services': self.services.__dict__,
            'calibration': self.calibration.__dict__,
            'detection': self.detection.__dict__,
            'metric_3d': self.metric_3d.__dict__,
            'tracking': self.tracking.__dict__,
            'verification': self.verification.__dict__,
        }

        with open(config_file, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)

    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'dataset': self.dataset.__dict__,
            'services': self.services.__dict__,
            'calibration': self.calibration.__dict__,
            'detection': self.detection.__dict__,
            'metric_3d': self.metric_3d.__dict__,
            'tracking': self.tracking.__dict__,
            'verification': self.verification.__dict__,
        }

    def __repr__(self) -> str:
        lines = [
            f"PipelineConfig(",
            f"  Dataset: {self.dataset.name}",
            f"  Data Dir: {self.dataset.data_dir}",
            f"  Cameras: {len(self.dataset.camera_names)}",
            f"  Has Calibration: {self.dataset.has_calibration}",
            f")"
        ]
        return "\n".join(lines)


# 便捷函数
def get_default_config(dataset_name: str = "droid") -> PipelineConfig:
    """
    获取默认配置

    Args:
        dataset_name: 数据集名称

    Returns:
        PipelineConfig对象
    """
    config = PipelineConfig()
    config.load_dataset_config(dataset_name)
    return config


if __name__ == "__main__":
    # 测试配置
    print("Testing PipelineConfig...")
    print()

    # 测试DROID配置
    config_droid = get_default_config("droid")
    print(config_droid)
    print()

    # 测试Bridge配置
    config_bridge = get_default_config("bridge")
    print(config_bridge)
    print()

    # 保存配置示例
    output_file = "/tmp/test_config.yaml"
    config_droid.save_to_yaml(output_file)
    print(f"Config saved to: {output_file}")

    # 加载配置
    config_loaded = PipelineConfig(output_file)
    print("Loaded config:")
    print(config_loaded)
