"""
深度尺度校正模块 (Depth Scale Correction)

核心功能：
1. 处理 DA3 深度输出（metric 模型直接使用，non-metric 模型用 focal * raw / 300 转换）
2. 使用EEF anchor点进行深度线性校正（z_true ≈ a*z_pred + b）
3. 处理域偏差和焦距误差

Pipeline:
  图像 → DA3推理 → [可选focal转换] → EEF anchor校正 → 校正深度图

Note on DA3 metric depth:
- DA3METRIC-LARGE (is_metric=1): 模型内部已做 apply_metric_scaling，输出是米制深度，
  不需要 focal * raw / 300 转换。
- DA3 non-metric (is_metric=0): 输出是相对深度，需要 focal * raw / 300 转换为米制。

Reference:
- DA3 metric formula: https://github.com/ByteDance-Seed/Depth-Anything-3
- Pipeline doc: ./task_doc/annotation_pipeline_obj_3d_metric.md
"""

import numpy as np
from typing import Tuple, List, Optional, Dict
from dataclasses import dataclass
from pathlib import Path
import logging
from scipy.spatial.transform import Rotation as R_scipy
from scipy.optimize import least_squares
from PIL import Image

import cv2
from annotator.utils.depth_client import DepthClient


@dataclass
class DepthCorrectionResult:
    """深度校正结果"""
    # 校正后的深度图
    depth_corrected: np.ndarray  # (H, W) 米制深度

    # 校正参数
    scale_a: float  # 线性校正系数 a
    bias_b: float   # 线性校正偏移 b

    # 质量指标
    n_samples: int  # 用于拟合的样本数
    rmse: float     # 拟合RMSE（米）
    inlier_ratio: float  # RANSAC inlier比例

    # 原始深度（可选，用于调试）
    depth_raw: Optional[np.ndarray] = None  # DA3原始输出
    depth_metric: Optional[np.ndarray] = None  # focal转换后（未校正）

    # DA3 置信度图（可选，Phase 2）
    confidence: Optional[np.ndarray] = None  # (H, W) [0, 1]

    # 高分辨率校正深度（504×504，用于高度估计）
    depth_corrected_highres: Optional[np.ndarray] = None  # (504, 504) 米制深度
    depth_metric_highres: Optional[np.ndarray] = None  # native DA3 metric depth
    confidence_highres: Optional[np.ndarray] = None  # native DA3 confidence


@dataclass
class Alignment3DResult:
    """3D camera-to-base transform with an optional affine depth model.

    For a raw pixel ray, first compute ``z'=scale*z+depth_bias`` and rebuild
    the complete camera point using z'. Then ``X_base=R_cb@X_cam'+t_cb``.
    """
    R_cb: np.ndarray       # (3, 3) cam→base rotation
    t_cb: np.ndarray       # (3,) cam→base translation
    scale: float           # depth scale factor
    rmse: float            # 3D alignment RMSE (metres)
    n_inliers: int
    n_samples: int
    # Offset-space filtering diagnostics
    offset_median: Optional[np.ndarray] = None  # (3,) EEF local offset median
    offset_mad: Optional[float] = None           # offset MAD (metres)
    n_offset_rejected: int = 0                    # frames rejected by offset filter
    # Spatiotemporal calibration extras
    tau: float = 0.0           # time offset (seconds)
    depth_scale: float = 1.0   # DA3 depth scale
    depth_bias: float = 0.0    # DA3 depth bias
    quality_status: str = "unknown"  # ok | weak | invalid | unknown
    approximate: bool = True
    fallback_source: Optional[str] = None
    quality_report: Optional[Dict[str, object]] = None

    @classmethod
    def from_calibration(
        cls,
        calibration,
        *,
        fallback_source: Optional[str] = None,
    ) -> "Alignment3DResult":
        """Build an alignment without dropping calibration diagnostics."""
        report = getattr(calibration, "quality_report", None)
        report_dict = report.to_dict() if report is not None else None
        status = report.status.value if report is not None else "unknown"
        return cls(
            R_cb=np.asarray(calibration.rotation, dtype=np.float64),
            t_cb=np.asarray(calibration.translation, dtype=np.float64),
            scale=float(calibration.depth_scale),
            rmse=float("nan"),
            n_inliers=int(
                getattr(calibration, "n_robust_inliers", calibration.num_inliers)
            ),
            n_samples=int(
                getattr(calibration, "n_fit_observations", calibration.num_inliers)
            ),
            offset_median=np.asarray(calibration.offset, dtype=np.float64),
            tau=float(getattr(calibration, "tau", 0.0)),
            depth_scale=float(calibration.depth_scale),
            quality_status=status,
            approximate=status != "ok",
            fallback_source=fallback_source,
            quality_report=report_dict,
        )


class DepthCorrector:
    """
    深度尺度校正器

    使用EEF anchor点校正DA3深度图的尺度偏差
    """

    def __init__(
        self,
        depth_client: DepthClient,
        logger: Optional[logging.Logger] = None
    ):
        """
        Args:
            depth_client: DA3深度服务客户端
            logger: Logger实例
        """
        self.depth_client = depth_client
        self.logger = logger or logging.getLogger(__name__)

        # 校正参数缓存（per-camera）
        self.correction_params: Dict[str, Tuple[float, float]] = {}

        # Native focal for DA3 non-metric depth conversion.
        # DA3 non-metric 公式: metric_depth = focal * raw / 300
        # DA3METRIC-LARGE 不需要此转换（输出已是米制）。
        # 设置后，correct_depth() 和 estimate_camera_distance() 自动使用。
        self.native_focal: Optional[float] = None

        # Preloaded depth cache: when using external geometry providers (VGGT/Pi3),
        # depths are prefetched and stored here. Key = frame index, value = infer result dict.
        # Format: {frame_idx: {'depth': (H,W) np.ndarray, 'is_metric': bool, 'confidence': optional}}
        self._preloaded_depths: Dict[int, Dict] = {}
        # DA3 results inferred during the current episode.  Calibration,
        # alignment, object metrics, and V3 geometry touch the same frames;
        # sharing this cache prevents repeated HTTP requests and GPU forwards.
        self._inferred_depths: Dict[int, Dict] = {}
        # Metric checkpoints intentionally have no legacy per-camera affine
        # parameters.  Avoid emitting one warning per frame for that expected
        # path while retaining one episode-level diagnostic per camera.
        self._uncorrected_warning_cameras = set()

    def clear_episode_cache(self) -> None:
        """Start a new episode without discarding persistent calibration."""
        self._preloaded_depths = {}
        self._inferred_depths = {}
        self._uncorrected_warning_cameras.clear()

    def prefetch_depths(
        self,
        images: List[Image.Image],
        *,
        frame_indices: Optional[List[int]] = None,
        batch_size: int = 1,
    ) -> None:
        """Populate the episode cache before CPU geometry consumes it.

        ``batch_size=1`` preserves single-view DA3 semantics.  A larger value
        is opt-in because DA3 may use cross-view attention for image lists.
        """
        indices = (
            list(range(len(images)))
            if frame_indices is None
            else [int(index) for index in frame_indices]
        )
        missing = [
            index for index in indices
            if index not in self._preloaded_depths
            and index not in self._inferred_depths
        ]
        step = max(1, int(batch_size))
        for offset in range(0, len(missing), step):
            chunk = missing[offset:offset + step]
            chunk_images = [images[index] for index in chunk]
            if len(chunk) == 1:
                results = [
                    self.depth_client.infer(chunk_images[0], use_binary=True)
                ]
            else:
                results = self.depth_client.batch_infer(
                    chunk_images,
                    use_binary=True,
                )
            self._inferred_depths.update(zip(chunk, results))

    def preload_depths(self, depths: Dict[int, Dict]):
        """Load pre-computed depth maps (e.g. from VGGT) into cache.

        Args:
            depths: {frame_idx: {'depth': (H,W), 'is_metric': bool, ...}}
        """
        self._preloaded_depths = depths
        self.logger.info(f"  Preloaded {len(depths)} depth maps from external provider")

    def _infer_depth(self, image: Image.Image, frame_idx: int = -1) -> Dict:
        """Get depth for a frame — from cache if available, otherwise DA3.

        Args:
            image: PIL Image
            frame_idx: frame index for cache lookup (-1 = no cache)

        Returns:
            dict with 'depth', 'is_metric', optionally 'confidence'
        """
        if frame_idx >= 0 and frame_idx in self._preloaded_depths:
            return self._preloaded_depths[frame_idx]
        if frame_idx >= 0 and frame_idx in self._inferred_depths:
            return self._inferred_depths[frame_idx]
        result = self.depth_client.infer(image, use_binary=True)
        if frame_idx >= 0:
            self._inferred_depths[frame_idx] = result
        return result

    def _resize_depth_to_image(
        self,
        depth: np.ndarray,
        target_w: int,
        target_h: int
    ) -> np.ndarray:
        """Resize depth map to match image resolution (DA3 outputs at 504x504)"""
        dh, dw = depth.shape[:2]
        if dh == target_h and dw == target_w:
            return depth
        return cv2.resize(depth, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    def compute_metric_depth(
        self,
        depth_raw: np.ndarray,
        focal: float
    ) -> np.ndarray:
        """
        将DA3 non-metric输出转换为米制深度

        公式: metric_depth = focal * net_output / 300

        注意：DA3METRIC-LARGE 输出已是米制深度，不需要调用此方法。
        使用 _to_metric_depth() 代替，它会自动检查 is_metric 标志。

        Reference:
        https://github.com/ByteDance-Seed/Depth-Anything-3?tab=readme-ov-file#faq

        Args:
            depth_raw: DA3原始输出 (H, W)
            focal: 焦距（像素）, 通常用 (fx + fy) / 2

        Returns:
            depth_metric: 米制深度 (H, W)
        """
        return focal * depth_raw / 300.0

    def _to_metric_depth(
        self,
        depth_raw: np.ndarray,
        focal: float,
        is_metric: bool = False
    ) -> np.ndarray:
        """
        将DA3输出转换为米制深度，自动处理 metric/non-metric 模型。

        Args:
            depth_raw: DA3输出 (H, W)
            focal: 焦距（像素），仅 non-metric 模型使用
            is_metric: True 表示 DA3METRIC-LARGE 输出（已是米制）

        Returns:
            depth_metric: 米制深度 (H, W)
        """
        if is_metric:
            return depth_raw.copy()
        return focal * depth_raw / 300.0

    def estimate_camera_distance(
        self,
        images: List[Image.Image],
        eef_positions: np.ndarray,  # (T, 3) base坐标
        eef_2d_points: np.ndarray,  # (T, 2) 图像坐标
        eef_visibility: np.ndarray,  # (T,) bool
        intrinsics: np.ndarray,  # (3, 3)
        native_focal: Optional[float] = None,
    ) -> Tuple[float, float, Dict]:
        """
        从 DA3 中心深度 + EEF anchor 估计 camera_distance 和 depth scale。

        策略：
        1. 获取 DA3 metric depth（metric模型直接使用，non-metric用 focal*raw/300）
        2. d = z_center（DA3 metric depth 给出相机到桌面距离）
        3. 用 EEF anchor 做 scale-only fit: z_true = a * z_pred
           其中 z_true = d - z_base（简化模型 R=diag(1,-1,-1), t=[0,0,d]）
        4. a 应该接近 1.0（作为健康指标），偏离说明模型有偏差

        Args:
            native_focal: 原始相机焦距（像素），仅 non-metric DA3 使用。

        Returns:
            camera_distance: 估计的相机距离（米）
            depth_scale_a: 深度校正系数（应接近 1.0）
            info: 拟合信息字典
        """
        # 选择用于 DA3 non-metric depth 的焦距
        resized_focal = (intrinsics[0, 0] + intrinsics[1, 1]) / 2.0
        if native_focal is not None:
            focal_for_da3 = native_focal
        elif self.native_focal is not None:
            focal_for_da3 = self.native_focal
        else:
            focal_for_da3 = resized_focal

        self.logger.info("Estimating camera distance from EEF data...")
        self.logger.info(f"  focal for DA3 (non-metric fallback): {focal_for_da3:.1f} "
                         f"(native={native_focal is not None}, "
                         f"resized_avg={resized_focal:.1f})")

        z_pred_list = []
        z_base_list = []
        center_depths = []

        for t_idx in range(len(images)):
            if not eef_visibility[t_idx]:
                continue

            z_base = eef_positions[t_idx, 2]

            result = self._infer_depth(images[t_idx], frame_idx=t_idx)
            depth_raw = result['depth']
            is_metric = bool(result.get('is_metric', 0))
            img_w, img_h = images[t_idx].size
            depth_raw = self._resize_depth_to_image(depth_raw, img_w, img_h)
            depth_metric = self._to_metric_depth(depth_raw, focal_for_da3, is_metric)

            if t_idx == 0:
                self.logger.info(f"  DA3 is_metric={is_metric} "
                                 f"(skip focal conversion: {is_metric})")

            # EEF pixel depth
            u, v = eef_2d_points[t_idx]
            u_int, v_int = int(round(u)), int(round(v))
            H, W = depth_metric.shape

            if 0 <= v_int < H and 0 <= u_int < W:
                z_pred = float(depth_metric[v_int, u_int])
                if z_pred > 0.01 and z_pred < 10.0:
                    z_pred_list.append(z_pred)
                    z_base_list.append(z_base)

            # Center patch depth (table surface)
            ch, cw = img_h // 2, img_w // 2
            r = min(img_h, img_w) // 8
            center_patch = depth_metric[ch-r:ch+r, cw-r:cw+r]
            center_depths.append(float(np.median(center_patch)))

        z_pred = np.array(z_pred_list)
        z_base = np.array(z_base_list)
        z_center = float(np.median(center_depths))

        self.logger.info(f"  Collected {len(z_pred)} valid EEF samples")
        self.logger.info(f"  z_center (DA3 metric, native focal): {z_center:.4f} m")

        # Step 1: d = z_center directly
        # 使用 native focal 后，DA3 metric depth 直接给出真实深度，不需要额外 scale
        d = z_center
        self.logger.info(f"  d = z_center = {d:.4f} m")

        if len(z_pred) < 3:
            self.logger.warning("  Not enough EEF samples, using d with a=1.0")
            return d, 1.0, {
                'n_samples': len(z_pred), 'method': 'center_only',
                'z_center': z_center, 'native_focal': focal_for_da3,
                'rmse': 0.0,
            }

        self.logger.info(f"  z_base range: [{z_base.min():.4f}, {z_base.max():.4f}]")
        self.logger.info(f"  z_pred range: [{z_pred.min():.4f}, {z_pred.max():.4f}]")

        # Step 2: Affine fit with EEF anchors
        # z_true = d - z_base, fit: z_true = a * z_pred + b
        z_true = d - z_base

        # Filter: z_true should be positive (EEF below camera)
        valid = z_true > 0.01
        if valid.sum() < 3:
            self.logger.warning("  z_true mostly <= 0, d estimate may be wrong")
            return d, 1.0, {
                'n_samples': len(z_pred), 'method': 'center_only',
                'z_center': z_center, 'native_focal': focal_for_da3,
                'rmse': 0.0, 'bias_b': 0.0,
            }

        z_true_v = z_true[valid]
        z_pred_v = z_pred[valid]

        # Affine fit: z_true = a * z_pred + b
        A_mat = np.column_stack([z_pred_v, np.ones(len(z_pred_v))])
        params, _, _, _ = np.linalg.lstsq(A_mat, z_true_v, rcond=None)
        a, b = float(params[0]), float(params[1])

        # Constraints: a > 0, |b| < 0.1m
        if a <= 0:
            # Fallback to scale-only
            a = float(np.sum(z_true_v * z_pred_v) / np.sum(z_pred_v ** 2))
            b = 0.0
            self.logger.info(f"  Affine a<=0, fallback scale-only: a={a:.4f}")
        if abs(b) > 0.1:
            b = float(np.clip(b, -0.1, 0.1))
            self.logger.info(f"  Affine b clipped to {b*100:.2f}cm")

        # Sanity: a should be positive and reasonable
        if a <= 0 or a > 10.0:
            self.logger.warning(f"  Scale-only a={a:.4f} out of range, falling back to a=1.0")
            a = 1.0

        # Expected behavior: a ≈ 1.0 - C/focal where C depends on scene geometry.
        # C = 300 * mean(z_base) * mean(raw_eef) / mean(raw_eef²), varies per episode.
        # This is NOT a sign of DA3 systematic error. It's the inherent bias of
        # the simplified model (z_true = d - z_base) which mixes focal-dependent
        # center depth d with focal-independent base-frame z_base.
        # Cross-episode: a can range from ~0.85 to ~1.20 depending on scene geometry.
        # See: diag_da3_focal_sweep.py, metric_3d_issues_and_findings.md #7
        if a < 0.5 or a > 1.5:
            self.logger.warning(
                f"  a={a:.4f} outside [0.5, 1.5], "
                f"depth correction unreliable — falling back to a=1.0, b=0.0"
            )
            a = 1.0
            b = 0.0
            depth_fallback = True
        else:
            self.logger.info(f"  a={a:.4f} (range [0.5, 1.5] OK)")
            depth_fallback = False

        # RMSE — computed after fallback so it reflects the final a, b values
        z_corr = a * z_pred_v + b
        rmse = float(np.sqrt(np.mean((z_true_v - z_corr) ** 2)))

        self.logger.info(f"  Affine fit: a={a:.4f}, b={b*100:.2f}cm")
        self.logger.info(f"  Estimated camera_distance: {d:.4f} m")
        self.logger.info(f"  RMSE: {rmse*1000:.1f} mm")

        info = {
            'n_samples': int(valid.sum()),
            'z_center': z_center,
            'native_focal': focal_for_da3,
            'rmse': rmse,
            'method': 'native_focal_eef_fit',
            'bias_b': b,
            'fallback': depth_fallback,
        }
        return float(d), float(a), info

    def calibrate_with_eef_anchor(
        self,
        images: List[Image.Image],
        eef_positions: np.ndarray,  # (T, 3) base坐标
        eef_2d_points: np.ndarray,  # (T, 2) 图像坐标
        eef_visibility: np.ndarray,  # (T,) bool
        intrinsics: np.ndarray,  # (3, 3)
        rotation: np.ndarray,    # (3, 3)
        translation: np.ndarray,  # (3,)
        camera_name: str = "camera",
        ransac_threshold: float = 0.05,  # 米
        ransac_iterations: int = 500
    ) -> Tuple[float, float, Dict]:
        """
        使用EEF anchor点标定深度校正参数

        拟合模型: z_true(t) = a * z_pred(t) + b

        Args:
            images: 图像序列 (T张)
            eef_positions: EEF在base坐标系的位置 (T, 3)
            eef_2d_points: EEF在图像中的2D位置 (T, 2)
            eef_visibility: EEF可见性 (T,)
            intrinsics: 相机内参 K (3, 3)
            rotation: 相机旋转 R (3, 3)
            translation: 相机平移 t (3,)
            camera_name: 相机名称
            ransac_threshold: RANSAC内点阈值（米）
            ransac_iterations: RANSAC迭代次数

        Returns:
            scale_a: 校正系数
            bias_b: 校正偏移
            info: 拟合信息字典
        """
        self.logger.info(f"Calibrating depth correction for {camera_name}...")
        self.logger.info(f"  Total frames: {len(images)}")
        self.logger.info(f"  Valid frames: {eef_visibility.sum()}")

        # Step 1: 计算EEF在camera坐标系的真实深度
        z_true_list = []
        z_pred_list = []

        # 使用 native focal 用于 DA3 metric depth 转换
        if self.native_focal is not None:
            focal = self.native_focal
        else:
            focal = (intrinsics[0, 0] + intrinsics[1, 1]) / 2.0

        for t in range(len(images)):
            if not eef_visibility[t]:
                continue

            # 计算真实深度（变换到camera坐标系）
            X_base = eef_positions[t]  # (3,)
            X_cam = rotation @ X_base + translation  # (3,)
            z_true = X_cam[2]  # camera坐标系的z就是深度

            # 获取预测深度
            result = self._infer_depth(images[t], frame_idx=t)
            depth_raw = result['depth']  # DA3原始输出
            is_metric = bool(result.get('is_metric', 0))
            # Resize to match image size (DA3 outputs at 504x504)
            img_w, img_h = images[t].size
            depth_raw = self._resize_depth_to_image(depth_raw, img_w, img_h)
            depth_metric = self._to_metric_depth(depth_raw, focal, is_metric)

            # 采样2D点的深度
            u, v = eef_2d_points[t]
            u_int, v_int = int(round(u)), int(round(v))

            # 边界检查
            H, W = depth_metric.shape
            if 0 <= v_int < H and 0 <= u_int < W:
                z_pred = depth_metric[v_int, u_int]

                # 过滤异常值（深度应该合理，z_true 可能为负）
                if z_pred > 0.01 and z_pred < 10.0 and abs(z_true) > 0.01:
                    z_true_list.append(z_true)
                    z_pred_list.append(z_pred)

        z_true = np.array(z_true_list)
        z_pred = np.array(z_pred_list)

        # 处理相机坐标系 z 轴方向翻转
        # PnP+BA 标定可能产生 z 朝后的坐标系，此时 z_true 全为负
        if len(z_true) > 0 and np.median(z_true) < 0:
            self.logger.info("  Detected flipped z-axis (z_true < 0), negating")
            z_true = -z_true

        self.logger.info(f"  Collected {len(z_true)} valid depth samples")
        if len(z_true) > 0:
            self.logger.info(f"    z_true range: [{z_true.min():.4f}, {z_true.max():.4f}]")
            self.logger.info(f"    z_pred range: [{z_pred.min():.4f}, {z_pred.max():.4f}]")

        if len(z_true) < 10:
            raise ValueError(f"Not enough valid samples for depth calibration: {len(z_true)} < 10")

        # Step 2: 拟合线性模型 z_true = a * z_pred + b
        # 少样本 + 窄z_pred范围时，用scale-only模型（无bias）
        # 因为focal误差导致的深度偏差是乘性的，不是加性的
        z_pred_spread = z_pred.max() - z_pred.min()
        z_pred_relative_spread = z_pred_spread / np.mean(z_pred)

        if len(z_true) < 30 or z_pred_relative_spread < 0.5:
            # Scale-only: z_true = a * z_pred
            # a = sum(z_true * z_pred) / sum(z_pred^2)
            best_a = np.sum(z_true * z_pred) / np.sum(z_pred ** 2)
            best_b = 0.0
            best_inliers = np.ones(len(z_true), dtype=bool)
            self.logger.info(
                f"  Using scale-only model ({len(z_true)} samples, "
                f"z_pred spread={z_pred_relative_spread:.2f}): a={best_a:.4f}"
            )
        else:
            # RANSAC for larger sample sets
            best_a, best_b = 1.0, 0.0
            best_inliers = np.zeros(len(z_true), dtype=bool)
            max_inlier_count = 0
            rng = np.random.default_rng(0)

            for _ in range(ransac_iterations):
                idx = rng.choice(len(z_true), size=2, replace=False)
                z_pred_sample = z_pred[idx]
                z_true_sample = z_true[idx]

                if abs(z_pred_sample[1] - z_pred_sample[0]) < 1e-6:
                    continue

                a = (z_true_sample[1] - z_true_sample[0]) / (z_pred_sample[1] - z_pred_sample[0])
                b = z_true_sample[0] - a * z_pred_sample[0]

                # 要求正斜率（更深的metric depth对应更深的true depth）
                if a <= 0:
                    continue

                z_fit = a * z_pred + b
                errors = np.abs(z_true - z_fit)
                inliers = errors < ransac_threshold
                inlier_count = inliers.sum()

                if inlier_count > max_inlier_count:
                    max_inlier_count = inlier_count
                    best_a, best_b = a, b
                    best_inliers = inliers

            # 用inliers重新拟合
            if best_inliers.sum() >= 2:
                z_pred_inliers = z_pred[best_inliers]
                z_true_inliers = z_true[best_inliers]
                A = np.column_stack([z_pred_inliers, np.ones(len(z_pred_inliers))])
                params, _, _, _ = np.linalg.lstsq(A, z_true_inliers, rcond=None)
                best_a, best_b = params

        # Sanity check: slope应该为正
        if best_a <= 0:
            self.logger.warning(
                f"  Fitted slope a={best_a:.4f} <= 0, falling back to "
                f"scale-only model (no bias)"
            )
            # Fallback: a = mean(z_true) / mean(z_pred), b = 0
            best_a = np.mean(z_true) / np.mean(z_pred)
            best_b = 0.0
            best_inliers = np.ones(len(z_true), dtype=bool)

        # Step 4: 计算拟合质量
        z_fit = best_a * z_pred[best_inliers] + best_b
        rmse = np.sqrt(np.mean((z_true[best_inliers] - z_fit) ** 2))
        inlier_ratio = best_inliers.sum() / len(z_true)

        self.logger.info(f"  Calibration result:")
        self.logger.info(f"    a={best_a:.4f}, b={best_b:.4f}")
        self.logger.info(f"    RMSE: {rmse*1000:.1f} mm")
        self.logger.info(f"    Inliers: {best_inliers.sum()}/{len(z_true)} ({inlier_ratio*100:.1f}%)")

        # 缓存校正参数
        self.correction_params[camera_name] = (best_a, best_b)

        info = {
            'n_samples': len(z_true),
            'n_inliers': best_inliers.sum(),
            'inlier_ratio': inlier_ratio,
            'rmse': rmse,
            'z_true': z_true,
            'z_pred': z_pred,
            'inliers': best_inliers
        }

        return best_a, best_b, info

    def _refit_procrustes(self, pts_cam, pts_base, inlier_mask):
        """Refit scale + R + t on inlier subset via SVD Procrustes.

        Returns:
            (R, t, s) — rotation (3,3), translation (3,), scale float.
        """
        inlier_cam = pts_cam[inlier_mask]
        inlier_base = pts_base[inlier_mask]

        # Re-estimate scale from pairwise distances
        dists_cam = []
        dists_base = []
        for i in range(len(inlier_cam)):
            for j in range(i + 1, min(i + 10, len(inlier_cam))):
                dc = np.linalg.norm(inlier_cam[i] - inlier_cam[j])
                db = np.linalg.norm(inlier_base[i] - inlier_base[j])
                if dc > 1e-6:
                    dists_cam.append(dc)
                    dists_base.append(db)
        if len(dists_cam) > 0:
            s = float(np.median(np.array(dists_base) / np.array(dists_cam)))
        else:
            s = 1.0

        # SVD Procrustes
        P_scaled = s * inlier_cam
        centroid_src = P_scaled.mean(axis=0)
        centroid_tgt = inlier_base.mean(axis=0)
        Ps = P_scaled - centroid_src
        Pt = inlier_base - centroid_tgt
        H_mat = Ps.T @ Pt
        U, S_vals, Vt = np.linalg.svd(H_mat)
        d = np.linalg.det(Vt.T @ U.T)
        R_cb = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
        t_cb = centroid_tgt - R_cb @ centroid_src

        return R_cb, t_cb, s

    def calibrate_3d_alignment(
        self,
        images: List[Image.Image],
        eef_positions: np.ndarray,      # (T, 3) base frame
        eef_2d_points: np.ndarray,      # (T, 2) pixel coords
        eef_visibility: np.ndarray,     # (T,) bool
        intrinsics: np.ndarray,         # (3, 3)
        camera_name: str = "camera",
        eef_quaternions: Optional[np.ndarray] = None,  # (T, 4)
        offset: Optional[np.ndarray] = None,           # (3,) gripper tip offset
        ransac_threshold: float = 0.03,  # metres
        ransac_iterations: int = 200,
    ) -> 'Alignment3DResult':
        """Compute a similarity transform (cam → base) using EEF ground truth.

        For each visible frame t:
          1. DA3 metric depth at EEF pixel → d_t
          2. Back-project to cam frame: X_cam = d_t * K^{-1} [u, v, 1]^T
          3. Base target: X_base = eef_positions[t] (+ optional offset rotation)

        Then solve: X_base = R_cb @ (s * X_cam) + t_cb  via RANSAC + SVD Procrustes.

        Returns:
            Alignment3DResult with R_cb, t_cb, scale, rmse, n_inliers, n_samples.
        """
        self.logger.info(f"Calibrating 3D alignment for {camera_name}...")

        # Focal for DA3 metric depth conversion
        if self.native_focal is not None:
            focal = self.native_focal
        else:
            focal = (intrinsics[0, 0] + intrinsics[1, 1]) / 2.0

        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]

        pts_cam = []
        pts_base = []
        frame_indices = []  # track which frame each point came from

        for t in range(len(images)):
            if not eef_visibility[t]:
                continue

            # DA3 metric depth at EEF pixel
            result = self._infer_depth(images[t], frame_idx=t)
            depth_raw = result['depth']
            is_metric = bool(result.get('is_metric', 0))
            img_w, img_h = images[t].size
            depth_raw = self._resize_depth_to_image(depth_raw, img_w, img_h)
            depth_metric = self._to_metric_depth(depth_raw, focal, is_metric)

            u, v = eef_2d_points[t]
            u_int, v_int = int(round(u)), int(round(v))
            H, W = depth_metric.shape
            if not (0 <= v_int < H and 0 <= u_int < W):
                continue

            d_t = float(depth_metric[v_int, u_int])
            if d_t < 0.01 or d_t > 10.0:
                continue

            # Back-project to camera frame
            x_cam = (u - cx) * d_t / fx
            y_cam = (v - cy) * d_t / fy
            z_cam = d_t
            pts_cam.append([x_cam, y_cam, z_cam])

            # Base target
            p_base = eef_positions[t].copy()
            if offset is not None and eef_quaternions is not None:
                R_eef = R_scipy.from_quat(eef_quaternions[t]).as_matrix()
                p_base = p_base + R_eef @ offset
            pts_base.append(p_base)
            frame_indices.append(t)

        pts_cam = np.array(pts_cam)
        pts_base = np.array(pts_base)
        n_samples = len(pts_cam)

        self.logger.info(f"  Collected {n_samples} valid 3D-3D correspondences")
        if n_samples < 4:
            raise ValueError(
                f"Not enough valid samples for 3D alignment: {n_samples} < 4"
            )

        # RANSAC loop
        best_R = np.eye(3)
        best_t = np.zeros(3)
        best_s = 1.0
        best_inlier_mask = np.zeros(n_samples, dtype=bool)
        best_inlier_count = 0
        rng = np.random.default_rng(0)

        for _ in range(ransac_iterations):
            idx = rng.choice(
                n_samples,
                size=min(4, n_samples),
                replace=False,
            )
            P_cam_s = pts_cam[idx]
            P_base_s = pts_base[idx]

            # Estimate scale from pairwise distances
            dists_cam = []
            dists_base = []
            for i in range(len(idx)):
                for j in range(i + 1, len(idx)):
                    dc = np.linalg.norm(P_cam_s[i] - P_cam_s[j])
                    db = np.linalg.norm(P_base_s[i] - P_base_s[j])
                    if dc > 1e-6:
                        dists_cam.append(dc)
                        dists_base.append(db)
            if len(dists_cam) == 0:
                continue
            s = float(np.median(np.array(dists_base) / np.array(dists_cam)))
            if s <= 0 or s > 20.0:
                continue

            # SVD Procrustes on scaled cam points
            P_scaled = s * P_cam_s
            centroid_src = P_scaled.mean(axis=0)
            centroid_tgt = P_base_s.mean(axis=0)
            Ps = P_scaled - centroid_src
            Pt = P_base_s - centroid_tgt
            H_mat = Ps.T @ Pt
            U, S_vals, Vt = np.linalg.svd(H_mat)
            d = np.linalg.det(Vt.T @ U.T)
            R_cb = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
            t_cb = centroid_tgt - R_cb @ centroid_src

            # Evaluate on all points
            transformed = (R_cb @ (s * pts_cam).T).T + t_cb
            residuals = np.linalg.norm(transformed - pts_base, axis=1)
            inlier_mask = residuals < ransac_threshold
            inlier_count = int(inlier_mask.sum())

            if inlier_count > best_inlier_count:
                best_inlier_count = inlier_count
                best_inlier_mask = inlier_mask
                best_R = R_cb
                best_t = t_cb
                best_s = s

        # Refit on all inliers
        if best_inlier_count >= 4:
            best_R, best_t, best_s = self._refit_procrustes(
                pts_cam, pts_base, best_inlier_mask
            )

        self.logger.info(f"  RANSAC result: {best_inlier_count}/{n_samples} inliers "
                         f"({best_inlier_count/n_samples*100:.1f}%)")

        # --- Offset-space iterative refinement ---
        # If the tracked point is on the same rigid-body location, its offset
        # in EEF local frame should be constant. Frames where the point drifts
        # to the arm will have a different offset → filter them out.
        total_offset_rejected = 0
        o_median_final = None
        o_mad_final = None

        if eef_quaternions is not None and best_inlier_mask.sum() >= 4:
            for refine_iter in range(2):
                # Transform cam points to base using current alignment
                X_base_vis = (best_R @ (best_s * pts_cam).T).T + best_t

                # Compute EEF local offset for each point
                offsets = np.zeros((n_samples, 3))
                for i in range(n_samples):
                    t = frame_indices[i]
                    p_eef = eef_positions[t]
                    R_eef = R_scipy.from_quat(eef_quaternions[t]).as_matrix()
                    offsets[i] = R_eef.T @ (X_base_vis[i] - p_eef)

                # Robust filtering on current inliers only
                inlier_offsets = offsets[best_inlier_mask]
                o_median = np.median(inlier_offsets, axis=0)
                o_dev = np.linalg.norm(offsets - o_median, axis=1)
                o_mad = float(np.median(o_dev[best_inlier_mask]))
                threshold = max(2.0 * o_mad, 0.02)  # at least 2cm tolerance
                offset_ok = o_dev < threshold

                # Intersect with current inlier mask
                combined_mask = best_inlier_mask & offset_ok
                n_kept = int(combined_mask.sum())
                n_rejected = int(best_inlier_mask.sum()) - n_kept
                total_offset_rejected += n_rejected

                self.logger.info(f"  Offset refinement iter {refine_iter}: "
                                 f"rejected {n_rejected}, kept {n_kept} "
                                 f"(MAD={o_mad*1000:.1f}mm, thr={threshold*1000:.1f}mm)")

                if n_kept < 4:
                    self.logger.info(f"  Offset refinement stopped: too few points ({n_kept})")
                    break

                if n_rejected == 0:
                    # Converged — no more outliers to remove
                    o_median_final = o_median
                    o_mad_final = o_mad
                    break

                # Refit on filtered subset
                best_R, best_t, best_s = self._refit_procrustes(
                    pts_cam, pts_base, combined_mask
                )
                best_inlier_mask = combined_mask
                o_median_final = o_median
                o_mad_final = o_mad

        best_inlier_count = int(best_inlier_mask.sum())

        # Final RMSE
        transformed = (best_R @ (best_s * pts_cam).T).T + best_t
        residuals_all = np.linalg.norm(transformed - pts_base, axis=1)
        inlier_residuals = residuals_all[best_inlier_mask]
        rmse = float(np.sqrt(np.mean(inlier_residuals ** 2))) if len(inlier_residuals) > 0 else 999.0

        self.logger.info(f"  3D alignment result:")
        self.logger.info(f"    scale: {best_s:.4f}")
        self.logger.info(f"    RMSE: {rmse*1000:.1f} mm")
        self.logger.info(f"    Inliers: {best_inlier_count}/{n_samples} ({best_inlier_count/n_samples*100:.1f}%)")
        if total_offset_rejected > 0:
            self.logger.info(f"    Offset-rejected: {total_offset_rejected}")

        alignment = Alignment3DResult(
            R_cb=best_R,
            t_cb=best_t,
            scale=best_s,
            rmse=rmse,
            n_inliers=best_inlier_count,
            n_samples=n_samples,
            offset_median=o_median_final,
            offset_mad=o_mad_final,
            n_offset_rejected=total_offset_rejected,
        )
        self.alignment_3d = alignment
        return alignment

    def calibrate_scale_from_support_plane(
        self,
        alignment: 'Alignment3DResult',
        support_plane_cam: Tuple[np.ndarray, float],
        eef_positions: Optional[np.ndarray] = None,
        table_margin: float = 0.03,
        max_scale_correction: float = 1.6,
        min_scale_correction: float = 0.6,
        eef_reliable: bool = True,
        depth_map: Optional[np.ndarray] = None,
        intrinsics: Optional[np.ndarray] = None,
        support_mask: Optional[np.ndarray] = None,
    ) -> 'Alignment3DResult':
        """用命名支撑面平面对 DA3 深度尺度做全局锚定校正。

        动机：EEF 锚点落在夹爪处，DA3 在该处深度往往不可靠，会把相似对齐的
        `scale` 单向拉偏（ep5 等场景 scale 被压到 0.70）。支撑面面积大、深度
        稳定，给出一个独立的尺度信号：

        在 base 系里，支撑面应当 (a) 近似水平、(b) 处于一个合理桌高。我们用
        「桌面在 base 系的高度」这一可观测量反推一个尺度乘子 k：

            X_base = R_cb @ (scale * X_cam) + t_cb

        平面上点的 base-z 中位数即观测桌高 h_obs。期望桌高 h_exp 取 EEF 轨迹
        最低点再下探 table_margin（夹爪在桌面上方操作）。若 EEF 锚定可靠，仅做
        小幅互校验；若不可靠（eef_reliable=False），更信任支撑面，做较大校正。

        注意尺度对几何的耦合：平面点经 (scale*k) 变换后，其 base-z 同比缩放，
        故 k ≈ (h_exp - z0) / (h_obs - z0)，这里以相机光心在 base 的投影近似
        处理为绕 t_cb 的缩放。为稳健，直接用 k = h_exp / h_obs 的鲁棒估计并夹紧。

        Args:
            alignment: 现有 EEF 相似对齐结果（提供 R_cb, t_cb, scale）。
            support_plane_cam: (normal_cam, d) 相机系支撑面（estimate_support_plane 输出）。
            eef_positions: (T, 3) base 系 EEF 轨迹，用于推期望桌高。
            table_margin: EEF 最低点到桌面的假定余量（米）。
            max/min_scale_correction: 尺度乘子 k 的夹紧范围。
            eef_reliable: EEF 对齐是否可信；False 时允许更大校正。
            depth_map, intrinsics, support_mask: 提供时直接从平面 mask 采样点云
                （比仅用平面方程更稳健）。

        Returns:
            校正后的 Alignment3DResult（scale 已乘 k；R_cb/t_cb 不变）。原对象不变。
        """
        if support_plane_cam is None or alignment is None:
            return alignment
        normal_cam, d_plane = support_plane_cam

        # 采样支撑面上的相机系点：优先用真实像素点云，回退到平面方程造点。
        pts_cam = None
        if depth_map is not None and intrinsics is not None and support_mask is not None:
            mask = support_mask.astype(bool)
            valid = (depth_map > 0.01) & (depth_map < 10.0) & mask
            vv, uu = np.where(valid)
            if len(vv) >= 50:
                if len(vv) > 4000:
                    idx = np.linspace(0, len(vv) - 1, 4000, dtype=int)
                    vv, uu = vv[idx], uu[idx]
                fx, fy = intrinsics[0, 0], intrinsics[1, 1]
                cx, cy = intrinsics[0, 2], intrinsics[1, 2]
                z = depth_map[vv, uu]
                x = (uu - cx) * z / fx
                y = (vv - cy) * z / fy
                pts_cam = np.column_stack([x, y, z])
                # 仅保留靠近平面的点（剔除凹陷/凸起残留）
                dist = np.abs(pts_cam @ normal_cam + d_plane)
                pts_cam = pts_cam[dist < 0.02]
        if pts_cam is None or len(pts_cam) < 20:
            self.logger.debug("  support-plane scale: insufficient plane points, skipped")
            return alignment

        R_cb, t_cb, scale = alignment.R_cb, alignment.t_cb, float(alignment.scale)

        # base 系平面点（用当前尺度）
        pts_base = (R_cb @ (scale * pts_cam).T).T + t_cb
        h_obs = float(np.median(pts_base[:, 2]))

        # base 系平面法向（应近似竖直）
        n_base = R_cb @ normal_cam
        n_base = n_base / (np.linalg.norm(n_base) + 1e-9)
        tilt_deg = float(np.degrees(np.arccos(min(abs(n_base[2]), 1.0))))

        # 期望桌高：EEF 轨迹最低点下探 margin。无 EEF 时无法定标，跳过。
        if eef_positions is None or len(eef_positions) == 0:
            self.logger.debug("  support-plane scale: no EEF positions, skipped")
            return alignment
        eef_z = np.asarray(eef_positions)[:, 2]
        eef_z = eef_z[np.isfinite(eef_z)]
        if len(eef_z) == 0:
            return alignment
        h_exp = float(np.percentile(eef_z, 5)) - table_margin

        # 尺度乘子：让观测桌高对齐期望桌高。
        # base-z 随 scale 同比缩放（绕 t_cb 的相机点缩放），故以 t_cb[2] 为基准：
        denom = (h_obs - t_cb[2])
        if abs(denom) < 1e-3:
            self.logger.debug("  support-plane scale: degenerate (plane near camera origin), skipped")
            return alignment
        k = (h_exp - t_cb[2]) / denom
        k_raw = float(k)

        # 健全性 + 倾斜门控
        if not np.isfinite(k) or k <= 0:
            return alignment
        if tilt_deg > 35.0:
            self.logger.info(
                f"  support-plane scale: plane tilt {tilt_deg:.1f}deg too large in base, skipped"
            )
            return alignment

        # EEF 可靠时：仅当支撑面与 EEF 显著分歧才介入（dead-zone），避免扰动
        # 已经标定良好的集；介入也只做小幅校正。不可靠时更信任支撑面，放宽范围。
        if eef_reliable:
            if abs(k - 1.0) < 0.12:
                self.logger.debug(
                    f"  support-plane scale: eef reliable & agreement ok (k={k:.3f}), skip"
                )
                return alignment
            k = float(np.clip(k, 0.90, 1.10))
        else:
            k = float(np.clip(k, min_scale_correction, max_scale_correction))

        new_scale = scale * k
        if not (0.3 <= new_scale <= 3.0):
            self.logger.info(
                f"  support-plane scale: corrected scale {new_scale:.3f} out of range, skipped"
            )
            return alignment

        self.logger.info(
            f"  support-plane scale anchor: h_obs={h_obs:.3f}m h_exp={h_exp:.3f}m "
            f"tilt={tilt_deg:.1f}deg k={k:.3f} scale {scale:.3f}->{new_scale:.3f} "
            f"(eef_reliable={eef_reliable})"
        )

        quality_report = dict(alignment.quality_report or {})
        quality_report["support_scale"] = {
            "applied": True,
            "observed_height_m": h_obs,
            "expected_height_m": h_exp,
            "tilt_deg": tilt_deg,
            "scale_multiplier_raw": k_raw,
            "scale_multiplier_applied": k,
            "scale_before": scale,
            "scale_after": new_scale,
            "clamped": not np.isclose(k, k_raw),
            "eef_reliable": bool(eef_reliable),
        }
        return Alignment3DResult(
            R_cb=R_cb,
            t_cb=t_cb,
            scale=new_scale,
            rmse=alignment.rmse,
            n_inliers=alignment.n_inliers,
            n_samples=alignment.n_samples,
            offset_median=alignment.offset_median,
            offset_mad=alignment.offset_mad,
            n_offset_rejected=alignment.n_offset_rejected,
            tau=alignment.tau,
            depth_scale=new_scale,
            depth_bias=alignment.depth_bias,
            quality_status=alignment.quality_status,
            approximate=alignment.approximate,
            fallback_source=alignment.fallback_source,
            quality_report=quality_report,
        )

    def calibrate_3d_spatiotemporal(
        self,
        images: List[Image.Image],
        eef_positions: np.ndarray,      # (T, 3) base frame
        eef_2d_points: np.ndarray,      # (T, 2) pixel coords
        eef_visibility: np.ndarray,     # (T,) bool
        intrinsics: np.ndarray,         # (3, 3)
        camera_name: str = "camera",
        eef_quaternions: Optional[np.ndarray] = None,  # (T, 4)
        init_alignment: Optional['Alignment3DResult'] = None,
        init_offset: Optional[np.ndarray] = None,      # (3,) Δ_eef
    ) -> 'Alignment3DResult':
        """Joint spatiotemporal calibration: optimize (R_cb, t_cb, scale, Δ_eef, s_depth, b_depth).

        Residuals per visible frame t:
          2D: u_t - π(K, R_cb^{-1}, -R_cb^{-1} t_cb, eef_pos[t] + R_eef[t] @ Δ_eef)
          3D: R_cb @ (s_d * d_t * K^{-1}[u,v,1]) + t_cb - (eef_pos[t] + R_eef[t] @ Δ_eef)

        where d_t = exp(log_s_depth) * d_raw_t + b_depth.
        """
        self.logger.info(f"Spatiotemporal 3D calibration for {camera_name}...")

        focal = self.native_focal or (intrinsics[0, 0] + intrinsics[1, 1]) / 2.0
        fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]

        # --- Collect per-frame data ---
        frames = []  # list of (t, d_raw, u, v, p_eef, R_eef)
        for t in range(len(images)):
            if not eef_visibility[t]:
                continue
            result = self._infer_depth(images[t], frame_idx=t)
            depth_raw = result['depth']
            is_metric = bool(result.get('is_metric', 0))
            img_w, img_h = images[t].size
            depth_raw = self._resize_depth_to_image(depth_raw, img_w, img_h)
            depth_metric = self._to_metric_depth(depth_raw, focal, is_metric)

            u, v = eef_2d_points[t]
            ui, vi = int(round(u)), int(round(v))
            H, W = depth_metric.shape
            if not (0 <= vi < H and 0 <= ui < W):
                continue
            d_raw = float(depth_metric[vi, ui])
            if d_raw < 0.01 or d_raw > 10.0:
                continue

            R_eef = (R_scipy.from_quat(eef_quaternions[t]).as_matrix()
                     if eef_quaternions is not None else np.eye(3))
            frames.append((t, d_raw, float(u), float(v),
                           eef_positions[t].copy(), R_eef))

        n = len(frames)
        self.logger.info(f"  {n} valid frames for joint optimization")
        if n < 4:
            raise ValueError(f"Not enough frames for spatiotemporal calibration: {n} < 4")

        # --- Initial parameters ---
        if init_alignment is not None:
            rvec0, _ = cv2.Rodrigues(init_alignment.R_cb)
            rvec0 = rvec0.ravel()
            t0 = init_alignment.t_cb.copy()
            log_s0 = float(np.log(max(init_alignment.scale, 1e-6)))
        else:
            rvec0 = np.zeros(3)
            t0 = np.array([0.0, 0.0, 1.0])
            log_s0 = 0.0

        delta0 = init_offset.copy() if init_offset is not None else np.zeros(3)
        # x = [rvec(3), t_cb(3), log_scale(1), delta_eef(3)]
        # s_depth fixed=1, b_depth fixed=0 to avoid scale/s_depth degeneracy
        x0 = np.concatenate([rvec0, t0, [log_s0], delta0])

        def residuals(x):
            rvec = x[0:3]
            t_cb = x[3:6]
            scale = float(np.exp(x[6]))
            delta = x[7:10]

            R_cb, _ = cv2.Rodrigues(rvec)
            R_bc = R_cb.T

            res = []
            for (t_idx, d_raw, u, v, p_eef, R_eef) in frames:
                anchor = p_eef + R_eef @ delta  # (3,) target in base

                # 2D residual: project anchor to image
                p_cam_anchor = R_bc @ (anchor - t_cb)
                if p_cam_anchor[2] > 1e-4:
                    u_proj = fx * p_cam_anchor[0] / p_cam_anchor[2] + cx
                    v_proj = fy * p_cam_anchor[1] / p_cam_anchor[2] + cy
                else:
                    u_proj, v_proj = cx, cy
                res.extend([(u - u_proj) / fx, (v - v_proj) / fy])

                # 3D residual: back-project depth to base
                x_cam = np.array([(u - cx) * d_raw / fx,
                                  (v - cy) * d_raw / fy,
                                  d_raw])
                p_base_pred = R_cb @ (scale * x_cam) + t_cb
                diff = p_base_pred - anchor
                res.extend(diff.tolist())

            # L2 regularization on delta (penalize offsets > ~0.3m)
            lam = 1.0
            res.extend((lam * delta).tolist())

            return np.array(res)

        result_opt = least_squares(residuals, x0, method='lm', max_nfev=2000)
        x = result_opt.x

        rvec_f = x[0:3]
        t_cb_f = x[3:6]
        scale_f = float(np.exp(x[6]))
        delta_f = x[7:10]
        s_d_f = 1.0
        b_d_f = 0.0

        R_cb_f, _ = cv2.Rodrigues(rvec_f)

        # Final RMSE (3D part only) — first n*5 elements are data residuals, last 3 are regularization
        res_final = result_opt.fun[:n * 5].reshape(n, 5)  # 2+3 per frame
        rmse_3d = float(np.sqrt(np.mean(res_final[:, 2:] ** 2)))
        rmse_2d_px = float(np.sqrt(np.mean(
            (res_final[:, 0] * fx) ** 2 + (res_final[:, 1] * fy) ** 2
        )))

        self.logger.info(f"  Joint opt: scale={scale_f:.4f}, s_depth={s_d_f:.4f}, "
                         f"b_depth={b_d_f*100:.2f}cm")
        self.logger.info(f"  RMSE 3D={rmse_3d*1000:.1f}mm, 2D={rmse_2d_px:.2f}px")
        self.logger.info(f"  Δ_eef={delta_f}")

        return Alignment3DResult(
            R_cb=R_cb_f,
            t_cb=t_cb_f,
            scale=scale_f,
            rmse=rmse_3d,
            n_inliers=n,
            n_samples=n,
            offset_median=delta_f,
            tau=0.0,
            depth_scale=s_d_f,
            depth_bias=b_d_f,
        )

    def correct_depth(
        self,
        image: Image.Image,
        intrinsics: np.ndarray,
        camera_name: str = "camera",
        return_intermediates: bool = False,
        native_focal: Optional[float] = None,
        frame_idx: int = -1
    ) -> DepthCorrectionResult:
        """
        校正单帧深度图

        Args:
            image: 输入图像
            intrinsics: 相机内参 (3, 3)
            camera_name: 相机名称（用于查找校正参数）
            return_intermediates: 是否返回中间结果
            native_focal: 原始相机焦距（像素），用于 DA3 metric depth 转换。
                         如果为 None，回退到 K 矩阵的 (fx+fy)/2。

        Returns:
            DepthCorrectionResult对象
        """
        # Step 1: DA3推理
        result = self._infer_depth(image, frame_idx=frame_idx)
        depth_raw_504 = result['depth']  # DA3 native resolution (504x504)
        confidence_native = result.get('confidence', None)
        if confidence_native is not None:
            confidence_native = np.asarray(confidence_native, dtype=np.float32)
        is_metric = bool(result.get('is_metric', 0))

        # Step 1.5: 选择焦距（仅 non-metric DA3 需要）
        # 优先级: 参数 native_focal > self.native_focal > K 矩阵 avg focal
        if native_focal is not None:
            focal = native_focal
        elif self.native_focal is not None:
            focal = self.native_focal
        else:
            focal = (intrinsics[0, 0] + intrinsics[1, 1]) / 2.0

        # Step 2: 在 504×504 原始分辨率上计算 metric + corrected depth（用于高度估计）
        depth_metric_504 = self._to_metric_depth(depth_raw_504, focal, is_metric)

        if camera_name in self.correction_params:
            a, b = self.correction_params[camera_name]
            depth_corrected_highres = a * depth_metric_504 + b
        else:
            depth_corrected_highres = depth_metric_504.copy()
            a, b = 1.0, 0.0

        # Step 3: Resize to image resolution for L/W estimation and backprojection
        img_w, img_h = image.size
        depth_raw = self._resize_depth_to_image(depth_raw_504, img_w, img_h)
        confidence_image = None
        if confidence_native is not None:
            confidence_image = self._resize_depth_to_image(
                confidence_native, img_w, img_h,
            )

        # Step 4: 转换为米制深度（image resolution）
        depth_metric = self._to_metric_depth(depth_raw, focal, is_metric)

        # Step 5: 应用校正（image resolution）
        if camera_name in self.correction_params:
            depth_corrected = a * depth_metric + b
        else:
            if camera_name not in self._uncorrected_warning_cameras:
                self.logger.info(
                    "No legacy affine correction for %s; using native metric "
                    "depth before episode-level alignment scale",
                    camera_name,
                )
                self._uncorrected_warning_cameras.add(camera_name)
            depth_corrected = depth_metric

        return DepthCorrectionResult(
            depth_corrected=depth_corrected,
            scale_a=a,
            bias_b=b,
            n_samples=0,  # 单帧推理无样本信息
            rmse=0.0,
            inlier_ratio=1.0,
            depth_raw=depth_raw if return_intermediates else None,
            depth_metric=depth_metric if return_intermediates else None,
            confidence=confidence_image,
            depth_corrected_highres=depth_corrected_highres,
            depth_metric_highres=depth_metric_504,
            confidence_highres=confidence_native,
        )

    def load_correction_params(self, camera_name: str, a: float, b: float):
        """手动加载校正参数"""
        self.correction_params[camera_name] = (a, b)
        self.logger.info(f"Loaded correction params for {camera_name}: a={a:.4f}, b={b:.4f}")

    def save_correction_params(self, output_path: Path):
        """保存校正参数到文件"""
        import json
        params_dict = {cam: {'a': float(a), 'b': float(b)}
                      for cam, (a, b) in self.correction_params.items()}

        with open(output_path, 'w') as f:
            json.dump(params_dict, f, indent=2)

        self.logger.info(f"Saved correction params to {output_path}")

    @classmethod
    def load_from_file(cls, param_path: Path, depth_client: DepthClient,
                      logger: Optional[logging.Logger] = None):
        """从文件加载校正参数"""
        import json

        corrector = cls(depth_client, logger)

        with open(param_path, 'r') as f:
            params_dict = json.load(f)

        for cam, params in params_dict.items():
            corrector.load_correction_params(cam, params['a'], params['b'])

        return corrector
