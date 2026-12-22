"""
3D度量估计模块 (3D Metric Estimation)

核心功能：
1. 从mask + depth生成3D采样点
2. 4层离群点过滤（MAD → 连通域 → SOR → 平面剔除）
3. 估计物体尺寸（world-aligned: 长宽高）
4. 可选OBB（oriented bounding box）

Pipeline:
  mask + depth → 3D points → 4-layer filtering → metric estimation

Filtering layers:
- Layer 1: 深度MAD统计裁剪（快速剔除明显异常值）
- Layer 2: 深度连通域（防止mask吃到背景）
- Layer 3: 3D SOR（Statistical Outlier Removal）
- Layer 4: 支撑平面剔除（桌面点）

Reference:
- Pipeline doc: annotation_pipeline_obj_3d_metric.md
"""

import numpy as np
import cv2
from typing import Tuple, Optional, Dict, List, Set, Any
from dataclasses import dataclass, field
import logging
from scipy import stats
from sklearn.decomposition import PCA

from annotator.pipeline.metric_3d.geometry import (
    correct_depth_values,
    mask_iou,
    rasterize_projected_obb_mask,
    rasterize_projected_base_obb_mask,
    unproject_pixels_to_cam,
)
from annotator.pipeline.metric_3d.shape_fitters import dispatch_shape_fitter


@dataclass
class ObjectMetrics:
    """物体3D度量结果"""
    # 尺寸（world-aligned，单位：米）
    length: float  # 长度（x方向）
    width: float   # 宽度（y方向）
    height: float  # 高度（z方向，重力方向）

    # 中心位置（世界坐标）
    center: np.ndarray  # (3,)

    # 质量指标
    n_points_raw: int  # 原始点数
    n_points_filtered: int  # 过滤后点数
    filtering_ratio: float  # 过滤比例

    # OBB（可选）
    obb_center: Optional[np.ndarray] = None  # (3,)
    obb_extents: Optional[np.ndarray] = None  # (3,) 三个主轴长度
    obb_rotation: Optional[np.ndarray] = None  # (3, 3) 旋转矩阵

    # 置信度估计
    confidence: float = 1.0  # [0, 1]

    # 2D-3D area consistency score
    consistency_2d3d: float = 1.0  # [0, 1]

    # Flatness detection
    is_flat: bool = False  # 是否为扁平物体（z_std < threshold）

    # Protrusion height (debug only, not used for final height)
    protrusion_height: Optional[float] = None

    # Basin depth (meters): for concave embedded surfaces (sink/basin), how far
    # the cavity drops BELOW the support plane. None for normal objects. This is
    # a separate property from height (which is the protrusion ABOVE the plane).
    basin_depth: Optional[float] = None

    # ── Shape classification ──
    support_type: str = "unknown"  # freestanding_rigid / hollow_container / support_surface / deformable / unknown
    shape_family: str = "generic"  # cuboid / cylinder / ellipsoid / thin_planar / generic

    # ── Visible vs full extent ──
    visible_extent: Optional[np.ndarray] = None  # (3,) L/W/H from visible points only
    full_extent_source: str = "visible"  # "visible" / "shape_prior" / "multi_view"

    # ── Quality ──
    quality_flags: Set[str] = field(default_factory=set)

    # ── Shape fitter diagnostics ──
    shape_fit_iou: float = 0.0  # fitted shape silhouette vs mask IoU
    shape_fit_residual: float = 0.0  # 3D points vs fitted shape surface residual (meters)

    # ── OBB / trajectory refinement diagnostics ──
    refinement_attempted: bool = False
    refinement_applied: bool = False
    refinement_stage1_attempted: bool = False
    refinement_stage1_applied: bool = False
    refinement_stage2_attempted: bool = False
    refinement_stage2_applied: bool = False
    refinement_source: str = "raw"  # raw / stage1 / stage2
    refinement_pre_mask_iou: Optional[float] = None
    refinement_post_mask_iou: Optional[float] = None
    refinement_pre_support_ratio: Optional[float] = None
    refinement_post_support_ratio: Optional[float] = None
    refinement_center_shift: Optional[float] = None
    refinement_seed_obb_center: Optional[np.ndarray] = None
    refinement_seed_obb_extents: Optional[np.ndarray] = None
    refinement_seed_obb_rotation: Optional[np.ndarray] = None
    refinement_reject_reason: Optional[str] = None
    refinement_reject_reasons: List[str] = field(default_factory=list)
    refinement_diagnostics: Dict[str, Any] = field(default_factory=dict)
    trajectory_refinement_window: Optional[List[int]] = None
    trajectory_valid_mask: Optional[np.ndarray] = None
    trajectory_observed_centers: Optional[np.ndarray] = None
    trajectory_smoothed_centers: Optional[np.ndarray] = None
    trajectory_relative_positions_to_eef: Optional[np.ndarray] = None
    trajectory_confidence: Optional[np.ndarray] = None

    def __repr__(self):
        return (f"ObjectMetrics(L={self.length*100:.1f}cm, "
                f"W={self.width*100:.1f}cm, H={self.height*100:.1f}cm, "
                f"points={self.n_points_filtered}, conf={self.confidence:.2f})")


class MetricEstimator:
    """
    3D度量估计器

    将mask + depth转换为3D度量
    """

    @staticmethod
    def _append_refinement_reason(metrics: ObjectMetrics, reason: str) -> None:
        if not reason:
            return
        metrics.refinement_reject_reason = reason
        if reason not in metrics.refinement_reject_reasons:
            metrics.refinement_reject_reasons.append(reason)

    @staticmethod
    def _set_refinement_diag(metrics: ObjectMetrics, key: str, value: Any) -> None:
        metrics.refinement_diagnostics[key] = value

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Args:
            logger: Logger实例
        """
        self.logger = logger or logging.getLogger(__name__)

    def backproject_to_3d(
        self,
        mask: np.ndarray,  # (H, W) bool
        depth: np.ndarray,  # (H, W) 米制深度
        intrinsics: np.ndarray,  # (3, 3) K矩阵
        rotation: Optional[np.ndarray] = None,  # (3, 3) R矩阵
        translation: Optional[np.ndarray] = None,  # (3,) t向量
        camera_distance: Optional[float] = None,  # 预期相机距离（米）
        alignment_3d=None,  # Alignment3DResult: similarity transform cam→base
    ) -> np.ndarray:
        """
        将mask区域的深度反投影到3D空间

        Args:
            mask: 物体mask（bool）
            depth: 深度图（米）
            intrinsics: 相机内参K
            rotation: 相机旋转R（camera→world）
            translation: 相机平移t（camera→world）
            camera_distance: 预期相机距离（米），用于深度可行性过滤。
                            如果提供，拒绝距离超出 [d-0.5, d+0.5] 范围的点。
            alignment_3d: Alignment3DResult, if provided uses similarity transform
                         X_base = R_cb @ (scale * X_cam) + t_cb instead of R/t.

        Returns:
            points_3d: (N, 3) 世界坐标系3D点
        """
        H, W = mask.shape

        # 提取mask内的像素
        v_coords, u_coords = np.where(mask)
        depths = np.asarray(depth[v_coords, u_coords], dtype=np.float64)

        depth_scale = (
            float(getattr(alignment_3d, "scale", 1.0))
            if alignment_3d is not None else 1.0
        )
        depth_bias = (
            float(getattr(alignment_3d, "depth_bias", 0.0))
            if alignment_3d is not None else 0.0
        )
        corrected_depths = correct_depth_values(
            depths, scale=depth_scale, bias=depth_bias,
        )

        # 过滤无效深度
        valid = (
            np.isfinite(depths)
            & np.isfinite(corrected_depths)
            & (depths > 0.01)
            & (depths < 10.0)
            & (corrected_depths > 0.01)
            & (corrected_depths < 10.0)
        )

        # Depth feasibility: reject points too far from expected camera distance
        if camera_distance is not None and camera_distance > 0:
            depth_lo = max(0.01, camera_distance - 0.5)
            depth_hi = camera_distance + 0.5
            feasible = (
                (corrected_depths > depth_lo)
                & (corrected_depths < depth_hi)
            )
            n_before = valid.sum()
            valid = valid & feasible
            n_rejected = n_before - valid.sum()
            if n_rejected > 0:
                self.logger.debug(
                    f"  Depth feasibility: rejected {n_rejected} points "
                    f"outside [{depth_lo:.2f}, {depth_hi:.2f}]m"
                )

        u_coords = u_coords[valid]
        v_coords = v_coords[valid]
        depths = depths[valid]

        if len(depths) == 0:
            return np.zeros((0, 3))

        # Back-project with the actual anisotropic intrinsics and apply the
        # metric correction along the complete camera ray exactly once.
        points_cam = unproject_pixels_to_cam(
            u_coords,
            v_coords,
            depths,
            intrinsics,
            depth_scale=depth_scale,
            depth_bias=depth_bias,
        )

        # 变换到world坐标系
        if alignment_3d is not None:
            # The canonical helper already applied scale/bias along each ray.
            points_world = (
                alignment_3d.R_cb @ points_cam.T
            ).T + alignment_3d.t_cb
        elif rotation is not None and translation is not None:
            points_world = (rotation.T @ (points_cam - translation).T).T
        else:
            points_world = points_cam

        return points_world

    def filter_outliers_4layer(
        self,
        points_2d: np.ndarray,  # (N, 2) 图像坐标（用于深度连通域）
        depths: np.ndarray,     # (N,) 深度值
        points_3d: np.ndarray,  # (N, 3) 3D点
        mad_k: float = 3.0,
        depth_conn_threshold: float = 0.03,  # 3cm
        sor_k: int = 20,
        sor_std_ratio: float = 2.0,
        plane_threshold: float = 0.005  # 5mm
    ) -> np.ndarray:
        """
        4层离群点过滤

        Args:
            points_2d: 2D像素坐标（用于连通域）
            depths: 深度值（用于MAD和连通域）
            points_3d: 3D点（用于SOR和平面剔除）
            mad_k: MAD阈值系数
            depth_conn_threshold: 深度连通域阈值（米）
            sor_k: SOR k-近邻数
            sor_std_ratio: SOR标准差倍数
            plane_threshold: 平面距离阈值（米）

        Returns:
            inliers: (N,) bool mask
        """
        N = len(points_3d)
        if N == 0:
            return np.zeros(N, dtype=bool)

        inliers = np.ones(N, dtype=bool)

        # Layer 1: MAD深度统计裁剪
        inliers_mad = self._filter_depth_mad(depths, k=mad_k)
        inliers &= inliers_mad
        self.logger.debug(f"  Layer 1 (MAD): {inliers.sum()}/{N} points")

        if inliers.sum() == 0:
            return inliers

        # Layer 2: 深度连通域
        inliers_conn = self._filter_depth_connectivity(
            points_2d[inliers],
            depths[inliers],
            threshold=depth_conn_threshold
        )
        inliers[inliers] = inliers_conn
        self.logger.debug(f"  Layer 2 (Conn): {inliers.sum()}/{N} points")

        if inliers.sum() < 10:
            return inliers

        # Layer 3: 3D SOR
        inliers_sor = self._filter_sor_3d(
            points_3d[inliers],
            k=sor_k,
            std_ratio=sor_std_ratio
        )
        inliers[inliers] = inliers_sor
        self.logger.debug(f"  Layer 3 (SOR): {inliers.sum()}/{N} points")

        if inliers.sum() < 10:
            return inliers

        # Layer 4: 支撑平面剔除（RANSAC平面拟合）
        inliers_plane = self._filter_support_plane(
            points_3d[inliers],
            threshold=plane_threshold
        )
        inliers[inliers] = inliers_plane
        self.logger.debug(f"  Layer 4 (Plane): {inliers.sum()}/{N} points")

        return inliers

    def filter_outliers_3layer(
        self,
        points_2d: np.ndarray,
        depths: np.ndarray,
        points_3d: np.ndarray,
        mad_k: float = 3.0,
        depth_conn_threshold: float = 0.03,
        sor_k: int = 20,
        sor_std_ratio: float = 2.0
    ) -> np.ndarray:
        """3层离群点过滤（MAD + Connectivity + SOR，不含支撑平面）"""
        N = len(points_3d)
        if N == 0:
            return np.zeros(N, dtype=bool)

        inliers = np.ones(N, dtype=bool)

        # Layer 1: MAD
        inliers &= self._filter_depth_mad(depths, k=mad_k)
        self.logger.debug(f"  Layer 1 (MAD): {inliers.sum()}/{N} points")
        if inliers.sum() == 0:
            return inliers

        # Layer 2: Connectivity
        inliers_conn = self._filter_depth_connectivity(
            points_2d[inliers], depths[inliers], threshold=depth_conn_threshold
        )
        inliers[inliers] = inliers_conn
        self.logger.debug(f"  Layer 2 (Conn): {inliers.sum()}/{N} points")
        if inliers.sum() < 10:
            return inliers

        # Layer 3: SOR
        inliers_sor = self._filter_sor_3d(
            points_3d[inliers], k=sor_k, std_ratio=sor_std_ratio
        )
        inliers[inliers] = inliers_sor
        self.logger.debug(f"  Layer 3 (SOR): {inliers.sum()}/{N} points")

        return inliers

    def _filter_depth_mad(self, depths: np.ndarray, k: float = 3.0) -> np.ndarray:
        """
        Layer 1: 深度离群点过滤（保守版）

        宽度低估的主要问题之一是：物体真实边缘点在深度上偏离中值，
        却并不是异常点。对 bowl / cup / plate，使用 median-centered MAD
        会把这些宽度关键点删掉。

        因此这里不再围绕 median 做硬裁，而是只去掉分布两端的极少数极端值。
        """
        if len(depths) == 0:
            return np.zeros(0, dtype=bool)
        if len(depths) < 20:
            return np.ones(len(depths), dtype=bool)

        p005, p995 = np.percentile(depths, [0.5, 99.5])
        inliers = (depths >= p005) & (depths <= p995)

        # 安全回退：如果有效点太少，直接全保留。
        if inliers.sum() < max(10, int(0.8 * len(depths))):
            return np.ones(len(depths), dtype=bool)

        return inliers

    def _filter_depth_connectivity(
        self,
        points_2d: np.ndarray,
        depths: np.ndarray,
        threshold: float = 0.03
    ) -> np.ndarray:
        """
        Layer 2: 深度连通域过滤

        在 mask 采样点上构建 4-neighborhood 图：
        - 像素是图节点
        - 4 邻域内且深度差 < threshold 的点连边
        - 保留最大连通分量

        这比简单的 median-depth gating 更能保留宽度边缘点，
        尤其对 bowl / cup / plate 这类具有连续深度梯度的物体。
        """
        N = len(points_2d)
        if N < 2:
            return np.ones(N, dtype=bool)

        pts = np.round(points_2d).astype(np.int32)
        coord_to_idx = {(int(u), int(v)): i for i, (u, v) in enumerate(pts)}
        visited = np.zeros(N, dtype=bool)
        components = []
        neighbors4 = ((1, 0), (-1, 0), (0, 1), (0, -1))

        for start in range(N):
            if visited[start]:
                continue
            queue = [start]
            visited[start] = True
            comp = [start]

            while queue:
                cur = queue.pop()
                u, v = pts[cur]
                d_cur = depths[cur]
                for du, dv in neighbors4:
                    nb = coord_to_idx.get((int(u + du), int(v + dv)))
                    if nb is None or visited[nb]:
                        continue
                    if abs(float(depths[nb]) - float(d_cur)) >= threshold:
                        continue
                    visited[nb] = True
                    queue.append(nb)
                    comp.append(nb)

            components.append(comp)

        if not components:
            return np.ones(N, dtype=bool)

        best = max(components, key=len)
        keep = np.zeros(N, dtype=bool)
        keep[np.array(best, dtype=np.int32)] = True

        # 安全回退：如果最大连通分量太小，说明图过碎，回退到全保留
        if keep.sum() < max(10, int(0.2 * N)):
            self.logger.debug(
                f"  Layer 2 (Conn): largest component too small ({keep.sum()}/{N}), fallback keep-all"
            )
            return np.ones(N, dtype=bool)

        return keep

    def _filter_sor_3d(
        self,
        points_3d: np.ndarray,
        k: int = 20,
        std_ratio: float = 2.0
    ) -> np.ndarray:
        """
        Layer 3: Statistical Outlier Removal

        原始 mean + std_ratio * std 对稀疏边缘点过于不友好，
        很容易把真正撑 footprint 宽度的 rim / side-wall 点删掉。

        这里改成更保守的 hybrid threshold：
        - 经典 mean + std_ratio * std
        - 再和高分位阈值 max(p98, median + 3*MAD) 取更宽松者
        """
        from sklearn.neighbors import NearestNeighbors

        N = len(points_3d)
        if N < k:
            return np.ones(N, dtype=bool)

        k_actual = min(k + 1, N)
        nbrs = NearestNeighbors(n_neighbors=k_actual).fit(points_3d)
        distances, _ = nbrs.kneighbors(points_3d)
        mean_distances = distances[:, 1:].mean(axis=1)

        mean_dist = mean_distances.mean()
        std_dist = mean_distances.std()
        median_dist = np.median(mean_distances)
        mad_dist = np.median(np.abs(mean_distances - median_dist))
        p98 = np.percentile(mean_distances, 98)

        classic_thr = mean_dist + std_ratio * std_dist
        robust_thr = median_dist + max(3.0 * mad_dist, 1e-6)
        threshold = max(classic_thr, p98, robust_thr)
        inliers = mean_distances <= threshold

        # 安全回退：如果 SOR 仍然剔除太多点，则只去掉最极端的 1%
        if inliers.sum() < max(20, int(0.7 * N)):
            p99 = np.percentile(mean_distances, 99)
            inliers = mean_distances <= p99

        return inliers

    def _ransac_fit_plane(
        self,
        points_3d: np.ndarray,
        threshold: float = 0.01,
        iterations: int = 300
    ) -> Optional[Tuple[np.ndarray, float, float, float]]:
        """
        RANSAC 平面拟合。

        Args:
            points_3d: (N, 3) 3D点
            threshold: 内点距离阈值（米）
            iterations: RANSAC迭代次数

        Returns:
            (normal, d, inlier_ratio, residual_std) 或 None
            normal: (3,) 归一化法向量
            d: 平面方程 normal . x + d = 0
            inlier_ratio: 内点比例
            residual_std: 内点残差标准差（深度噪声估计）
        """
        N = len(points_3d)
        if N < 3:
            return None

        best_plane = None
        best_inlier_count = 0
        rng = np.random.default_rng(0)

        for _ in range(iterations):
            idx = rng.choice(N, size=3, replace=False)
            p1, p2, p3 = points_3d[idx]

            v1 = p2 - p1
            v2 = p3 - p1
            normal = np.cross(v1, v2)
            norm_len = np.linalg.norm(normal)
            if norm_len < 1e-8:
                continue
            normal = normal / norm_len

            d = -np.dot(normal, p1)
            distances = np.abs(points_3d @ normal + d)
            inlier_count = (distances < threshold).sum()

            if inlier_count > best_inlier_count:
                best_inlier_count = inlier_count
                best_plane = (normal, d)

        if best_plane is None:
            return None

        normal, d = best_plane
        distances = np.abs(points_3d @ normal + d)
        inlier_mask = distances < threshold
        inlier_ratio = inlier_mask.sum() / N
        residual_std = float(distances[inlier_mask].std()) if inlier_mask.sum() > 3 else 0.01
        return normal, d, inlier_ratio, residual_std

    def _filter_support_plane(
        self,
        points_3d: np.ndarray,
        threshold: float = 0.005,
        ransac_iterations: int = 200,
        min_plane_ratio: float = 0.3,
        margin: float = 0.002
    ) -> np.ndarray:
        """
        Layer 4: 支撑平面剔除（RANSAC平面拟合）

        检测主平面（如桌面），移除属于该平面的点，
        保留平面上方 margin 以上的点。

        Args:
            points_3d: (N, 3) 3D点
            threshold: RANSAC平面距离阈值（米）
            ransac_iterations: RANSAC迭代次数
            min_plane_ratio: 主平面最少包含点的比例（>此值才认为是支撑面）
            margin: 保留平面上方此距离以上的点（米）

        Returns:
            inliers: (N,) bool mask（保留的点）
        """
        N = len(points_3d)
        if N < 10:
            return np.ones(N, dtype=bool)

        best_plane = None
        best_inlier_count = 0
        rng = np.random.default_rng(0)

        for _ in range(ransac_iterations):
            # 随机采样3个点
            idx = rng.choice(N, size=3, replace=False)
            p1, p2, p3 = points_3d[idx]

            # 计算平面法向量
            v1 = p2 - p1
            v2 = p3 - p1
            normal = np.cross(v1, v2)
            norm_len = np.linalg.norm(normal)
            if norm_len < 1e-8:
                continue
            normal = normal / norm_len

            # 平面方程: normal . (x - p1) = 0
            d = -np.dot(normal, p1)

            # 计算所有点到平面的距离
            distances = np.abs(points_3d @ normal + d)
            plane_inliers = distances < threshold
            inlier_count = plane_inliers.sum()

            if inlier_count > best_inlier_count:
                best_inlier_count = inlier_count
                best_plane = (normal, d)

        if best_plane is None:
            return np.ones(N, dtype=bool)

        normal, d = best_plane
        plane_ratio = best_inlier_count / N

        if plane_ratio < min_plane_ratio:
            # 主平面包含点太少，不认为是支撑面
            self.logger.debug(
                f"  Plane ratio {plane_ratio:.2f} < {min_plane_ratio}, "
                f"skipping plane removal"
            )
            return np.ones(N, dtype=bool)

        # 计算有符号距离（正方向 = 平面上方）
        signed_distances = points_3d @ normal + d

        # 确保法向量指向"上方"（即大多数物体点在平面上方）
        # 如果大多数点在负侧，翻转法向量
        if np.median(signed_distances) < 0:
            signed_distances = -signed_distances

        # 保留平面上方 margin 以上的点
        keep = signed_distances > margin

        self.logger.debug(
            f"  Support plane: ratio={plane_ratio:.2f}, "
            f"removed={N - keep.sum()}/{N} points"
        )

        # 安全检查：如果剔除太多点（>80%），可能误判，保留所有点
        if keep.sum() < N * 0.2:
            self.logger.warning(
                f"  Plane removal would discard >80% points, skipping"
            )
            return np.ones(N, dtype=bool)

        return keep

    def estimate_table_normal(
        self,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        object_masks: Optional[List[np.ndarray]] = None,
        max_points: int = 5000,
        ransac_threshold: float = 0.02,
        ransac_iterations: int = 300,
        min_inlier_ratio: float = 0.3
    ) -> Optional[Tuple[np.ndarray, float, float, float]]:
        """
        从深度图估计桌面法向量（相机坐标系）。

        用 RANSAC 拟合非物体区域的深度点云到平面，得到桌面法向量。
        法向量约定：指向相机方向（n_cam[2] < 0）。

        Args:
            depth: (H, W) 米制深度图（校正后）
            intrinsics: (3, 3) 相机内参 K
            object_masks: 物体 mask 列表（排除区域），可选
            max_points: 最大采样点数
            ransac_threshold: RANSAC 距离阈值（米）
            ransac_iterations: RANSAC 迭代次数
            min_inlier_ratio: 最小内点比例门控

        Returns:
            (n_cam, d, inlier_ratio, depth_noise_sigma) 或 None
            n_cam: (3,) 归一化法向量（指向相机，n_cam[2] < 0）
            d: 平面方程 normal . x + d = 0
            inlier_ratio: RANSAC 内点比例
            depth_noise_sigma: 平面拟合残差 std（深度噪声估计）
        """
        H, W = depth.shape

        # 创建 table_mask：有效深度 AND NOT 任何物体
        valid_depth = (depth > 0.01) & (depth < 10.0)
        table_mask = valid_depth.copy()
        if object_masks is not None:
            for m in object_masks:
                if m is not None and m.shape == (H, W):
                    table_mask &= ~m.astype(bool)

        v_coords, u_coords = np.where(table_mask)
        if len(v_coords) < 100:
            self.logger.debug("  estimate_table_normal: too few table pixels")
            return None

        z_all = depth[v_coords, u_coords]

        # 主峰深度滤波（鲁棒化）：桌面像素深度集中在一个主带，sink 盆底/高物体
        # /墙面等会拉出长尾，把平面 RANSAC 带歪。先用 IQR 围绕主带裁掉长尾，
        # 让平面锁定在真正的桌面深度上。即使没传 object_masks 也能抗干扰。
        if len(z_all) >= 200:
            q25, q50, q75 = np.percentile(z_all, [25, 50, 75])
            iqr = max(q75 - q25, 1e-3)
            band = (z_all >= q25 - 1.5 * iqr) & (z_all <= q75 + 1.5 * iqr)
            if band.sum() >= 100:
                v_coords = v_coords[band]
                u_coords = u_coords[band]
                z_all = z_all[band]

        # 子采样
        if len(v_coords) > max_points:
            idx = np.linspace(
                0, len(v_coords) - 1, max_points, dtype=int,
            )
            v_coords = v_coords[idx]
            u_coords = u_coords[idx]
            z_all = z_all[idx]

        # 反投影到相机坐标系（不用 R,t）
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        z = z_all
        x = (u_coords - cx) * z / fx
        y = (v_coords - cy) * z / fy
        points_cam = np.column_stack([x, y, z])

        # RANSAC 平面拟合
        result = self._ransac_fit_plane(
            points_cam,
            threshold=ransac_threshold,
            iterations=ransac_iterations
        )
        if result is None:
            self.logger.debug("  estimate_table_normal: RANSAC failed")
            return None

        normal, d, inlier_ratio, residual_std = result

        if inlier_ratio < min_inlier_ratio:
            self.logger.debug(
                f"  estimate_table_normal: low inlier ratio {inlier_ratio:.2f} "
                f"< {min_inlier_ratio}"
            )
            return None

        # 确保法向量指向相机（n_cam[2] < 0）
        # 桌面在相机前方，法向量朝向相机意味着 z 分量为负
        if normal[2] > 0:
            normal = -normal
            d = -d

        return normal, d, inlier_ratio, residual_std

    def estimate_support_plane(
        self,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        support_mask: np.ndarray,
        max_points: int = 8000,
        ransac_threshold: float = 0.012,
        ransac_iterations: int = 500,
        min_inlier_ratio: float = 0.25,
    ) -> Optional[Tuple[np.ndarray, float, float, float]]:
        """从命名支撑面 mask 内拟合一个干净的支撑平面（相机坐标系）。

        与 estimate_table_normal 的区别：只在「真正的支撑面」像素内 RANSAC，
        而不是「全部非物体像素」。这样：
          - 凹陷（水池/盆）的盆底点、凸起（mask 边缘蹭到的物体）点会被 RANSAC
            自然当作 outlier 剔除，得到的是物体真正"坐"的那个平面。
          - 用作深度全局尺度锚定时，平面更可信。

        Args:
            depth: (H, W) 米制深度图。
            intrinsics: (3, 3) 相机内参 K。
            support_mask: (H, W) bool, 命名支撑面的分割 mask。
            ransac_threshold: 内点距离阈值（米），略大以容忍 DA3 噪声。
            min_inlier_ratio: 平面内点占采样点比例的下限门控。

        Returns:
            (n_cam, d, inlier_ratio, residual_std) 或 None。
            n_cam 指向相机（n_cam[2] < 0），与 estimate_table_normal 约定一致。
        """
        if support_mask is None:
            return None
        H, W = depth.shape
        mask = support_mask.astype(bool)
        if mask.shape != (H, W):
            return None

        valid = (depth > 0.01) & (depth < 10.0) & mask
        v_coords, u_coords = np.where(valid)
        if len(v_coords) < 100:
            self.logger.debug(
                f"  estimate_support_plane: too few support pixels ({len(v_coords)})"
            )
            return None

        if len(v_coords) > max_points:
            idx = np.linspace(
                0, len(v_coords) - 1, max_points, dtype=int,
            )
            v_coords, u_coords = v_coords[idx], u_coords[idx]

        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        z = depth[v_coords, u_coords]
        x = (u_coords - cx) * z / fx
        y = (v_coords - cy) * z / fy
        points_cam = np.column_stack([x, y, z])

        result = self._ransac_fit_plane(
            points_cam, threshold=ransac_threshold, iterations=ransac_iterations
        )
        if result is None:
            self.logger.debug("  estimate_support_plane: RANSAC failed")
            return None

        normal, d, inlier_ratio, residual_std = result
        if inlier_ratio < min_inlier_ratio:
            self.logger.debug(
                f"  estimate_support_plane: low inlier ratio {inlier_ratio:.2f} "
                f"< {min_inlier_ratio} (likely concave/cluttered surface)"
            )
            return None

        if normal[2] > 0:
            normal = -normal
            d = -d

        self.logger.info(
            f"  Support plane (named surface): n=[{normal[0]:.3f},{normal[1]:.3f},"
            f"{normal[2]:.3f}], inlier={inlier_ratio:.2f}, "
            f"residual={residual_std*100:.2f}cm, n_pts={len(points_cam)}"
        )
        return normal, d, inlier_ratio, residual_std

    def compute_gravity_rotation(self, table_normal: np.ndarray) -> np.ndarray:
        """
        从桌面法向量构造重力对齐旋转矩阵。

        将相机坐标系旋转到：z=竖直向上, x/y=水平面。

        Args:
            table_normal: (3,) 桌面法向量（指向相机，n[2] < 0）

        Returns:
            R_grav: (3, 3) 旋转矩阵，使得 R_grav @ point_cam 得到重力对齐坐标
        """
        # 法向量指向相机，取反得到"向上"（远离桌面、朝向天花板）
        z_grav = -table_normal
        z_grav = z_grav / np.linalg.norm(z_grav)

        # x_grav: 相机 x 轴投影到水平面
        e_x = np.array([1.0, 0.0, 0.0])
        x_grav = e_x - np.dot(e_x, z_grav) * z_grav
        x_norm = np.linalg.norm(x_grav)
        if x_norm < 1e-6:
            # 退化情况：z_grav 与 e_x 平行，用 e_y
            e_y = np.array([0.0, 1.0, 0.0])
            x_grav = e_y - np.dot(e_y, z_grav) * z_grav
            x_norm = np.linalg.norm(x_grav)
        x_grav = x_grav / x_norm

        # y_grav: 右手系
        y_grav = np.cross(z_grav, x_grav)

        return np.array([x_grav, y_grav, z_grav])  # (3, 3)

    def estimate_height_from_table(
        self,
        mask: np.ndarray,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        dilate_pixels: int = 15,
        min_table_pixels: int = 50,
        table_normal: Optional[np.ndarray] = None,
        depth_highres: Optional[np.ndarray] = None
    ) -> Optional[float]:
        """
        通过比较物体深度与周围桌面深度来估计物体高度

        原理：桌面在物体位置的插值深度 - 物体顶部深度 = z-buffer 突出量。
        真实高度 H = protrusion / |n_cam[2]|，其中 n_cam 是桌面法向量。

        推导：物体顶部 3D 位移 = H × n_cam（沿法向量），z-buffer 深度差 = H × |n_cam[2]|。
        当相机俯视 (n_cam=[0,0,-1])，|n_cam[2]|=1，H=protrusion（无修正）。
        当相机倾斜 θ 度，|n_cam[2]|=cos(θ)，H=protrusion/cos(θ)（倾斜修正）。

        配合多帧 median 使用（在调用方 estimate_multi_frame 中实现）。

        Args:
            mask: (H, W) bool, 物体mask
            depth: (H, W) float, 校正后深度图（米）
            intrinsics: (3, 3) 相机内参
            dilate_pixels: 膨胀像素数（用于采样周围桌面）
            min_table_pixels: 最少桌面采样点数
            table_normal: (3,) 桌面法向量（相机坐标系，指向相机），可选。
                          如果提供，用 |n[2]| 做倾斜修正；否则假设俯视（cos_tilt=1）。
            depth_highres: (Hh, Wh) float, 高分辨率校正深度图（如 504×504），可选。
                          如果提供，将 mask resize 到高分辨率进行 protrusion 计算，
                          利用更多像素采样降低深度噪声。

        Returns:
            height_m: 估计高度（米），或 None（如果无法估计）
        """
        # 如果有高分辨率深度，在高分辨率下计算 protrusion
        if depth_highres is not None:
            return self._estimate_height_highres(
                mask, depth_highres, intrinsics,
                dilate_pixels=dilate_pixels,
                min_table_pixels=min_table_pixels,
                table_normal=table_normal
            )

        mask = mask.astype(bool)
        H, W = mask.shape
        mask_uint8 = mask.astype(np.uint8)

        # 膨胀mask得到周围区域
        kernel = np.ones((dilate_pixels * 2 + 1, dilate_pixels * 2 + 1), np.uint8)
        dilated = cv2.dilate(mask_uint8, kernel, iterations=1).astype(bool)

        # 桌面环 = 膨胀区域 - 原始mask
        table_ring = dilated & (~mask)

        # 采样桌面深度
        table_depths = depth[table_ring]
        table_depths = table_depths[(table_depths > 0.01) & (table_depths < 10.0)]

        if len(table_depths) < min_table_pixels:
            self.logger.debug(f"  Table ring too small: {len(table_depths)} pixels")
            return None

        # 物体深度（取较小值 = 离相机更近 = 物体顶部）
        obj_depths = depth[mask]
        obj_depths = obj_depths[(obj_depths > 0.01) & (obj_depths < 10.0)]

        if len(obj_depths) < 10:
            return None

        # 桌面深度：用中位数（稳健）
        table_depth_median = np.median(table_depths)

        # 物体顶部深度：用较小的分位数（p10，物体最近的部分）
        obj_top_depth = np.percentile(obj_depths, 10)

        # 突出量 = 桌面深度 - 物体顶部深度
        protrusion = table_depth_median - obj_top_depth

        if protrusion <= 0:
            self.logger.debug(
                f"  Negative protrusion: table={table_depth_median:.4f}, "
                f"obj_top={obj_top_depth:.4f}"
            )
            return None

        # 噪声下限检查：用 table_ring 深度 IQR 估计噪声水平
        table_iqr = np.percentile(table_depths, 75) - np.percentile(table_depths, 25)
        noise_floor = table_iqr * 0.5
        if protrusion < noise_floor:
            self.logger.debug(
                f"  Protrusion below noise floor: protrusion={protrusion*100:.2f}cm, "
                f"noise_floor={noise_floor*100:.2f}cm (table_iqr={table_iqr*100:.2f}cm)"
            )
            return None

        # 倾斜修正：H = protrusion / cos_tilt
        # cos_tilt = |n_cam[2]| = |n_cam · [0,0,1]|
        if table_normal is not None:
            cos_tilt = abs(table_normal[2])
            cos_tilt = max(cos_tilt, 0.5)  # 安全下限，防止极端倾斜
        else:
            cos_tilt = 1.0  # 回退：假设俯视

        height = protrusion / cos_tilt

        self.logger.debug(
            f"  Table-relative height: table_d={table_depth_median:.4f}m, "
            f"obj_top={obj_top_depth:.4f}m, protrusion={protrusion*100:.2f}cm, "
            f"cos_tilt={cos_tilt:.3f}, height={height*100:.2f}cm"
        )

        return height

    def _estimate_height_highres(
        self,
        mask: np.ndarray,
        depth_highres: np.ndarray,
        intrinsics: np.ndarray,
        dilate_pixels: int = 15,
        min_table_pixels: int = 50,
        table_normal: Optional[np.ndarray] = None
    ) -> Optional[float]:
        """
        在高分辨率深度图（如 504×504）上估计高度。

        将 mask resize 到高分辨率，利用更多像素采样降低深度噪声。
        504² vs 256² ≈ 3.9x 更多像素 → std 降低约 2x。

        Args:
            mask: (H, W) bool, 原始分辨率物体 mask
            depth_highres: (Hh, Wh) float, 高分辨率校正深度图
            intrinsics: (3, 3) 相机内参（不用于 protrusion 计算，仅保持接口一致）
            dilate_pixels: 膨胀像素数
            min_table_pixels: 最少桌面采样点数
            table_normal: (3,) 桌面法向量

        Returns:
            height_m: 估计高度（米），或 None
        """
        Hh, Wh = depth_highres.shape
        H, W = mask.shape

        # Resize mask to highres using nearest-neighbor (preserve binary mask)
        mask_hr = cv2.resize(
            mask.astype(np.uint8), (Wh, Hh),
            interpolation=cv2.INTER_NEAREST
        ).astype(bool)

        # Scale dilate_pixels proportionally
        scale = Hh / H
        dilate_hr = max(1, int(round(dilate_pixels * scale)))

        # Dilate mask to get surrounding table ring
        kernel = np.ones((dilate_hr * 2 + 1, dilate_hr * 2 + 1), np.uint8)
        dilated = cv2.dilate(mask_hr.astype(np.uint8), kernel, iterations=1).astype(bool)
        table_ring = dilated & (~mask_hr.astype(bool))

        # Sample table depths
        table_depths = depth_highres[table_ring]
        table_depths = table_depths[(table_depths > 0.01) & (table_depths < 10.0)]

        if len(table_depths) < min_table_pixels:
            self.logger.debug(
                f"  [highres] Table ring too small: {len(table_depths)} pixels "
                f"(resolution {Wh}x{Hh})"
            )
            return None

        # Object depths (top = closest to camera = smallest depth)
        obj_depths = depth_highres[mask_hr]
        obj_depths = obj_depths[(obj_depths > 0.01) & (obj_depths < 10.0)]

        if len(obj_depths) < 10:
            return None

        table_depth_median = np.median(table_depths)
        obj_top_depth = np.percentile(obj_depths, 10)
        protrusion = table_depth_median - obj_top_depth

        if protrusion <= 0:
            self.logger.debug(
                f"  [highres] Negative protrusion: table={table_depth_median:.4f}, "
                f"obj_top={obj_top_depth:.4f}"
            )
            return None

        # 噪声下限检查
        table_iqr = np.percentile(table_depths, 75) - np.percentile(table_depths, 25)
        noise_floor = table_iqr * 0.5
        if protrusion < noise_floor:
            self.logger.debug(
                f"  [highres] Protrusion below noise floor: "
                f"protrusion={protrusion*100:.2f}cm, noise_floor={noise_floor*100:.2f}cm"
            )
            return None

        # Tilt correction
        if table_normal is not None:
            cos_tilt = abs(table_normal[2])
            cos_tilt = max(cos_tilt, 0.5)
        else:
            cos_tilt = 1.0

        height = protrusion / cos_tilt

        self.logger.debug(
            f"  [highres {Wh}x{Hh}] Table-relative height: "
            f"table_d={table_depth_median:.4f}m, obj_top={obj_top_depth:.4f}m, "
            f"protrusion={protrusion*100:.2f}cm, cos_tilt={cos_tilt:.3f}, "
            f"height={height*100:.2f}cm "
            f"(table_px={len(table_depths)}, obj_px={len(obj_depths)})"
        )

        return height

    def estimate_metrics(
        self,
        points_3d: np.ndarray,  # (N, 3) 过滤后的3D点
        use_obb: bool = False,
        gravity_rotation: Optional[np.ndarray] = None,
        depth_noise_sigma: Optional[float] = None,
        table_plane: Optional[Tuple[np.ndarray, float]] = None,
        object_name: str = "",
        representative_mask: Optional[np.ndarray] = None,
        intrinsics: Optional[np.ndarray] = None,
    ) -> ObjectMetrics:
        """
        估计物体3D度量

        Args:
            points_3d: 过滤后的3D点（world坐标系或相机坐标系）
            use_obb: 是否计算OBB
            gravity_rotation: (3, 3) 重力对齐旋转矩阵（可选）。
                              如果提供，先旋转点云到重力对齐坐标系再计算 L/W/H。
            depth_noise_sigma: 深度噪声估计（米），用于噪声感知 flatness 阈值
            table_plane: (normal, d) 桌面平面参数（相机坐标系），可选。
                         如果提供，H 用 plane-distance，L/W 投影到桌面。

        Returns:
            ObjectMetrics对象
        """
        if len(points_3d) < 10:
            self.logger.warning("Too few points for metric estimation")
            return ObjectMetrics(
                length=0.0, width=0.0, height=0.0,
                center=np.zeros(3),
                n_points_raw=0,
                n_points_filtered=len(points_3d),
                filtering_ratio=0.0,
                confidence=0.0
            )

        # 计算中心
        center = points_3d.mean(axis=0)

        # 如果有重力对齐旋转，先旋转点云
        if gravity_rotation is not None:
            points_aligned = (gravity_rotation @ points_3d.T).T
        else:
            points_aligned = points_3d

        # World-aligned度量（假设z是重力方向）
        # L/W: 2D PCA on XY plane (avoids AABB overestimate for rotated objects)
        # H: percentile on Z axis (gravity direction)
        #
        # If table_plane is available:
        #   H: plane-distance range (avoids 1/cos(tilt) noise amplification)
        #   L/W: project onto table plane then 2D PCA (true footprint)
        # 物体点云相对支撑平面的垂直 signed distance（仅当有 table_plane 时可算）。
        # 约定：正=平面上方（朝物体）。
        #   - 上方凸出量 h_above_plane：平面以上点 95 分位（凹陷面≈0）→ 用作凹陷面 H。
        #   - 下方凹陷量 h_below_plane：平面以下点的最深处（sink 盆深）→ basin_depth。
        h_above_plane = None
        h_below_plane = None
        if table_plane is not None:
            normal, d_plane = table_plane
            # Signed distance: positive = above table
            signed_dist = points_3d @ normal + d_plane
            # normal 指向相机 → 桌面上方物体 signed_dist < 0（离相机更近）
            if np.median(signed_dist) > 0:
                signed_dist = -signed_dist
            h_lo, h_hi = np.percentile(signed_dist, [5, 95])
            height = h_hi - h_lo
            # 上方凸出量：平面以上点的 95 分位（凹陷面接近 0）
            above = signed_dist[signed_dist > 0]
            h_above_plane = float(np.percentile(above, 95)) if len(above) > 0 else 0.0
            # 下方凹陷量（盆深）：取“盆底平台”而非单个最深角落。
            # sink 平面下方点呈双峰：浅区是盆壁斜坡，深区是平整盆底，盆底是一个
            # 紧密簇。用平面下方点深度的 90 分位代表盆底标高（避开最深 2~5% 的
            # DA3 纹理拉伸/分割溢出噪点，比 p2/p5 更稳健）。
            below = signed_dist[signed_dist < 0]
            h_below_plane = (
                float(np.percentile(np.abs(below), 90)) if len(below) > 0 else 0.0
            )

            # L/W: project points onto table plane, build 2D coords
            dist_to_plane = points_3d @ normal + d_plane
            points_on_plane = points_3d - dist_to_plane[:, None] * normal[None, :]
            u_axis, v_axis = self._make_plane_basis(normal)
            coords_2d = np.column_stack([
                points_on_plane @ u_axis,
                points_on_plane @ v_axis
            ])
            length, width = self._compute_lw_from_2d(coords_2d)
        else:
            length, width = self._compute_lw_2d_pca(points_aligned)
            z_min, z_max = np.percentile(points_aligned[:, 2], [5, 95])
            height = z_max - z_min

        # Spatial extent sanity: if any dim > 0.5m, try DBSCAN to isolate main cluster
        max_dim = max(length, width, height)
        if max_dim > 0.5 and len(points_aligned) > 100:
            try:
                from sklearn.cluster import DBSCAN
                clustering = DBSCAN(eps=0.02, min_samples=50).fit(points_aligned)
                labels = clustering.labels_
                unique_labels = set(labels) - {-1}
                if len(unique_labels) >= 1:
                    # Keep largest cluster
                    largest = max(unique_labels, key=lambda l: (labels == l).sum())
                    cluster_mask = labels == largest
                    n_before = len(points_aligned)
                    points_aligned = points_aligned[cluster_mask]
                    points_3d = points_3d[cluster_mask]
                    center = points_3d.mean(axis=0)

                    # Recompute metrics on cleaned cluster
                    if table_plane is not None:
                        normal, d_plane = table_plane
                        signed_dist = points_3d @ normal + d_plane
                        if np.median(signed_dist) > 0:
                            signed_dist = -signed_dist
                        h_lo, h_hi = np.percentile(signed_dist, [5, 95])
                        height = h_hi - h_lo
                        dist_to_plane = points_3d @ normal + d_plane
                        points_on_plane = points_3d - dist_to_plane[:, None] * normal[None, :]
                        u_axis, v_axis = self._make_plane_basis(normal)
                        coords_2d = np.column_stack([
                            points_on_plane @ u_axis,
                            points_on_plane @ v_axis
                        ])
                        length, width = self._compute_lw_from_2d(coords_2d)
                    else:
                        length, width = self._compute_lw_2d_pca(points_aligned)
                        z_min, z_max = np.percentile(points_aligned[:, 2], [5, 95])
                        height = z_max - z_min

                    self.logger.info(
                        f"    DBSCAN: {n_before} -> {len(points_aligned)} points "
                        f"(largest cluster), new L={length*100:.1f}cm W={width*100:.1f}cm"
                    )
            except Exception as e:
                self.logger.warning(f"    DBSCAN failed: {e}")

        # Flatness detection: shape-aware criterion
        if table_plane is not None:
            z_std = np.std(signed_dist)
        else:
            z_std = np.std(points_aligned[:, 2])

        aspect_ratio_h = height / max(length, width, 0.01)
        # Only cap H when object is genuinely thin (H < 5% of max extent) AND z_std is small
        is_flat = aspect_ratio_h < 0.05 and z_std < 0.01

        if is_flat:
            capped_h = max(2.0 * z_std, 0.002)
            if capped_h < height:
                self.logger.info(
                    f"    Flatness detected: z_std={z_std*100:.2f}cm, "
                    f"aspect_h={aspect_ratio_h:.3f}, "
                    f"H capped {height*100:.1f}cm -> {capped_h*100:.1f}cm"
                )
                height = capped_h

        # OBB（可选）
        obb_center, obb_extents, obb_rotation = None, None, None
        if use_obb:
            obb_center, obb_extents, obb_rotation = self._compute_obb(points_3d)

        # 置信度估计（基于点数）
        confidence = min(len(points_3d) / 500.0, 1.0)

        support_type = self._classify_support_type(object_name, length, width, height)

        # 凹陷/支撑面（sink/basin/台面）嵌在支撑面里、往下凹，"盆深"不是高度。
        # 高度以干净桌面平面为参照：H = 顶沿相对台面的上方凸出量（h_above_plane，
        # sink≈0），而盆体向下凹的量单独记到 basin_depth，不混进 H。
        basin_depth = None
        if support_type == "support_surface" and height > 0.03:
            if h_above_plane is not None:
                # 上方凸出量（夹紧到 [0, 2cm]，超出多半是边缘噪声/分割溢出）
                new_h = float(np.clip(h_above_plane, 0.0, 0.02))
            else:
                # 无平面信息时回退到一个保守小值（台面/边沿厚度量级）
                new_h = 0.005
            # 凹陷深度（仅记录平面下方的真实下凹量，几何值）
            if h_below_plane is not None and h_below_plane > 0.02:
                basin_depth = h_below_plane
            self.logger.info(
                f"    Concave/support surface '{object_name}': H {height*100:.1f}cm "
                f"-> {new_h*100:.2f}cm (above-plane); "
                f"basin_depth={'%.1fcm' % (basin_depth*100) if basin_depth else 'n/a'}"
            )
            height = new_h

        shape_family = self._default_shape_family(support_type, length, width, height)
        visible_extent = np.array([length, width, height], dtype=np.float32)
        metrics = ObjectMetrics(
            length=length,
            width=width,
            height=height,
            center=center,
            n_points_raw=len(points_3d),  # TODO: 传入原始点数
            n_points_filtered=len(points_3d),
            filtering_ratio=1.0,  # TODO: 计算实际过滤比例
            obb_center=obb_center,
            obb_extents=obb_extents,
            obb_rotation=obb_rotation,
            confidence=confidence,
            is_flat=is_flat,
            support_type=support_type,
            shape_family=shape_family,
            visible_extent=visible_extent,
            full_extent_source="visible",
            basin_depth=basin_depth,
        )

        if representative_mask is not None and intrinsics is not None:
            depth_mean = float(center[2]) if center[2] > 0.01 else 0.8
            metrics = self._maybe_apply_shape_prior(
                metrics=metrics,
                points_3d=points_3d,
                representative_mask=representative_mask,
                intrinsics=intrinsics,
                depth_mean=depth_mean,
                object_name=object_name,
                table_plane=table_plane,
            )

        return metrics

    def validate_2d_3d_consistency(
        self,
        metrics: ObjectMetrics,
        mask: np.ndarray,
        intrinsics: np.ndarray,
        depth_mean: float,
    ) -> float:
        """
        Validate 3D metric estimate against 2D mask observation.

        Computes expected 2D area from L*W*fx*fy/z^2 and compares
        with actual mask area. Returns consistency score [0, 1].

        Args:
            metrics: estimated ObjectMetrics
            mask: (H, W) bool segmentation mask
            intrinsics: (3, 3) camera K matrix
            depth_mean: mean depth of object in meters

        Returns:
            consistency: float in [0, 1], where 1 = perfect match
        """
        if metrics.length <= 0 or metrics.width <= 0 or depth_mean <= 0.01:
            return 0.0

        fx = intrinsics[0, 0]
        fy = intrinsics[1, 1]

        # Expected 2D area from 3D dimensions
        expected_area = (metrics.length * fx / depth_mean) * (metrics.width * fy / depth_mean)

        # Actual mask area
        actual_area = float(mask.sum())

        if actual_area < 1 or expected_area < 1:
            return 0.0

        # Ratio (clamped to avoid extreme values)
        ratio = expected_area / actual_area
        if ratio > 1:
            ratio = 1.0 / ratio

        consistency = max(0.0, min(1.0, ratio))

        self.logger.debug(
            f"    2D-3D consistency: expected_area={expected_area:.0f}px, "
            f"actual_area={actual_area:.0f}px, ratio={ratio:.2f}"
        )

        return consistency

    @staticmethod
    def _compute_lw_2d_pca(points_aligned: np.ndarray) -> Tuple[float, float]:
        """
        2D PCA on XY plane to compute (length, width), sorted large→small.

        AABB on XY is biased when objects are rotated (1.2-1.4x overestimate).
        2D PCA finds the principal axes in XY and measures extent along them,
        giving tighter L/W estimates.

        Works on any coordinate frame — for gravity-aligned points, XY is
        the horizontal plane; for camera-frame points, XY is the image plane.

        Args:
            points_aligned: (N, 3) points; only the first two columns (XY) are used

        Returns:
            (length, width) in meters, large→small
        """
        xy = points_aligned[:, :2]  # (N, 2)
        pca = PCA(n_components=2)
        pca.fit(xy)
        projected = pca.transform(xy)  # (N, 2)

        # Measure extent along each principal axis using [5, 95] percentile
        dims = []
        for axis in range(2):
            lo = np.percentile(projected[:, axis], 5)
            hi = np.percentile(projected[:, axis], 95)
            dims.append(hi - lo)

        # Sort large → small
        length = max(dims)
        width = min(dims)
        return length, width

    @staticmethod
    def _make_plane_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """构造平面上的两个正交基向量"""
        n = normal / np.linalg.norm(normal)
        # 选一个不平行于 n 的向量
        if abs(n[0]) < 0.9:
            t = np.array([1.0, 0.0, 0.0])
        else:
            t = np.array([0.0, 1.0, 0.0])
        u = t - np.dot(t, n) * n
        u = u / np.linalg.norm(u)
        v = np.cross(n, u)
        return u, v

    @staticmethod
    def _compute_lw_from_2d(coords_2d: np.ndarray) -> Tuple[float, float]:
        """2D PCA on arbitrary 2D coordinates to compute (length, width)."""
        pca = PCA(n_components=2)
        pca.fit(coords_2d)
        projected = pca.transform(coords_2d)
        dims = []
        for axis in range(2):
            lo, hi = np.percentile(projected[:, axis], [5, 95])
            dims.append(hi - lo)
        return max(dims), min(dims)

    @staticmethod
    def _make_obb_rotation_from_axes(axis_u: np.ndarray, axis_v: np.ndarray, axis_n: np.ndarray) -> np.ndarray:
        """Build a right-handed OBB rotation matrix from plane basis axes."""
        rotation = np.column_stack([
            axis_u / max(np.linalg.norm(axis_u), 1e-8),
            axis_v / max(np.linalg.norm(axis_v), 1e-8),
            axis_n / max(np.linalg.norm(axis_n), 1e-8),
        ])
        if np.linalg.det(rotation) < 0:
            rotation[:, 1] *= -1.0
        return rotation

    def _compute_projected_obb_mask_iou(
        self,
        center: np.ndarray,
        extents: np.ndarray,
        rotation: np.ndarray,
        mask: np.ndarray,
        intrinsics: np.ndarray,
        alignment_3d=None,
    ) -> float:
        # In the aligned path the OBB lives in base frame, so project base→pixel
        # using the similarity transform. Otherwise use direct camera-frame K projection.
        if alignment_3d is not None:
            projected = rasterize_projected_base_obb_mask(
                center, extents, rotation,
                alignment_3d.R_cb, alignment_3d.t_cb, alignment_3d.scale,
                intrinsics, mask.shape,
            )
        else:
            projected = rasterize_projected_obb_mask(center, extents, rotation, intrinsics, mask.shape)
        return mask_iou(projected, mask)

    def _score_obb_support(
        self,
        points_3d: np.ndarray,
        center: np.ndarray,
        extents: np.ndarray,
        rotation: np.ndarray,
        plane_normal: np.ndarray,
        plane_d: float,
    ) -> Tuple[float, float, float]:
        local = (points_3d - center) @ rotation
        half = 0.5 * extents
        lateral_margin = 0.05 * np.maximum(extents[:2], 1e-3) + 0.005
        vertical_margin = 0.05 * max(extents[2], 1e-3) + 0.005

        inside_xy = np.logical_and(
            np.abs(local[:, 0]) <= half[0] + lateral_margin[0],
            np.abs(local[:, 1]) <= half[1] + lateral_margin[1],
        )
        inside_xyz = np.logical_and(inside_xy, np.abs(local[:, 2]) <= half[2] + vertical_margin)
        support_ratio = float(inside_xyz.mean()) if len(points_3d) else 0.0
        footprint_ratio = float(inside_xy.mean()) if len(points_3d) else 0.0

        bottom_center = center + 0.5 * extents[2] * rotation[:, 2]
        bottom_dist = float(bottom_center @ plane_normal + plane_d)
        if np.median(points_3d @ plane_normal + plane_d) > 0:
            bottom_dist = -bottom_dist
        return support_ratio, footprint_ratio, bottom_dist

    def _maybe_refine_tabletop_obb(
        self,
        metrics: ObjectMetrics,
        points_3d: np.ndarray,
        mask: np.ndarray,
        intrinsics: np.ndarray,
        table_plane: Optional[Tuple[np.ndarray, float]],
        object_name: str,
        alignment_3d=None,
    ) -> ObjectMetrics:
        metrics.refinement_attempted = True
        metrics.refinement_stage1_attempted = True
        metrics.refinement_source = metrics.refinement_source or "raw"

        # In the aligned base-frame path `table_plane` (camera frame) is intentionally
        # not supplied (issues.md §13.2). The robot base frame has +Z up, so the
        # support plane normal is [0,0,1]; derive the plane offset from the object's
        # own point cloud (table sits at the bottom of the support points). This lets
        # refinement actually run in the aligned path instead of always bailing out
        # with `obb_refine_scene_unstable`.
        if table_plane is None and alignment_3d is not None and len(points_3d) >= 80:
            z_vals = points_3d[:, 2]
            z_table = float(np.percentile(z_vals, 5))  # bottom of the support points
            table_plane = (np.array([0.0, 0.0, 1.0], dtype=np.float64), -z_table)
            self._set_refinement_diag(metrics, "stage1_base_plane_z", z_table)

        if table_plane is None:
            metrics.quality_flags.add("obb_refine_scene_unstable")
            self._append_refinement_reason(metrics, "obb_refine_scene_unstable")
            self._set_refinement_diag(metrics, "stage1_table_plane_available", False)
            return metrics
        if metrics.obb_center is None or metrics.obb_extents is None or metrics.obb_rotation is None:
            metrics.quality_flags.add("obb_refine_no_seed")
            self._append_refinement_reason(metrics, "obb_refine_no_seed")
            return metrics
        if mask is None or int(mask.sum()) < 150:
            metrics.quality_flags.add("obb_refine_low_mask_support")
            self._append_refinement_reason(metrics, "obb_refine_low_mask_support")
            self._set_refinement_diag(metrics, "stage1_mask_pixels", int(mask.sum()) if mask is not None else 0)
            return metrics
        if len(points_3d) < 80:
            metrics.quality_flags.add("obb_refine_too_few_points")
            self._append_refinement_reason(metrics, "obb_refine_too_few_points")
            self._set_refinement_diag(metrics, "stage1_points_3d", int(len(points_3d)))
            return metrics

        name = (object_name or "").lower()
        if metrics.support_type == "support_surface" or "table" in name:
            metrics.quality_flags.add("obb_refine_skipped_support_surface")
            self._append_refinement_reason(metrics, "obb_refine_skipped_support_surface")
            return metrics

        plane_normal, plane_d = table_plane
        plane_normal = plane_normal / max(np.linalg.norm(plane_normal), 1e-8)
        signed = points_3d @ plane_normal + plane_d
        if np.median(signed) > 0:
            plane_normal = -plane_normal
            plane_d = -plane_d
            signed = -signed

        u_axis, v_axis = self._make_plane_basis(plane_normal)
        points_on_plane = points_3d - signed[:, None] * plane_normal[None, :]
        coords_2d = np.column_stack([points_on_plane @ u_axis, points_on_plane @ v_axis])
        seed_center = np.asarray(metrics.obb_center, dtype=np.float32)
        seed_extents = np.asarray(metrics.obb_extents, dtype=np.float32)
        seed_rotation = np.asarray(metrics.obb_rotation, dtype=np.float32)
        seed_height = float(max(seed_extents[2], metrics.height, 0.005))

        axis0 = seed_rotation[:, 0]
        axis0 = axis0 - np.dot(axis0, plane_normal) * plane_normal
        if np.linalg.norm(axis0) < 1e-6:
            axis0 = u_axis.copy()
        axis0 = axis0 / max(np.linalg.norm(axis0), 1e-8)
        axis1 = np.cross(plane_normal, axis0)
        axis1 = axis1 / max(np.linalg.norm(axis1), 1e-8)
        yaw_seed = float(np.arctan2(np.dot(axis0, v_axis), np.dot(axis0, u_axis)))

        seed_proj_center = np.array([
            np.dot(seed_center, u_axis),
            np.dot(seed_center, v_axis),
        ], dtype=np.float32)
        center_steps = [0.0, 0.15, -0.15, 0.3, -0.3]
        yaw_steps_deg = [0.0, -12.0, -6.0, 6.0, 12.0]
        scale_steps = [0.85, 0.95, 1.0, 1.08, 1.16]

        seed_mask_iou = self._compute_projected_obb_mask_iou(
            seed_center, seed_extents, seed_rotation, mask, intrinsics, alignment_3d=alignment_3d
        )
        seed_support_ratio, seed_footprint_ratio, seed_bottom_dist = self._score_obb_support(
            points_3d, seed_center, seed_extents, seed_rotation, plane_normal, plane_d
        )
        metrics.refinement_seed_obb_center = seed_center.copy()
        metrics.refinement_seed_obb_extents = seed_extents.copy()
        metrics.refinement_seed_obb_rotation = seed_rotation.copy()
        metrics.refinement_pre_mask_iou = seed_mask_iou
        metrics.refinement_pre_support_ratio = seed_support_ratio
        self._set_refinement_diag(metrics, "stage1_seed_mask_iou", float(seed_mask_iou))
        self._set_refinement_diag(metrics, "stage1_seed_support_ratio", float(seed_support_ratio))
        self._set_refinement_diag(metrics, "stage1_seed_footprint_ratio", float(seed_footprint_ratio))
        self._set_refinement_diag(metrics, "stage1_seed_bottom_dist", float(seed_bottom_dist))

        xy_std = np.std(coords_2d, axis=0)
        center_step_u = max(seed_extents[0] * 0.1, xy_std[0] * 0.15, 0.004)
        center_step_v = max(seed_extents[1] * 0.1, xy_std[1] * 0.15, 0.004)

        best = None
        seed_extent_xy = np.maximum(seed_extents[:2], 0.01)
        z_low, z_high = np.percentile(signed, [5, 95])
        center_plane_height = 0.5 * (z_low + z_high)

        for du_scale in center_steps:
            for dv_scale in center_steps:
                candidate_center_2d = seed_proj_center + np.array([
                    du_scale * center_step_u,
                    dv_scale * center_step_v,
                ], dtype=np.float32)
                for yaw_deg in yaw_steps_deg:
                    yaw = yaw_seed + np.deg2rad(yaw_deg)
                    dir_u = np.cos(yaw) * u_axis + np.sin(yaw) * v_axis
                    dir_v = -np.sin(yaw) * u_axis + np.cos(yaw) * v_axis
                    rotation = self._make_obb_rotation_from_axes(dir_u, dir_v, plane_normal)
                    for su in scale_steps:
                        for sv in scale_steps:
                            extent_xy = np.array([
                                max(0.01, seed_extent_xy[0] * su),
                                max(0.01, seed_extent_xy[1] * sv),
                            ], dtype=np.float32)
                            center = (
                                candidate_center_2d[0] * u_axis
                                + candidate_center_2d[1] * v_axis
                                + center_plane_height * plane_normal
                                - plane_d * plane_normal
                            )
                            extents = np.array([extent_xy[0], extent_xy[1], seed_height], dtype=np.float32)
                            support_ratio, footprint_ratio, bottom_dist = self._score_obb_support(
                                points_3d, center, extents, rotation, plane_normal, plane_d
                            )
                            if bottom_dist < -0.02 or bottom_dist > 0.06:
                                continue
                            mask_iou = self._compute_projected_obb_mask_iou(center, extents, rotation, mask, intrinsics, alignment_3d=alignment_3d)
                            center_shift = float(np.linalg.norm(center - seed_center))
                            yaw_shift = abs(yaw - yaw_seed)
                            extent_shift = np.linalg.norm((extent_xy - seed_extent_xy) / np.maximum(seed_extent_xy, 1e-3))
                            prior_penalty = (
                                center_shift / max(seed_extents.max(), 1e-3)
                                + 0.5 * yaw_shift
                                + 0.3 * extent_shift
                            )
                            support_term = 0.7 * support_ratio + 0.3 * footprint_ratio
                            bottom_penalty = abs(bottom_dist) / 0.02
                            score = 1.5 * mask_iou + 1.2 * support_term - 0.25 * prior_penalty - 0.1 * bottom_penalty
                            candidate = {
                                "score": score,
                                "center": center,
                                "extents": extents,
                                "rotation": rotation,
                                "mask_iou": mask_iou,
                                "support_ratio": support_ratio,
                                "center_shift": center_shift,
                            }
                            if best is None or candidate["score"] > best["score"]:
                                best = candidate

        if best is None:
            metrics.quality_flags.add("obb_refine_no_candidate")
            self._append_refinement_reason(metrics, "obb_refine_no_candidate")
            return metrics

        self._set_refinement_diag(metrics, "stage1_best_score", float(best["score"]))
        self._set_refinement_diag(metrics, "stage1_best_mask_iou", float(best["mask_iou"]))
        self._set_refinement_diag(metrics, "stage1_best_support_ratio", float(best["support_ratio"]))

        mask_gain = best["mask_iou"] - seed_mask_iou
        support_gain = best["support_ratio"] - seed_support_ratio
        self._set_refinement_diag(metrics, "stage1_mask_gain", float(mask_gain))
        self._set_refinement_diag(metrics, "stage1_support_gain", float(support_gain))
        if mask_gain < 0.02 and support_gain < 0.05:
            metrics.refinement_post_mask_iou = best["mask_iou"]
            metrics.refinement_post_support_ratio = best["support_ratio"]
            metrics.refinement_center_shift = best["center_shift"]
            metrics.quality_flags.add("obb_refine_no_gain")
            self._append_refinement_reason(metrics, "obb_refine_no_gain")
            return metrics

        metrics.obb_center = best["center"]
        metrics.obb_extents = best["extents"]
        metrics.obb_rotation = best["rotation"]
        metrics.length = float(max(best["extents"][0], best["extents"][1]))
        metrics.width = float(min(best["extents"][0], best["extents"][1]))
        metrics.refinement_applied = True
        metrics.refinement_stage1_applied = True
        metrics.refinement_source = "stage1"
        metrics.refinement_post_mask_iou = best["mask_iou"]
        metrics.refinement_post_support_ratio = best["support_ratio"]
        metrics.refinement_center_shift = best["center_shift"]
        metrics.quality_flags.add("obb_refine_applied")
        return metrics

    @staticmethod
    def _classify_support_type(object_name: str, length: float, width: float, height: float) -> str:
        name = (object_name or "").lower()
        # Concave features embedded in the support surface (sink basin, drop-in
        # tub) or the support surface itself (counter/table). These should NOT
        # report a "height" equal to their basin depth — they are part of the
        # scene's support, not free objects resting on it.
        embedded_surface_keywords = {
            "sink", "basin", "countertop", "counter", "worktop",
            "tabletop", "table", "stovetop", "cooktop", "desk",
        }
        hollow_keywords = {
            "bowl", "cup", "mug", "jar", "glass", "plate", "pan",
            "pot", "colander", "tray", "vase", "bucket", "tumbler"
        }
        deformable_keywords = {"bag", "cloth", "towel", "napkin", "sponge", "paper"}
        if any(kw in name for kw in embedded_surface_keywords):
            return "support_surface"
        if any(kw in name for kw in hollow_keywords):
            return "hollow_container"
        if any(kw in name for kw in deformable_keywords):
            return "deformable"
        if max(length, width, height) > 0 and height / max(length, width, 1e-6) < 0.08:
            return "support_surface"
        return "freestanding_rigid"

    @staticmethod
    def _default_shape_family(support_type: str, length: float, width: float, height: float) -> str:
        if support_type == "hollow_container":
            return "cylinder"
        if max(length, width, height) > 0 and height / max(length, width, 1e-6) < 0.06:
            return "thin_planar"
        return "generic"

    @staticmethod
    def _mask_short_side_pixels(mask: np.ndarray) -> float:
        ys, xs = np.where(mask.astype(bool))
        if len(xs) == 0:
            return 0.0
        return float(min(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))

    @staticmethod
    def _width_underestimate_score(
        length: float,
        width: float,
        height: float,
        n_points: int,
        mask: Optional[np.ndarray] = None,
        intrinsics: Optional[np.ndarray] = None,
        depth_mean: Optional[float] = None,
        support_type: str = "unknown",
        object_name: str = "",
    ) -> Tuple[float, Dict[str, bool]]:
        flags = {
            "width_likely_underestimated": False,
            "width_low_observability": False,
            "width_below_2d_floor": False,
            "width_category_ratio_implausible": False,
        }
        score = 0.0
        major = max(length, width, 1e-6)
        minor = min(length, width)
        lw_ratio = major / max(minor, 1e-6)
        flat_ratio = height / major

        if lw_ratio > 1.8 and flat_ratio < 0.55:
            score += 1.0
        if lw_ratio > 2.3 and flat_ratio < 0.35:
            score += 1.0
        if n_points < 120:
            flags["width_low_observability"] = True
            score += 0.5

        weak_prior = support_type == "hollow_container" or any(
            kw in (object_name or "").lower()
            for kw in ("bowl", "cup", "mug", "plate", "pan", "tray", "colander", "glass", "jar")
        )
        if weak_prior and lw_ratio > 1.45:
            flags["width_category_ratio_implausible"] = True
            score += 0.75

        if (
            mask is not None and intrinsics is not None and depth_mean is not None
            and depth_mean > 0.05 and minor > 0
        ):
            fx = float(intrinsics[0, 0])
            fy = float(intrinsics[1, 1])
            focal = max(0.5 * (fx + fy), 1e-6)
            short_px = MetricEstimator._mask_short_side_pixels(mask)
            if short_px > 1:
                conservative_floor = 0.6 * short_px * depth_mean / focal
                if minor < conservative_floor * 0.9:
                    flags["width_below_2d_floor"] = True
                    score += 1.0

        if score >= 1.5:
            flags["width_likely_underestimated"] = True
        return score, flags

    def _maybe_apply_shape_prior(
        self,
        metrics: ObjectMetrics,
        points_3d: np.ndarray,
        representative_mask: Optional[np.ndarray],
        intrinsics: np.ndarray,
        depth_mean: float,
        object_name: str,
        table_plane: Optional[Tuple[np.ndarray, float]] = None,
    ) -> ObjectMetrics:
        if representative_mask is None or representative_mask.sum() == 0 or len(points_3d) < 50:
            return metrics

        support_type = metrics.support_type or "unknown"
        suspicious_score, suspicious_flags = self._width_underestimate_score(
            metrics.length,
            metrics.width,
            metrics.height,
            metrics.n_points_filtered,
            mask=representative_mask,
            intrinsics=intrinsics,
            depth_mean=depth_mean,
            support_type=support_type,
            object_name=object_name,
        )
        for flag, enabled in suspicious_flags.items():
            if enabled:
                metrics.quality_flags.add(flag)

        weak_prior_allowed = support_type == "hollow_container" or any(
            kw in (object_name or "").lower()
            for kw in ("bowl", "cup", "mug", "jar", "glass", "plate", "pan", "tray", "colander")
        )
        if not weak_prior_allowed or suspicious_score < 1.5:
            return metrics

        fit = dispatch_shape_fitter(
            support_type=support_type,
            object_name=object_name,
            points_3d=points_3d,
            mask_2d=representative_mask,
            intrinsics=intrinsics,
            table_plane=table_plane,
        )
        if fit is None:
            return metrics

        baseline_consistency = self.validate_2d_3d_consistency(metrics, representative_mask, intrinsics, depth_mean)
        candidate = ObjectMetrics(
            length=max(fit.length, fit.width),
            width=min(fit.length, fit.width),
            height=fit.height,
            center=metrics.center.copy(),
            n_points_raw=metrics.n_points_raw,
            n_points_filtered=metrics.n_points_filtered,
            filtering_ratio=metrics.filtering_ratio,
            obb_center=metrics.obb_center,
            obb_extents=metrics.obb_extents,
            obb_rotation=metrics.obb_rotation,
            confidence=metrics.confidence,
            consistency_2d3d=metrics.consistency_2d3d,
            is_flat=metrics.is_flat,
            protrusion_height=metrics.protrusion_height,
            support_type=support_type,
            shape_family=fit.shape_family,
            visible_extent=None if metrics.visible_extent is None else metrics.visible_extent.copy(),
            full_extent_source=metrics.full_extent_source,
            quality_flags=set(metrics.quality_flags),
            shape_fit_iou=fit.fit_iou,
            shape_fit_residual=fit.fit_residual,
            refinement_attempted=metrics.refinement_attempted,
            refinement_applied=metrics.refinement_applied,
            refinement_stage1_attempted=metrics.refinement_stage1_attempted,
            refinement_stage1_applied=metrics.refinement_stage1_applied,
            refinement_stage2_attempted=metrics.refinement_stage2_attempted,
            refinement_stage2_applied=metrics.refinement_stage2_applied,
            refinement_source=metrics.refinement_source,
            refinement_pre_mask_iou=metrics.refinement_pre_mask_iou,
            refinement_post_mask_iou=metrics.refinement_post_mask_iou,
            refinement_pre_support_ratio=metrics.refinement_pre_support_ratio,
            refinement_post_support_ratio=metrics.refinement_post_support_ratio,
            refinement_center_shift=metrics.refinement_center_shift,
            refinement_seed_obb_center=None if metrics.refinement_seed_obb_center is None else metrics.refinement_seed_obb_center.copy(),
            refinement_seed_obb_extents=None if metrics.refinement_seed_obb_extents is None else metrics.refinement_seed_obb_extents.copy(),
            refinement_seed_obb_rotation=None if metrics.refinement_seed_obb_rotation is None else metrics.refinement_seed_obb_rotation.copy(),
            refinement_reject_reason=metrics.refinement_reject_reason,
            refinement_reject_reasons=list(metrics.refinement_reject_reasons),
            refinement_diagnostics=dict(metrics.refinement_diagnostics),
            trajectory_refinement_window=None if metrics.trajectory_refinement_window is None else list(metrics.trajectory_refinement_window),
            trajectory_valid_mask=None if metrics.trajectory_valid_mask is None else metrics.trajectory_valid_mask.copy(),
            trajectory_observed_centers=None if metrics.trajectory_observed_centers is None else metrics.trajectory_observed_centers.copy(),
            trajectory_smoothed_centers=None if metrics.trajectory_smoothed_centers is None else metrics.trajectory_smoothed_centers.copy(),
            trajectory_relative_positions_to_eef=None if metrics.trajectory_relative_positions_to_eef is None else metrics.trajectory_relative_positions_to_eef.copy(),
            trajectory_confidence=None if metrics.trajectory_confidence is None else metrics.trajectory_confidence.copy(),
        )
        candidate_consistency = self.validate_2d_3d_consistency(candidate, representative_mask, intrinsics, depth_mean)

        width_gain = candidate.width / max(metrics.width, 1e-6)
        physically_reasonable = max(candidate.length, candidate.width, candidate.height) < 1.0
        accepted = (
            width_gain > 1.1 and
            fit.fit_iou >= 0.35 and
            fit.fit_residual <= 0.04 and
            physically_reasonable and
            candidate_consistency + 0.02 >= baseline_consistency
        )

        if not accepted:
            metrics.shape_fit_iou = max(metrics.shape_fit_iou, fit.fit_iou)
            metrics.shape_fit_residual = fit.fit_residual
            metrics.quality_flags.add("width_shape_prior_rejected")
            return metrics

        candidate.full_extent_source = "shape_prior"
        candidate.consistency_2d3d = candidate_consistency
        candidate.quality_flags.add("width_shape_prior_applied")
        return candidate

    def _compute_obb(self, points_3d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        计算OBB（Oriented Bounding Box）

        使用PCA找主轴方向

        Returns:
            center: (3,)
            extents: (3,) 三个主轴长度
            rotation: (3, 3) 旋转矩阵
        """
        # PCA
        pca = PCA(n_components=3)
        pca.fit(points_3d)

        # 主轴方向
        rotation = pca.components_.T  # (3, 3)

        # 投影到主轴
        points_pca = (points_3d - points_3d.mean(axis=0)) @ rotation

        # 各轴范围
        extents = (points_pca.max(axis=0) - points_pca.min(axis=0))

        center = points_3d.mean(axis=0)

        return center, extents, rotation

    def compute_3d_bbox_with_plane_fitting(
        self,
        mask: np.ndarray,
        depth_corrected: np.ndarray,
        intrinsics: np.ndarray,
        erosion_iter: int = 2,
        r2_threshold: float = 0.85
    ) -> Optional[Dict]:
        """
        计算3D bbox，使用平面拟合来改进深度（厚度）估计

        对于平面物体（如布、桌面），相机倾斜会导致深度范围远大于实际厚度。
        通过拟合平面 depth = a*x + b*y + c，用残差范围估计真实厚度。

        Args:
            mask: (H, W) bool, 物体mask
            depth_corrected: (H, W) float, 校正后的深度图（米）
            intrinsics: (3, 3) 相机内参
            erosion_iter: erosion迭代次数，去除边缘噪声
            r2_threshold: R²阈值，高于此值认为是平面物体

        Returns:
            dict: 3D bbox信息，包含：
                - center_3d: {x, y, z} 中心位置
                - dimensions: {width, height, depth} 尺寸（米）
                - dimensions_cm: {width, height, depth} 尺寸（厘米）
                - bbox_3d: {x_min, x_max, y_min, y_max, z_min, z_max}
                - plane_fitting: {r_squared, is_planar, method, residual_std, original_depth_range}
                - num_points: 有效点数
            或 None（如果点数不足）
        """
        H, W = mask.shape
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]

        # Erosion去除边缘噪声（DA深度在边缘不准确）
        kernel = np.ones((3, 3), np.uint8)
        eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=erosion_iter)
        interior_mask = eroded.astype(bool)

        if interior_mask.sum() < 100:
            interior_mask = mask  # fallback到原始mask

        # 获取内部像素的深度
        ys, xs = np.where(interior_mask)
        depths = depth_corrected[ys, xs]

        # 过滤有效深度
        valid = (depths > 0.1) & (depths < 2.0)
        if valid.sum() < 50:
            return None

        xs_valid = xs[valid]
        ys_valid = ys[valid]
        depths_valid = depths[valid]

        # 平面拟合: depth = a*x + b*y + c
        A = np.column_stack([xs_valid, ys_valid, np.ones(len(xs_valid))])
        params, _, _, _ = np.linalg.lstsq(A, depths_valid, rcond=None)
        depths_pred = params[0] * xs_valid + params[1] * ys_valid + params[2]
        residuals = depths_valid - depths_pred

        # 计算R²（平面度）
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((depths_valid - depths_valid.mean()) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        # 反投影到3D（相机坐标系）
        X = (xs_valid - cx) * depths_valid / fx
        Y = (ys_valid - cy) * depths_valid / fy
        Z = depths_valid

        # 计算XY维度（2D PCA on XY plane, avoids AABB overestimate for rotated objects）
        pts_cam = np.column_stack([X, Y, Z])
        width, height = self._compute_lw_2d_pca(pts_cam)

        # AABB bounds still needed for center and bbox_3d (spatial position, not dimension)
        x_min, x_max = float(X.min()), float(X.max())
        y_min, y_max = float(Y.min()), float(Y.max())

        # 计算Z维度（根据平面度决定方法）
        if r_squared > r2_threshold:
            # 平面物体：用残差范围作为厚度
            # 使用5-95 percentile减少异常值影响
            residual_range = np.percentile(residuals, 95) - np.percentile(residuals, 5)
            depth_dim = residual_range
            method = "plane_residual"
        else:
            # 3D物体：用原始深度范围的5-95 percentile
            depth_dim = np.percentile(depths_valid, 95) - np.percentile(depths_valid, 5)
            method = "depth_range"

        z_min, z_max = Z.min(), Z.max()
        center_z = (z_min + z_max) / 2

        return {
            'center_3d': {
                'x': float((x_min + x_max) / 2),
                'y': float((y_min + y_max) / 2),
                'z': float(center_z)
            },
            'dimensions': {
                'width': float(width),
                'height': float(height),
                'depth': float(depth_dim)
            },
            'dimensions_cm': {
                'width': float(width * 100),
                'height': float(height * 100),
                'depth': float(depth_dim * 100)
            },
            'bbox_3d': {
                'x_min': float(x_min), 'x_max': float(x_max),
                'y_min': float(y_min), 'y_max': float(y_max),
                'z_min': float(z_min), 'z_max': float(z_max)
            },
            'plane_fitting': {
                'r_squared': float(r_squared),
                'is_planar': bool(r_squared > r2_threshold),
                'method': method,
                'residual_std': float(residuals.std()),
                'original_depth_range': float((z_max - z_min) * 100)
            },
            'num_points': int(valid.sum())
        }

    def estimate_single_frame(
        self,
        mask: np.ndarray,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        rotation: Optional[np.ndarray] = None,
        translation: Optional[np.ndarray] = None,
        use_obb: bool = False,
        enable_filtering: bool = True,
        table_normal: Optional[np.ndarray] = None,
        gravity_rotation: Optional[np.ndarray] = None,
        depth_highres: Optional[np.ndarray] = None,
        depth_noise_sigma: Optional[float] = None,
        table_plane: Optional[Tuple[np.ndarray, float]] = None,
        object_name: str = "",
        alignment_3d=None,  # Alignment3DResult: similarity transform cam→base
    ) -> ObjectMetrics:
        """
        估计单帧物体度量（完整pipeline）

        Args:
            mask: 物体mask (H, W)
            depth: 深度图 (H, W)
            intrinsics: 相机内参
            rotation: 相机旋转（可选）
            translation: 相机平移（可选）
            use_obb: 是否计算OBB
            enable_filtering: 是否启用4层过滤
            table_normal: (3,) 桌面法向量（相机坐标系），用于 H 倾斜修正
            gravity_rotation: (3, 3) 重力对齐旋转矩阵，用于 L/W 对齐
            depth_highres: (Hh, Wh) 高分辨率校正深度图，用于高度估计
            alignment_3d: Alignment3DResult, if provided uses similarity transform
                         instead of R/t for backprojection.

        Returns:
            ObjectMetrics对象
        """
        # Step 1: 反投影到3D
        mask = mask.astype(bool)
        # 如果有 gravity_rotation，在相机坐标系下工作（不用 R,t）
        if gravity_rotation is not None:
            points_3d = self.backproject_to_3d(mask, depth, intrinsics)
        elif alignment_3d is not None:
            points_3d = self.backproject_to_3d(
                mask, depth, intrinsics, alignment_3d=alignment_3d
            )
        else:
            points_3d = self.backproject_to_3d(mask, depth, intrinsics, rotation, translation)
        n_raw = len(points_3d)

        if n_raw == 0:
            self.logger.warning("No valid 3D points from backprojection")
            return ObjectMetrics(
                length=0.0, width=0.0, height=0.0,
                center=np.zeros(3),
                n_points_raw=0,
                n_points_filtered=0,
                filtering_ratio=0.0,
                confidence=0.0
            )

        # Step 2: 3层过滤（MAD + Connectivity + SOR，不含支撑平面）
        if enable_filtering and n_raw > 10:
            v_coords, u_coords = np.where(mask)
            points_2d = np.column_stack([u_coords, v_coords])
            depths = depth[v_coords, u_coords]

            inliers = self.filter_outliers_3layer(
                points_2d, depths, points_3d
            )

            points_3d_filtered = points_3d[inliers]
            filtering_ratio = inliers.sum() / n_raw

            self.logger.info(f"  Filtered: {inliers.sum()}/{n_raw} points ({filtering_ratio*100:.1f}%)")
        else:
            points_3d_filtered = points_3d
            filtering_ratio = 1.0

        # 坐标系一致性修正：table_plane 是在【相机坐标系】拟合的 (n_cam, d)，
        # 但当 alignment_3d 提供时 points_3d 已变换到【base 坐标系】。两者直接
        # 点乘会算出错误的 signed distance（曾导致 sink basin_depth 报 ~54cm）。
        # 把平面同步变换到 base 坐标系：x_cam = (1/s) R^T (x_base - t)，代入
        # n·x_cam + d = 0 得 base 系平面 (R n)·x_base + (s d - (R n)·t) = 0。
        table_plane_for_metrics = table_plane
        if table_plane is not None and alignment_3d is not None and gravity_rotation is None:
            n_cam, d_cam = table_plane
            R_cb = alignment_3d.R_cb
            t_cb = alignment_3d.t_cb
            s = float(alignment_3d.scale)
            n_base = R_cb @ n_cam
            nb_norm = np.linalg.norm(n_base)
            if nb_norm > 1e-9 and s > 1e-9:
                n_base = n_base / nb_norm
                # 由 n_cam·x_cam + d_cam = 0，x_cam=(1/s)R^T(x_base - t)：
                # (R n_cam)·x_base = s(n_cam·x_cam) + (R n_cam)·t = -s d_cam + (R n_cam)·t
                # → n_base·x_base + d_base = 0, d_base = (s d_cam - (R n_cam)·t)/|R n_cam|
                d_base = (s * d_cam - float((R_cb @ n_cam) @ t_cb)) / nb_norm
                table_plane_for_metrics = (n_base, d_base)

        # Step 3: 估计度量（plane-distance H 优先，回退 gravity z-range）
        metrics = self.estimate_metrics(
            points_3d_filtered, use_obb=use_obb,
            gravity_rotation=gravity_rotation,
            depth_noise_sigma=depth_noise_sigma,
            table_plane=table_plane_for_metrics,
            object_name=object_name,
            representative_mask=mask,
            intrinsics=intrinsics,
        )
        metrics.n_points_raw = n_raw
        metrics.filtering_ratio = filtering_ratio

        # Step 4: 计算 protrusion（仅存储为 debug 信息，不覆盖 gravity H）
        table_height = self.estimate_height_from_table(
            mask, depth, intrinsics,
            table_normal=table_normal,
            depth_highres=depth_highres
        )
        if table_height is not None and table_height > 0.005:
            metrics.protrusion_height = table_height
            self.logger.info(
                f"    Height: gravity={metrics.height*100:.2f}cm, "
                f"protrusion={table_height*100:.2f}cm (debug only)"
            )

        # Step 5: refine tabletop-supported OBB against 3D support + projected mask IoU
        # 同样用与 points_3d 同坐标系的平面（base 系，若有 alignment_3d）。
        if use_obb:
            metrics = self._maybe_refine_tabletop_obb(
                metrics=metrics,
                points_3d=points_3d_filtered,
                mask=mask,
                intrinsics=intrinsics,
                table_plane=table_plane_for_metrics,
                object_name=object_name,
                alignment_3d=alignment_3d,
            )

        # H 合理性约束: H 不应超过 max(L, W) * 2（允许瓶子等竖直物体）
        max_reasonable_h = max(metrics.length, metrics.width) * 2.0
        if metrics.height > max_reasonable_h and metrics.height > 0.05:
            self.logger.info(
                f"    H clamped: {metrics.height*100:.1f}cm -> {max_reasonable_h*100:.1f}cm"
            )
            metrics.height = max_reasonable_h

        return metrics

    def _fuse_height_pixel_level(
        self,
        frame_data: List[Tuple[np.ndarray, np.ndarray, float]],
        intrinsics: np.ndarray,
        table_normal: Optional[np.ndarray] = None,
        depth_highres_list: Optional[List[Optional[np.ndarray]]] = None,
        dilate_pixels: int = 15,
        min_table_pixels: int = 50,
        min_frames: int = 2
    ) -> Optional[float]:
        """
        像素级多帧深度融合 → 单次 protrusion 计算。

        将 N 帧深度图在像素级取 median，独立噪声降低 √N 倍。
        如果有高分辨率深度，在高分辨率下融合。

        Args:
            frame_data: list of (mask, depth, weight)
            intrinsics: 相机内参
            table_normal: 桌面法向量
            depth_highres_list: 高分辨率深度图列表
            dilate_pixels: 膨胀像素数
            min_table_pixels: 最少桌面采样点
            min_frames: 最少有效帧数

        Returns:
            height_m 或 None
        """
        # 决定是否使用高分辨率
        use_highres = (
            depth_highres_list is not None and
            any(d is not None for d in depth_highres_list)
        )

        # 收集有效帧的 depth maps 和 masks
        depth_maps = []
        masks = []

        for i, (mask, depth, weight) in enumerate(frame_data):
            if weight < 0.1 or mask.sum() < 50:
                continue

            if use_highres and i < len(depth_highres_list) and depth_highres_list[i] is not None:
                d_hr = depth_highres_list[i]
                Hh, Wh = d_hr.shape
                H, W = mask.shape
                # Resize mask to highres
                mask_hr = cv2.resize(
                    mask.astype(np.uint8), (Wh, Hh),
                    interpolation=cv2.INTER_NEAREST
                ).astype(bool)
                depth_maps.append(d_hr)
                masks.append(mask_hr)
            else:
                depth_maps.append(depth)
                masks.append(mask.astype(bool))

        if len(depth_maps) < min_frames:
            return None

        # 确认所有 depth maps 同尺寸
        shapes = set(d.shape for d in depth_maps)
        if len(shapes) > 1:
            self.logger.debug(
                f"  [pixel-fusion] Inconsistent depth shapes: {shapes}, "
                f"falling back to per-frame"
            )
            return None

        # Pixel-wise median fusion
        depth_stack = np.stack(depth_maps, axis=0)  # (N, H, W)
        depth_fused = np.median(depth_stack, axis=0)  # (H, W)

        # Mask intersection（保守策略，避免边界污染）
        mask_stack = np.stack(masks, axis=0)  # (N, H, W)
        mask_fused = np.all(mask_stack, axis=0)  # (H, W)

        if mask_fused.sum() < 50:
            self.logger.debug(
                f"  [pixel-fusion] Mask intersection too small: "
                f"{mask_fused.sum()} pixels"
            )
            return None

        H_img, W_img = depth_fused.shape

        # 用融合后的深度计算 protrusion（单次）
        # Scale dilate_pixels if using highres
        if use_highres and len(frame_data) > 0:
            orig_H = frame_data[0][0].shape[0]
            scale = H_img / orig_H
            dilate_px = max(1, int(round(dilate_pixels * scale)))
        else:
            dilate_px = dilate_pixels

        mask_uint8 = mask_fused.astype(np.uint8)
        kernel = np.ones((dilate_px * 2 + 1, dilate_px * 2 + 1), np.uint8)
        dilated = cv2.dilate(mask_uint8, kernel, iterations=1).astype(bool)
        table_ring = dilated & (~mask_fused.astype(bool))

        table_depths = depth_fused[table_ring]
        table_depths = table_depths[(table_depths > 0.01) & (table_depths < 10.0)]

        if len(table_depths) < min_table_pixels:
            self.logger.debug(
                f"  [pixel-fusion] Table ring too small: {len(table_depths)} pixels"
            )
            return None

        obj_depths = depth_fused[mask_fused.astype(bool)]
        obj_depths = obj_depths[(obj_depths > 0.01) & (obj_depths < 10.0)]

        if len(obj_depths) < 10:
            return None

        table_depth_median = np.median(table_depths)
        obj_top_depth = np.percentile(obj_depths, 10)
        protrusion = table_depth_median - obj_top_depth

        if protrusion <= 0:
            self.logger.debug(
                f"  [pixel-fusion] Negative protrusion: "
                f"table={table_depth_median:.4f}, obj_top={obj_top_depth:.4f}"
            )
            return None

        # 噪声下限检查
        table_iqr = np.percentile(table_depths, 75) - np.percentile(table_depths, 25)
        noise_floor = table_iqr * 0.5
        if protrusion < noise_floor:
            self.logger.debug(
                f"  [pixel-fusion] Protrusion below noise floor: "
                f"protrusion={protrusion*100:.2f}cm, noise_floor={noise_floor*100:.2f}cm"
            )
            return None

        # Tilt correction
        if table_normal is not None:
            cos_tilt = abs(table_normal[2])
            cos_tilt = max(cos_tilt, 0.5)
        else:
            cos_tilt = 1.0

        height = protrusion / cos_tilt

        res_str = f"{W_img}x{H_img}"
        self.logger.info(
            f"    [pixel-fusion {len(depth_maps)} frames, {res_str}] "
            f"table_d={table_depth_median:.4f}m, obj_top={obj_top_depth:.4f}m, "
            f"protrusion={protrusion*100:.2f}cm, cos_tilt={cos_tilt:.3f}, "
            f"height={height*100:.2f}cm "
            f"(table_px={len(table_depths)}, obj_px={len(obj_depths)})"
        )

        return height

    def refine_trajectory_multi_frame(
        self,
        metrics: ObjectMetrics,
        trajectory_frame_data: Optional[List[Dict[str, Any]]],
        intrinsics: np.ndarray,
        eef_positions_base: Optional[np.ndarray] = None,
        table_z_base: float = 0.0,
    ) -> ObjectMetrics:
        metrics.refinement_stage2_attempted = True
        metrics.refinement_attempted = True

        if not trajectory_frame_data:
            self._append_refinement_reason(metrics, "trajectory_window_missing")
            return metrics
        if eef_positions_base is None or len(eef_positions_base) == 0:
            self._append_refinement_reason(metrics, "trajectory_missing_eef_kin")
            return metrics

        frame_indices = [int(item.get("frame_idx", idx)) for idx, item in enumerate(trajectory_frame_data) if item is not None]
        T = len(eef_positions_base) if eef_positions_base is not None else (max(frame_indices) + 1 if frame_indices else len(trajectory_frame_data))
        observed = np.full((T, 3), np.nan, dtype=np.float32)
        confidence = np.zeros(T, dtype=np.float32)
        proximity = np.full(T, np.inf, dtype=np.float32)
        valid = np.zeros(T, dtype=bool)
        reject_counts = {
            "gripper_occlusion": 0,
            "mask_border_truncated": 0,
            "low_mask_pixels": 0,
            "no_depth_support": 0,
            "weak_proximity": 0,
        }
        window_indices: List[int] = []

        fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
        for ti, item in enumerate(trajectory_frame_data):
            if item is None:
                continue
            frame_idx = int(item.get("frame_idx", ti))
            if frame_idx < 0 or frame_idx >= T:
                continue
            mask = np.asarray(item.get("mask"), dtype=bool) if item.get("mask") is not None else None
            depth = item.get("depth")
            quality_flags = set(item.get("quality_flags", []) or [])
            if mask is None or depth is None:
                reject_counts["no_depth_support"] += 1
                continue
            mask_pixels = int(mask.sum())
            if mask_pixels < 20:
                reject_counts["low_mask_pixels"] += 1
                continue
            if "gripper_occlusion" in quality_flags:
                reject_counts["gripper_occlusion"] += 1
                continue
            if "mask_border_truncated" in quality_flags:
                reject_counts["mask_border_truncated"] += 1
            ys, xs = np.where(mask)
            z_vals = depth[ys, xs]
            z_good = z_vals > 0.01
            if not np.any(z_good):
                reject_counts["no_depth_support"] += 1
                continue
            z_med = float(np.median(z_vals[z_good]))
            cu = float(np.mean(xs[z_good]))
            cv = float(np.mean(ys[z_good]))
            p_cam = np.array([(cu - cx) * z_med / fx, (cv - cy) * z_med / fy, z_med], dtype=np.float32)
            p_base = p_cam.copy()
            if item.get("rotation") is not None and item.get("translation") is not None:
                p_base = item["rotation"] @ p_cam + item["translation"]
            observed[frame_idx] = p_base
            valid[frame_idx] = np.isfinite(p_base).all()
            if frame_idx < len(eef_positions_base):
                proximity[frame_idx] = float(np.linalg.norm(p_base - eef_positions_base[frame_idx]))
            confidence[frame_idx] = min(1.0, 0.25 + 0.75 * min(mask_pixels / 300.0, 1.0))
            if np.isfinite(proximity[frame_idx]) and proximity[frame_idx] <= 0.2:
                window_indices.append(frame_idx)
            elif frame_idx > 0 and np.isfinite(observed[frame_idx - 1]).all() and np.linalg.norm(p_base - observed[frame_idx - 1]) > 0.01:
                window_indices.append(frame_idx)

        if valid.sum() < 3:
            self._append_refinement_reason(metrics, "trajectory_window_insufficient_support")
            metrics.trajectory_observed_centers = observed
            metrics.trajectory_valid_mask = valid
            metrics.trajectory_confidence = confidence
            self._set_refinement_diag(metrics, "stage2_reject_breakdown", reject_counts)
            return metrics

        window_indices = sorted(set(window_indices))
        if len(window_indices) < 3:
            self._append_refinement_reason(metrics, "trajectory_window_too_short")
            metrics.trajectory_observed_centers = observed
            metrics.trajectory_valid_mask = valid
            metrics.trajectory_confidence = confidence
            self._set_refinement_diag(metrics, "stage2_reject_breakdown", reject_counts)
            return metrics

        smoothed = observed.copy()
        idx = np.where(valid)[0]
        for dim in range(3):
            vals = observed[idx, dim]
            smoothed[:, dim] = np.interp(np.arange(T), idx, vals)
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        for dim in range(3):
            smoothed[:, dim] = np.convolve(smoothed[:, dim], kernel, mode="same")
        smoothed[:, 2] = np.maximum(smoothed[:, 2], table_z_base)

        relative = np.full((T, 3), np.nan, dtype=np.float32)
        upto = min(T, len(eef_positions_base))
        relative[:upto] = smoothed[:upto] - eef_positions_base[:upto]
        stability = None
        if upto >= 2:
            diffs = np.diff(relative[:upto], axis=0)
            stability = float(np.mean(np.linalg.norm(diffs, axis=1)))

        metrics.trajectory_refinement_window = window_indices
        metrics.trajectory_observed_centers = observed
        metrics.trajectory_smoothed_centers = smoothed
        metrics.trajectory_relative_positions_to_eef = relative
        metrics.trajectory_valid_mask = valid
        metrics.trajectory_confidence = confidence
        metrics.refinement_stage2_applied = True
        metrics.refinement_applied = metrics.refinement_applied or True
        metrics.refinement_source = "stage2"
        self._set_refinement_diag(metrics, "stage2_reject_breakdown", reject_counts)
        self._set_refinement_diag(metrics, "stage2_window_length", len(window_indices))
        self._set_refinement_diag(metrics, "stage2_valid_frames", int(valid.sum()))
        if stability is not None:
            self._set_refinement_diag(metrics, "stage2_relative_motion_stability", stability)
        return metrics

    def _filter_static_frames(
        self,
        frame_data: List[Tuple[np.ndarray, np.ndarray, float]],
        iou_threshold: float = 0.7,
        centroid_threshold: float = 5.0  # pixels
    ) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        """
        过滤掉物体移动的帧，只保留 mask 位置稳定的帧。

        策略：以第一帧为参考，保留 IoU > threshold 且质心偏移 < threshold 的帧。
        """
        if len(frame_data) <= 1:
            return frame_data

        ref_mask = frame_data[0][0]
        ref_centroid = self._mask_centroid(ref_mask)

        static_frames = [frame_data[0]]  # 参考帧总是保留

        for i in range(1, len(frame_data)):
            mask_i = frame_data[i][0]
            # Masks may differ in shape across frames; skip IoU/centroid if shapes differ
            if mask_i.shape != ref_mask.shape:
                static_frames.append(frame_data[i])
                continue
            iou = self._mask_iou(ref_mask, mask_i)
            centroid_i = self._mask_centroid(mask_i)
            dist = np.linalg.norm(centroid_i - ref_centroid)

            if iou >= iou_threshold and dist <= centroid_threshold:
                static_frames.append(frame_data[i])
            else:
                self.logger.debug(
                    f"    Motion gating: frame {i} rejected "
                    f"(IoU={iou:.2f}, dist={dist:.1f}px)"
                )

        if len(static_frames) < len(frame_data):
            self.logger.info(
                f"    Motion gating: {len(static_frames)}/{len(frame_data)} "
                f"frames retained"
            )

        return static_frames if len(static_frames) >= 1 else frame_data

    @staticmethod
    def _mask_centroid(mask: np.ndarray) -> np.ndarray:
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return np.array([0.0, 0.0])
        return np.array([xs.mean(), ys.mean()])

    @staticmethod
    def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        intersection = (mask_a & mask_b).sum()
        union = (mask_a | mask_b).sum()
        return intersection / union if union > 0 else 0.0

    def estimate_multi_frame(
        self,
        frame_data: List[Tuple[np.ndarray, np.ndarray, float]],
        intrinsics: np.ndarray,
        rotation: Optional[np.ndarray] = None,
        translation: Optional[np.ndarray] = None,
        use_obb: bool = False,
        enable_filtering: bool = True,
        table_normal: Optional[np.ndarray] = None,
        gravity_rotation: Optional[np.ndarray] = None,
        depth_highres_list: Optional[List[Optional[np.ndarray]]] = None,
        depth_noise_sigma: Optional[float] = None,
        table_plane: Optional[Tuple[np.ndarray, float]] = None,
        object_name: str = "",
        representative_mask: Optional[np.ndarray] = None,
        trajectory_frame_data: Optional[List[Dict[str, Any]]] = None,
        eef_positions_base: Optional[np.ndarray] = None,
        table_z_base: float = 0.0,
    ) -> ObjectMetrics:
        """
        多帧物体度量估计

        将多帧的 mask+depth 反投影到3D，合并点云后过滤和估计。
        高度估计使用像素级深度融合（多帧 median）+ 高分辨率深度。

        Args:
            frame_data: list of (mask, depth, weight) 元组
                - mask: (H, W) bool
                - depth: (H, W) 米制深度
                - weight: 该帧权重 [0, 1]
            intrinsics: 相机内参 (3, 3)
            rotation: 相机旋转（可选）
            translation: 相机平移（可选）
            use_obb: 是否计算OBB
            enable_filtering: 是否启用4层过滤
            table_normal: (3,) 桌面法向量（相机坐标系），用于 H 倾斜修正
            gravity_rotation: (3, 3) 重力对齐旋转矩阵，用于 L/W 对齐
            depth_highres_list: list of highres depth maps (one per frame_data entry),
                               用于高分辨率高度估计。None 条目将被跳过。

        Returns:
            ObjectMetrics对象
        """
        all_points_3d = []
        all_points_2d = []
        all_depths = []
        total_raw = 0

        # Motion gating: only merge frames where the object hasn't moved
        if len(frame_data) > 1:
            frame_data = self._filter_static_frames(frame_data)

        # 如果有 gravity_rotation，在相机坐标系下工作（不用 R,t）
        use_R = None if gravity_rotation is not None else rotation
        use_t = None if gravity_rotation is not None else translation

        for mask, depth, weight in frame_data:
            if weight < 0.1:
                continue

            pts = self.backproject_to_3d(
                mask, depth, intrinsics, use_R, use_t
            )
            if len(pts) == 0:
                continue

            total_raw += len(pts)
            all_points_3d.append(pts)

            # 收集2D坐标和深度用于过滤
            v_coords, u_coords = np.where(mask)
            valid = (depth[v_coords, u_coords] > 0.01) & \
                    (depth[v_coords, u_coords] < 10.0)
            all_points_2d.append(
                np.column_stack([u_coords[valid], v_coords[valid]])
            )
            all_depths.append(depth[v_coords[valid], u_coords[valid]])

        if len(all_points_3d) == 0:
            self.logger.warning("No valid 3D points from any frame")
            return ObjectMetrics(
                length=0.0, width=0.0, height=0.0,
                center=np.zeros(3),
                n_points_raw=0, n_points_filtered=0,
                filtering_ratio=0.0, confidence=0.0
            )

        # 合并点云
        points_3d = np.concatenate(all_points_3d, axis=0)
        points_2d = np.concatenate(all_points_2d, axis=0)
        depths = np.concatenate(all_depths, axis=0)

        self.logger.info(
            f"  Multi-frame: {len(frame_data)} frames, "
            f"{total_raw} total points"
        )

        # 3层过滤（不含支撑平面）
        if enable_filtering and len(points_3d) > 10:
            inliers = self.filter_outliers_3layer(
                points_2d, depths, points_3d
            )
            points_3d_filtered = points_3d[inliers]
            ratio = inliers.sum() / len(points_3d)
            self.logger.info(
                f"  Filtered: {inliers.sum()}/{len(points_3d)} "
                f"({ratio*100:.1f}%)"
            )
        else:
            points_3d_filtered = points_3d
            ratio = 1.0

        rep_mask = representative_mask if representative_mask is not None else frame_data[0][0]
        metrics = self.estimate_metrics(
            points_3d_filtered, use_obb=use_obb,
            gravity_rotation=gravity_rotation,
            depth_noise_sigma=depth_noise_sigma,
            table_plane=table_plane,
            object_name=object_name,
            representative_mask=rep_mask,
            intrinsics=intrinsics,
        )
        metrics.n_points_raw = total_raw
        metrics.filtering_ratio = ratio

        # 多帧 protrusion（仅存储为 debug 信息，不覆盖 gravity H）
        # Strategy: 先尝试像素级融合（降噪 √N 倍），失败时回退到 per-frame median
        fused_height = self._fuse_height_pixel_level(
            frame_data, intrinsics, table_normal=table_normal,
            depth_highres_list=depth_highres_list
        )

        if fused_height is not None and fused_height > 0.005:
            metrics.protrusion_height = fused_height
            self.logger.info(
                f"    Height: gravity={metrics.height*100:.2f}cm, "
                f"pixel-fused={fused_height*100:.2f}cm (debug only)"
            )
        else:
            # Fallback: per-frame height → median（仍仅存储）
            table_heights = []
            for i, (mask, depth, weight) in enumerate(frame_data):
                if weight < 0.1 or mask.sum() < 50:
                    continue
                hr = None
                if depth_highres_list is not None and i < len(depth_highres_list):
                    hr = depth_highres_list[i]
                table_height = self.estimate_height_from_table(
                    mask, depth, intrinsics,
                    table_normal=table_normal,
                    depth_highres=hr
                )
                if table_height is not None and table_height > 0.005:
                    table_heights.append(table_height)

            if len(table_heights) > 0:
                metrics.protrusion_height = float(np.median(table_heights))
                self.logger.info(
                    f"    Height: gravity={metrics.height*100:.2f}cm, "
                    f"protrusion(median of {len(table_heights)} frames)"
                    f"={metrics.protrusion_height*100:.2f}cm (debug only)"
                )

        # H 合理性约束: H 不应超过 max(L, W) * 2（允许瓶子等竖直物体）
        max_reasonable_h = max(metrics.length, metrics.width) * 2.0
        if metrics.height > max_reasonable_h and metrics.height > 0.05:
            self.logger.info(
                f"    H clamped: {metrics.height*100:.1f}cm -> {max_reasonable_h*100:.1f}cm"
            )
            metrics.height = max_reasonable_h

        # 多帧置信度提升
        n_frames_used = sum(
            1 for _, _, w in frame_data if w >= 0.1
        )
        metrics.confidence = min(
            metrics.confidence * (1 + 0.1 * (n_frames_used - 1)),
            1.0
        )

        if trajectory_frame_data is not None and eef_positions_base is not None:
            metrics = self.refine_trajectory_multi_frame(
                metrics=metrics,
                trajectory_frame_data=trajectory_frame_data,
                intrinsics=intrinsics,
                eef_positions_base=eef_positions_base,
                table_z_base=table_z_base,
            )

        return metrics
