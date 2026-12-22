"""
夹爪标尺校准模块 (Gripper-Based Scale Calibration)

用已知夹爪尺寸校准场景深度尺度。

原理：
- bridge/droid 数据集中夹爪在每帧可见且尺寸已知
- 用 pipeline 测量的夹爪尺寸与真实尺寸比较，得到 scale_factor
- 对所有物体应用 scale_factor 校正

支持数据集：
- bridge: WidowX 250, 张开宽度 74mm
- droid: Franka Panda Hand, L=205mm
- fractal: 无公开数据，跳过校准
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from annotator.configs.pipeline_config import (
    GRIPPER_GT_DIMENSIONS,
    GRIPPER_DETECTION_PROMPTS,
)
from annotator.pipeline.metric_3d.metric_estimator import ObjectMetrics
from annotator.pipeline.metric_3d.robot_cad import get_robot_cad_profile


class GripperScaleCalibrator:
    """用已知夹爪尺寸校准场景尺度"""

    def __init__(
        self,
        dataset_name: Optional[str],
        logger: Optional[logging.Logger] = None,
        scale_min: float = 0.3,
        scale_max: float = 5.0,
    ):
        """
        Args:
            dataset_name: 数据集名称 (bridge/droid/fractal)
            logger: Logger
            scale_min: 允许的最小 scale factor
            scale_max: 允许的最大 scale factor
        """
        self.logger = logger or logging.getLogger(__name__)
        self.dataset_name = dataset_name
        self.scale_min = scale_min
        self.scale_max = scale_max

        self.gt = GRIPPER_GT_DIMENSIONS.get(dataset_name) if dataset_name else None
        self.prompt = GRIPPER_DETECTION_PROMPTS.get(dataset_name) if dataset_name else None
        self.cad_profile = get_robot_cad_profile(dataset_name)
        self.last_measurement_diagnostics: Dict[str, object] = {}
        self.enabled = self.gt is not None and self.prompt is not None

        if self.enabled:
            self.logger.info(
                f"GripperScaleCalibrator: enabled for '{dataset_name}', "
                f"ref_value={self.gt['ref_value']*1000:.0f}mm"
            )
        else:
            self.logger.info(
                f"GripperScaleCalibrator: disabled for '{dataset_name}' "
                f"(no GT dimensions or prompt)"
            )

    def compute_scale_factor(self, measured_metrics: ObjectMetrics) -> float:
        """
        计算 scale factor = gt_ref_value / measured_max_dim

        返回 >1 表示 pipeline 测量偏小，<1 表示偏大。
        超出 [scale_min, scale_max] 范围时回退到 1.0。

        Args:
            measured_metrics: pipeline 测量的夹爪度量

        Returns:
            scale_factor
        """
        if not self.enabled:
            return 1.0

        measured_max = max(
            measured_metrics.length,
            measured_metrics.width,
            measured_metrics.height,
        )

        if measured_max < 0.001:
            self.logger.warning(
                "Gripper measured_max < 1mm, skip calibration"
            )
            return 1.0

        gt_ref = self.gt["ref_value"]
        scale = gt_ref / measured_max

        if not (self.scale_min <= scale <= self.scale_max):
            self.logger.warning(
                f"Gripper scale factor {scale:.3f} out of range "
                f"[{self.scale_min}, {self.scale_max}], skip calibration"
            )
            return 1.0

        return scale

    def _compute_pca_dims(self, pts: np.ndarray) -> Tuple[List[float], np.ndarray]:
        """
        PCA 主轴拟合，返回排序后的三个维度 extent（大→小）。

        Args:
            pts: (N, 3) 点云

        Returns:
            dims_sorted: 3个 extent (大→小), 单位米
            components: (3, 3) PCA rotation matrix
        """
        from sklearn.decomposition import PCA

        pca = PCA(n_components=3)
        pca.fit(pts)
        projected = pca.transform(pts)  # (N, 3)

        dims = []
        for axis in range(3):
            lo = np.percentile(projected[:, axis], 5)
            hi = np.percentile(projected[:, axis], 95)
            dims.append(hi - lo)

        # 按大→小排序
        order = np.argsort(dims)[::-1]
        dims_sorted = [dims[i] for i in order]
        return dims_sorted, pca.components_

    def _match_multi_dim_scale(
        self,
        measured: List[float],
        ref: List[float],
        ref_weights: Optional[List[float]] = None,
    ) -> float:
        """
        多维度加权匹配计算 scale factor。

        Args:
            measured: 测量维度 (大→小排序)
            ref: 参考维度 (大→小排序)
            ref_weights: 各维度置信度权重

        Returns:
            加权 scale factor
        """
        if ref_weights is None:
            ref_weights = [1.0] * len(ref)

        scales = []
        weights = []
        for m, r, rw in zip(measured, ref, ref_weights):
            if m < 0.01:  # <1cm 不可信（遮挡/看不全）
                weights.append(0.0)
                scales.append(1.0)
            else:
                s = r / m
                weights.append(rw)
                scales.append(s)

        w_sum = sum(weights)
        if w_sum < 0.5:  # 不够可信维度
            return scales[0] if weights[0] > 0 else 1.0

        # 一致性检查
        valid_scales = [s for s, w in zip(scales, weights) if w > 0]
        if len(valid_scales) >= 2:
            mean_s = float(np.mean(valid_scales))
            std_s = float(np.std(valid_scales))
            if mean_s > 0 and std_s / mean_s > 0.3:
                # 维度匹配不一致（可能遮挡严重），只用最可信维度
                self.logger.warning(
                    f"  PCA dims inconsistent (std/mean={std_s/mean_s:.2f}), "
                    f"using max-only"
                )
                return valid_scales[0]

        return sum(s * w for s, w in zip(scales, weights)) / w_sum

    def compute_scale_from_eef_region(
        self,
        eef_mask: np.ndarray,
        eef_keypoint: np.ndarray,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        gravity_rotation: Optional[np.ndarray] = None,
        crop_radius_m: float = 0.07,
        depth_filter_delta: float = 0.05,
        gripper_opening: Optional[float] = None,
        eef_quaternion_wxyz: Optional[np.ndarray] = None,
        camera_to_base_rotation: Optional[np.ndarray] = None,
        return_none_on_failure: bool = False,
    ) -> Optional[float]:
        """
        用 EEF tracker mask + depth 反投影 3D 测量夹爪壳体尺寸，计算 scale factor。

        Args:
            eef_mask: (H, W) bool — EEF tracker 的 arm mask
            eef_keypoint: (2,) — [u, v] 像素坐标
            depth: (H, W) — 校正后深度 (meters)
            intrinsics: (3, 3) — 相机内参 K
            gravity_rotation: (3, 3) — 重力对齐旋转 (可选)
            crop_radius_m: 物理裁切半径 (默认 7cm)
            depth_filter_delta: 深度过滤范围 ±δ (meters)，过滤掉距 keypoint
                               深度过远的前臂像素。设为 None 禁用。

        Returns:
            scale_factor。默认保持兼容，失败时回退 1.0；当
            ``return_none_on_failure=True`` 时失败返回 ``None``，供需要区分
            “真实 1.0”与“无有效测量”的共识标定器使用。
        """
        failure_value = None if return_none_on_failure else 1.0
        self.last_measurement_diagnostics = {
            "method": "unavailable",
            "dataset": self.dataset_name,
        }
        if not self.enabled:
            return failure_value

        if self.cad_profile is not None:
            crop_radius_m = max(
                float(crop_radius_m), float(self.cad_profile.crop_radius_m),
            )

        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]

        # 1. keypoint 处取 depth
        u_kp, v_kp = int(round(eef_keypoint[0])), int(round(eef_keypoint[1]))
        H, W = depth.shape
        u_kp = np.clip(u_kp, 0, W - 1)
        v_kp = np.clip(v_kp, 0, H - 1)

        # 取 keypoint 周围 5x5 的 median depth（更稳健）
        r = 2
        patch = depth[
            max(0, v_kp - r):min(H, v_kp + r + 1),
            max(0, u_kp - r):min(W, u_kp + r + 1),
        ]
        valid_patch = patch[patch > 0.01]
        if len(valid_patch) == 0:
            self.logger.warning("EEF keypoint depth invalid, skip calibration")
            return failure_value
        depth_at_kp = float(np.median(valid_patch))

        # 2. 像素裁切半径
        crop_px = crop_radius_m * fx / depth_at_kp
        crop_px = int(round(crop_px))

        # 矩形 crop 与 arm mask 取交集
        u_min = max(0, u_kp - crop_px)
        u_max = min(W, u_kp + crop_px)
        v_min = max(0, v_kp - crop_px)
        v_max = min(H, v_kp + crop_px)

        local_mask = np.zeros((H, W), dtype=bool)
        local_mask[v_min:v_max, u_min:u_max] = True
        local_mask &= eef_mask.astype(bool)

        n_pixels = local_mask.sum()
        if n_pixels < 50:
            self.logger.warning(
                f"EEF local mask too small ({n_pixels} px), skip calibration"
            )
            return failure_value

        # 3. 反投影 local_mask 像素到 3D 点云
        vs, us = np.where(local_mask)
        d = depth[vs, us]
        valid = d > 0.01
        us, vs, d = us[valid], vs[valid], d[valid]

        # 3.5 深度范围过滤：去除前臂等远离夹爪端的像素，避免 PCA dims 被拉大
        #
        # 注意：用 crop 区域的 median depth（而非 keypoint depth）做窗口中心。
        # 原因：EEF tracker 的 keypoint 有时漂到前臂上，其深度与夹爪差距 >5cm，
        # 如果用 keypoint depth 做中心，会把夹爪像素全部过滤掉。
        # Median depth 自动对准点云密集区域，更稳健。
        if depth_filter_delta is not None and depth_filter_delta > 0:
            n_before_df = len(d)
            depth_center = float(np.median(d))
            depth_lo = depth_center - depth_filter_delta
            depth_hi = depth_center + depth_filter_delta
            keep = (d >= depth_lo) & (d <= depth_hi)
            us, vs, d = us[keep], vs[keep], d[keep]
            self.logger.info(
                f"  EEF depth filter: {n_before_df} -> {len(d)} pts "
                f"(±{depth_filter_delta*100:.0f}cm from median={depth_center:.3f}m, "
                f"kp={depth_at_kp:.3f}m)"
            )

        if len(d) < 50:
            self.logger.warning(
                f"EEF 3D points too few ({len(d)}), skip calibration"
            )
            return failure_value

        x = (us - cx) * d / fx
        y = (vs - cy) * d / fy
        z = d
        pts = np.stack([x, y, z], axis=1)  # (N, 3)

        # 4. CAD-axis fit (preferred).  Unlike PCA, this compares the observed
        # point cloud in the physical EEF axes and therefore does not confuse
        # the Google Robot's changing jaw span with its fixed palm dimension.
        cad_scale = self._orientation_aware_cad_scale(
            pts,
            gripper_opening=gripper_opening,
            eef_quaternion_wxyz=eef_quaternion_wxyz,
            camera_to_base_rotation=camera_to_base_rotation,
        )
        if cad_scale is not None:
            return cad_scale
        # Google Robot has no safe orientation-free maximum dimension: its
        # envelope changes by more than 2x with articulation. Never fall back
        # to a static PCA/AABB guess for Fractal.
        if self.dataset_name == "fractal" and self.cad_profile is not None:
            return failure_value

        # 4.5 可选重力对齐
        if gravity_rotation is not None:
            pts = (gravity_rotation @ pts.T).T

        # 4.5 RANSAC 平面方法（优先）：拟合 crossbar 主平面，面内测 width
        #     比 PCA 更稳健：不受前臂/遮挡影响，直接测最大面宽度
        if len(pts) >= 80:
            ransac_scale = self._ransac_plane_scale(pts)
            if ransac_scale is not None:
                if self.scale_min <= ransac_scale <= self.scale_max:
                    self.logger.info(
                        f"  EEF RANSAC plane scale: {ransac_scale:.3f} "
                        f"({n_pixels} px, {len(d)} 3D pts, "
                        f"depth_kp={depth_at_kp:.3f}m)"
                    )
                    return ransac_scale
                else:
                    self.logger.warning(
                        f"  RANSAC plane scale {ransac_scale:.3f} out of range, "
                        f"falling back to PCA"
                    )

        # 5. PCA 主轴拟合 + 多维匹配（fallback），失败时退回 AABB
        ref_dims = self.gt.get("ref_dims_sorted")
        ref_weights = self.gt.get("ref_weights")

        if ref_dims is not None and len(d) >= 100:
            try:
                pca_dims, pca_components = self._compute_pca_dims(pts)
                self.logger.info(
                    f"  EEF PCA dims: [{pca_dims[0]*100:.1f}, "
                    f"{pca_dims[1]*100:.1f}, {pca_dims[2]*100:.1f}] cm"
                )
                self.logger.info(
                    f"  EEF ref dims: [{ref_dims[0]*100:.1f}, "
                    f"{ref_dims[1]*100:.1f}, {ref_dims[2]*100:.1f}] cm"
                )

                # 逐维度 scale
                for i, (m, r) in enumerate(zip(pca_dims, ref_dims)):
                    s_i = r / m if m > 0.01 else float('nan')
                    w_i = ref_weights[i] if ref_weights else 1.0
                    self.logger.info(
                        f"    dim{i+1}: measured={m*100:.1f}cm, "
                        f"ref={r*100:.1f}cm, scale={s_i:.3f}, weight={w_i}"
                    )

                scale = self._match_multi_dim_scale(
                    pca_dims, ref_dims, ref_weights
                )

                self.logger.info(
                    f"  EEF region: {n_pixels} px, {len(d)} 3D pts, "
                    f"depth_kp={depth_at_kp:.3f}m"
                )
            except Exception as e:
                self.logger.warning(
                    f"  PCA fitting failed ({e}), falling back to AABB max"
                )
                # fallback to AABB
                lo = np.percentile(pts, 5, axis=0)
                hi = np.percentile(pts, 95, axis=0)
                dims = hi - lo
                measured_max = float(np.max(dims))
                self.logger.info(
                    f"  EEF region (AABB fallback): {n_pixels} px, "
                    f"{len(d)} 3D pts, "
                    f"dims=[{dims[0]*100:.1f}, {dims[1]*100:.1f}, "
                    f"{dims[2]*100:.1f}] cm, max={measured_max*100:.1f} cm"
                )
                if measured_max < 0.001:
                    return failure_value
                gt_ref = self.gt["ref_value"]
                scale = gt_ref / measured_max
        else:
            # AABB fallback（点太少或无 ref_dims_sorted 配置）
            lo = np.percentile(pts, 5, axis=0)
            hi = np.percentile(pts, 95, axis=0)
            dims = hi - lo
            measured_max = float(np.max(dims))

            self.logger.info(
                f"  EEF region: {n_pixels} px, {len(d)} 3D pts, "
                f"dims=[{dims[0]*100:.1f}, {dims[1]*100:.1f}, "
                f"{dims[2]*100:.1f}] cm, "
                f"max={measured_max*100:.1f} cm, "
                f"depth_kp={depth_at_kp:.3f}m"
            )

            if measured_max < 0.001:
                self.logger.warning("EEF measured_max < 1mm, skip calibration")
                return failure_value

            gt_ref = self.gt["ref_value"]
            scale = gt_ref / measured_max

        # 6. 范围检查
        if not (self.scale_min <= scale <= self.scale_max):
            self.logger.warning(
                f"EEF scale factor {scale:.3f} out of range "
                f"[{self.scale_min}, {self.scale_max}], skip calibration"
            )
            return failure_value

        gt_ref = self.gt["ref_value"]
        self.logger.info(
            f"  EEF scale factor: {scale:.3f} "
            f"(ref_max={gt_ref*100:.1f}cm)"
        )
        return scale

    def _orientation_aware_cad_scale(
        self,
        points_camera: np.ndarray,
        *,
        gripper_opening: Optional[float],
        eef_quaternion_wxyz: Optional[np.ndarray],
        camera_to_base_rotation: Optional[np.ndarray],
    ) -> Optional[float]:
        """Fit scale on articulation-invariant CAD axes in the EEF frame."""
        profile = self.cad_profile
        if (
            profile is None
            or eef_quaternion_wxyz is None
            or camera_to_base_rotation is None
        ):
            self.last_measurement_diagnostics.update({
                "method": "orientation_aware_cad_extent",
                "reason": "pose_or_profile_unavailable",
            })
            return None
        quaternion = np.asarray(eef_quaternion_wxyz, dtype=np.float64).reshape(-1)
        rotation_cb = np.asarray(
            camera_to_base_rotation, dtype=np.float64,
        )
        if (
            quaternion.shape != (4,)
            or rotation_cb.shape != (3, 3)
            or not np.isfinite(quaternion).all()
            or not np.isfinite(rotation_cb).all()
            or np.linalg.norm(quaternion) <= 1e-8
        ):
            self.last_measurement_diagnostics.update({
                "method": "orientation_aware_cad_extent",
                "reason": "invalid_pose",
            })
            return None
        # Input quaternions are wxyz; scipy expects xyzw.
        rotation_be = Rotation.from_quat([
            quaternion[1], quaternion[2], quaternion[3], quaternion[0],
        ]).as_matrix()
        points_base_directions = (rotation_cb @ points_camera.T).T
        points_eef = (rotation_be.T @ points_base_directions.T).T
        lower = np.percentile(points_eef, 5.0, axis=0)
        upper = np.percentile(points_eef, 95.0, axis=0)
        measured = upper - lower
        expected = profile.expected_extents_m(open_fraction=gripper_opening)
        weights = np.asarray(profile.stable_axis_weights, dtype=np.float64)
        ratios = []
        ratio_weights = []
        used_axes = []
        stable_axis_image_plane_fractions = []
        minimum_image_plane_fraction = 0.90
        for axis, weight in enumerate(weights):
            if weight <= 0.0:
                continue
            axis_camera = rotation_cb.T @ rotation_be[:, axis]
            image_plane_fraction = float(np.linalg.norm(axis_camera[:2]))
            stable_axis_image_plane_fractions.append({
                "axis": int(axis),
                "image_plane_fraction": image_plane_fraction,
            })
            # A monocular depth map contains only the visible surface.  When
            # the fixed CAD axis points toward the camera, its 3-D point-cloud
            # extent is a censored surface thickness rather than the physical
            # palm width (the Google Robot ep002 1.9x false scale came from
            # exactly this geometry).  Keep such frames as diagnostics only.
            if (
                image_plane_fraction < minimum_image_plane_fraction
                or measured[axis] < 0.01
            ):
                continue
            ratio = float(expected[axis] / measured[axis])
            # Supports the requested 0.5x--2x correction range while rejecting
            # fragments that expose too little of the fixed CAD component.
            coverage = float(measured[axis] / max(expected[axis], 1e-9))
            if not 0.45 <= coverage <= 2.20:
                continue
            ratios.append(ratio)
            ratio_weights.append(float(weight))
            used_axes.append(int(axis))
        if not ratios:
            self.last_measurement_diagnostics.update({
                "method": "orientation_aware_cad_extent",
                "reason": "no_stable_axis",
                "measured_extents_m": measured.tolist(),
                "expected_extents_m": expected.tolist(),
                "stable_axis_views": stable_axis_image_plane_fractions,
                "minimum_image_plane_fraction": minimum_image_plane_fraction,
            })
            return None
        log_scale = float(np.average(
            np.log(np.asarray(ratios)), weights=np.asarray(ratio_weights),
        ))
        scale = float(np.exp(log_scale))
        if not self.scale_min <= scale <= self.scale_max:
            self.last_measurement_diagnostics.update({
                "method": "orientation_aware_cad_extent",
                "reason": "scale_out_of_range",
                "scale": scale,
            })
            return None
        self.last_measurement_diagnostics = {
            "method": "orientation_aware_cad_extent",
            "reason": None,
            "scale": scale,
            "used_axes": used_axes,
            "measured_extents_m": measured.tolist(),
            "expected_extents_m": expected.tolist(),
            "stable_axis_views": stable_axis_image_plane_fractions,
            "minimum_image_plane_fraction": minimum_image_plane_fraction,
            "gripper_open_fraction": (
                float(gripper_opening)
                if gripper_opening is not None else None
            ),
            "cad_profile_version": "robot_cad_v1",
        }
        return scale

    def compute_scale_multi_frame(
        self,
        frame_data_list: List[Tuple],
        intrinsics: np.ndarray,
        gravity_rotation: Optional[np.ndarray] = None,
        crop_radius_m: float = 0.07,
        depth_filter_delta: float = 0.05,
    ) -> float:
        """
        多帧 scale 计算：每帧独立算 scale，取 robust median。

        Args:
            frame_data_list: [(eef_mask, depth, eef_keypoint), ...] or
                             [(eef_mask, depth, eef_keypoint, gripper_opening), ...] per frame
            intrinsics: (3, 3) 相机内参 K
            gravity_rotation: (3, 3) 重力对齐旋转 (可选)
            crop_radius_m: 物理裁切半径
            depth_filter_delta: 深度过滤范围 ±δ (meters)

        Returns:
            robust median scale factor
        """
        if not self.enabled:
            return 1.0

        scales = []
        for i, frame_data in enumerate(frame_data_list):
            if len(frame_data) >= 4:
                mask, depth, keypoint, gripper_opening = frame_data[:4]
            else:
                mask, depth, keypoint = frame_data[:3]
                gripper_opening = None
            s = self.compute_scale_from_eef_region(
                eef_mask=mask,
                eef_keypoint=keypoint,
                depth=depth,
                intrinsics=intrinsics,
                gravity_rotation=gravity_rotation,
                crop_radius_m=crop_radius_m,
                depth_filter_delta=depth_filter_delta,
                gripper_opening=gripper_opening,
            )
            if self.scale_min <= s <= self.scale_max and abs(s - 1.0) > 1e-6:
                scales.append(s)
                self.logger.info(f"    Frame {i}: scale={s:.3f}")
            else:
                self.logger.info(f"    Frame {i}: skipped (scale={s:.3f})")

        if not scales:
            self.logger.warning("  No valid frames for multi-frame scale, returning 1.0")
            return 1.0

        median_scale = float(np.median(scales))
        self.logger.info(
            f"  Multi-frame scale: median={median_scale:.3f} "
            f"from {len(scales)} frames "
            f"(std={np.std(scales):.4f})"
        )
        return median_scale

    def _ransac_plane_scale(
        self,
        pts: np.ndarray,
        ransac_threshold: float = 0.005,
        ransac_iterations: int = 200,
    ) -> Optional[float]:
        """
        RANSAC 平面拟合 + 面内宽度测量，计算 scale factor。

        原理：gripper 的 crossbar 正面近似平面，RANSAC 能稳定拟合到它。
        在平面内构造正交基，沿两个方向测 [5,95] percentile extent，
        取较大的一个作为 width（对应 crossbar 的 9.8cm）。

        已在 100 eps 诊断实验中验证：median width=9.6cm, scale median=1.024, std=0.29。

        Args:
            pts: (N, 3) 点云（可以是重力对齐的，也可以不是）
            ransac_threshold: RANSAC 距离阈值（米）
            ransac_iterations: RANSAC 迭代次数

        Returns:
            scale_factor or None if fitting fails
        """
        N = len(pts)
        if N < 50:
            return None

        best_count = 0
        best_normal = None
        best_distances = None
        rng = np.random.default_rng(0)

        for _ in range(ransac_iterations):
            idx = rng.choice(N, size=3, replace=False)
            p1, p2, p3 = pts[idx]
            v1, v2 = p2 - p1, p3 - p1
            normal = np.cross(v1, v2)
            norm_len = np.linalg.norm(normal)
            if norm_len < 1e-8:
                continue
            normal = normal / norm_len
            d_val = -np.dot(normal, p1)
            distances = np.abs(pts @ normal + d_val)
            count = int((distances < ransac_threshold).sum())

            if count > best_count:
                best_count = count
                best_normal = normal
                best_distances = distances

        if best_normal is None:
            return None

        inlier_ratio = best_count / N
        if inlier_ratio < 0.2:
            self.logger.info(f"  RANSAC plane: low inlier ratio {inlier_ratio:.2f}, skip")
            return None

        # Use inlier points for measurement
        inlier_mask = best_distances < ransac_threshold
        inlier_pts = pts[inlier_mask]
        if len(inlier_pts) < 20:
            inlier_pts = pts

        # Build orthonormal basis on the plane
        up = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(best_normal, up)) > 0.95:
            up = np.array([1.0, 0.0, 0.0])
        t1 = np.cross(best_normal, up)
        t1 = t1 / np.linalg.norm(t1)
        t2 = np.cross(best_normal, t1)

        # Project inlier points onto plane axes
        proj_t1 = inlier_pts @ t1
        proj_t2 = inlier_pts @ t2

        def extent(arr):
            return float(np.percentile(arr, 95) - np.percentile(arr, 5))

        w1 = extent(proj_t1)
        w2 = extent(proj_t2)
        width = max(w1, w2)

        if width < 0.001:
            return None

        gt_ref = self.gt["ref_value"]
        scale = gt_ref / width

        self.logger.info(
            f"  RANSAC plane: width={width*100:.1f}cm, "
            f"inlier={inlier_ratio:.2f}, scale={scale:.3f}"
        )
        return scale

    def _segment_gripper_structure(
        self,
        pts: np.ndarray,
        gripper_opening: float,
    ) -> Dict[str, np.ndarray]:
        """
        将重力对齐后的 gripper 点云分割为 finger / crossbar / servo 三层。

        策略：沿 z_grav 轴从底部往上按预期部件厚度切片。

        Args:
            pts: (N, 3) 重力对齐后的点云 [x_grav, y_grav, z_grav]
            gripper_opening: 当前开合度 [0, 1]

        Returns:
            {"finger_L": pts, "finger_R": pts, "crossbar": pts, "servo": pts}
            缺失部件返回空数组
        """
        empty = np.zeros((0, 3))
        result = {"finger_L": empty, "finger_R": empty,
                  "crossbar": empty, "servo": empty}

        if len(pts) < 50:
            return result

        z = pts[:, 2]
        z_min = float(np.percentile(z, 2))

        # 从底部往上按预期厚度切片（含 margin）
        finger_top = z_min + 0.055     # finger ~5.0cm + 0.5cm margin
        crossbar_top = finger_top + 0.035  # crossbar ~2.8cm + 0.7cm margin
        servo_top = crossbar_top + 0.050   # servo ~4.6cm + 0.4cm margin

        # 分层
        finger_mask = z < finger_top
        crossbar_mask = (z >= finger_top) & (z < crossbar_top)
        servo_mask = (z >= crossbar_top) & (z < servo_top)
        # servo_top 以上 → forearm, 丢弃

        result["crossbar"] = pts[crossbar_mask]
        result["servo"] = pts[servo_mask]

        # Finger 分离
        finger_pts = pts[finger_mask]
        if len(finger_pts) < 10:
            pass  # keep empty
        elif gripper_opening > 0.3:
            # 张开时：沿 x_grav 做 DBSCAN 分左右
            x_finger = finger_pts[:, 0]
            x_med = float(np.median(x_finger))
            left_mask = x_finger < x_med
            right_mask = ~left_mask
            # 验证确实分成了两群（gap > 5mm）
            if left_mask.sum() > 5 and right_mask.sum() > 5:
                left_centroid_x = float(np.median(x_finger[left_mask]))
                right_centroid_x = float(np.median(x_finger[right_mask]))
                if abs(right_centroid_x - left_centroid_x) > 0.005:
                    result["finger_L"] = finger_pts[left_mask]
                    result["finger_R"] = finger_pts[right_mask]
                else:
                    # gap 太小，合为一体
                    result["finger_L"] = finger_pts
            else:
                result["finger_L"] = finger_pts
        else:
            # 闭合时：finger 合为一体，不分 L/R
            result["finger_L"] = finger_pts

        self.logger.info(
            f"  Structural segments: "
            f"finger_L={len(result['finger_L'])}, "
            f"finger_R={len(result['finger_R'])}, "
            f"crossbar={len(result['crossbar'])}, "
            f"servo={len(result['servo'])} pts"
        )
        return result

    def _measure_structural(
        self,
        segments: Dict[str, np.ndarray],
        gripper_opening: float,
    ) -> Dict[str, float]:
        """
        对每个部件独立测量并计算 scale。

        Args:
            segments: 分割结果 from _segment_gripper_structure
            gripper_opening: 当前开合度 [0, 1]

        Returns:
            字典包含各测量值和 scale
        """
        gt = self.gt
        centroid_gap_closed = gt.get("finger_centroid_gap_closed_m", 0.0)
        centroid_gap_delta = gt.get(
            "finger_centroid_gap_delta_m", gt.get("max_opening_m", 0.074),
        )
        result = {}

        def extent_percentile(pts, axis, lo=5, hi=95):
            """计算沿某轴的 [lo, hi] percentile extent"""
            vals = pts[:, axis]
            return float(np.percentile(vals, hi) - np.percentile(vals, lo))

        # 1. crossbar_width: crossbar 沿 x_grav 的 extent
        crossbar = segments.get("crossbar", np.zeros((0, 3)))
        if len(crossbar) >= 30:
            cw = extent_percentile(crossbar, axis=0)
            result["crossbar_width"] = cw
            if cw > 0.01:
                result["scale_crossbar"] = gt["crossbar"]["x"] / cw
            self.logger.info(f"    crossbar width: {cw*100:.1f}cm")

        # 2. servo_depth: servo 沿 y_grav 的 extent
        servo = segments.get("servo", np.zeros((0, 3)))
        if len(servo) >= 30:
            sd = extent_percentile(servo, axis=1)
            result["servo_depth"] = sd
            if sd > 0.01:
                result["scale_servo"] = gt["servo"]["y"] / sd
            self.logger.info(f"    servo depth: {sd*100:.1f}cm")

        # 3. finger_opening: 当 opening > 0.3 时，两 finger centroid 的 x 距离
        finger_L = segments.get("finger_L", np.zeros((0, 3)))
        finger_R = segments.get("finger_R", np.zeros((0, 3)))
        if len(finger_L) >= 10 and len(finger_R) >= 10 and gripper_opening > 0.3:
            cx_L = float(np.median(finger_L[:, 0]))
            cx_R = float(np.median(finger_R[:, 0]))
            measured_gap = abs(cx_R - cx_L)
            ref_opening = centroid_gap_closed + gripper_opening * centroid_gap_delta
            result["finger_opening_measured"] = measured_gap
            result["finger_opening_ref"] = ref_opening
            if measured_gap > 0.005:
                result["scale_finger_opening"] = ref_opening / measured_gap
            self.logger.info(
                f"    finger opening: measured={measured_gap*100:.1f}cm, "
                f"ref={ref_opening*100:.1f}cm"
            )

        # 4. finger_height: finger(L+R合并) 沿 z_grav 的 extent
        all_finger = np.concatenate(
            [f for f in [finger_L, finger_R] if len(f) > 0], axis=0
        ) if (len(finger_L) > 0 or len(finger_R) > 0) else np.zeros((0, 3))
        if len(all_finger) >= 20:
            fh = extent_percentile(all_finger, axis=2)
            result["finger_height"] = fh
            if fh > 0.01:
                result["scale_finger_height"] = gt["finger"]["z"] / fh
            self.logger.info(f"    finger height: {fh*100:.1f}cm")

        # 5. total_z: finger_bottom 到 servo_top 的 z 范围
        all_pts = np.concatenate(
            [s for s in segments.values() if len(s) > 0], axis=0
        ) if any(len(s) > 0 for s in segments.values()) else np.zeros((0, 3))
        if len(all_pts) >= 50:
            total_z = extent_percentile(all_pts, axis=2, lo=2, hi=98)
            result["total_z"] = total_z
            ref_total_z = 0.096  # finger 5.0 + crossbar 2.8 + gap ~1.8
            if total_z > 0.01:
                result["scale_total_z"] = ref_total_z / total_z
            self.logger.info(f"    total z: {total_z*100:.1f}cm")

        return result

    def _fuse_structural_scales(
        self,
        measurements: Dict[str, float],
    ) -> float:
        """
        多部件 scale 加权融合 + 一致性检查。

        权重:
        - crossbar_width: 1.0（最可靠，面积大、形状简单）
        - servo_depth: 0.6（较小、黑色表面点少）
        - finger_opening: 0.8（动态参考，当开度>0.3时）
        - finger_height: 0.3（经常遮挡）
        - total_z: 0.5（受分割边界影响）

        Returns:
            融合后的 scale factor, 或 1.0 如果无有效测量
        """
        weight_map = {
            "scale_crossbar": 1.0,
            "scale_servo": 0.6,
            "scale_finger_opening": 0.8,
            "scale_finger_height": 0.3,
            "scale_total_z": 0.5,
        }

        scales = []
        weights = []
        for key, w in weight_map.items():
            if key in measurements:
                s = measurements[key]
                if self.scale_min <= s <= self.scale_max:
                    scales.append(s)
                    weights.append(w)

        if not scales:
            self.logger.warning("  No valid structural scales, returning 1.0")
            return 1.0

        # 一致性检查: 如果 std/mean > 0.3, 只用 crossbar (最可靠)
        if len(scales) >= 2:
            mean_s = float(np.mean(scales))
            std_s = float(np.std(scales))
            if mean_s > 0 and std_s / mean_s > 0.3:
                self.logger.warning(
                    f"  Structural scales inconsistent "
                    f"(std/mean={std_s/mean_s:.2f}), "
                    f"using crossbar only"
                )
                if "scale_crossbar" in measurements:
                    return measurements["scale_crossbar"]
                # no crossbar, use highest-weight available
                return scales[0]

        # 加权平均
        w_sum = sum(weights)
        fused = sum(s * w for s, w in zip(scales, weights)) / w_sum
        self.logger.info(
            f"  Structural fused scale: {fused:.3f} "
            f"from {len(scales)} measurements"
        )
        return fused

    def apply_scale(self, metrics: ObjectMetrics, scale: float) -> ObjectMetrics:
        """
        对物体度量结果应用 scale 校正（in-place 修改）

        Args:
            metrics: 待校正的度量
            scale: scale factor

        Returns:
            校正后的 metrics（同一对象）
        """
        metrics.length *= scale
        metrics.width *= scale
        metrics.height *= scale
        return metrics
