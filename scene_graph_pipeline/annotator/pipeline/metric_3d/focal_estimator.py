"""
焦距自动标定模块 (Focal Length Auto-Calibration)

核心功能：
三级策略估计焦距，替代固定 focal_scale=0.8：
1. DA3 内参估计：利用 DA3 多视角推理返回的 prediction.intrinsics
2. EEF 重投影优化：如有 robot states，最小化 EEF 重投影误差
3. 数据集查找表：bridge/fractal 已知相机的近似焦距

Reference:
- Pipeline doc: annotation_pipeline_obj_3d_metric.md
"""

import numpy as np
from typing import Optional, Tuple, Dict
from dataclasses import dataclass
import logging
from PIL import Image


# 已知数据集相机焦距查找表（像素单位，基于常见分辨率）
#
# 关键概念：native focal vs resized focal
# - original_focal: 相机原始焦距（对应 original_resolution）
# - fx_256/fy_256: 非等比缩放后的焦距（对应当前图像分辨率）
# - DA3 metric depth 公式 (depth = focal * raw / 300) 需要用 original_focal，
#   因为 DA3 不知道图像被缩放过，它的 metric 预测基于原始相机参数
# - K 矩阵反投影需要用 fx_256/fy_256，因为像素坐标在缩放后的空间
DATASET_FOCAL_TABLE: Dict[str, Dict] = {
    "bridge": {
        # BridgeData V2: 主视角 Intel RealSense D435 (over-the-shoulder)
        # 原始分辨率 640×480, D435 典型 fx≈fy≈607
        # OXE→LeRobot 转换用 tf.image.resize([256,256]) 非等比拉伸
        # fx_256 = 607 * 256/640 = 242.8
        # fy_256 = 607 * 256/480 = 323.7
        "camera": "Intel RealSense D435",
        "profile": "legacy_d435",
        "original_resolution": [640, 480],
        "original_focal": 607.0,
        "fx_256": 242.8,
        "fy_256": 323.7,
        "focal_scale_x": 0.949,  # 242.8/256
        "focal_scale_y": 1.265,  # 323.7/256
        "focal_scale": 0.949,  # 用 fx（较小值），保守估计
    },
    "fractal": {
        # Google Robot (Fractal) dataset: Intel RealSense D435
        # 典型分辨率 480x640, FOV ~69 degrees
        # focal ~ 640 / (2 * tan(34.5)) ~ 465
        "camera": "Intel RealSense D435",
        "original_resolution": [640, 480],
        "original_focal": 465.0,
        "focal_px_640": 465.0,
        "focal_px_320": 232.5,
        "focal_scale": 0.727,  # 465/640
    },
    "droid": {
        # DROID dataset: ZED 2 stereo camera
        # 典型分辨率 720x1280, FOV ~110 degrees
        # focal ~ 1280 / (2 * tan(55)) ~ 448
        "camera": "ZED 2",
        "original_resolution": [1280, 720],
        "original_focal": 448.0,
        "focal_px_1280": 448.0,
        "focal_px_640": 224.0,
        "focal_scale": 0.35,  # 448/1280
    },
}


# Bridge conversion artifacts do not retain camera identity or per-episode K.
# Keep the deployed legacy estimate and the exact SimplerEnv C920 proxy as
# explicit, auditable A/B profiles instead of silently claiming one universal K.
BRIDGE_INTRINSICS_PROFILES: Dict[str, Dict] = {
    "legacy_d435": {
        "camera": "Intel RealSense D435 (legacy approximation)",
        "source": "legacy_dataset_focal_table",
        "native_resolution": [640, 480],
        "fx": 607.0,
        # Preserve the deployed rounded 256px value fy=323.7 exactly.
        "fy": 606.9375,
        "cx": 320.0,
        "cy": 240.0,
    },
    "c920_proxy": {
        "camera": "Logitech C920 (SimplerEnv Bridge proxy)",
        "source": "simplerenv_bridge_camera_proxy",
        "native_resolution": [640, 480],
        "fx": 623.588,
        "fy": 623.588,
        "cx": 319.501,
        "cy": 239.545,
    },
}


def bridge_intrinsics_for_image(
    image_width: int,
    image_height: int,
    profile: str = "legacy_d435",
) -> Tuple[np.ndarray, str]:
    """Resolve an explicit Bridge intrinsics profile at the current size."""
    profile_name = str(profile or "legacy_d435").strip().lower()
    if profile_name not in BRIDGE_INTRINSICS_PROFILES:
        raise ValueError(
            f"unknown Bridge intrinsics profile: {profile_name}; expected one "
            f"of {sorted(BRIDGE_INTRINSICS_PROFILES)}"
        )
    spec = BRIDGE_INTRINSICS_PROFILES[profile_name]
    native_width, native_height = spec["native_resolution"]
    scale_x = float(image_width) / float(native_width)
    scale_y = float(image_height) / float(native_height)
    intrinsics = np.array([
        [spec["fx"] * scale_x, 0.0, spec["cx"] * scale_x],
        [0.0, spec["fy"] * scale_y, spec["cy"] * scale_y],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    source = (
        f"bridge_intrinsics_profile:{profile_name}:"
        f"{spec['source']}:{spec['camera']}"
    )
    return intrinsics, source


def get_native_focal(
    dataset_name: Optional[str],
    image_width: int,
    image_height: int,
) -> Optional[float]:
    """
    计算 DA3 metric depth 公式所需的 native focal。

    DA3 公式: metric_depth = focal * raw / 300
    这里的 focal 应该是原始相机焦距（original_focal），而不是缩放后的焦距。

    原因：DA3 不知道图像被缩放过，它的 metric 预测假设输入图像的焦距
    等于原始相机焦距。如果用缩放后的焦距（如 283.25），metric depth 会
    系统性偏小 original_focal/resized_focal 倍（如 607/283.25 = 2.14x）。

    Args:
        dataset_name: 数据集名称
        image_width: 当前图像宽度
        image_height: 当前图像高度

    Returns:
        native focal (像素), 或 None（未知数据集）
    """
    if dataset_name is None:
        return None

    name = dataset_name.lower()
    if name not in DATASET_FOCAL_TABLE:
        return None

    table = DATASET_FOCAL_TABLE[name]
    original_focal = table.get("original_focal")
    if original_focal is None:
        return None

    return float(original_focal)


@dataclass
class FocalEstimateResult:
    """焦距估计结果"""
    focal_px: float  # 估计焦距（像素），fx 和 fy 的平均
    focal_scale: float  # 焦距/图像宽度
    method: str  # 使用的方法
    confidence: float  # 置信度 [0, 1]
    details: Optional[Dict] = None  # 额外信息
    # 非方形像素时 fx ≠ fy
    fx: Optional[float] = None
    fy: Optional[float] = None


class FocalEstimator:
    """
    焦距自动估计器

    三级策略：DA3内参 → EEF重投影 → 数据集查找表
    """

    def __init__(
        self,
        logger: Optional[logging.Logger] = None
    ):
        self.logger = logger or logging.getLogger(__name__)

    def estimate_focal(
        self,
        image_width: int,
        image_height: int,
        dataset_name: Optional[str] = None,
        da3_intrinsics: Optional[np.ndarray] = None,
        eef_data: Optional[Dict] = None,
        fallback_scale: float = 0.8
    ) -> FocalEstimateResult:
        """
        估计焦距（三级策略）

        Args:
            image_width: 图像宽度
            image_height: 图像高度
            dataset_name: 数据集名称（用于查找表）
            da3_intrinsics: DA3 返回的内参矩阵 (3,3)
            eef_data: EEF 数据字典（用于重投影优化）
            fallback_scale: 最终 fallback 的焦距比例

        Returns:
            FocalEstimateResult
        """
        # Strategy 1: DA3 内参估计
        if da3_intrinsics is not None:
            result = self._estimate_from_da3(
                da3_intrinsics, image_width
            )
            if result is not None:
                self.logger.info(
                    f"Focal estimated from DA3 intrinsics: "
                    f"{result.focal_px:.1f}px "
                    f"(scale={result.focal_scale:.3f})"
                )
                return result

        # Strategy 2: EEF 重投影优化
        if eef_data is not None:
            result = self._estimate_from_eef(
                eef_data, image_width, image_height
            )
            if result is not None:
                self.logger.info(
                    f"Focal estimated from EEF reprojection: "
                    f"{result.focal_px:.1f}px "
                    f"(scale={result.focal_scale:.3f})"
                )
                return result

        # Strategy 3: 数据集查找表
        if dataset_name is not None:
            result = self._estimate_from_lookup(
                dataset_name, image_width
            )
            if result is not None:
                self.logger.info(
                    f"Focal estimated from dataset lookup "
                    f"({dataset_name}): "
                    f"{result.focal_px:.1f}px "
                    f"(scale={result.focal_scale:.3f})"
                )
                return result

        # Fallback: 固定比例
        focal_px = image_width * fallback_scale
        self.logger.warning(
            f"Using fallback focal scale={fallback_scale}: "
            f"{focal_px:.1f}px"
        )
        return FocalEstimateResult(
            focal_px=focal_px,
            focal_scale=fallback_scale,
            method="fallback",
            confidence=0.3
        )

    def _estimate_from_da3(
        self,
        intrinsics: np.ndarray,
        image_width: int
    ) -> Optional[FocalEstimateResult]:
        """
        从 DA3 返回的内参矩阵估计焦距

        Args:
            intrinsics: (3, 3) 内参矩阵
            image_width: 图像宽度

        Returns:
            FocalEstimateResult or None
        """
        try:
            fx = intrinsics[0, 0]
            fy = intrinsics[1, 1]

            if fx <= 0 or fy <= 0:
                return None

            focal = (fx + fy) / 2.0
            scale = focal / image_width

            # 合理性检查
            if scale < 0.2 or scale > 3.0:
                self.logger.warning(
                    f"DA3 focal scale {scale:.3f} out of "
                    f"reasonable range [0.2, 3.0]"
                )
                return None

            return FocalEstimateResult(
                focal_px=focal,
                focal_scale=scale,
                method="da3_intrinsics",
                confidence=0.8,
                details={"fx": float(fx), "fy": float(fy)}
            )
        except Exception as e:
            self.logger.warning(f"DA3 intrinsics parsing failed: {e}")
            return None

    def _estimate_from_eef(
        self,
        eef_data: Dict,
        image_width: int,
        image_height: int
    ) -> Optional[FocalEstimateResult]:
        """
        通过最小化 EEF 重投影误差估计焦距

        Args:
            eef_data: {
                'positions_3d': (N, 3),  # EEF 3D 位置
                'points_2d': (N, 2),     # EEF 2D 图像坐标
                'visibility': (N,) bool  # 可见性
            }
            image_width: 图像宽度
            image_height: 图像高度

        Returns:
            FocalEstimateResult or None
        """
        try:
            positions = eef_data['positions_3d']
            points_2d = eef_data['points_2d']
            visibility = eef_data['visibility']

            # 筛选可见帧
            valid = visibility.astype(bool)
            if valid.sum() < 5:
                return None

            pos_valid = positions[valid]
            pts_valid = points_2d[valid]

            cx = image_width / 2.0
            cy = image_height / 2.0

            # 网格搜索焦距
            best_focal = image_width * 0.8
            best_error = float('inf')

            for scale in np.linspace(0.3, 1.5, 50):
                f = image_width * scale

                # 简化投影: u = f * X/Z + cx
                Z = pos_valid[:, 2]
                valid_z = Z > 0.01
                if valid_z.sum() < 3:
                    continue

                u_proj = f * pos_valid[valid_z, 0] / Z[valid_z] + cx
                v_proj = f * pos_valid[valid_z, 1] / Z[valid_z] + cy

                u_gt = pts_valid[valid_z, 0]
                v_gt = pts_valid[valid_z, 1]

                error = np.sqrt(
                    ((u_proj - u_gt) ** 2 + (v_proj - v_gt) ** 2).mean()
                )

                if error < best_error:
                    best_error = error
                    best_focal = f

            scale = best_focal / image_width

            # 合理性检查
            if scale < 0.2 or scale > 3.0:
                return None
            if best_error > 50.0:
                self.logger.warning(
                    f"EEF reprojection error too high: "
                    f"{best_error:.1f}px"
                )
                return None

            confidence = max(0.4, 1.0 - best_error / 50.0)

            return FocalEstimateResult(
                focal_px=best_focal,
                focal_scale=scale,
                method="eef_reprojection",
                confidence=confidence,
                details={
                    "reproj_error_px": float(best_error),
                    "n_samples": int(valid.sum())
                }
            )
        except Exception as e:
            self.logger.warning(f"EEF focal estimation failed: {e}")
            return None

    def _estimate_from_lookup(
        self,
        dataset_name: str,
        image_width: int
    ) -> Optional[FocalEstimateResult]:
        """
        从数据集查找表获取焦距

        Args:
            dataset_name: 数据集名称
            image_width: 图像宽度

        Returns:
            FocalEstimateResult or None
        """
        name = dataset_name.lower()
        if name not in DATASET_FOCAL_TABLE:
            return None

        table = DATASET_FOCAL_TABLE[name]
        focal_scale = table.get("focal_scale", 0.8)
        focal_px = image_width * focal_scale

        # 非等比缩放时 fx ≠ fy
        fx = table.get("fx_256", focal_px)
        fy = table.get("fy_256", focal_px)

        return FocalEstimateResult(
            focal_px=focal_px,
            focal_scale=focal_scale,
            method=f"dataset_lookup_{name}",
            confidence=0.7,
            details={"dataset": name, "table": table},
            fx=fx,
            fy=fy,
        )
