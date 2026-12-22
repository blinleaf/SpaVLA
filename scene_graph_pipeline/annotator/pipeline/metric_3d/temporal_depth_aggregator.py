"""
时序深度聚合模块 (Temporal Depth Aggregation)

核心功能：
1. 从 episode 中选取 N 帧（均匀分布，优先高质量 mask 帧）
2. 并发调用 DA3 深度推理（通过 ServicePoolManager socket 连接池）
3. 逐像素聚合策略：trimmed_mean / median / confidence_weighted_median
4. 输出融合深度图 + 置信度图 + 帧间标准差图

Pipeline:
  多帧图像 → DA3并发推理(socket pool) → 深度校正 → 逐像素聚合 → 融合深度

Reference:
- Pipeline doc: annotation_pipeline_obj_3d_metric.md
"""

import asyncio
import numpy as np
from typing import List, Optional, Tuple, Dict, Any, TYPE_CHECKING
from dataclasses import dataclass
import logging
from PIL import Image

from annotator.pipeline.metric_3d.depth_corrector import DepthCorrector, DepthCorrectionResult

if TYPE_CHECKING:
    from annotator.services.pool.service_pool_manager import ServicePoolManager


@dataclass
class AggregatedDepthResult:
    """多帧聚合深度结果"""
    # 融合深度图
    depth_fused: np.ndarray  # (H, W) 米制深度

    # 质量指标
    confidence_map: np.ndarray  # (H, W) 置信度 [0, 1]
    std_map: np.ndarray  # (H, W) 帧间标准差（米）

    # 聚合信息
    n_frames_used: int  # 实际使用的帧数
    frame_indices: List[int]  # 使用的帧索引
    aggregation_method: str  # 聚合方法名称

    # 每帧的校正结果（可选，用于调试）
    per_frame_results: Optional[List[DepthCorrectionResult]] = None


class TemporalDepthAggregator:
    """
    时序深度聚合器

    从 episode 中选取多帧，聚合深度估计以提升稳健性。
    利用帧间噪声独立性，通过统计聚合降低单帧深度波动。
    """

    def __init__(
        self,
        depth_corrector: DepthCorrector,
        n_frames: int = 5,
        aggregation_method: str = "trimmed_mean",
        trim_ratio: float = 0.2,
        logger: Optional[logging.Logger] = None,
        pool_manager: Optional['ServicePoolManager'] = None
    ):
        """
        Args:
            depth_corrector: 深度校正器实例（sync fallback）
            n_frames: 聚合帧数（默认5）
            aggregation_method: 聚合方法 ("trimmed_mean", "median",
                                "confidence_weighted_median")
            trim_ratio: trimmed_mean 的裁剪比例（默认0.2，去掉最高/最低20%）
            logger: Logger实例
            pool_manager: 服务池管理器（启用并发 socket 推理）
        """
        self.depth_corrector = depth_corrector
        self.n_frames = n_frames
        self.aggregation_method = aggregation_method
        self.trim_ratio = trim_ratio
        self.logger = logger or logging.getLogger(__name__)
        self.pool_manager = pool_manager

    def select_frames(
        self,
        total_frames: int,
        quality_scores: Optional[np.ndarray] = None,
        n_frames: Optional[int] = None
    ) -> List[int]:
        """
        从 episode 中选取 N 帧用于聚合

        策略：均匀分布 + 优先选 mask 质量高的帧

        Args:
            total_frames: 总帧数
            quality_scores: (T,) 每帧质量分数（可选）
            n_frames: 覆盖默认帧数

        Returns:
            selected_indices: 选中的帧索引列表
        """
        n = n_frames or self.n_frames
        n = min(n, total_frames)

        if quality_scores is None:
            # 无质量分数：均匀采样
            indices = np.linspace(0, total_frames - 1, n, dtype=int).tolist()
            return sorted(set(indices))

        # 有质量分数：均匀分布 + 质量加权
        # 将帧分成 n 个区间，每个区间选质量最高的帧
        segment_size = total_frames / n
        selected = []

        for i in range(n):
            start = int(i * segment_size)
            end = int((i + 1) * segment_size)
            end = min(end, total_frames)

            if start >= end:
                continue

            # 在区间内选质量最高的帧
            segment_scores = quality_scores[start:end]
            best_local_idx = np.argmax(segment_scores)
            selected.append(start + best_local_idx)

        return sorted(set(selected))

    def aggregate_depths(
        self,
        images: List[Image.Image],
        intrinsics: np.ndarray,
        camera_name: str = "camera",
        frame_indices: Optional[List[int]] = None,
        quality_scores: Optional[np.ndarray] = None,
        confidence_maps: Optional[List[np.ndarray]] = None,
        return_per_frame: bool = False
    ) -> AggregatedDepthResult:
        """
        多帧深度聚合

        Args:
            images: 完整图像序列
            intrinsics: 相机内参 (3, 3)
            camera_name: 相机名称
            frame_indices: 指定帧索引（可选，否则自动选取）
            quality_scores: 每帧质量分数（用于帧选取）
            confidence_maps: DA3 置信度图列表（Phase 2 后可用）
            return_per_frame: 是否返回每帧结果

        Returns:
            AggregatedDepthResult 对象
        """
        # Step 1: 选取帧
        if frame_indices is None:
            frame_indices = self.select_frames(
                len(images), quality_scores
            )

        n_frames = len(frame_indices)
        self.logger.info(f"Aggregating depth from {n_frames} frames: {frame_indices}")

        # Step 2: 获取校正深度（并发 or 串行）
        if self.pool_manager is not None:
            self.logger.info("  Using async pool for concurrent depth inference")
            depth_stack, conf_stack, per_frame_results = self._infer_concurrent(
                images, intrinsics, camera_name, frame_indices,
                confidence_maps, return_per_frame
            )
        else:
            depth_stack, conf_stack, per_frame_results = self._infer_sequential(
                images, intrinsics, camera_name, frame_indices,
                confidence_maps, return_per_frame
            )

        # (N, H, W) 深度堆叠
        depth_array = np.stack(depth_stack, axis=0)

        # Step 3: 逐像素聚合
        method = self.aggregation_method

        if method == "trimmed_mean":
            depth_fused, std_map = self._aggregate_trimmed_mean(
                depth_array, self.trim_ratio
            )
        elif method == "median":
            depth_fused, std_map = self._aggregate_median(depth_array)
        elif method == "confidence_weighted_median":
            if len(conf_stack) == n_frames:
                conf_array = np.stack(conf_stack, axis=0)
            else:
                conf_array = None
            depth_fused, std_map = self._aggregate_confidence_weighted(
                depth_array, conf_array
            )
        else:
            raise ValueError(f"Unknown aggregation method: {method}")

        # Step 4: 计算置信度图
        confidence_map = self._compute_confidence_map(
            depth_array, std_map, n_frames
        )

        self.logger.info(
            f"  Aggregation complete: method={method}, "
            f"mean_std={std_map.mean()*1000:.1f}mm"
        )

        return AggregatedDepthResult(
            depth_fused=depth_fused,
            confidence_map=confidence_map,
            std_map=std_map,
            n_frames_used=n_frames,
            frame_indices=frame_indices,
            aggregation_method=method,
            per_frame_results=per_frame_results if return_per_frame else None
        )

    def _aggregate_trimmed_mean(
        self,
        depth_array: np.ndarray,
        trim_ratio: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Trimmed mean 聚合：去掉最高/最低 trim_ratio，取剩余均值

        Args:
            depth_array: (N, H, W) 深度堆叠
            trim_ratio: 裁剪比例

        Returns:
            depth_fused: (H, W) 融合深度
            std_map: (H, W) 标准差
        """
        N = depth_array.shape[0]

        if N <= 2:
            # 帧数太少，直接取均值
            depth_fused = np.mean(depth_array, axis=0)
            std_map = np.std(depth_array, axis=0)
            return depth_fused, std_map

        # 排序
        sorted_depths = np.sort(depth_array, axis=0)

        # 计算裁剪数量
        n_trim = max(1, int(N * trim_ratio))
        # 确保至少保留1帧
        n_trim = min(n_trim, (N - 1) // 2)

        # 裁剪后取均值
        trimmed = sorted_depths[n_trim:N - n_trim]
        depth_fused = np.mean(trimmed, axis=0)
        std_map = np.std(depth_array, axis=0)

        return depth_fused, std_map

    def _aggregate_median(
        self,
        depth_array: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        中位数聚合

        Args:
            depth_array: (N, H, W) 深度堆叠

        Returns:
            depth_fused: (H, W) 融合深度
            std_map: (H, W) 标准差
        """
        depth_fused = np.median(depth_array, axis=0)
        std_map = np.std(depth_array, axis=0)
        return depth_fused, std_map

    def _aggregate_confidence_weighted(
        self,
        depth_array: np.ndarray,
        confidence_array: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        置信度加权中位数聚合

        如果无置信度图，退化为普通中位数。

        Args:
            depth_array: (N, H, W) 深度堆叠
            confidence_array: (N, H, W) 置信度堆叠（可选）

        Returns:
            depth_fused: (H, W) 融合深度
            std_map: (H, W) 标准差
        """
        if confidence_array is None:
            self.logger.warning(
                "No confidence maps available, falling back to median"
            )
            return self._aggregate_median(depth_array)

        # 置信度加权均值
        # 归一化权重
        weights = confidence_array / (confidence_array.sum(axis=0, keepdims=True) + 1e-8)
        depth_fused = (depth_array * weights).sum(axis=0)
        std_map = np.std(depth_array, axis=0)

        return depth_fused, std_map

    def _compute_confidence_map(
        self,
        depth_array: np.ndarray,
        std_map: np.ndarray,
        n_frames: int
    ) -> np.ndarray:
        """
        计算融合置信度图

        基于：
        - 帧间一致性（标准差越小越好）
        - 使用帧数（越多越好）

        Args:
            depth_array: (N, H, W) 深度堆叠
            std_map: (H, W) 标准差
            n_frames: 使用帧数

        Returns:
            confidence: (H, W) 置信度 [0, 1]
        """
        # 一致性分数：std 越小越好
        # 使用 sigmoid-like 映射：std=0 → 1.0, std=0.1m → ~0.5
        consistency_score = np.exp(-std_map / 0.05)

        # 帧数分数
        frame_score = min(n_frames / 5.0, 1.0)

        # 有效深度分数（深度>0的比例）
        valid_ratio = (depth_array > 0.01).mean(axis=0)

        confidence = consistency_score * frame_score * valid_ratio
        return np.clip(confidence, 0.0, 1.0)

    # ----------------------------------------------------------------
    # 推理后端：串行 (fallback) / 并发 (socket pool)
    # ----------------------------------------------------------------

    def _infer_sequential(
        self,
        images: List[Image.Image],
        intrinsics: np.ndarray,
        camera_name: str,
        frame_indices: List[int],
        confidence_maps: Optional[List[np.ndarray]],
        return_per_frame: bool
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[DepthCorrectionResult]]:
        """
        串行逐帧推理（原有逻辑，通过 DepthCorrector sync 调用）
        """
        depth_stack = []
        conf_stack = []
        per_frame_results = []

        for idx in frame_indices:
            self.logger.debug(f"  Processing frame {idx} (sequential)...")

            depth_result = self.depth_corrector.correct_depth(
                images[idx],
                intrinsics,
                camera_name,
                return_intermediates=return_per_frame
            )

            depth_stack.append(depth_result.depth_corrected)
            per_frame_results.append(depth_result)

            if confidence_maps is not None and idx < len(confidence_maps):
                conf_stack.append(confidence_maps[idx])
            elif depth_result.confidence is not None:
                conf_stack.append(depth_result.confidence)

        return depth_stack, conf_stack, per_frame_results

    def _infer_concurrent(
        self,
        images: List[Image.Image],
        intrinsics: np.ndarray,
        camera_name: str,
        frame_indices: List[int],
        confidence_maps: Optional[List[np.ndarray]],
        return_per_frame: bool
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[DepthCorrectionResult]]:
        """
        并发推理（通过 ServicePoolManager socket 连接池）

        流程：
        1. 构建 N 个 DA3 infer 请求
        2. 通过 pool.batch_request() 并发发送
        3. 本地做 focal 转换 + 深度校正
        """
        loop = self._get_or_create_event_loop()
        return loop.run_until_complete(
            self._infer_concurrent_async(
                images, intrinsics, camera_name, frame_indices,
                confidence_maps, return_per_frame
            )
        )

    def _get_or_create_event_loop(self) -> asyncio.AbstractEventLoop:
        """获取或创建事件循环（兼容已有循环的场景）"""
        try:
            loop = asyncio.get_running_loop()
            # 已在 async 上下文中，不能 run_until_complete
            # 需要在新线程中运行
            raise RuntimeError(
                "Cannot use sync _infer_concurrent from async context. "
                "Use _infer_concurrent_async directly."
            )
        except RuntimeError as e:
            if "Cannot use sync" in str(e):
                raise
            # 没有运行中的循环，正常

        try:
            loop = asyncio.get_event_loop()
            if loop.is_closed():
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        return loop

    async def _infer_concurrent_async(
        self,
        images: List[Image.Image],
        intrinsics: np.ndarray,
        camera_name: str,
        frame_indices: List[int],
        confidence_maps: Optional[List[np.ndarray]],
        return_per_frame: bool
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[DepthCorrectionResult]]:
        """
        异步并发推理（通过 ServicePoolManager socket 连接池）

        流程：
        1. 构建 N 个 DA3 infer 请求（每帧一个）
        2. 通过 pool_manager.batch_request('da3', ...) 并发发送
        3. 本地做 focal 转换 + 深度校正
        4. 返回与 _infer_sequential 相同格式的结果

        Args:
            images: 完整图像序列
            intrinsics: 相机内参 (3, 3)
            camera_name: 相机名称
            frame_indices: 选中的帧索引
            confidence_maps: 外部置信度图（可选）
            return_per_frame: 是否保留每帧中间结果

        Returns:
            (depth_stack, conf_stack, per_frame_results)
        """
        # 预计算 focal 和校正参数
        # 优先使用 native_focal（原始相机焦距）用于 DA3 metric depth 转换
        if self.depth_corrector.native_focal is not None:
            focal = self.depth_corrector.native_focal
        else:
            focal = (intrinsics[0, 0] + intrinsics[1, 1]) / 2.0
        if camera_name in self.depth_corrector.correction_params:
            a, b = self.depth_corrector.correction_params[camera_name]
        else:
            a, b = 1.0, 0.0
            self.logger.warning(
                f"No correction params for {camera_name}, using uncorrected depth"
            )

        # Step 1: 构建请求列表
        requests = []
        for idx in frame_indices:
            np_image = np.array(images[idx])
            requests.append({
                'command': 'infer',
                'image': np_image,
                'resolution': 504
            })

        self.logger.info(
            f"  Sending {len(requests)} concurrent DA3 requests via pool..."
        )

        # Step 2: 并发发送
        responses = await self.pool_manager.batch_request(
            'da3', requests, max_concurrency=len(requests)
        )

        self.logger.info(
            f"  Received {len(responses)} responses, applying depth correction..."
        )

        # Step 3: 本地深度校正
        depth_stack = []
        conf_stack = []
        per_frame_results = []

        for i, (idx, resp) in enumerate(zip(frame_indices, responses)):
            depth_raw = resp['depth']
            if isinstance(depth_raw, list):
                depth_raw = np.array(depth_raw, dtype=np.float32)

            # focal 转米制: metric_depth = focal * net_output / 300
            depth_metric = focal * depth_raw / 300.0

            # 线性校正: depth_corrected = a * depth_metric + b
            depth_corrected = a * depth_metric + b

            depth_stack.append(depth_corrected)

            # 置信度处理
            conf_raw = resp.get('confidence', None)
            if confidence_maps is not None and idx < len(confidence_maps):
                conf_stack.append(confidence_maps[idx])
            elif conf_raw is not None:
                if isinstance(conf_raw, list):
                    conf_raw = np.array(conf_raw, dtype=np.float32)
                conf_stack.append(conf_raw)

            # 构建 DepthCorrectionResult
            result = DepthCorrectionResult(
                depth_corrected=depth_corrected,
                scale_a=a,
                bias_b=b,
                n_samples=0,
                rmse=0.0,
                inlier_ratio=1.0,
                depth_raw=depth_raw if return_per_frame else None,
                depth_metric=depth_metric if return_per_frame else None,
                confidence=conf_raw
            )
            per_frame_results.append(result)

            self.logger.debug(
                f"  Frame {idx}: depth range "
                f"[{depth_corrected.min():.3f}, {depth_corrected.max():.3f}]m"
            )

        return depth_stack, conf_stack, per_frame_results
