"""
物体分割模块 (Object Segmentation)

核心功能：
1. 使用Grounded SAM2进行物体分割和追踪
2. Mask interior提取（腐蚀，避免SAM边界误差）
3. 质量评分和过滤

Pipeline:
  文本prompt → Grounded SAM2 → mask track → interior mask

用于后续：
- mask + depth → 3D点采样
- 度量估计（不需要完整点云）

Reference:
- Grounded SAM2: https://github.com/IDEA-Research/Grounded-SAM-2
- Pipeline doc: annotation_pipeline_obj_3d_metric.md
"""

import numpy as np
import cv2
from scipy import ndimage
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
from PIL import Image
import logging

from annotator.utils.grounded_sam2_client import GroundedSAM2Client
from annotator.utils.cotracker_client import CoTrackerClient


@dataclass
class MaskTrack:
    """单个物体的mask轨迹"""
    object_id: int  # 物体ID
    masks: List[np.ndarray]  # (T,) list of (H, W) bool masks
    scores: List[float]  # (T,) 分割置信度
    bboxes: List[np.ndarray]  # (T,) list of (4,) [x1, y1, x2, y2]
    text_label: str  # 文本标签（如"cup", "bottle"）

    def __len__(self):
        return len(self.masks)

    def get_interior_masks(self, erosion_size: int = 0) -> List[np.ndarray]:
        """
        获取interior masks（可选腐蚀后的高置信区域）

        注意：默认erosion_size=0（不腐蚀），因为：
        1. 腐蚀会移除边缘点，导致深度范围估计不准
        2. 4层离群点过滤已经能处理边界误差
        3. 只有当SAM mask有明显boundary bleeding时才需要腐蚀

        Args:
            erosion_size: 腐蚀核大小（像素），0表示不腐蚀

        Returns:
            interior_masks: list of (H, W) bool masks
        """
        # 如果不需要腐蚀，直接返回原始mask
        if erosion_size <= 0:
            return [mask.astype(bool) for mask in self.masks]

        interior_masks = []
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erosion_size, erosion_size))

        for mask in self.masks:
            # 转换为uint8
            mask_uint8 = (mask * 255).astype(np.uint8)

            # 腐蚀
            eroded = cv2.erode(mask_uint8, kernel, iterations=1)

            interior_masks.append(eroded > 0)

        return interior_masks

    def get_masks_for_depth(self, boundary_filter_mode: str = 'none') -> List[np.ndarray]:
        """
        获取用于深度采样的masks（专门用于3D度量估计）

        支持多种边界处理模式：
        - 'none': 不做边界处理，保留完整mask（推荐，依赖离群点过滤）
        - 'light': 轻微腐蚀（1-2像素），仅处理极端边界情况
        - 'moderate': 中等腐蚀（3-5像素），用于SAM边界明显有问题时

        Args:
            boundary_filter_mode: 边界处理模式

        Returns:
            masks: list of (H, W) bool masks
        """
        if boundary_filter_mode == 'none':
            return [mask.astype(bool) for mask in self.masks]
        elif boundary_filter_mode == 'light':
            return self.get_interior_masks(erosion_size=2)
        elif boundary_filter_mode == 'moderate':
            return self.get_interior_masks(erosion_size=4)
        else:
            raise ValueError(f"Unknown boundary_filter_mode: {boundary_filter_mode}")

    def get_mask_centroids(self) -> np.ndarray:
        """
        获取mask质心（用于跨视角匹配）

        Returns:
            centroids: (T, 2) [u, v]
        """
        centroids = []

        for mask in self.masks:
            if mask.sum() == 0:
                centroids.append([np.nan, np.nan])
                continue

            # 计算质心
            y_coords, x_coords = np.where(mask)
            centroid_x = x_coords.mean()
            centroid_y = y_coords.mean()

            centroids.append([centroid_x, centroid_y])

        return np.array(centroids)

    def get_quality_scores(self) -> np.ndarray:
        """
        获取每帧质量分数

        综合考虑：
        - 分割置信度
        - mask面积（太小/太大都不好）
        - mask完整性（bbox填充率）

        Returns:
            scores: (T,) 质量分数 [0, 1]
        """
        quality_scores = []

        for mask, score, bbox in zip(self.masks, self.scores, self.bboxes):
            if mask.sum() == 0:
                quality_scores.append(0.0)
                continue

            # 1. 分割置信度
            conf_score = score

            # 2. 面积分数（假设合理范围 0.5% - 30% 图像）
            H, W = mask.shape
            area_ratio = mask.sum() / (H * W)
            if area_ratio < 0.005 or area_ratio > 0.3:
                area_score = 0.5  # 惩罚过小或过大
            else:
                area_score = 1.0

            # 3. 完整性分数（mask占bbox的比例）
            x1, y1, x2, y2 = bbox
            bbox_area = (x2 - x1) * (y2 - y1)
            if bbox_area > 0:
                fill_ratio = mask.sum() / bbox_area
                fill_score = min(fill_ratio / 0.7, 1.0)  # 期望70%+填充
            else:
                fill_score = 0.0

            # 综合分数
            final_score = conf_score * 0.5 + area_score * 0.25 + fill_score * 0.25
            quality_scores.append(final_score)

        return np.array(quality_scores)


@dataclass
class SegmentationResult:
    """多物体分割结果"""
    tracks: List[MaskTrack]  # 物体track列表
    frame_count: int  # 总帧数
    camera_name: str  # 相机名称

    def __len__(self):
        return len(self.tracks)

    def get_track_by_id(self, object_id: int) -> Optional[MaskTrack]:
        """根据ID获取track"""
        for track in self.tracks:
            if track.object_id == object_id:
                return track
        return None

    def get_frame_masks(self, frame_idx: int) -> List[Tuple[int, np.ndarray, float]]:
        """
        获取某一帧的所有masks

        Returns:
            list of (object_id, mask, score)
        """
        frame_masks = []
        for track in self.tracks:
            if frame_idx < len(track.masks):
                frame_masks.append((
                    track.object_id,
                    track.masks[frame_idx],
                    track.scores[frame_idx]
                ))
        return frame_masks


class ObjectSegmenter:
    """
    物体分割器

    使用Grounded SAM2进行多物体分割和追踪
    """

    def __init__(
        self,
        gsam2_client: GroundedSAM2Client,
        logger: Optional[logging.Logger] = None,
        use_video_propagation: bool = False,
        cotracker_client: Optional[CoTrackerClient] = None
    ):
        """
        Args:
            gsam2_client: Grounded SAM2客户端
            logger: Logger实例
            use_video_propagation: 是否使用SAM2视频传播（Phase 3）
            cotracker_client: CoTracker客户端（用于点追踪稳定化）
        """
        self.gsam2_client = gsam2_client
        self.logger = logger or logging.getLogger(__name__)
        self.use_video_propagation = use_video_propagation
        self.cotracker_client = cotracker_client

    def segment_objects(
        self,
        images: List[Image.Image],
        text_prompts: List[str],
        camera_name: str = "camera",
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
        track_confidence: float = 0.5
    ) -> SegmentationResult:
        """
        分割和追踪多个物体

        Args:
            images: 图像序列 (T张)
            text_prompts: 物体文本提示列表，如 ["cup", "bottle", "apple"]
            camera_name: 相机名称
            box_threshold: Grounding box阈值
            text_threshold: Grounding text阈值
            track_confidence: 追踪置信度阈值

        Returns:
            SegmentationResult对象
        """
        self.logger.info(f"Segmenting objects for {camera_name}...")
        self.logger.info(f"  Frames: {len(images)}")
        self.logger.info(f"  Prompts: {text_prompts}")

        tracks = []

        for prompt_idx, prompt in enumerate(text_prompts):
            self.logger.info(f"\n  Tracking '{prompt}' (#{prompt_idx})...")

            track = self._track_single_object(
                images,
                prompt,
                object_id=prompt_idx,
                box_threshold=box_threshold,
                text_threshold=text_threshold
            )

            if track is not None:
                # 过滤低质量帧
                quality = track.get_quality_scores()
                valid_ratio = (quality > track_confidence).sum() / len(quality)

                self.logger.info(f"    Tracked {len(track)} frames")
                self.logger.info(f"    Valid frames: {(quality > track_confidence).sum()}/{len(quality)} ({valid_ratio*100:.1f}%)")
                self.logger.info(f"    Avg quality: {quality.mean():.3f}")

                if valid_ratio > 0.3:  # 至少30%帧有效
                    tracks.append(track)
                else:
                    self.logger.warning(f"    ⚠️  Too few valid frames, skipping '{prompt}'")

        self.logger.info(f"\n✓ Segmentation completed: {len(tracks)} objects tracked")

        return SegmentationResult(
            tracks=tracks,
            frame_count=len(images),
            camera_name=camera_name
        )

    def _track_single_object(
        self,
        images: List[Image.Image],
        text_prompt: str,
        object_id: int,
        box_threshold: float,
        text_threshold: float
    ) -> Optional[MaskTrack]:
        """
        追踪单个物体

        策略：
        1. 首帧用Grounded SAM2检测+分割
        2. 后续帧用SAM2 video predictor追踪

        Args:
            images: 图像序列
            text_prompt: 物体文本提示
            object_id: 物体ID
            box_threshold: Grounding阈值
            text_threshold: Text阈值

        Returns:
            MaskTrack or None（检测失败）
        """
        # Step 1: 首帧检测
        first_image = images[0]

        try:
            result = self.gsam2_client.detect_and_segment(
                image=first_image,
                text_prompt=text_prompt,
                box_threshold=box_threshold,
                text_threshold=text_threshold
            )
        except Exception as e:
            self.logger.warning(f"    Failed to detect '{text_prompt}': {e}")
            return None

        if result['num_detections'] == 0:
            self.logger.warning(f"    No detection for '{text_prompt}' in first frame")
            return None

        # 取最高置信度的检测
        best_idx = np.argmax(result['detection_scores'])
        first_mask = result['masks'][best_idx]
        first_score = result['detection_scores'][best_idx]
        first_bbox = result['boxes'][best_idx]

        # Step 2: 后续帧追踪
        # 优先使用SAM2 video predictor（时序一致），fallback到逐帧检测
        if self.use_video_propagation and len(images) > 1:
            track = self._track_with_video_propagation(
                images, first_mask, first_score, first_bbox,
                text_prompt, object_id
            )
            if track is not None:
                return track
            self.logger.warning(
                f"    Video propagation failed, falling back to per-frame detection"
            )

        # Try CoTracker-guided tracking before plain per-frame fallback
        if self.cotracker_client is not None and len(images) > 1:
            try:
                track = self._track_with_cotracker_guidance(
                    images, first_mask, first_score, first_bbox,
                    text_prompt, object_id, box_threshold, text_threshold
                )
                if track is not None:
                    return track
                self.logger.warning(
                    f"    CoTracker-guided tracking failed, falling back to per-frame"
                )
            except Exception as e:
                self.logger.warning(
                    f"    CoTracker-guided tracking exception: {e}, falling back to per-frame"
                )

        # Fallback: 逐帧检测 + IoU匹配
        return self._track_per_frame(
            images, first_mask, first_score, first_bbox,
            text_prompt, object_id, box_threshold, text_threshold
        )

    def _track_with_video_propagation(
        self,
        images: List[Image.Image],
        first_mask: np.ndarray,
        first_score: float,
        first_bbox: np.ndarray,
        text_prompt: str,
        object_id: int
    ) -> Optional[MaskTrack]:
        """
        使用SAM2 Video Predictor传播mask

        Args:
            images: 图像序列
            first_mask: 首帧mask
            first_score: 首帧分数
            first_bbox: 首帧bbox
            text_prompt: 物体文本提示
            object_id: 物体ID

        Returns:
            MaskTrack or None（传播失败）
        """
        try:
            frames_np = [np.array(img) for img in images]
            init_masks = {object_id: first_mask.astype(bool)}

            result = self.gsam2_client.propagate_video_masks(
                frames=frames_np,
                init_masks=init_masks,
                init_frame_idx=0
            )

            if 'error' in result:
                self.logger.warning(f"    Video propagation error: {result['error']}")
                return None

            obj_masks = result['masks'].get(object_id, [])
            obj_scores = result['scores'].get(object_id, [])

            if len(obj_masks) != len(images):
                self.logger.warning(
                    f"    Frame count mismatch: {len(obj_masks)} vs {len(images)}"
                )
                return None

            # 从masks计算bboxes
            bboxes = []
            for mask in obj_masks:
                if mask.sum() > 0:
                    ys, xs = np.where(mask)
                    bboxes.append(np.array([
                        xs.min(), ys.min(), xs.max(), ys.max()
                    ]))
                else:
                    bboxes.append(first_bbox)

            self.logger.info(f"    Video propagation: {len(obj_masks)} frames")

            return MaskTrack(
                object_id=object_id,
                masks=obj_masks,
                scores=obj_scores,
                bboxes=bboxes,
                text_label=text_prompt
            )

        except Exception as e:
            self.logger.warning(f"    Video propagation exception: {e}")
            return None

    def _track_per_frame(
        self,
        images: List[Image.Image],
        first_mask: np.ndarray,
        first_score: float,
        first_bbox: np.ndarray,
        text_prompt: str,
        object_id: int,
        box_threshold: float,
        text_threshold: float
    ) -> MaskTrack:
        """
        逐帧检测 + IoU匹配追踪（fallback方法）
        """
        masks = [first_mask]
        scores = [first_score]
        bboxes = [first_bbox]

        for i in range(1, len(images)):
            try:
                result_frame = self.gsam2_client.detect_and_segment(
                    image=images[i],
                    text_prompt=text_prompt,
                    box_threshold=box_threshold,
                    text_threshold=text_threshold
                )

                if result_frame['num_detections'] > 0:
                    best_match_idx = self._find_best_match(
                        masks[-1], result_frame['masks']
                    )
                    masks.append(result_frame['masks'][best_match_idx])
                    scores.append(result_frame['detection_scores'][best_match_idx])
                    bboxes.append(result_frame['boxes'][best_match_idx])
                else:
                    masks.append(np.zeros_like(masks[-1]))
                    scores.append(0.0)
                    bboxes.append(bboxes[-1])

            except Exception as e:
                masks.append(np.zeros_like(masks[-1]))
                scores.append(0.0)
                bboxes.append(bboxes[-1])

        return MaskTrack(
            object_id=object_id,
            masks=masks,
            scores=scores,
            bboxes=bboxes,
            text_label=text_prompt
        )

    # ── CoTracker-guided tracking methods ────────────────────────────────

    @staticmethod
    def _sample_points_from_mask(mask: np.ndarray, n_points: int = 8) -> np.ndarray:
        """
        从mask内部采样点（距离变换，远离边界优先）

        Args:
            mask: (H, W) bool mask
            n_points: 采样点数

        Returns:
            points: (N, 2) 坐标 [x, y]
        """
        mask_uint8 = mask.astype(np.uint8) * 255
        dist = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)

        # 取距离最大的候选点
        ys, xs = np.where(dist > 0)
        if len(ys) == 0:
            return np.empty((0, 2), dtype=np.float32)

        dist_vals = dist[ys, xs]
        # 按距离降序排列
        order = np.argsort(-dist_vals)

        # 贪心采样：每次选距离变换值最大且与已选点不太近的点
        selected = []
        min_dist_between = max(mask.shape) * 0.05  # 至少隔开图像的5%

        for idx in order:
            pt = np.array([xs[idx], ys[idx]], dtype=np.float32)
            too_close = False
            for sp in selected:
                if np.linalg.norm(pt - sp) < min_dist_between:
                    too_close = True
                    break
            if not too_close:
                selected.append(pt)
            if len(selected) >= n_points:
                break

        if len(selected) == 0:
            # fallback: 取距离最大的点
            best = order[0]
            selected.append(np.array([xs[best], ys[best]], dtype=np.float32))

        return np.array(selected, dtype=np.float32)

    def _track_points_cotracker(
        self,
        images: List[Image.Image],
        init_points: np.ndarray,
        init_frame_idx: int = 0
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        用CoTracker追踪点并计算每帧bbox

        Args:
            images: 图像序列
            init_points: (N, 2) 初始点 [x, y]
            init_frame_idx: 初始帧索引

        Returns:
            tracks: (T, N, 2) 轨迹
            visibility: (T, N) bool
            bboxes_per_frame: (T, 4) 每帧的追踪bbox [x1, y1, x2, y2]
        """
        if self.cotracker_client is None or len(init_points) == 0:
            return None, None, None

        # 构建视频 (T, H, W, 3)
        video = np.stack([np.array(img) for img in images], axis=0)

        # 构建queries (N, 3) [t, x, y]
        N = len(init_points)
        queries = np.zeros((N, 3), dtype=np.float32)
        queries[:, 0] = init_frame_idx
        queries[:, 1] = init_points[:, 0]  # x
        queries[:, 2] = init_points[:, 1]  # y

        tracks, visibility = self.cotracker_client.track(
            video=video,
            queries=queries,
            backward_tracking=False
        )

        if tracks is None or visibility is None:
            return None, None, None

        # tracks: (T, N, 2), visibility: (T, N)
        T = len(images)

        # 计算每帧的追踪bbox
        bboxes_per_frame = np.zeros((T, 4), dtype=np.float32)
        H, W = video.shape[1], video.shape[2]

        for t in range(T):
            vis_mask = visibility[t].astype(bool)
            if vis_mask.sum() >= 2:
                vis_pts = tracks[t][vis_mask]  # (M, 2) [x, y]
                x1 = max(0, vis_pts[:, 0].min())
                y1 = max(0, vis_pts[:, 1].min())
                x2 = min(W, vis_pts[:, 0].max())
                y2 = min(H, vis_pts[:, 1].max())
                # 扩展bbox 20%
                w, h = x2 - x1, y2 - y1
                pad_x, pad_y = w * 0.2, h * 0.2
                bboxes_per_frame[t] = [
                    max(0, x1 - pad_x), max(0, y1 - pad_y),
                    min(W, x2 + pad_x), min(H, y2 + pad_y)
                ]
            else:
                # 不够可见点时用NaN标记
                bboxes_per_frame[t] = [np.nan, np.nan, np.nan, np.nan]

        return tracks, visibility, bboxes_per_frame

    def _track_with_cotracker_guidance(
        self,
        images: List[Image.Image],
        first_mask: np.ndarray,
        first_score: float,
        first_bbox: np.ndarray,
        text_prompt: str,
        object_id: int,
        box_threshold: float,
        text_threshold: float,
        n_sample_points: int = 8,
        iou_weight: float = 0.5,
        bbox_overlap_weight: float = 0.5
    ) -> Optional[MaskTrack]:
        """
        CoTracker引导的逐帧检测追踪

        首帧SAM2检测 → 采样点 → CoTracker追踪 →
        后续帧用CoTracker bbox约束SAM2匹配

        Args:
            images: 图像序列
            first_mask: 首帧mask
            first_score: 首帧分数
            first_bbox: 首帧bbox
            text_prompt: 物体文本提示
            object_id: 物体ID
            box_threshold: Grounding阈值
            text_threshold: Text阈值
            n_sample_points: mask内采样点数
            iou_weight: IoU匹配权重
            bbox_overlap_weight: CoTracker bbox overlap匹配权重

        Returns:
            MaskTrack or None
        """
        # Step 1: 从首帧mask采样点
        sample_pts = self._sample_points_from_mask(first_mask, n_points=n_sample_points)
        if len(sample_pts) == 0:
            self.logger.warning(f"    No sample points from mask, skipping CoTracker")
            return None

        self.logger.info(f"    CoTracker: sampled {len(sample_pts)} points from first mask")

        # Step 2: CoTracker追踪
        tracks, visibility, ct_bboxes = self._track_points_cotracker(
            images, sample_pts, init_frame_idx=0
        )
        if tracks is None:
            return None

        self.logger.info(f"    CoTracker: tracked {tracks.shape[1]} points across {tracks.shape[0]} frames")

        # Step 3: 逐帧检测 + CoTracker bbox引导匹配
        masks = [first_mask]
        scores = [first_score]
        bboxes = [first_bbox]

        for i in range(1, len(images)):
            ct_bbox = ct_bboxes[i]  # [x1, y1, x2, y2] from CoTracker
            has_ct_bbox = not np.any(np.isnan(ct_bbox))

            try:
                result_frame = self.gsam2_client.detect_and_segment(
                    image=images[i],
                    text_prompt=text_prompt,
                    box_threshold=box_threshold,
                    text_threshold=text_threshold
                )

                if result_frame['num_detections'] > 0:
                    best_idx = self._find_best_match_guided(
                        prev_mask=masks[-1],
                        curr_masks=result_frame['masks'],
                        curr_bboxes=result_frame['boxes'],
                        ct_bbox=ct_bbox if has_ct_bbox else None,
                        iou_weight=iou_weight,
                        bbox_overlap_weight=bbox_overlap_weight
                    )
                    masks.append(result_frame['masks'][best_idx])
                    scores.append(result_frame['detection_scores'][best_idx])
                    bboxes.append(result_frame['boxes'][best_idx])
                elif has_ct_bbox:
                    # SAM2没检测到但CoTracker有位置 → 生成fallback mask
                    fb_mask = self._generate_fallback_mask_from_points(
                        tracks[i], visibility[i],
                        (first_mask.shape[0], first_mask.shape[1])
                    )
                    masks.append(fb_mask)
                    scores.append(0.3)  # low confidence fallback
                    bboxes.append(ct_bbox.astype(np.float64))
                else:
                    masks.append(np.zeros_like(masks[-1]))
                    scores.append(0.0)
                    bboxes.append(bboxes[-1])

            except Exception as e:
                masks.append(np.zeros_like(masks[-1]))
                scores.append(0.0)
                bboxes.append(bboxes[-1])

        return MaskTrack(
            object_id=object_id,
            masks=masks,
            scores=scores,
            bboxes=bboxes,
            text_label=text_prompt
        )

    def _find_best_match_guided(
        self,
        prev_mask: np.ndarray,
        curr_masks: List[np.ndarray],
        curr_bboxes: List[np.ndarray],
        ct_bbox: Optional[np.ndarray],
        iou_weight: float = 0.5,
        bbox_overlap_weight: float = 0.5
    ) -> int:
        """
        CoTracker引导的匹配：IoU + CoTracker bbox overlap加权

        Args:
            prev_mask: 前一帧mask (H, W)
            curr_masks: 当前帧mask列表
            curr_bboxes: 当前帧bbox列表
            ct_bbox: CoTracker预测bbox [x1, y1, x2, y2] 或 None
            iou_weight: IoU权重
            bbox_overlap_weight: bbox overlap权重

        Returns:
            best_idx
        """
        best_score = -1.0
        best_idx = 0

        for idx, (curr_mask, curr_bbox) in enumerate(zip(curr_masks, curr_bboxes)):
            # IoU with previous mask
            intersection = np.logical_and(prev_mask, curr_mask).sum()
            union = np.logical_or(prev_mask, curr_mask).sum()
            iou = intersection / union if union > 0 else 0.0

            if ct_bbox is not None:
                # bbox overlap with CoTracker prediction
                overlap = self._bbox_iou(curr_bbox, ct_bbox)
                combined = iou_weight * iou + bbox_overlap_weight * overlap
            else:
                combined = iou

            if combined > best_score:
                best_score = combined
                best_idx = idx

        return best_idx

    @staticmethod
    def _bbox_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
        """计算两个bbox的IoU"""
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union = area_a + area_b - inter

        return inter / union if union > 0 else 0.0

    @staticmethod
    def _generate_fallback_mask_from_points(
        tracked_points: np.ndarray,
        point_visibility: np.ndarray,
        shape: Tuple[int, int]
    ) -> np.ndarray:
        """
        从追踪点生成fallback mask（convex hull）

        Args:
            tracked_points: (N, 2) [x, y]
            point_visibility: (N,) bool
            shape: (H, W)

        Returns:
            mask: (H, W) bool
        """
        H, W = shape
        vis = point_visibility.astype(bool)
        if vis.sum() < 3:
            return np.zeros((H, W), dtype=bool)

        pts = tracked_points[vis].astype(np.int32)
        # Clip to image bounds
        pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)

        hull = cv2.convexHull(pts)
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull, 1)
        return mask.astype(bool)

    def _find_best_match(
        self,
        prev_mask: np.ndarray,
        curr_masks: List[np.ndarray]
    ) -> int:
        """
        在当前帧masks中找与前一帧IoU最大的mask

        Args:
            prev_mask: 前一帧mask (H, W)
            curr_masks: 当前帧mask列表

        Returns:
            best_idx: 最佳匹配索引
        """
        best_iou = 0.0
        best_idx = 0

        for idx, curr_mask in enumerate(curr_masks):
            # 计算IoU
            intersection = np.logical_and(prev_mask, curr_mask).sum()
            union = np.logical_or(prev_mask, curr_mask).sum()

            if union > 0:
                iou = intersection / union
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

        return best_idx

    def visualize_segmentation(
        self,
        images: List[Image.Image],
        seg_result: SegmentationResult,
        output_dir: Path,
        max_frames: int = 10
    ):
        """
        可视化分割结果（保存前N帧）

        Args:
            images: 原始图像
            seg_result: 分割结果
            output_dir: 输出目录
            max_frames: 最多可视化帧数
        """
        from pathlib import Path
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        colors = [
            (255, 0, 0),    # 红
            (0, 255, 0),    # 绿
            (0, 0, 255),    # 蓝
            (255, 255, 0),  # 黄
            (255, 0, 255),  # 品红
            (0, 255, 255),  # 青
        ]

        for frame_idx in range(min(len(images), max_frames)):
            img = np.array(images[frame_idx])
            overlay = img.copy()

            # 叠加所有物体的mask
            for track_idx, track in enumerate(seg_result.tracks):
                if frame_idx < len(track.masks):
                    mask = track.masks[frame_idx].astype(bool)  # Ensure boolean type
                    score = track.scores[frame_idx]

                    if mask.sum() > 0:
                        color = colors[track_idx % len(colors)]

                        # 半透明叠加
                        overlay[mask] = overlay[mask] * 0.5 + np.array(color) * 0.5

                        # 绘制标签
                        y, x = np.where(mask)
                        if len(y) > 0:
                            cy, cx = int(y.mean()), int(x.mean())
                            cv2.putText(
                                overlay,
                                f"{track.text_label} ({score:.2f})",
                                (cx - 30, cy),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                color,
                                2
                            )

            # 保存
            output_path = output_dir / f"seg_frame_{frame_idx:03d}.jpg"
            cv2.imwrite(str(output_path), cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_RGB2BGR))

        self.logger.info(f"  Saved {min(len(images), max_frames)} visualization frames to {output_dir}")
