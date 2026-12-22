"""
EEF (End-Effector) 追踪器

功能：
1. 使用Grounded SAM2检测gripper
2. 提取mask内部稳定关键点（Distance Transform Incenter）
3. 使用CoTracker3平滑2D轨迹
4. 帧质量过滤（遮挡、面积、速度检查）

按照文档最佳实践：
- 不要求精确找到EEF base点，而是找稳定的视觉点
- 通过offset参数在BA中对齐
- 使用mask内部的最稳定点（内切圆中心）
- CoTracker3进行时序平滑

Usage:
    from annotator.pipeline.calibration.eef_tracker import EEFTracker

    tracker = EEFTracker(config, logger)
    results = tracker.track_episode(episode_data)
"""

import numpy as np
import cv2
from typing import Any, Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
import warnings

from annotator.configs.pipeline_config import CalibrationParams
from annotator.utils.grounded_sam2_client import GroundedSAM2Client
from annotator.utils.cotracker_client import CoTrackerClient
from annotator.pipeline.calibration.canonical_anchor import (
    evaluate_dual_anchor_pair_consistency,
    select_dual_anchor_seed_frame,
)


@dataclass
class EEFTrackResult:
    """单个相机的EEF追踪结果"""
    camera_name: str
    points_2d: np.ndarray  # (T, 2) 平滑后的主轨迹
    visibility: np.ndarray  # (T,) bool, 主轨迹是否可见
    masks: List[np.ndarray]  # List of (H, W) bool masks
    confidences: np.ndarray  # (T,) 检测置信度
    quality_scores: np.ndarray  # (T,) 综合质量分数

    # 多锚点输出
    anchor_points_2d: Optional[np.ndarray] = None  # (T, M, 2)
    anchor_visibility: Optional[np.ndarray] = None  # (T, M) bool
    anchor_names: Optional[List[str]] = None
    seed_frame_idx: Optional[int] = None
    pair_consistency: Optional[Dict[str, float]] = None
    num_anchors: int = 1

    # 原始检测结果（调试用）
    raw_points_2d: Optional[np.ndarray] = None  # 单点CoTracker之前的点
    frame_valid: Optional[np.ndarray] = None  # (T,) 单点帧是否有效
    point_sources: Optional[np.ndarray] = None  # cotracker | mask_anchor | invalid
    raw_fallback_count: int = 0


class EEFTracker:
    """EEF追踪器"""

    def __init__(
        self,
        config: CalibrationParams,
        gsam2_client: GroundedSAM2Client,
        cotracker_client: CoTrackerClient,
        logger: Optional[logging.Logger] = None
    ):
        """
        Args:
            config: 标定参数配置
            gsam2_client: Grounded SAM2客户端
            cotracker_client: CoTracker3客户端
            logger: Logger实例
        """
        self.config = config
        self.gsam2_client = gsam2_client
        self.cotracker_client = cotracker_client
        self.logger = logger or logging.getLogger(__name__)

    def _select_sparse_candidates_by_flow(
        self,
        images: List[np.ndarray],
        candidate_sets: Dict[
            int, List[Tuple[np.ndarray, float, np.ndarray]]
        ],
        eef_positions: Optional[np.ndarray],
    ) -> Dict[int, Tuple[np.ndarray, float]]:
        """Associate sparse detector candidates with one moving EEF track.

        Text confidence alone often prefers a large black appliance or a
        stationary clamp over the WidowX gripper.  Track every plausible seed
        in one CoTracker request, match it back to independently detected masks
        at the other reference frames, and reject a visually static track when
        the robot state moved materially.  This is a selection step only; the
        downstream held-out PnP fit remains the calibration acceptance gate.
        """
        if (
            self.cotracker_client is None
            or eef_positions is None
            or len(eef_positions) != len(images)
        ):
            return {}
        query_rows = []
        query_metadata = []
        for frame_idx in sorted(candidate_sets):
            for candidate_idx, (_, score, point) in enumerate(
                candidate_sets[frame_idx]
            ):
                if not np.isfinite(point).all():
                    continue
                query_rows.append([
                    float(frame_idx), float(point[0]), float(point[1]),
                ])
                query_metadata.append((frame_idx, candidate_idx, score))
        if len(query_rows) < 2:
            return {}

        try:
            tracks, track_visibility = self.cotracker_client.track(
                video=np.asarray(images),
                queries=np.asarray(query_rows, dtype=np.float32),
                backward_tracking=True,
                grid_size=0,
            )
        except Exception as exc:
            self.logger.warning(
                "  Sparse EEF candidate flow association failed: %s", exc,
            )
            return {}
        if tracks is None or track_visibility is None:
            return {}
        tracks = np.asarray(tracks, dtype=np.float32)
        track_visibility = np.asarray(track_visibility, dtype=bool)
        if (
            tracks.ndim != 3
            or tracks.shape[0] != len(images)
            or tracks.shape[1] != len(query_rows)
        ):
            self.logger.warning(
                "  Sparse EEF candidate flow returned shape %s for %d queries",
                tracks.shape,
                len(query_rows),
            )
            return {}

        reference = np.asarray(eef_positions, dtype=np.float64)
        episode_robot_span = float(np.max(np.linalg.norm(
            reference[:, None, :3] - reference[None, :, :3], axis=2,
        )))
        best = None
        for query_idx in range(len(query_rows)):
            matches = []
            for frame_idx in sorted(candidate_sets):
                if not track_visibility[frame_idx, query_idx]:
                    continue
                point = tracks[frame_idx, query_idx]
                if not np.isfinite(point).all():
                    continue
                u, v = np.rint(point).astype(int)
                ranked = []
                for candidate_idx, (mask, score, anchor) in enumerate(
                    candidate_sets[frame_idx]
                ):
                    height, width = mask.shape[:2]
                    if not (0 <= u < width and 0 <= v < height):
                        continue
                    support = cv2.dilate(
                        np.asarray(mask, dtype=np.uint8),
                        np.ones((5, 5), np.uint8),
                        iterations=1,
                    ).astype(bool)
                    if not support[v, u]:
                        continue
                    anchor_distance = float(np.linalg.norm(point - anchor))
                    ranked.append((
                        float(score) - 0.002 * anchor_distance,
                        candidate_idx,
                        float(score),
                    ))
                if ranked:
                    _, candidate_idx, score = max(ranked)
                    matches.append((
                        frame_idx,
                        candidate_idx,
                        score,
                        point.astype(np.float64),
                    ))
            if len(matches) < 2:
                continue
            matched_frames = [item[0] for item in matches]
            image_points = np.stack([item[3] for item in matches])
            robot_points = reference[matched_frames]
            image_span = float(np.max(np.linalg.norm(
                image_points[:, None, :] - image_points[None, :, :],
                axis=2,
            )))
            robot_span = float(np.max(np.linalg.norm(
                robot_points[:, None, :] - robot_points[None, :, :],
                axis=2,
            )))
            if robot_span >= 0.03 and image_span < 4.0:
                # The candidate is a static scene object, not an EEF whose
                # state trajectory spans several centimetres.
                continue
            if (
                len(matches) < 3
                and episode_robot_span >= 0.05
                and image_span < 4.0
            ):
                # Two accidental hits on the same static scene mask are common
                # when the true gripper is visible only near one end of the
                # episode.  With so little temporal support they cannot prove
                # an optical-axis motion; leave calibration unavailable unless
                # another moving candidate supplies evidence.
                continue

            pair_robot = []
            pair_image = []
            for first in range(len(matches)):
                for second in range(first + 1, len(matches)):
                    pair_robot.append(float(np.linalg.norm(
                        robot_points[second] - robot_points[first]
                    )))
                    pair_image.append(float(np.linalg.norm(
                        image_points[second] - image_points[first]
                    )))
            correlation = 0.0
            if (
                len(pair_robot) >= 3
                and np.std(pair_robot) > 1e-6
                and np.std(pair_image) > 1e-3
            ):
                correlation = float(np.corrcoef(
                    pair_robot, pair_image,
                )[0, 1])
                if not np.isfinite(correlation):
                    correlation = 0.0
            score = (
                float(len(matches))
                + 0.5 * float(np.mean([item[2] for item in matches]))
                + 0.25 * min(image_span / 30.0, 2.0)
                + 0.25 * max(correlation, 0.0)
            )
            candidate = (score, len(matches), image_span, matches, query_idx)
            if best is None or candidate[:3] > best[:3]:
                best = candidate

        if best is None:
            self.logger.warning(
                "  Sparse EEF candidate flow found no moving consistent track",
            )
            return {}
        _, match_count, image_span, matches, query_idx = best
        selected = {
            int(frame_idx): (
                candidate_sets[frame_idx][candidate_idx][0],
                candidate_sets[frame_idx][candidate_idx][1],
            )
            for frame_idx, candidate_idx, _, _ in matches
        }
        source_frame, source_candidate, _ = query_metadata[query_idx]
        self.logger.info(
            "  Sparse EEF candidate flow: query=%d:%d matched %d/%d "
            "reference frames (image span=%.1fpx)",
            source_frame,
            source_candidate,
            match_count,
            len(candidate_sets),
            image_span,
        )
        return selected

    def detect_eef_masks(
        self,
        images: List[np.ndarray],
        text_prompt: Optional[str] = None,
        eef_positions: Optional[np.ndarray] = None,
    ) -> Tuple[List[np.ndarray], List[float]]:
        """
        使用Grounded SAM2检测所有帧的EEF mask

        Args:
            images: 图像列表 [(H, W, 3) uint8]
            text_prompt: 文本提示（默认使用config中的）

        Returns:
            masks: List of (H, W) bool masks
            scores: List of confidence scores
        """
        if text_prompt is None:
            text_prompt = self.config.eef_prompt

        self.logger.info(f"Detecting EEF masks for {len(images)} frames...")
        self.logger.info(f"  Text prompt: {text_prompt}")

        batch_method = getattr(
            self.gsam2_client, "detect_and_segment_batch", None,
        )
        propagate_method = getattr(
            self.gsam2_client, "propagate_video_masks_multi_seed", None,
        )

        def detect_indices(frame_indices):
            frame_indices = list(frame_indices)
            items = [
                {
                    "image": images[frame_index],
                    "text_prompt": text_prompt,
                    "box_threshold": self.config.eef_box_threshold,
                    "text_threshold": self.config.eef_text_threshold,
                    "max_detections": 5,
                    # Every item is a different frame; never reuse a SAM image
                    # embedding across these keys.
                    "group_key": f"eef_frame_{frame_index}",
                }
                for frame_index in frame_indices
            ]
            if callable(batch_method):
                try:
                    results = batch_method(items)
                    if len(results) != len(frame_indices):
                        raise RuntimeError(
                            "EEF batch returned "
                            f"{len(results)} results for "
                            f"{len(frame_indices)} frames"
                        )
                    self.logger.info(
                        "  Batched EEF detection: %d frames in one RPC",
                        len(frame_indices),
                    )
                    return dict(zip(frame_indices, results))
                except Exception as exc:
                    self.logger.warning(
                        "  Batched EEF detection unavailable; using per-frame "
                        "fallback: %s",
                        exc,
                    )
            results = {}
            for frame_index, item in zip(frame_indices, items):
                results[frame_index] = self.gsam2_client.detect_and_segment(
                    item["image"],
                    text_prompt=text_prompt,
                    box_threshold=self.config.eef_box_threshold,
                    text_threshold=self.config.eef_text_threshold,
                    max_detections=5,
                )
            return results

        def detection_candidates(result):
            if int(result.get("num_detections", 0)) <= 0:
                return []
            detection_scores = np.asarray(
                result.get("detection_scores", result.get("scores", [])),
                dtype=np.float32,
            )
            if len(detection_scores) == 0:
                return []
            result_masks = list(result.get("masks", ()))
            max_area_ratio = float(getattr(
                self.config, "eef_seed_max_area_ratio", 0.20,
            ))
            candidates = []
            for candidate_idx in np.argsort(detection_scores)[::-1]:
                candidate_idx = int(candidate_idx)
                if candidate_idx >= len(result_masks):
                    continue
                mask = np.asarray(result_masks[candidate_idx], dtype=bool)
                if not mask.any():
                    continue
                area_ratio = float(mask.mean())
                minimum_pixels = max(4, int(round(mask.size * 0.0005)))
                if int(mask.sum()) < minimum_pixels:
                    continue
                # Large false positives are typically an appliance, robot
                # base, or background wall.  A WidowX gripper/forearm seed is
                # consistently far smaller; video flow below handles partial
                # border truncation without requiring it to be fully visible.
                if area_ratio > max_area_ratio:
                    continue
                point = self.extract_stable_keypoint(mask)
                if point is None:
                    continue
                candidates.append((
                    mask,
                    float(detection_scores[candidate_idx]),
                    np.asarray(point, dtype=np.float32),
                ))
            return candidates

        def best_candidate(result):
            candidates = detection_candidates(result)
            return None if not candidates else candidates[0][:2]

        reference_count = min(
            len(images),
            max(2, int(getattr(
                self.config, "eef_detection_reference_frames", 6,
            ))),
        )
        if (
            len(images) > reference_count
            and callable(propagate_method)
            and reference_count >= 2
        ):
            references = sorted(set(np.linspace(
                0,
                len(images) - 1,
                reference_count,
                dtype=int,
            ).tolist()))
            try:
                detected = detect_indices(references)
                candidate_sets = {
                    frame_index: detection_candidates(result)
                    for frame_index, result in detected.items()
                }
                candidates = self._select_sparse_candidates_by_flow(
                    images,
                    candidate_sets,
                    eef_positions,
                )
                if not candidates:
                    candidates = {
                        frame_index: candidate_set[0][:2]
                        for frame_index, candidate_set in candidate_sets.items()
                        if candidate_set
                    }
                if len(candidates) < 2:
                    raise RuntimeError(
                        f"only {len(candidates)} valid sparse EEF seeds"
                    )
                areas = np.asarray(
                    [candidate[0].sum() for candidate in candidates.values()],
                    dtype=np.float64,
                )
                median_area = float(np.median(areas))
                outlier_ratio = max(1.0, float(getattr(
                    self.config, "eef_seed_area_outlier_ratio", 3.0,
                )))
                candidates = {
                    frame_index: candidate
                    for frame_index, candidate in candidates.items()
                    if candidate[0].sum() <= median_area * outlier_ratio
                }
                if len(candidates) < 2:
                    raise RuntimeError(
                        "too few sparse EEF seeds after area filtering"
                    )
                init_masks_by_frame = {
                    frame_index: {0: candidate[0]}
                    for frame_index, candidate in candidates.items()
                }
                video_frames = [
                    np.ascontiguousarray(np.asarray(image)) for image in images
                ]
                propagated = propagate_method(
                    frames=video_frames,
                    init_masks_by_frame=init_masks_by_frame,
                )
                if "error" in propagated:
                    raise RuntimeError(str(propagated["error"]))
                propagated_masks = propagated.get("masks", {})
                mask_sequence = propagated_masks.get(
                    0, propagated_masks.get("0"),
                )
                if mask_sequence is None or len(mask_sequence) != len(images):
                    raise RuntimeError("invalid EEF propagation mask sequence")
                masks = [
                    np.asarray(mask, dtype=bool) for mask in mask_sequence
                ]
                coverage = float(np.mean([mask.any() for mask in masks]))
                min_coverage = float(getattr(
                    self.config, "eef_propagation_min_coverage", 0.80,
                ))
                if coverage < min_coverage:
                    raise RuntimeError(
                        f"EEF propagation coverage {coverage:.3f} "
                        f"< {min_coverage:.3f}"
                    )
                propagated_scores = propagated.get("scores", {})
                score_sequence = propagated_scores.get(
                    0, propagated_scores.get("0"),
                )
                scores = (
                    [float(score) for score in score_sequence]
                    if score_sequence is not None
                    and len(score_sequence) == len(images)
                    else [0.5 if mask.any() else 0.0 for mask in masks]
                )
                for frame_index, (_, score) in candidates.items():
                    scores[frame_index] = max(scores[frame_index], score)
                self.logger.info(
                    "✓ Sparse EEF detection+propagation: %d seeds -> %d/%d "
                    "valid frames (coverage=%.1f%%)",
                    len(candidates),
                    sum(mask.any() for mask in masks),
                    len(masks),
                    100.0 * coverage,
                )
                return masks, scores
            except Exception as exc:
                self.logger.warning(
                    "  Sparse EEF propagation unavailable; using full-frame "
                    "detection fallback: %s",
                    exc,
                )

        batch_results = detect_indices(range(len(images))) if images else {}
        masks = []
        scores = []
        for i, image in enumerate(images):
            try:
                candidate = best_candidate(batch_results[i])
                if candidate is not None:
                    mask, score = candidate
                    masks.append(mask)
                    scores.append(score)
                else:
                    # 未检测到，使用空mask
                    img_arr = np.array(image)
                    masks.append(np.zeros(img_arr.shape[:2], dtype=bool))
                    scores.append(0.0)
                    if i < 5:  # Only log first 5 to avoid spam
                        self.logger.warning(f"  Frame {i}: No EEF detected")

            except Exception as e:
                self.logger.error(f"  Frame {i}: Detection failed: {e}")
                img_arr = np.array(image)
                masks.append(np.zeros(img_arr.shape[:2], dtype=bool))
                scores.append(0.0)

        self.logger.info(f"✓ Detection completed: {sum(s > 0 for s in scores)}/{len(scores)} frames valid")
        return masks, scores

    def extract_multiple_candidates(self, mask: np.ndarray, num_points: int = 10) -> Tuple[np.ndarray, List[str]]:
        """
        从 mask 上采样多个候选点

        策略：
        1. 骨架端点
        2. 轮廓极值点（上下左右）
        3. 内切圆中心
        4. 轮廓上均匀采样

        Args:
            mask: (H, W) bool mask
            num_points: 采样点数

        Returns:
            candidates: (N, 2) array of (u, v) points
            types: List of point type strings
        """
        if not mask.any():
            return np.array([]).reshape(0, 2), []

        candidates = []
        types = []
        mask_uint8 = mask.astype(np.uint8)

        # 1. 骨架端点
        try:
            from skimage.morphology import skeletonize
            skeleton = skeletonize(mask)
            # 找端点（只有一个邻居的骨架点）
            kernel = np.array([[1,1,1],[1,10,1],[1,1,1]])
            neighbors = cv2.filter2D(skeleton.astype(np.uint8), -1, kernel)
            endpoints = np.where((skeleton > 0) & (neighbors == 11))  # 10 + 1 neighbor
            if len(endpoints[0]) > 0:
                for y, x in zip(endpoints[0], endpoints[1]):
                    candidates.append([x, y])
                    types.append('skeleton_endpoint')
        except:
            pass

        # 2. 轮廓极值点
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            if len(largest_contour) > 0:
                # 上下左右极值点
                top_pt = tuple(largest_contour[largest_contour[:,:,1].argmin()][0])
                bottom_pt = tuple(largest_contour[largest_contour[:,:,1].argmax()][0])
                left_pt = tuple(largest_contour[largest_contour[:,:,0].argmin()][0])
                right_pt = tuple(largest_contour[largest_contour[:,:,0].argmax()][0])
                for pt in [top_pt, bottom_pt, left_pt, right_pt]:
                    candidates.append([pt[0], pt[1]])
                    types.append('contour_extrema')

        # 3. 内切圆中心 + 周围稳定点
        kernel = np.ones((3, 3), np.uint8)
        mask_eroded = cv2.erode(mask_uint8, kernel, iterations=1)
        if mask_eroded.any():
            dist = cv2.distanceTransform(mask_eroded, cv2.DIST_L2, 5)
            _, max_val, _, max_loc = cv2.minMaxLoc(dist)
            # 主中心点
            candidates.append([max_loc[0], max_loc[1]])
            types.append('incircle_center')
            # 采样周围稳定区域的点（距离 > 0.7 * max_radius）
            if max_val > 5:  # 只在mask足够大时采样
                stable_mask = dist > (0.7 * max_val)
                ys, xs = np.where(stable_mask)
                if len(xs) > 0:
                    # 根据num_points动态采样更多稳定点（最多采样num_points//2个）
                    n_samples = min(num_points // 2, len(xs))
                    indices = np.linspace(0, len(xs)-1, n_samples, dtype=int)
                    for idx in indices:
                        pt = [xs[idx], ys[idx]]
                        # 避免与中心点重复
                        if np.linalg.norm(np.array(pt) - np.array([max_loc[0], max_loc[1]])) > 3:
                            candidates.append([float(xs[idx]), float(ys[idx])])
                            types.append('interior_stable')

        # 4. 轮廓上均匀采样
        if contours and len(largest_contour) > 10:
            step = max(1, len(largest_contour) // 5)
            for i in range(0, len(largest_contour), step):
                pt = largest_contour[i][0]
                candidates.append([pt[0], pt[1]])
                types.append('contour_sample')

        # 去重
        if candidates:
            candidates = np.array(candidates, dtype=np.float32)
            # 简单去重（距离 < 5 像素视为同一点）
            unique = [candidates[0]]
            unique_types = [types[0]]
            for pt, pt_type in zip(candidates[1:], types[1:]):
                if all(np.linalg.norm(pt - u) > 5 for u in unique):
                    unique.append(pt)
                    unique_types.append(pt_type)
            candidates = np.array(unique[:num_points])
            types = unique_types[:num_points]
        else:
            candidates = np.array([]).reshape(0, 2)
            types = []

        return candidates, types

    def extract_stable_keypoint(
        self,
        mask: np.ndarray,
        *,
        prefer_distal: bool = False,
    ) -> Optional[Tuple[float, float]]:
        """
        从mask中提取稳定关键点（内切圆中心）

        按照文档最佳实践：使用Distance Transform Incenter

        Args:
            mask: (H, W) bool mask

        Returns:
            (u, v) 或 None（如果mask无效）
        """
        if not mask.any():
            return None

        # 腐蚀去边界（避免SAM边界抖动）
        kernel = np.ones((5, 5), np.uint8)
        mask_eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)

        if not mask_eroded.any():
            # 腐蚀后为空，直接用质心
            moments = cv2.moments(mask.astype(np.uint8))
            if moments['m00'] > 0:
                cx = moments['m10'] / moments['m00']
                cy = moments['m01'] / moments['m00']
                return (cx, cy)
            else:
                return None

        # 距离变换
        dist_transform = cv2.distanceTransform(
            mask_eroded.astype(np.uint8),
            cv2.DIST_L2,
            5
        )

        # A robot arm commonly enters through an image boundary.  In that
        # case the global incenter is often the thick, truncated wrist at the
        # border rather than a point on the visible distal gripper.  Such a
        # point is subsequently (correctly) rejected by the border gate and
        # can leave calibration with no 2-D anchors.  Restrict the incenter
        # search to the distal quarter of a mask that is attached to exactly
        # one dominant image edge.  The distance transform still keeps the
        # selected point away from the noisy SAM contour.
        height, width = mask_eroded.shape[:2]
        edge_contacts = {
            "top": int(mask[:2, :].sum()),
            "bottom": int(mask[max(0, height - 2):, :].sum()),
            "left": int(mask[:, :2].sum()),
            "right": int(mask[:, max(0, width - 2):].sum()),
        }
        attached_edges = [
            name for name, count in edge_contacts.items() if count >= 2
        ]
        dominant = None
        dominant_clear = False
        if attached_edges:
            dominant = max(attached_edges, key=edge_contacts.get)
            # Avoid imposing an arbitrary distal direction on corner-filling
            # or nearly full-frame failure masks.  A clear dominant edge is
            # required when more than one boundary is touched.  The 1.5x
            # margin intentionally tolerates a top-entering arm that later
            # brushes the side border; requiring 2x made the anchor jump from
            # the distal gripper back to the thick wrist for those frames.
            ordered = sorted(edge_contacts.values(), reverse=True)
            dominant_clear = (
                len(attached_edges) == 1
                or ordered[0] >= max(2, 1.5 * ordered[1])
            )
        elif prefer_distal:
            # SAM propagation may stop a few pixels before the image boundary.
            # Fractal still has a clear whole-arm entry direction in that case:
            # use the uniquely nearest bbox edge, but only within 12% of the
            # image span so an isolated compact object cannot acquire an
            # arbitrary distal direction.
            ys_mask, xs_mask = np.nonzero(mask)
            edge_gaps = {
                "top": int(ys_mask.min()),
                "bottom": int(height - 1 - ys_mask.max()),
                "left": int(xs_mask.min()),
                "right": int(width - 1 - xs_mask.max()),
            }
            ordered_gaps = sorted(edge_gaps.items(), key=lambda item: item[1])
            nearest_name, nearest_gap = ordered_gaps[0]
            second_gap = ordered_gaps[1][1]
            if (
                nearest_gap <= 0.12 * min(height, width)
                and second_gap >= nearest_gap + 4
            ):
                dominant = nearest_name
                dominant_clear = True

        if dominant is not None and dominant_clear:
            ys, xs = np.nonzero(mask_eroded)
            if dominant == "top":
                progress = ys.astype(np.float32)
            elif dominant == "bottom":
                progress = (height - 1 - ys).astype(np.float32)
            elif dominant == "left":
                progress = xs.astype(np.float32)
            else:
                progress = (width - 1 - xs).astype(np.float32)
            # Use geometric extent rather than a pixel-count percentile: a
            # wide proximal link can otherwise pull the percentile back toward
            # the entry boundary.  The distal quarter remains eroded so the
            # selected point is insensitive to mask-edge shimmer.
            distal_threshold = float(
                progress.min() + 0.75 * (progress.max() - progress.min())
            )
            distal = np.zeros_like(mask_eroded, dtype=bool)
            distal[
                ys[progress >= distal_threshold],
                xs[progress >= distal_threshold],
            ] = True
            distal_scores = np.where(distal, dist_transform, 0.0)
            if float(distal_scores.max()) > 0.0:
                _, _, _, max_loc = cv2.minMaxLoc(distal_scores)
                return (float(max_loc[0]), float(max_loc[1]))

        # 找到最大距离点（内切圆中心）
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(dist_transform)

        # max_loc是(x, y)，需要转为(u, v)
        u, v = max_loc  # (x, y) = (u, v)

        return (float(u), float(v))

    def extract_keypoints_from_masks(
        self,
        masks: List[np.ndarray],
        *,
        prefer_distal: bool = False,
    ) -> np.ndarray:
        """
        从所有mask中提取关键点

        Args:
            masks: List of (H, W) bool masks

        Returns:
            points: (T, 2) array, 无效帧为 [NaN, NaN]
        """
        points = []

        for i, mask in enumerate(masks):
            kp = self.extract_stable_keypoint(
                mask, prefer_distal=prefer_distal,
            )
            if kp is not None:
                points.append(kp)
            else:
                points.append([np.nan, np.nan])

        return np.array(points, dtype=np.float32)

    def smooth_trajectory_cotracker(
        self,
        video: np.ndarray,
        initial_points: np.ndarray,
        valid_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        使用CoTracker3平滑轨迹

        Args:
            video: (T, H, W, 3) uint8
            initial_points: (T, 2) 初始点（可能有NaN）
            valid_mask: (T,) bool, 哪些帧有效

        Returns:
            smoothed_points: (T, 2) 平滑后的轨迹
            visibility: (T,) bool, CoTracker的可见性
        """
        # 找到第一个有效帧作为query frame
        first_valid = np.where(valid_mask)[0]
        if len(first_valid) == 0:
            self.logger.warning("No valid frames for CoTracker, returning raw points")
            return initial_points, valid_mask

        query_frame_idx = first_valid[0]
        query_point = initial_points[query_frame_idx]

        self.logger.info(f"Running CoTracker3 from frame {query_frame_idx}...")
        self.logger.info(f"  Query point: {query_point}")

        # 构建CoTracker query格式: (N, 3) where each row is [t, x, y]
        queries = np.array([[query_frame_idx, query_point[0], query_point[1]]], dtype=np.float32)

        try:
            # 调用CoTracker
            tracks, visibility = self.cotracker_client.track(
                video=video,
                queries=queries,
                backward_tracking=self.config.cotracker_backward if hasattr(self.config, 'cotracker_backward') else True,
                grid_size=0  # 只追踪query点
            )

            if tracks is not None:
                # tracks: (T, N, 2), N=1
                smoothed_points = tracks[:, 0, :]  # (T, 2)
                vis = visibility[:, 0]  # (T,)

                self.logger.info(f"✓ CoTracker completed: {vis.sum()}/{len(vis)} frames visible")
                return smoothed_points, vis
            else:
                self.logger.warning("CoTracker failed, returning raw points")
                return initial_points, valid_mask

        except Exception as e:
            self.logger.error(f"CoTracker error: {e}")
            return initial_points, valid_mask

    def track_multi_points_select_best(
        self,
        video: np.ndarray,
        masks: List[np.ndarray],
        eef_positions: np.ndarray = None,
        num_candidates: int = 10,
        edge_margin: int = 15
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        从 mask 采样多个点，用 CoTracker 追踪，选择与 EEF 运动最一致的点

        策略：
        1. 从第一个有效 mask 采样多个候选点
        2. 过滤掉边缘候选点（y < edge_margin）
        3. 用 CoTracker 追踪所有候选点
        4. 计算每个点的运动轨迹
        5. 选择运动幅度最大（或与 EEF 3D 运动相关性最高）的点

        Args:
            video: (T, H, W, 3) uint8
            masks: List of (H, W) bool masks
            eef_positions: (T, 3) EEF 位置（可选，用于相关性计算）
            num_candidates: 候选点数
            edge_margin: 边缘排除距离（像素）

        Returns:
            best_trajectory: (T, 2) 最佳轨迹
            visibility: (T,) 可见性
        """
        T = len(masks)
        H, W = video.shape[1], video.shape[2]

        # 找第一个有效 mask，并验证质量
        first_valid_idx = None
        best_mask_idx = None
        best_mask_score = -1

        for i, mask in enumerate(masks[:min(10, T)]):  # 检查前10帧
            if not mask.any():
                continue

            # 计算mask质量分数
            area = mask.sum()
            h, w = mask.shape
            area_ratio = area / (h * w)

            # 质量标准：面积在合理范围内（0.5%-10%）
            if 0.005 < area_ratio < 0.1:
                y_coords, x_coords = np.where(mask)
                center_y, center_x = y_coords.mean(), x_coords.mean()

                # 避免边缘mask（可能是误检）
                margin = 20
                if margin < center_x < w - margin and margin < center_y < h - margin:
                    score = area_ratio  # 简单用面积比作为分数
                    if score > best_mask_score:
                        best_mask_score = score
                        best_mask_idx = i

            if first_valid_idx is None:
                first_valid_idx = i

        if best_mask_idx is not None:
            use_idx = best_mask_idx
            self.logger.info(f"  Using frame {use_idx} for sampling (quality score={best_mask_score:.4f})")
        elif first_valid_idx is not None:
            use_idx = first_valid_idx
            self.logger.warning(f"  No high-quality mask found, using first valid frame {use_idx}")
        else:
            self.logger.warning("No valid masks found")
            return np.full((T, 2), np.nan), np.zeros(T, dtype=bool)

        # 从选定的 mask 采样多个候选点
        candidates, candidate_types = self.extract_multiple_candidates(masks[use_idx], num_candidates)
        self.logger.info(f"  Extracted {len(candidates)} candidate points from frame {first_valid_idx}")

        # 过滤掉边缘候选点
        non_edge_mask = (
            (candidates[:, 0] >= edge_margin) &
            (candidates[:, 0] <= W - edge_margin) &
            (candidates[:, 1] >= edge_margin) &
            (candidates[:, 1] <= H - edge_margin)
        )
        edge_filtered = candidates[non_edge_mask]
        types_filtered = [candidate_types[i] for i in range(len(candidate_types)) if non_edge_mask[i]]

        original_indices = np.where(non_edge_mask)[0]

        if len(edge_filtered) == 0:
            self.logger.warning(f"  All {len(candidates)} candidates are at edge, using all")
            edge_filtered = candidates
            types_filtered = candidate_types
            original_indices = np.arange(len(candidates))
        else:
            self.logger.info(f"  After edge filtering: {len(edge_filtered)}/{len(candidates)} candidates (margin={edge_margin}px)")
            for i, idx in enumerate(original_indices):
                self.logger.info(f"    Point {i} (orig {idx}): ({edge_filtered[i, 0]:.1f}, {edge_filtered[i, 1]:.1f}) type={types_filtered[i]}")

        candidates = edge_filtered
        candidate_types = types_filtered

        if len(candidates) == 0:
            self.logger.warning("No candidate points extracted")
            return np.full((T, 2), np.nan), np.zeros(T, dtype=bool)

        # 用 CoTracker 追踪所有候选点
        queries = np.array([
            [use_idx, pt[0], pt[1]] for pt in candidates
        ], dtype=np.float32)

        self.logger.info(f"  Running CoTracker on {len(queries)} candidate points...")

        try:
            tracks, visibility = self.cotracker_client.track(
                video=video,
                queries=queries,
                backward_tracking=True,
                grid_size=0
            )

            if tracks is None:
                self.logger.warning("CoTracker failed")
                return np.full((T, 2), np.nan), np.zeros(T, dtype=bool)

            # tracks: (T, N, 2), visibility: (T, N)
            N = tracks.shape[1]
            self.logger.info(f"  CoTracker returned {N} tracks")

            # 计算每个点的运动幅度
            motion_scores = []
            for i in range(N):
                track = tracks[:, i, :]  # (T, 2)
                vis = visibility[:, i]   # (T,)

                vis_indices = np.where(vis)[0]
                if len(vis_indices) < 5:
                    motion_scores.append(0)
                    continue

                total_motion = 0
                for j in range(1, len(vis_indices)):
                    idx_prev, idx_curr = vis_indices[j-1], vis_indices[j]
                    disp = np.linalg.norm(track[idx_curr] - track[idx_prev])
                    total_motion += disp

                motion_scores.append(total_motion)

            motion_scores = np.array(motion_scores)
            self.logger.info(f"  Motion scores: min={motion_scores.min():.1f}, max={motion_scores.max():.1f}")

            # 过滤stuck点：平均运动 < 0.5px/帧
            avg_motion_per_frame = np.array([
                motion_scores[i] / max(1, visibility[:, i].sum()) for i in range(N)
            ])
            stuck_mask = avg_motion_per_frame < 0.5
            if stuck_mask.any():
                stuck_count = stuck_mask.sum()
                self.logger.warning(f"  Detected {stuck_count}/{N} stuck points (avg_motion < 0.5px/frame)")
                for i in np.where(stuck_mask)[0]:
                    self.logger.warning(f"    Point {i}: motion={motion_scores[i]:.1f}, vis={visibility[:, i].sum()}, avg={avg_motion_per_frame[i]:.2f}px/frame")

                # 如果所有点都stuck，返回无效tracking
                if stuck_count == N:
                    self.logger.error(f"  ✗ All {N} candidate points are stuck! Initial mask likely wrong or gripper not visible.")
                    return np.full((T, 2), np.nan), np.zeros(T, dtype=bool)

                # 完全排除stuck点：将visibility也设为0
                visibility[:, stuck_mask] = False
                motion_scores[stuck_mask] = 0

            # 如果有 EEF 位置，计算与 EEF 运动的相关性
            if eef_positions is not None:
                eef_motion = np.linalg.norm(np.diff(eef_positions, axis=0), axis=1)

                correlations = []
                for i in range(N):
                    track = tracks[:, i, :]
                    vis = visibility[:, i]

                    track_motion = np.linalg.norm(np.diff(track, axis=0), axis=1)

                    vis_motion = vis[:-1] & vis[1:]
                    if vis_motion.sum() < 5:
                        correlations.append(0)
                        continue

                    eef_m = eef_motion[vis_motion]
                    track_m = track_motion[vis_motion]

                    if np.std(eef_m) > 0 and np.std(track_m) > 0:
                        corr = np.corrcoef(eef_m, track_m)[0, 1]
                        correlations.append(corr if not np.isnan(corr) else 0)
                    else:
                        correlations.append(0)

                correlations = np.array(correlations)
                self.logger.info(f"  Correlations with EEF: min={correlations.min():.2f}, max={correlations.max():.2f}")

                # 过滤低correlation点：corr < 0.2 且 motion > 10
                # (如果点在动但不跟EEF相关，说明track到了错误物体)
                low_corr_mask = (correlations < 0.2) & (motion_scores > 10)
                if low_corr_mask.any():
                    low_corr_count = low_corr_mask.sum()
                    self.logger.warning(f"  Detected {low_corr_count}/{N} points with low correlation (corr<0.2, motion>10)")
                    for i in np.where(low_corr_mask)[0]:
                        self.logger.warning(f"    Point {i}: corr={correlations[i]:.2f}, motion={motion_scores[i]:.1f} - likely wrong object")
                    # 将这些点的combined score降低
                    correlations[low_corr_mask] = -0.5  # 负值会被clip到0，但记录下来

                # 计算visibility score（可见帧比例）
                visibility_scores = np.array([visibility[:, i].sum() / T for i in range(N)])
                self.logger.info(f"  Visibility scores: min={visibility_scores.min():.2f}, max={visibility_scores.max():.2f}")

                # Log per-point details with types
                for i in range(N):
                    pt_type = candidate_types[i] if i < len(candidate_types) else 'unknown'
                    self.logger.info(f"    Point {i} ({pt_type}): vis={visibility_scores[i]:.2f}, motion={motion_scores[i]:.1f}, corr={correlations[i]:.2f}")

                # 过滤低visibility点：vis < 0.15，但只在有更好选择时过滤
                low_vis_threshold = 0.15
                low_vis_mask = visibility_scores < low_vis_threshold
                if low_vis_mask.any() and not low_vis_mask.all():
                    # 只在不是所有点都低visibility时才过滤
                    low_vis_count = low_vis_mask.sum()
                    self.logger.warning(f"  Filtering {low_vis_count}/{N} points with visibility <{low_vis_threshold}")
                    visibility[:, low_vis_mask] = False
                    visibility_scores[low_vis_mask] = 0
                elif low_vis_mask.all():
                    self.logger.warning(f"  All {N} points have low visibility (<{low_vis_threshold}), keeping all")

                motion_norm = motion_scores / (motion_scores.max() + 1e-6)
                corr_norm = np.clip(correlations, 0, 1)
                combined_score = 0.3 * motion_norm + 0.3 * corr_norm + 0.4 * visibility_scores
            else:
                # 没有EEF数据时，只用motion和visibility
                visibility_scores = np.array([visibility[:, i].sum() / T for i in range(N)])
                self.logger.info(f"  Visibility scores: min={visibility_scores.min():.2f}, max={visibility_scores.max():.2f}")

                # Log per-point details with types
                for i in range(N):
                    pt_type = candidate_types[i] if i < len(candidate_types) else 'unknown'
                    self.logger.info(f"    Point {i} ({pt_type}): vis={visibility_scores[i]:.2f}, motion={motion_scores[i]:.1f}")

                # 过滤低visibility点：vis < 0.15，但只在有更好选择时过滤
                low_vis_threshold = 0.15
                low_vis_mask = visibility_scores < low_vis_threshold
                if low_vis_mask.any() and not low_vis_mask.all():
                    low_vis_count = low_vis_mask.sum()
                    self.logger.warning(f"  Filtering {low_vis_count}/{N} points with visibility <{low_vis_threshold}")
                    visibility[:, low_vis_mask] = False
                    visibility_scores[low_vis_mask] = 0
                elif low_vis_mask.all():
                    self.logger.warning(f"  All {N} points have low visibility (<{low_vis_threshold}), keeping all")

                motion_norm = motion_scores / (motion_scores.max() + 1e-6)
                combined_score = 0.5 * motion_norm + 0.5 * visibility_scores

            best_idx = np.argmax(combined_score)
            self.logger.info(f"  Selected point {best_idx} with score {combined_score[best_idx]:.2f}")

            # 诊断日志：检查选中的track是否真的在移动
            selected_track = tracks[:, best_idx, :]
            selected_vis = visibility[:, best_idx]
            track_motion_per_frame = np.sqrt(np.sum(np.diff(selected_track, axis=0)**2, axis=1))
            vis_frames = selected_vis.sum()
            moving_frames = (track_motion_per_frame > 1.0).sum()  # >1px移动
            self.logger.info(f"  Track diagnostic: vis_frames={vis_frames}/{T}, moving_frames={moving_frames}/{T-1}, avg_motion={track_motion_per_frame.mean():.1f}px")

            # 如果track几乎不动，记录详细信息
            if moving_frames < T * 0.1:
                self.logger.warning(f"  ⚠ Selected track barely moves! Only {moving_frames}/{T-1} frames have >1px motion")
                self.logger.warning(f"  Track positions (first 10 frames): {selected_track[:10].tolist()}")

            # Mask验证：检查track点是否在mask内
            mask_valid = np.zeros(T, dtype=bool)
            for t in range(T):
                if not selected_vis[t]:
                    continue
                pt = selected_track[t]
                if np.isnan(pt[0]) or np.isnan(pt[1]):
                    continue
                x, y = int(round(pt[0])), int(round(pt[1]))
                if 0 <= x < W and 0 <= y < H and masks[t][y, x]:
                    mask_valid[t] = True

            # 更新visibility：只保留在mask内的帧
            original_vis = selected_vis.sum()
            selected_vis = selected_vis & mask_valid
            mask_filtered_vis = selected_vis.sum()
            if mask_filtered_vis < original_vis:
                self.logger.warning(f"  Mask validation: {original_vis - mask_filtered_vis}/{original_vis} frames filtered (track outside mask)")

            # 如果过滤后visibility太低，警告
            if mask_filtered_vis < T * 0.2:
                self.logger.warning(f"  ⚠ Low visibility after mask filtering: {mask_filtered_vis}/{T} ({mask_filtered_vis/T*100:.1f}%)")

            return tracks[:, best_idx, :], selected_vis

        except Exception as e:
            self.logger.error(f"Multi-point tracking error: {e}")
            import traceback
            traceback.print_exc()
            return np.full((T, 2), np.nan), np.zeros(T, dtype=bool)

    def _sample_dense_grid(
        self, mask: np.ndarray, target_n: int = 100, min_edge_dist: float = 7.0
    ) -> np.ndarray:
        """在 mask 内部采样密集网格点。

        策略：
        1. 对 mask 做 distance transform
        2. 只在 dist > min_edge_dist 的内部区域采样（排除边缘噪声）
        3. 在内部区域均匀下采样到 target_n

        Returns: (N, 2) array of (u, v) points, may be empty
        """
        if not mask.any():
            return np.empty((0, 2), dtype=np.float32)

        mask_uint8 = mask.astype(np.uint8) if mask.dtype != np.uint8 else mask
        dist = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)
        interior = dist > min_edge_dist

        ys, xs = np.where(interior)
        if len(xs) == 0:
            # Fallback: mask too thin, use all mask pixels
            ys, xs = np.where(mask)
            if len(xs) == 0:
                return np.empty((0, 2), dtype=np.float32)

        if len(xs) > target_n:
            indices = np.linspace(0, len(xs) - 1, target_n, dtype=int)
            xs, ys = xs[indices], ys[indices]

        return np.column_stack([xs, ys]).astype(np.float32)

    def track_multi_points_cluster(
        self,
        video: np.ndarray,
        masks: List[np.ndarray],
        eef_positions: Optional[np.ndarray] = None,
        num_candidates: int = 100,
        edge_margin: int = 8,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        密集网格采样 + 跨帧 mask consistency 过滤 + 聚类中位数轨迹

        核心思路：
        1. 在 mask 内采样密集网格（~100 点），覆盖整个 mask 区域
        2. CoTracker 联合追踪所有点
        3. 对每条 track，算跨帧 mask consistency：该点在多少帧里仍落在 GSAM2 mask 内
        4. Gripper tip 上的点会一直留在 mask 里；arm 上的点随运动离开 mask
        5. 只保留 consistency 高的 tracks，逐帧取中位数

        Args:
            video: (T, H, W, 3) uint8
            masks: List of (H, W) bool masks
            eef_positions: (T, 3) EEF base-frame positions (optional)
            num_candidates: 密集采样点数（default 100）
            edge_margin: 边缘排除距离（像素）

        Returns:
            median_trajectory: (T, 2) 聚类中位数轨迹
            visibility: (T,) bool 可见性
        """
        T = len(masks)
        H, W = video.shape[1], video.shape[2]

        # ── Step 1: 找第一个有效 mask，密集采样 ──
        first_valid_idx = None
        for i, mask in enumerate(masks):
            if mask.any():
                first_valid_idx = i
                break

        if first_valid_idx is None:
            self.logger.warning("No valid masks found")
            return np.full((T, 2), np.nan), np.zeros(T, dtype=bool)

        candidates = self._sample_dense_grid(masks[first_valid_idx], target_n=num_candidates)
        self.logger.info(f"  Dense grid: {len(candidates)} points from frame {first_valid_idx}")

        if len(candidates) == 0:
            self.logger.warning("No candidate points from dense grid")
            return np.full((T, 2), np.nan), np.zeros(T, dtype=bool)

        # 过滤边缘候选点
        non_edge = (
            (candidates[:, 0] >= edge_margin) &
            (candidates[:, 0] <= W - edge_margin) &
            (candidates[:, 1] >= edge_margin) &
            (candidates[:, 1] <= H - edge_margin)
        )
        if non_edge.sum() > 0:
            candidates = candidates[non_edge]
            self.logger.info(f"  After edge filtering: {len(candidates)} candidates")
        else:
            self.logger.warning(f"  All candidates at edge, keeping all {len(candidates)}")

        # ── Step 2: CoTracker 联合追踪 ──
        queries = np.array([
            [first_valid_idx, pt[0], pt[1]] for pt in candidates
        ], dtype=np.float32)

        self.logger.info(f"  Running CoTracker on {len(queries)} dense points...")

        try:
            tracks, vis = self.cotracker_client.track(
                video=video,
                queries=queries,
                backward_tracking=True,
                grid_size=0,
            )
        except Exception as e:
            self.logger.error(f"CoTracker error: {e}")
            return np.full((T, 2), np.nan), np.zeros(T, dtype=bool)

        if tracks is None:
            self.logger.warning("CoTracker returned None")
            return np.full((T, 2), np.nan), np.zeros(T, dtype=bool)

        # tracks: (T, N, 2), vis: (T, N)
        N = tracks.shape[1]
        self.logger.info(f"  CoTracker returned {N} tracks")

        # ── Step 3: 跨帧 Mask Consistency 过滤 ──
        mask_consistency = np.zeros(N, dtype=np.float32)
        for i in range(N):
            n_in_mask = 0
            n_visible = 0
            for t in range(T):
                if not vis[t, i]:
                    continue
                n_visible += 1
                x = int(round(tracks[t, i, 0]))
                y = int(round(tracks[t, i, 1]))
                if 0 <= x < W and 0 <= y < H and masks[t][y, x]:
                    n_in_mask += 1
            mask_consistency[i] = n_in_mask / max(n_visible, 1)

        # 只保留 consistency > 0.7 的 tracks
        consistency_threshold = 0.7
        good_mask = mask_consistency > consistency_threshold
        n_good = good_mask.sum()
        self.logger.info(
            f"  Mask consistency: {n_good}/{N} tracks above {consistency_threshold} "
            f"(median={np.median(mask_consistency):.2f}, "
            f"min={mask_consistency.min():.2f}, max={mask_consistency.max():.2f})"
        )

        # 如果没有足够好的 track，降低阈值
        if n_good < 3:
            fallback_threshold = 0.4
            good_mask = mask_consistency > fallback_threshold
            n_good = good_mask.sum()
            self.logger.warning(
                f"  Too few good tracks, lowered threshold to {fallback_threshold}: {n_good}/{N}"
            )
        if n_good == 0:
            # 最后兜底：取 top-10% consistency
            top_k = max(3, N // 10)
            top_indices = np.argsort(mask_consistency)[-top_k:]
            good_mask = np.zeros(N, dtype=bool)
            good_mask[top_indices] = True
            n_good = good_mask.sum()
            self.logger.warning(f"  Fallback: using top-{top_k} tracks by consistency")

        # ── Step 4: Stuck detection ──
        stuck_mask = np.zeros(N, dtype=bool)
        if eef_positions is not None and len(eef_positions) == T:
            disp_3d = np.linalg.norm(np.diff(eef_positions, axis=0), axis=1)  # (T-1,)
            for i in range(N):
                if not good_mask[i]:
                    continue
                track_i = tracks[:, i, :]
                vis_i = vis[:, i]
                disp_2d = np.linalg.norm(np.diff(track_i, axis=0), axis=1)
                vis_pair = vis_i[:-1] & vis_i[1:]
                if vis_pair.sum() < 3:
                    continue
                n_stuck = np.sum((disp_3d > 0.02) & (disp_2d < 2.0) & vis_pair)
                n_moving_3d = np.sum((disp_3d > 0.02) & vis_pair)
                if n_moving_3d > 0 and n_stuck / n_moving_3d > 0.5:
                    stuck_mask[i] = True

            n_stuck_total = (stuck_mask & good_mask).sum()
            if n_stuck_total > 0:
                self.logger.info(f"  Stuck detection: {n_stuck_total}/{n_good} good tracks marked stuck")

        # ── Step 5: 从 good & ~stuck tracks 中选最优单条 ──
        use_mask = good_mask & ~stuck_mask
        use_indices = np.where(use_mask)[0]

        if len(use_indices) == 0:
            self.logger.warning("No usable tracks after filtering")
            return np.full((T, 2), np.nan), np.zeros(T, dtype=bool)

        # 最低可见帧门槛：consistency 高但只有半数帧可见的 track 不可靠
        # (ep5 教训：选中 consistency=1.00 但 vis=12/24 且漂出 tip 的点)
        # 优先保留可见帧 >= min_vis_ratio*T 的 track；若全都低于门槛则保留全部。
        min_vis_ratio = 0.6
        vis_counts_all = vis[:, use_indices].sum(axis=0)  # (K,)
        vis_ratio_all = vis_counts_all / max(T, 1)
        high_vis = vis_ratio_all >= min_vis_ratio
        if high_vis.any():
            use_indices = use_indices[high_vis]
            self.logger.info(
                f"  Min-visibility gate: {high_vis.sum()}/{len(high_vis)} tracks "
                f"with vis >= {min_vis_ratio:.0%}"
            )
        else:
            self.logger.warning(
                f"  No track meets vis >= {min_vis_ratio:.0%} "
                f"(max vis_ratio={vis_ratio_all.max():.2f}); keeping all"
            )

        # 边缘停留惩罚：统计每条 track 落在画面边缘 margin 内的可见帧比例。
        # 漂到画面顶/侧边卡死的点 (如 ep5 右上角 px=(247,22)) 会被强烈降权。
        edge_band = max(edge_margin, 12)
        edge_linger = np.zeros(len(use_indices), dtype=np.float32)
        for j, idx in enumerate(use_indices):
            track_j = tracks[:, idx, :]
            vis_j = vis[:, idx]
            n_vis = int(vis_j.sum())
            if n_vis == 0:
                edge_linger[j] = 1.0
                continue
            near_edge = (
                (track_j[:, 0] < edge_band) | (track_j[:, 0] > W - edge_band) |
                (track_j[:, 1] < edge_band) | (track_j[:, 1] > H - edge_band)
            )
            edge_linger[j] = float((near_edge & vis_j).sum()) / n_vis

        # 中心一致性：偏好靠近所有候选 track 逐帧中位位置的轨迹，
        # 远离 cluster 中位的离群轨迹(已漂走的点)被降权。
        usable_tracks = tracks[:, use_indices, :]            # (T, K, 2)
        usable_vis = vis[:, use_indices]                     # (T, K)
        masked_xy = np.where(usable_vis[..., None], usable_tracks, np.nan)
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            median_xy = np.nanmedian(masked_xy, axis=1)      # (T, 2)
        dist_to_median = np.full(len(use_indices), np.inf, dtype=np.float32)
        for j in range(len(use_indices)):
            vis_j = usable_vis[:, j]
            if not vis_j.any():
                continue
            d = np.linalg.norm(usable_tracks[vis_j, j, :] - median_xy[vis_j], axis=1)
            dist_to_median[j] = float(np.nanmean(d)) if np.isfinite(d).any() else np.inf
        finite_d = dist_to_median[np.isfinite(dist_to_median)]
        d_scale = float(np.median(finite_d)) + 1e-6 if len(finite_d) else 1.0

        vis_counts = vis[:, use_indices].sum(axis=0)         # (K,)
        consistency_scores = mask_consistency[use_indices]   # (K,)
        vis_ratio = vis_counts / max(T, 1)

        # 综合打分：mask consistency 为主 + 可见率 - 边缘停留(ep5 主因) - 轻微中心偏离惩罚。
        # 中心偏离仅作弱 tie-breaker(权重小)，避免过度偏好 gripper 中心点而劣化标定几何。
        combined = (
            consistency_scores
            + 0.4 * vis_ratio
            - 0.7 * edge_linger
            - 0.1 * np.clip(dist_to_median / d_scale, 0.0, 3.0)
        )
        best_local = int(np.argmax(combined))
        best_idx = use_indices[best_local]

        best_track = tracks[:, best_idx, :]   # (T, 2)
        best_vis = vis[:, best_idx]            # (T,) bool

        self.logger.info(
            f"  Best track: idx={best_idx}, "
            f"consistency={mask_consistency[best_idx]:.2f}, "
            f"vis={best_vis.sum()}/{T}, "
            f"edge_linger={edge_linger[best_local]:.2f}, "
            f"dist_to_median={dist_to_median[best_local]:.1f}px"
        )
        return best_track, best_vis

    @staticmethod
    def _dual_anchor_quality_tier(stats: Any) -> str:
        """Classify a dual track with a stable near-threshold fallback.

        A partial gripper mask can put one canonical tip just outside the mask
        even while the pair keeps its ordering and distance.  Discarding such
        a coherent pair makes the much weaker dense-cluster fallback dominate
        calibration and creates run-to-run quality flips.
        """
        valid_pairs = int(np.asarray(stats.valid_pair_mask, dtype=bool).sum())
        coherent = bool(
            stats.in_mask_ratio >= 0.50
            and stats.order_flip_ratio <= 0.25
            and stats.distance_cv <= 0.35
            and valid_pairs >= 4
        )
        if coherent and stats.joint_visibility_ratio >= 0.30:
            return "good"
        if coherent and stats.joint_visibility_ratio >= 0.15:
            return "degraded"
        near_coherent = bool(
            stats.joint_visibility_ratio >= 0.50
            and stats.in_mask_ratio >= 0.40
            and stats.order_flip_ratio <= 0.20
            and stats.distance_cv <= 0.20
            and valid_pairs >= 4
        )
        return "degraded" if near_coherent else "reject"

    def track_dual_anchors(
        self,
        video: np.ndarray,
        masks: List[np.ndarray],
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List[str]], Optional[int], Optional[Dict[str, float]]]:
        """Track two canonical anchor points with pair-consistency checks."""
        seed = select_dual_anchor_seed_frame(masks)
        if seed is None:
            self.logger.warning("No suitable dual-anchor seed frame found")
            return None, None, None, None, None

        queries = np.array([
            [seed.frame_idx, pt[0], pt[1]] for pt in seed.points_2d
        ], dtype=np.float32)
        self.logger.info(
            f"  Running dual-anchor CoTracker from frame {seed.frame_idx} with {len(queries)} anchors"
        )

        try:
            tracks, visibility = self.cotracker_client.track(
                video=video,
                queries=queries,
                backward_tracking=self.config.cotracker_backward if hasattr(self.config, 'cotracker_backward') else True,
                grid_size=0,
            )
        except Exception as e:
            self.logger.error(f"Dual-anchor tracking error: {e}")
            return None, None, None, None, None

        if tracks is None or visibility is None:
            return None, None, None, None, None

        stats = evaluate_dual_anchor_pair_consistency(tracks, visibility, masks)
        quality = {
            'joint_visibility_ratio': stats.joint_visibility_ratio,
            'in_mask_ratio': stats.in_mask_ratio,
            'order_flip_ratio': stats.order_flip_ratio,
            'distance_cv': stats.distance_cv,
        }
        self.logger.info(
            "  Dual-anchor pair consistency: "
            f"joint_vis={stats.joint_visibility_ratio:.2f}, "
            f"in_mask={stats.in_mask_ratio:.2f}, "
            f"flip={stats.order_flip_ratio:.2f}, "
            f"dist_cv={stats.distance_cv:.2f}"
        )

        quality_tier = self._dual_anchor_quality_tier(stats)
        if quality_tier == "good":
            quality['degraded'] = False
            return tracks.astype(np.float32), visibility.astype(bool), seed.anchor_names, seed.frame_idx, quality

        # 降级保留：当对偶其余指标都好(in_mask/flip/dist_cv 达标)、仅联合可见率
        # 偏低(0.15~0.30) 时，dual 选出的两个 tip 点仍比 cluster 随机点更靠谱。
        # 保留 dual 轨迹但标记 degraded，由 track_camera 用更可见的那条 anchor 作主点。
        if quality_tier == "degraded":
            self.logger.warning(
                "Dual-anchor marginal but pair coherent "
                f"(joint={stats.joint_visibility_ratio:.2f}, "
                f"in_mask={stats.in_mask_ratio:.2f}); "
                "keeping degraded dual-anchor (single tip from more-visible anchor)"
            )
            quality['degraded'] = True
            return tracks.astype(np.float32), visibility.astype(bool), seed.anchor_names, seed.frame_idx, quality

        self.logger.warning("Dual-anchor tracking failed consistency checks; fallback to single anchor")
        quality['degraded'] = False
        return None, None, None, None, quality

    def compute_quality_scores(
        self,
        masks: List[np.ndarray],
        confidences: np.ndarray,
        points_2d: np.ndarray,
        visibility: np.ndarray
    ) -> np.ndarray:
        """
        计算每帧的综合质量分数

        考虑因素：
        1. Mask面积（太小=遮挡/太远，太大=检测错误）
        2. 检测置信度
        3. CoTracker可见性
        4. 轨迹速度（急剧跳变=跟丢）

        Args:
            masks: List of masks
            confidences: (T,) 检测置信度
            points_2d: (T, 2) 2D轨迹
            visibility: (T,) CoTracker可见性

        Returns:
            quality_scores: (T,) 综合质量分数 [0, 1]
        """
        T = len(masks)
        scores = np.zeros(T, dtype=np.float32)

        # 1. Mask面积分数
        image_area = masks[0].size if masks else 1.0
        for i, mask in enumerate(masks):
            area = mask.sum()
            area_ratio = area / image_area

            # 合理范围：0.01 ~ 0.3 （mask占图像的1%-30%）
            if 0.01 <= area_ratio <= 0.3:
                area_score = 1.0
            elif area_ratio < 0.01:
                area_score = max(0.0, area_ratio / 0.01)  # 线性衰减
            else:
                area_score = max(0.0, 1.0 - (area_ratio - 0.3) / 0.7)  # 线性衰减

            # 2. 检测置信度分数
            conf_score = confidences[i]

            # 3. CoTracker可见性分数
            vis_score = 1.0 if visibility[i] else 0.0

            # 4. 轨迹速度分数（检测急剧跳变）
            if i > 0 and not np.isnan(points_2d[i]).any() and not np.isnan(points_2d[i-1]).any():
                displacement = np.linalg.norm(points_2d[i] - points_2d[i-1])
                # 假设合理位移 < 50像素/帧（约30fps时）
                velocity_score = 1.0 if displacement < 50.0 else max(0.0, 1.0 - (displacement - 50) / 200)
            else:
                velocity_score = 1.0  # 第一帧或无效帧

            # 综合得分（加权平均）
            scores[i] = (
                0.3 * area_score +
                0.3 * conf_score +
                0.2 * vis_score +
                0.2 * velocity_score
            )

        return scores

    @staticmethod
    def fuse_mask_anchor_observations(
        tracked_points: np.ndarray,
        tracked_visibility: np.ndarray,
        raw_points: np.ndarray,
        masks: List[np.ndarray],
        confidences: np.ndarray,
        image_shape: Tuple[int, int],
        eef_positions: Optional[np.ndarray] = None,
        border: int = 14,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fill rejected flow frames with independently observed mask anchors.

        SAM video propagation supplies a per-frame mask observation.  CoTracker
        remains the preferred source, but a failed flow visibility gate must not
        erase an otherwise sound, interior mask anchor.  Fallback observations
        are admitted only after border, confidence, mask-area, isolated-jump,
        and EEF-vs-image stuck checks.  The returned provenance makes the mixed
        observation stream auditable.
        """
        points = np.asarray(tracked_points, dtype=np.float64).copy()
        visibility = np.asarray(tracked_visibility, dtype=bool).copy()
        raw = np.asarray(raw_points, dtype=np.float64)
        scores = np.asarray(confidences, dtype=np.float64).reshape(-1)
        n_frames = len(visibility)
        height, width = image_shape
        sources = np.full(n_frames, "invalid", dtype="<U16")
        sources[visibility] = "cotracker"

        raw_valid = (
            np.isfinite(raw).all(axis=1)
            & (raw[:, 0] >= border)
            & (raw[:, 0] <= width - border)
            & (raw[:, 1] >= border)
            & (raw[:, 1] <= height - border)
            & (scores >= 0.20)
        )

        areas = np.asarray(
            [int(np.asarray(mask, dtype=bool).sum()) for mask in masks],
            dtype=np.float64,
        )
        positive_areas = areas[areas > 0]
        if len(positive_areas):
            # Border-entry sequences naturally grow from a small partial arm
            # to a complete gripper.  A median-only upper bound treats the
            # useful late masks as outliers when most early frames contain
            # only a sliver.  Quartile references admit a sustained growth
            # sequence while an isolated giant mask remains bounded by the
            # upper quartile and the absolute image-area cap.
            lower_reference = float(np.percentile(positive_areas, 25.0))
            upper_reference = float(np.percentile(positive_areas, 75.0))
            raw_valid &= areas >= max(20.0, 0.20 * lower_reference)
            raw_valid &= areas <= min(
                0.25 * height * width,
                5.0 * upper_reference,
            )
        else:
            raw_valid[:] = False

        # Require the proposed anchor to lie inside an eroded mask whenever
        # erosion leaves enough pixels.  This rejects boundary points that are
        # most sensitive to propagation drift.
        for frame_idx in np.flatnonzero(raw_valid):
            mask = np.asarray(masks[frame_idx], dtype=np.uint8)
            eroded = cv2.erode(
                mask, np.ones((3, 3), np.uint8), iterations=1,
            )
            support = eroded if int(eroded.sum()) >= 9 else mask
            u, v = np.rint(raw[frame_idx]).astype(int)
            if not (0 <= u < width and 0 <= v < height and support[v, u]):
                raw_valid[frame_idx] = False

        # Suppress only isolated temporal spikes.  Sustained motion is retained
        # because it can be genuine robot motion.
        for frame_idx in range(1, n_frames - 1):
            if not raw_valid[frame_idx]:
                continue
            if not (raw_valid[frame_idx - 1] and raw_valid[frame_idx + 1]):
                continue
            neighbor_span = float(np.linalg.norm(
                raw[frame_idx + 1] - raw[frame_idx - 1]
            ))
            left_jump = float(np.linalg.norm(
                raw[frame_idx] - raw[frame_idx - 1]
            ))
            right_jump = float(np.linalg.norm(
                raw[frame_idx] - raw[frame_idx + 1]
            ))
            if neighbor_span < 20.0 and min(left_jump, right_jump) > 35.0:
                raw_valid[frame_idx] = False

        # Do not compare raw 2-D step magnitude directly with the 3-D EEF step:
        # motion along the camera optical axis legitimately has almost no pixel
        # displacement.  Mask interior/area/confidence/temporal gates above and
        # downstream held-out reprojection provide the geometry-aware checks.
        del eef_positions

        fallback = ~visibility & raw_valid

        # Never splice two different anatomical points into one calibration
        # trajectory.  A short CoTracker fragment can remain attached to a
        # wrist pixel while per-frame mask anchors describe the distal
        # gripper.  Filling the missing frames alone then creates an artificial
        # jump exactly at the provenance boundary, even though each source is
        # individually smooth.  When mask observations cover most of the
        # episode, are needed for a substantial fraction of frames, and
        # disagree consistently with the overlapping flow fragment, use the
        # independently observed mask anchor for the whole calibration stream.
        # A well-covered flow track, a small source offset, or a temporally
        # erratic mask sequence still keeps the normal CoTracker-first policy.
        overlap = visibility & raw_valid
        minimum_raw = max(8, int(np.ceil(0.70 * n_frames)))
        minimum_fallback = max(3, int(np.ceil(0.25 * n_frames)))
        if (
            int(raw_valid.sum()) >= minimum_raw
            and int(fallback.sum()) >= minimum_fallback
            and int(overlap.sum()) >= 3
        ):
            source_offsets = np.linalg.norm(
                points[overlap] - raw[overlap], axis=1,
            )
            consecutive = raw_valid[:-1] & raw_valid[1:]
            raw_steps = np.linalg.norm(
                np.diff(raw, axis=0)[consecutive], axis=1,
            )
            image_diagonal = float(np.hypot(height, width))
            offset_threshold = max(10.0, 0.035 * image_diagonal)
            step_limit = max(30.0, 0.20 * image_diagonal)
            coherent_raw = (
                len(raw_steps) == 0
                or float(np.percentile(raw_steps, 95.0)) <= step_limit
            )
            if (
                coherent_raw
                and float(np.median(source_offsets)) >= offset_threshold
            ):
                points[:] = np.nan
                visibility[:] = False
                sources[:] = "invalid"
                points[raw_valid] = raw[raw_valid]
                visibility[raw_valid] = True
                sources[raw_valid] = "mask_anchor"
                return points.astype(np.float32), visibility, sources

        points[fallback] = raw[fallback]
        visibility[fallback] = True
        sources[fallback] = "mask_anchor"
        return points.astype(np.float32), visibility, sources

    def track_camera(
        self,
        camera_name: str,
        images: List[np.ndarray],
        eef_positions: np.ndarray = None,
        use_multi_point: bool = True
    ) -> EEFTrackResult:
        """
        追踪单个相机的EEF

        Args:
            camera_name: 相机名称
            images: 图像列表 [(H, W, 3) uint8]
            eef_positions: (T, 3) EEF 位置（用于多点选择时计算运动相关性）
            use_multi_point: 是否使用多点采样+选择策略

        Returns:
            EEFTrackResult对象
        """
        self.logger.info(f"")
        self.logger.info(f"Tracking EEF for camera: {camera_name}")
        self.logger.info(f"  Total frames: {len(images)}")
        self.logger.info(f"  Multi-point mode: {use_multi_point}")

        # 1. 检测所有帧的mask
        masks, confidences = self.detect_eef_masks(
            images, eef_positions=eef_positions,
        )
        confidences = np.array(confidences)

        # 2. 从mask提取关键点
        anchor_policy = str(getattr(
            self.config, "eef_anchor_policy", "multi_point",
        )).strip().lower()
        prefer_distal = anchor_policy == "distal_mask"
        raw_points = self.extract_keypoints_from_masks(
            masks, prefer_distal=prefer_distal,
        )
        valid_mask = ~np.isnan(raw_points[:, 0])

        self.logger.info(f"  Keypoints extracted: {valid_mask.sum()}/{len(valid_mask)} valid")

        # 3. CoTracker追踪
        video = np.array(images)  # (T, H, W, 3)
        anchor_points_2d = None
        anchor_visibility = None
        anchor_names = None
        seed_frame_idx = None
        pair_consistency = None

        if prefer_distal:
            # Fractal's ``robot arm`` mask spans articulated links.  A
            # principal-axis pair or whole-mask cluster may sit on the elbow
            # and is not rigidly attached to the EEF.  Track the geometrically
            # distal interior observation instead; all existing mask, drift,
            # holdout-PnP, and metric-consensus gates remain unchanged.
            smoothed_points, visibility = self.smooth_trajectory_cotracker(
                video,
                raw_points,
                valid_mask,
            )
            self.logger.info("  Using distal-mask EEF anchor policy")
        elif use_multi_point:
            dual_tracks, dual_vis, dual_names, seed_frame_idx, pair_consistency = self.track_dual_anchors(
                video, masks
            )
            degraded_dual = bool(pair_consistency.get('degraded', False)) if pair_consistency else False
            if dual_tracks is not None and not degraded_dual:
                anchor_points_2d = dual_tracks
                anchor_visibility = dual_vis
                anchor_names = dual_names
                smoothed_points = dual_tracks[:, 0, :]
                visibility = dual_vis[:, 0]
                self.logger.info("  Using dual-anchor tracking result")
            elif dual_tracks is not None and degraded_dual:
                # 降级 dual：联合可见率低。取更可见的那条 anchor 作单点候选，但同时跑
                # cluster 追踪，最终选可用帧更多的那个(避免选到过稀疏的 anchor)。
                vis_per_anchor = dual_vis.sum(axis=0)  # (2,)
                primary = int(np.argmax(vis_per_anchor))
                dual_single_pts = dual_tracks[:, primary, :]
                dual_single_vis = dual_vis[:, primary]
                dual_vis_count = int(dual_single_vis.sum())

                self.logger.info(f"  Using multi-point cluster tracking (degraded-dual fallback)...")
                cluster_pts, cluster_vis = self.track_multi_points_cluster(
                    video, masks, eef_positions, num_candidates=100, edge_margin=8
                )
                cluster_vis_count = int(cluster_vis.sum())

                # 选可用帧更多者；degraded-dual 的 tip 更靠谱，平局/略少时(>=cluster-2)优先用它
                if dual_vis_count >= cluster_vis_count - 2 and dual_vis_count >= 4:
                    smoothed_points = dual_single_pts
                    visibility = dual_single_vis
                    self.logger.info(
                        f"  -> using degraded dual-anchor tip "
                        f"(anchor #{primary}, vis={dual_vis_count}/{len(dual_vis)} "
                        f"vs cluster {cluster_vis_count})"
                    )
                else:
                    smoothed_points = cluster_pts
                    visibility = cluster_vis
                    self.logger.info(
                        f"  -> using cluster track "
                        f"(vis={cluster_vis_count} vs degraded-dual {dual_vis_count})"
                    )
            else:
                self.logger.info(f"  Using multi-point cluster tracking...")
                smoothed_points, visibility = self.track_multi_points_cluster(
                    video, masks, eef_positions, num_candidates=100, edge_margin=8
                )
        else:
            # 原始方法：单点追踪
            smoothed_points, visibility = self.smooth_trajectory_cotracker(
                video,
                raw_points,
                valid_mask
            )

        # 4. 边界 margin 抑制：近画面边缘的帧标记为不可见
        border = 14  # px (ep5 教训：8px 太小，漂到顶边 y=22 的点没被挡住)
        H_img, W_img = images[0].shape[:2] if isinstance(images[0], np.ndarray) else np.array(images[0]).shape[:2]
        pts = smoothed_points
        if not np.all(np.isnan(pts)):
            near_edge = (
                (pts[:, 0] < border) | (pts[:, 0] > W_img - border) |
                (pts[:, 1] < border) | (pts[:, 1] > H_img - border)
            )
            n_suppressed = (near_edge & visibility).sum()
            if n_suppressed > 0:
                visibility[near_edge] = False
                self.logger.info(f"  Border margin: suppressed {n_suppressed} near-edge frames")

        # 4b. 漂移/卡死抑制：当主轨迹点在 2D 几乎不动、但 EEF 在 3D 明显移动的帧，
        # 说明追踪点已脱离 gripper tip(粘在背景/边缘)，标记为不可见。
        if (
            eef_positions is not None
            and len(eef_positions) == len(visibility)
            and not np.all(np.isnan(smoothed_points))
        ):
            disp_3d = np.linalg.norm(np.diff(eef_positions, axis=0), axis=1)  # (T-1,)
            disp_2d = np.linalg.norm(np.diff(smoothed_points, axis=0), axis=1)  # (T-1,)
            vis_pair = visibility[:-1] & visibility[1:]
            # EEF 明显移动(>2cm) 但 2D 几乎不动(<1.5px) → 追踪点卡死
            stuck_pair = (disp_3d > 0.02) & (disp_2d < 1.5) & vis_pair
            if stuck_pair.sum() >= 2:
                # 将卡死段两端帧标记为不可见
                stuck_frames = np.zeros(len(visibility), dtype=bool)
                stuck_frames[:-1] |= stuck_pair
                stuck_frames[1:] |= stuck_pair
                n_stuck_suppressed = (stuck_frames & visibility).sum()
                if n_stuck_suppressed > 0:
                    visibility[stuck_frames] = False
                    self.logger.info(
                        f"  Drift suppression: suppressed {n_stuck_suppressed} stuck frames "
                        f"(EEF moving but 2D point pinned)"
                    )

        # 5. Fuse independently observed SAM mask anchors after all flow gates.
        # This recovers frames where CoTracker says invisible without weakening
        # the checks applied to a visible flow trajectory.
        smoothed_points, visibility, point_sources = (
            self.fuse_mask_anchor_observations(
                smoothed_points,
                visibility,
                raw_points,
                masks,
                confidences,
                (H_img, W_img),
                eef_positions=eef_positions,
                border=int(getattr(
                    self.config, "eef_mask_anchor_border_px", 6,
                )),
            )
        )
        raw_fallback_count = int(np.sum(point_sources == "mask_anchor"))
        if raw_fallback_count:
            self.logger.info(
                "  Mask-anchor fusion: recovered %d independently observed frames",
                raw_fallback_count,
            )

        # Quality must describe the final, post-gate fused stream.
        quality_scores = self.compute_quality_scores(
            masks,
            confidences,
            smoothed_points,
            visibility,
        )

        # 6. 构建结果
        result = EEFTrackResult(
            camera_name=camera_name,
            points_2d=smoothed_points,
            visibility=visibility,
            masks=masks,
            confidences=confidences,
            quality_scores=quality_scores,
            anchor_points_2d=anchor_points_2d,
            anchor_visibility=anchor_visibility,
            anchor_names=anchor_names,
            seed_frame_idx=seed_frame_idx,
            pair_consistency=pair_consistency,
            num_anchors=anchor_points_2d.shape[1] if anchor_points_2d is not None else 1,
            raw_points_2d=raw_points,
            frame_valid=valid_mask,
            point_sources=point_sources,
            raw_fallback_count=raw_fallback_count,
        )

        self.logger.info(f"✓ Tracking completed for {camera_name}")
        self.logger.info(f"    Final valid frames: {visibility.sum()}/{len(visibility)}")
        self.logger.info(f"    Avg quality score: {quality_scores.mean():.3f}")

        return result

    def track_episode(
        self,
        episode_data
    ) -> Dict[str, EEFTrackResult]:
        """
        追踪一个episode的所有相机

        Args:
            episode_data: EpisodeData对象

        Returns:
            {camera_name: EEFTrackResult}
        """
        self.logger.info(f"")
        self.logger.info(f"="*60)
        self.logger.info(f"Tracking episode {episode_data.episode_idx}")
        self.logger.info(f"  Instruction: {episode_data.instruction[:100]}...")
        self.logger.info(f"  Cameras: {episode_data.camera_names}")
        self.logger.info(f"  Frames: {len(episode_data.frames)}")
        self.logger.info(f"="*60)

        results = {}

        for camera_name in episode_data.camera_names:
            # 提取图像序列
            images = episode_data.get_image_sequence(camera_name)

            if not images:
                self.logger.warning(f"No images for camera {camera_name}, skipping")
                continue

            # 转为numpy数组
            images_np = [np.array(img) for img in images]

            # 追踪
            result = self.track_camera(camera_name, images_np)
            results[camera_name] = result

        self.logger.info(f"")
        self.logger.info(f"✓ Episode tracking completed: {len(results)} cameras")

        return results


# 测试代码
if __name__ == "__main__":
    print("EEF Tracker module loaded")
    print("Run full tests with test_eef_tracker.py")
