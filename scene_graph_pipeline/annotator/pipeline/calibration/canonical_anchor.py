"""Canonical anchor extraction helpers for EEF calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class DualAnchorSeed:
    """Seed-frame dual-anchor definition."""

    frame_idx: int
    points_2d: np.ndarray  # (2, 2) float32, [upper, lower]
    anchor_names: List[str]
    score: float
    reason: str = "ok"


@dataclass
class PairConsistencyStats:
    """Diagnostics for tracked dual-anchor quality."""

    joint_visibility_ratio: float
    in_mask_ratio: float
    order_flip_ratio: float
    distance_cv: float
    valid_pair_mask: np.ndarray


_MIN_AXIS_NORM = 1e-6


def _mask_principal_axis(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    ys, xs = np.where(mask)
    if len(xs) < 10:
        raise ValueError("mask too small for PCA")
    pts = np.column_stack([xs, ys]).astype(np.float32)
    center = pts.mean(axis=0)
    cov = np.cov((pts - center).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)
    major = eigvecs[:, order[-1]]
    major_norm = float(np.linalg.norm(major))
    if major_norm < _MIN_AXIS_NORM:
        raise ValueError("degenerate principal axis")
    major = major / major_norm
    elongation = float(np.sqrt(max(eigvals[order[-1]], 1e-8) / max(eigvals[order[0]], 1e-8)))
    return center, major.astype(np.float32), elongation


def extract_dual_anchors_from_mask(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract two stable anchor points on the mask principal axis."""
    if mask.dtype != np.uint8:
        mask_u8 = mask.astype(np.uint8)
    else:
        mask_u8 = mask
    center, major, _ = _mask_principal_axis(mask_u8 > 0)

    mask_inner = cv2.erode(mask_u8, np.ones((3, 3), np.uint8), iterations=1)
    if not np.any(mask_inner):
        mask_inner = mask_u8
    dist = cv2.distanceTransform(mask_inner, cv2.DIST_L2, 5)

    ys_i, xs_i = np.where(mask_inner > 0)
    pts_i = np.column_stack([xs_i, ys_i]).astype(np.float32)
    proj = (pts_i - center) @ major

    q15 = float(np.percentile(proj, 15))
    q85 = float(np.percentile(proj, 85))
    upper_region = pts_i[proj >= q85]
    lower_region = pts_i[proj <= q15]

    def pick_region_anchor(region_pts: np.ndarray) -> np.ndarray:
        if len(region_pts) == 0:
            return center.astype(np.float32)
        xs_r = np.clip(np.round(region_pts[:, 0]).astype(int), 0, dist.shape[1] - 1)
        ys_r = np.clip(np.round(region_pts[:, 1]).astype(int), 0, dist.shape[0] - 1)
        scores = dist[ys_r, xs_r]
        return region_pts[int(np.argmax(scores))].astype(np.float32)

    anchor_upper = pick_region_anchor(upper_region)
    anchor_lower = pick_region_anchor(lower_region)
    return anchor_upper, anchor_lower


def select_dual_anchor_seed_frame(
    masks: Sequence[np.ndarray],
    edge_margin: int = 12,
    min_elongation: float = 1.2,
    min_anchor_distance: float = 8.0,
) -> Optional[DualAnchorSeed]:
    """Select the best seed frame for dual-anchor tracking."""
    best: Optional[DualAnchorSeed] = None

    for idx, mask in enumerate(masks):
        if mask is None or not np.any(mask):
            continue
        h, w = mask.shape[:2]
        try:
            center, major, elongation = _mask_principal_axis(mask > 0)
            upper, lower = extract_dual_anchors_from_mask(mask)
        except Exception:
            continue

        dist = float(np.linalg.norm(upper - lower))
        if elongation < min_elongation or dist < min_anchor_distance:
            continue

        anchors = np.stack([upper, lower], axis=0)
        near_edge = (
            (anchors[:, 0] < edge_margin)
            | (anchors[:, 0] > w - edge_margin)
            | (anchors[:, 1] < edge_margin)
            | (anchors[:, 1] > h - edge_margin)
        )
        if np.any(near_edge):
            continue

        area = float(np.count_nonzero(mask))
        score = elongation * dist + 0.001 * area
        if best is None or score > best.score:
            sign = 1.0 if major[1] >= 0 else -1.0
            ordered = np.stack([upper, lower], axis=0)
            # Keep names stable with respect to principal-axis signed projection.
            proj = (ordered - center) @ (major * sign)
            order = np.argsort(-proj)
            ordered = ordered[order]
            best = DualAnchorSeed(
                frame_idx=idx,
                points_2d=ordered.astype(np.float32),
                anchor_names=["upper", "lower"],
                score=score,
            )

    return best


def evaluate_dual_anchor_pair_consistency(
    tracks: np.ndarray,
    visibility: np.ndarray,
    masks: Sequence[np.ndarray],
) -> PairConsistencyStats:
    """Evaluate whether dual-anchor tracks remain a coherent pair."""
    if tracks.ndim != 3 or tracks.shape[1] != 2:
        raise ValueError(f"expected tracks shape (T, 2, 2), got {tracks.shape}")
    if visibility.shape != tracks.shape[:2]:
        raise ValueError("visibility shape mismatch")

    t_len = tracks.shape[0]
    pair_vis = visibility[:, 0].astype(bool) & visibility[:, 1].astype(bool)
    in_mask = np.zeros(t_len, dtype=bool)
    order_ok = np.zeros(t_len, dtype=bool)
    distances = np.full(t_len, np.nan, dtype=np.float32)

    for t in range(t_len):
        if not pair_vis[t]:
            continue
        h, w = masks[t].shape[:2]
        pts = tracks[t]
        ui = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        vi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        in_mask[t] = bool(masks[t][vi[0], ui[0]] and masks[t][vi[1], ui[1]])
        distances[t] = float(np.linalg.norm(pts[0] - pts[1]))

        try:
            center, major, _ = _mask_principal_axis(masks[t] > 0)
            proj = (pts - center) @ major
            order_ok[t] = bool(proj[0] >= proj[1])
        except Exception:
            order_ok[t] = False

    valid_pair_mask = pair_vis & in_mask & order_ok
    valid_distances = distances[valid_pair_mask]
    if len(valid_distances) > 1:
        distance_cv = float(np.std(valid_distances) / (np.mean(valid_distances) + 1e-6))
    else:
        distance_cv = float("inf")

    denom = max(1, int(pair_vis.sum()))
    return PairConsistencyStats(
        joint_visibility_ratio=float(pair_vis.mean()),
        in_mask_ratio=float(in_mask[pair_vis].mean()) if pair_vis.any() else 0.0,
        order_flip_ratio=float(1.0 - order_ok[pair_vis].mean()) if pair_vis.any() else 1.0,
        distance_cv=distance_cv,
        valid_pair_mask=valid_pair_mask,
    )
