"""Shared projection utilities for base↔pixel coordinate transforms."""

import cv2
import numpy as np


def correct_depth_values(
    depth: np.ndarray | float,
    scale: float = 1.0,
    bias: float = 0.0,
) -> np.ndarray:
    """Apply the episode metric-depth model ``z_metric = scale*z + bias``.

    Keeping this operation next to the ray unprojection prevents the affine
    bias from being added only to camera-z while x/y retain the old depth.
    """
    return float(scale) * np.asarray(depth, dtype=np.float64) + float(bias)


def unproject_pixels_to_cam(
    u: np.ndarray | float,
    v: np.ndarray | float,
    depth: np.ndarray | float,
    K: np.ndarray,
    *,
    depth_scale: float = 1.0,
    depth_bias: float = 0.0,
) -> np.ndarray:
    """Back-project pixels after applying one canonical depth correction.

    The corrected depth is used along the complete camera ray:
    ``[(u-cx)/fx*z, (v-cy)/fy*z, z]``.  In particular, anisotropic ``fx`` and
    ``fy`` are preserved; they must not be replaced by an averaged focal.
    """
    u_array, v_array, depth_array = np.broadcast_arrays(
        np.asarray(u, dtype=np.float64),
        np.asarray(v, dtype=np.float64),
        np.asarray(depth, dtype=np.float64),
    )
    corrected = correct_depth_values(
        depth_array, scale=depth_scale, bias=depth_bias,
    )
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x = (u_array - cx) * corrected / fx
    y = (v_array - cy) * corrected / fy
    return np.stack([x, y, corrected], axis=-1)


def project_base_to_pixel(pts_base: np.ndarray, R_cb: np.ndarray, t_cb: np.ndarray,
                           scale: float, K: np.ndarray) -> np.ndarray:
    """Project (N,3) base-frame points to (N,2) pixel coords.

    Args:
        pts_base: (N, 3) points in robot base frame
        R_cb:     (3, 3) rotation, cam←base  (columns = base axes in cam frame)
        t_cb:     (3,)   translation, cam←base
        scale:    depth scale factor (metric_depth = scale * raw_depth)
        K:        (3, 3) camera intrinsics

    Returns:
        (N, 2) pixel coordinates [u, v]
    """
    pts_base = np.atleast_2d(pts_base)
    # base → cam:  p_cam = R_cb^T (p_base - t_cb) / scale
    pts_cam = (R_cb.T @ (pts_base - t_cb).T).T / scale
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u = fx * pts_cam[:, 0] / pts_cam[:, 2] + cx
    v = fy * pts_cam[:, 1] / pts_cam[:, 2] + cy
    return np.column_stack([u, v])


def unproject_pixel_to_cam(u: float, v: float, depth: float, K: np.ndarray) -> np.ndarray:
    """Back-project a single pixel to camera-frame 3D point.

    Args:
        u, v:  pixel coordinates
        depth: metric depth at (u, v)
        K:     (3, 3) camera intrinsics

    Returns:
        (3,) point in camera frame
    """
    return unproject_pixels_to_cam(u, v, depth, K)


def build_obb_corners(center: np.ndarray, extents: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Build 8 world/camera-frame OBB corners from center/extents/rotation."""
    center = np.asarray(center, dtype=np.float32).reshape(1, 3)
    extents = np.asarray(extents, dtype=np.float32)
    rotation = np.asarray(rotation, dtype=np.float32)
    half = 0.5 * extents
    local = np.array([
        [-half[0], -half[1], -half[2]],
        [-half[0], -half[1],  half[2]],
        [-half[0],  half[1], -half[2]],
        [-half[0],  half[1],  half[2]],
        [ half[0], -half[1], -half[2]],
        [ half[0], -half[1],  half[2]],
        [ half[0],  half[1], -half[2]],
        [ half[0],  half[1],  half[2]],
    ], dtype=np.float32)
    return center + local @ rotation.T


def project_points_to_pixel(points_3d: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points in camera frame to image pixels, returning valid depth mask."""
    points_3d = np.asarray(points_3d, dtype=np.float32)
    z = points_3d[:, 2]
    valid = z > 1e-6
    uv = np.full((len(points_3d), 2), np.nan, dtype=np.float32)
    if not np.any(valid):
        return uv, valid
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    uv_valid = np.column_stack([
        fx * points_3d[valid, 0] / z[valid] + cx,
        fy * points_3d[valid, 1] / z[valid] + cy,
    ])
    uv[valid] = uv_valid
    return uv, valid


def _rasterize_projected_polygon_mask(points_2d: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    """Rasterize a convex hull from projected 2D points."""
    H, W = image_shape
    mask = np.zeros((H, W), dtype=np.uint8)
    points = np.asarray(points_2d, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
        return mask.astype(bool)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 3:
        return mask.astype(bool)
    points[:, 0] = np.clip(points[:, 0], 0, W - 1)
    points[:, 1] = np.clip(points[:, 1], 0, H - 1)
    hull = cv2.convexHull(points.astype(np.float32))
    if hull is None or len(hull) < 3:
        return mask.astype(bool)
    hull = np.round(hull[:, 0, :]).astype(np.int32)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(bool)


def rasterize_projected_obb_mask(
    center: np.ndarray,
    extents: np.ndarray,
    rotation: np.ndarray,
    K: np.ndarray,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Rasterize a projected OBB silhouette mask in image space."""
    H, W = image_shape
    mask = np.zeros((H, W), dtype=np.uint8)
    if center is None or extents is None or rotation is None:
        return mask.astype(bool)

    corners = build_obb_corners(center, extents, rotation)
    uv, valid = project_points_to_pixel(corners, K)
    if valid.sum() < 4:
        return mask.astype(bool)
    return _rasterize_projected_polygon_mask(uv[valid], image_shape)


def rasterize_projected_base_obb_mask(
    center: np.ndarray,
    extents: np.ndarray,
    rotation: np.ndarray,
    R_cb: np.ndarray,
    t_cb: np.ndarray,
    scale: float,
    K: np.ndarray,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Rasterize a base-frame OBB silhouette by projecting its corners to image space."""
    H, W = image_shape
    mask = np.zeros((H, W), dtype=np.uint8)
    if center is None or extents is None or rotation is None:
        return mask.astype(bool)

    corners = build_obb_corners(center, extents, rotation)
    uv = project_base_to_pixel(corners, R_cb, t_cb, scale, K)
    return _rasterize_projected_polygon_mask(uv, image_shape)


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute IoU between two boolean masks."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(inter / union)
