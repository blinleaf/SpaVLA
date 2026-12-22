"""Round-trip tests for geometry projection utilities."""

import logging
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from annotator.pipeline.metric_3d.geometry import (
    mask_iou,
    project_base_to_pixel,
    rasterize_projected_obb_mask,
    unproject_pixel_to_cam,
)
from annotator.pipeline.metric_3d.depth_corrector import Alignment3DResult
from annotator.pipeline.metric_3d.focal_estimator import bridge_intrinsics_for_image
from annotator.pipeline.metric_3d.metric_estimator import MetricEstimator, ObjectMetrics


# Synthetic camera: Bridge-like non-square K
K = np.array([
    [242.8,   0.0, 128.0],
    [  0.0, 323.7, 128.0],
    [  0.0,   0.0,   1.0],
], dtype=np.float64)

# cam→base: R_cb = diag(1,-1,-1), t_cb = [0,0,0.8], scale=1.0
R_cb = np.diag([1.0, -1.0, -1.0])
t_cb = np.array([0.0, 0.0, 0.8])
SCALE = 1.0


def _cam_to_base(p_cam):
    """p_base = R_cb @ p_cam + t_cb"""
    return R_cb @ p_cam + t_cb


def test_roundtrip():
    """pixel → cam → base → pixel, error < 0.1px"""
    rng = np.random.default_rng(42)
    # Random cam-frame points in front of camera
    pts_cam = rng.uniform([-0.2, -0.2, 0.4], [0.2, 0.2, 1.2], size=(20, 3))
    pts_base = np.array([_cam_to_base(p) for p in pts_cam])

    # Project base → pixel
    uv = project_base_to_pixel(pts_base, R_cb, t_cb, SCALE, K)

    # Unproject pixel → cam using known depth
    for i, (u, v) in enumerate(uv):
        depth = pts_cam[i, 2] * SCALE
        p_cam_back = unproject_pixel_to_cam(u, v, depth, K)
        err = np.linalg.norm(p_cam_back - pts_cam[i])
        assert err < 1e-9, f"point {i}: roundtrip error {err:.2e}"


def test_synthetic_cube():
    """Known base-frame cube: project corners, unproject, check L/W/H < 1% error."""
    # 8cm × 6cm × 10cm box centered at base [0.05, -0.1, 0.05]
    L, W, H = 0.08, 0.06, 0.10
    center_base = np.array([0.05, -0.10, 0.05])

    half = np.array([L, W, H]) / 2.0
    signs = np.array([
        [-1, -1, -1], [-1, -1, +1], [-1, +1, -1], [-1, +1, +1],
        [+1, -1, -1], [+1, -1, +1], [+1, +1, -1], [+1, +1, +1],
    ], dtype=np.float64)
    corners_base = signs * half + center_base  # (8, 3)

    # Project to pixel
    uv = project_base_to_pixel(corners_base, R_cb, t_cb, SCALE, K)

    # Recover cam-frame corners via unproject (use known depth from cam transform)
    corners_cam = np.array([
        R_cb.T @ (cb - t_cb) / SCALE for cb in corners_base
    ])
    corners_back = np.array([
        unproject_pixel_to_cam(uv[i, 0], uv[i, 1], corners_cam[i, 2], K)
        for i in range(8)
    ])

    # Recover base from cam
    corners_base_back = np.array([R_cb @ cb + t_cb for cb in corners_back])

    # Measure extents
    extents = corners_base_back.max(axis=0) - corners_base_back.min(axis=0)
    for measured, expected, name in zip(extents, [L, W, H], ["L", "W", "H"]):
        err_pct = abs(measured - expected) / expected
        assert err_pct < 0.01, f"{name}: measured={measured*100:.2f}cm expected={expected*100:.2f}cm err={err_pct:.1%}"


def test_backprojection_preserves_anisotropic_intrinsics_and_affine_depth():
    estimator = MetricEstimator(logging.getLogger("test_affine_backprojection"))
    mask = np.zeros((256, 256), dtype=bool)
    depth = np.zeros((256, 256), dtype=np.float32)
    pixels = [(176, 96), (152, 112), (144, 104)]
    for u, v in pixels:
        mask[v, u] = True
        depth[v, u] = 0.80
    alignment = Alignment3DResult(
        R_cb=np.eye(3),
        t_cb=np.zeros(3),
        scale=1.20,
        depth_bias=0.04,
        rmse=0.0,
        n_inliers=3,
        n_samples=3,
    )

    points = estimator.backproject_to_3d(
        mask, depth, K, alignment_3d=alignment,
    )
    corrected_depth = 1.20 * 0.80 + 0.04
    expected = np.asarray([
        [
            (u - K[0, 2]) * corrected_depth / K[0, 0],
            (v - K[1, 2]) * corrected_depth / K[1, 1],
            corrected_depth,
        ]
        for u, v in pixels
    ])

    np.testing.assert_allclose(
        points[np.lexsort((points[:, 0], points[:, 1]))],
        expected[np.lexsort((expected[:, 0], expected[:, 1]))],
        atol=1e-7,
    )


def test_bridge_intrinsics_profiles_are_explicit_and_anisotropic_after_resize():
    legacy, legacy_source = bridge_intrinsics_for_image(
        256, 256, "legacy_d435",
    )
    c920, c920_source = bridge_intrinsics_for_image(256, 256, "c920_proxy")

    np.testing.assert_allclose(legacy[:2, :3], K[:2, :3])
    assert c920[0, 0] == pytest.approx(249.4352)
    assert c920[1, 1] == pytest.approx(332.5802666667)
    assert c920[0, 2] == pytest.approx(127.8004)
    assert c920[1, 2] == pytest.approx(127.7573333333)
    assert "legacy_d435" in legacy_source
    assert "c920_proxy" in c920_source




def _make_box_points(center, extents, yaw_deg=0.0, samples_xy=14, samples_z=8):
    yaw = np.deg2rad(yaw_deg)
    rot = np.array([
        [np.cos(yaw), -np.sin(yaw), 0.0],
        [np.sin(yaw),  np.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    xs = np.linspace(-extents[0] / 2, extents[0] / 2, samples_xy)
    ys = np.linspace(-extents[1] / 2, extents[1] / 2, samples_xy)
    zs = np.linspace(-extents[2] / 2 + 0.002, extents[2] / 2, samples_z)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    return center + grid @ rot.T


def test_rasterized_obb_mask_has_self_iou_one():
    center = np.array([0.0, 0.0, 0.8], dtype=np.float32)
    extents = np.array([0.18, 0.10, 0.06], dtype=np.float32)
    rotation = np.eye(3, dtype=np.float32)
    mask = rasterize_projected_obb_mask(center, extents, rotation, K, (256, 256))
    assert mask.any()
    assert mask_iou(mask, mask) == 1.0


def test_tabletop_obb_refinement_improves_mask_iou():
    estimator = MetricEstimator(logging.getLogger("test"))
    table_plane = (np.array([0.0, 0.0, -1.0], dtype=np.float32), 0.75)

    yaw_deg = 22.0
    yaw = np.deg2rad(yaw_deg)
    true_rotation = np.array([
        [np.cos(yaw), -np.sin(yaw), 0.0],
        [np.sin(yaw),  np.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    true_center = np.array([0.02, -0.01, 0.78], dtype=np.float32)
    true_extents = np.array([0.16, 0.10, 0.06], dtype=np.float32)
    points = _make_box_points(true_center, true_extents, yaw_deg=yaw_deg)
    mask = rasterize_projected_obb_mask(true_center, true_extents, true_rotation, K, (256, 256))

    seed_center = true_center + np.array([0.02, -0.015, 0.0], dtype=np.float32)
    seed_extents = np.array([0.12, 0.08, 0.06], dtype=np.float32)
    seed_rotation = np.eye(3, dtype=np.float32)
    metrics = ObjectMetrics(
        length=0.12,
        width=0.08,
        height=0.06,
        center=seed_center.copy(),
        n_points_raw=len(points),
        n_points_filtered=len(points),
        filtering_ratio=1.0,
        obb_center=seed_center.copy(),
        obb_extents=seed_extents.copy(),
        obb_rotation=seed_rotation.copy(),
        support_type="freestanding_rigid",
    )

    refined = estimator._maybe_refine_tabletop_obb(
        metrics=metrics,
        points_3d=points,
        mask=mask,
        intrinsics=K,
        table_plane=table_plane,
        object_name="bottle",
    )

    assert refined.refinement_attempted is True
    assert refined.refinement_pre_mask_iou is not None
    assert refined.refinement_post_mask_iou is not None
    assert refined.refinement_post_mask_iou >= refined.refinement_pre_mask_iou
    assert refined.refinement_applied is True
    assert "obb_refine_applied" in refined.quality_flags


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
