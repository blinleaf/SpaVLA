import numpy as np

from annotator.pipeline.scene_graph.episode_scene import (
    stabilize_temporal_depths,
)


def test_temporal_depth_stabilization_removes_global_frame_drift():
    height, width = 48, 64
    yy, xx = np.mgrid[:height, :width]
    scene = 0.7 + 0.002 * xx + 0.001 * yy
    injected = np.asarray([0.82, 0.91, 1.0, 1.08, 1.19, 0.95])
    depths = []
    for frame_idx, scale in enumerate(injected):
        value = scene * scale
        # A moving foreground patch must not determine the global correction.
        left = 4 + 6 * frame_idx
        value = value.copy()
        value[15:28, left:left + 10] = 0.35 + 0.03 * frame_idx
        depths.append(value.astype(np.float32))

    stabilized, factors, diagnostics = stabilize_temporal_depths(
        depths, minimum_stable_pixels=256,
    )

    assert diagnostics["status"] == "applied"
    medians = np.asarray([np.median(value) for value in stabilized])
    assert np.ptp(medians) < 0.015
    normalized = injected * factors
    assert np.ptp(normalized) < 0.02
    assert diagnostics["stable_pixel_ratio"] > 0.5


def test_temporal_depth_stabilization_is_all_or_nothing():
    depths = [np.full((16, 16), value, dtype=np.float32) for value in (1.0, 1.2, 0.8)]
    stabilized, factors, diagnostics = stabilize_temporal_depths(depths)

    assert diagnostics["status"] == "insufficient_frames"
    assert np.allclose(factors, 1.0)
    for original, result in zip(depths, stabilized):
        assert np.array_equal(original, result)
