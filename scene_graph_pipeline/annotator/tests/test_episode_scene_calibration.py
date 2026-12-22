"""Regression checks for scene-graph metric-depth alignment."""

from types import SimpleNamespace
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from annotator.pipeline.scene_graph.episode_scene import (
    _predict_anchor_camera_depths,
)
from annotator.scripts.run_scene_graph_visualization_3gpu import (
    _resolve_episodes,
)


def test_trusted_pnp_extrinsics_supply_metric_camera_depths():
    calibration = SimpleNamespace(
        rotation=np.eye(3),
        translation=np.array([0.1, -0.2, 0.3]),
        quality_report=SimpleNamespace(trusted=True),
    )
    positions = np.array([
        [0.1, -0.2, 1.3],
        [0.4, 0.2, 2.3],
    ])

    depths = _predict_anchor_camera_depths(calibration, positions)

    np.testing.assert_allclose(depths, [1.0, 2.0])


def test_untrusted_pnp_never_drives_metric_scale():
    calibration = SimpleNamespace(
        rotation=np.eye(3),
        translation=np.zeros(3),
        quality_report=SimpleNamespace(trusted=False),
    )

    depths = _predict_anchor_camera_depths(
        calibration, np.array([[0.0, 0.0, 1.0]]),
    )

    assert np.isnan(depths).all()


def test_visualization_runner_resolves_explicit_episode_subset():
    assert _resolve_episodes(0, 49, "17,6,17,14") == [6, 14, 17]
