"""Regression for real episodes with an occluded object in one frame."""
import json
import numpy as np
import pytest

from annotator.pipeline.annotate_episode import save_result
from annotator.pipeline.scene_graph.scene_3d_builder import ObjectTrajectory


def test_save_missing_observations_preserves_time_and_mask_alignment(tmp_path):
    observed = np.array([[.1, .2, .3], [np.nan, np.nan, np.nan], [.4, .5, .6]])
    measured = np.array([.1, np.nan, .4])
    trajectory = ObjectTrajectory(
        label="block", centers_base=observed, observed_centers_base=observed,
        heights_above_table=measured, distances_to_gripper=measured,
        relative_positions_to_gripper=observed,
        trajectory_valid_mask=np.array([True, False, True]),
    )
    output = save_result({
        "dynamic_3d": {"object_trajectory": trajectory.to_dict()},
        "_mask_cache_payload": {"labels": np.array(["block"]),
                                "masks": np.ones((1, 3, 2, 2), dtype=bool)},
    }, tmp_path, 1)
    payload = json.loads(output.read_text())
    track = payload["dynamic_3d"]["object_trajectory"]
    assert track["trajectory_valid_mask"] == [True, False, True]
    for field in ("centers_base", "observed_centers_base", "relative_positions_to_gripper"):
        assert track[field] == [[.1, .2, .3], [None, None, None], [.4, .5, .6]]
    for field in ("heights_above_table", "distances_to_gripper"):
        assert track[field] == [.1, None, .4]
    with np.load(tmp_path / payload["mask_cache"]["file"], allow_pickle=False) as masks:
        assert masks["masks"].shape[1] == 3


def test_invalid_infinite_distance_is_rejected(tmp_path):
    trajectory = ObjectTrajectory("block", np.zeros((1, 3)), np.zeros(1), np.array([np.inf]))
    with pytest.raises(ValueError, match="Out of range"):
        save_result({"dynamic_3d": {"object_trajectory": trajectory.to_dict()}}, tmp_path, 3)
