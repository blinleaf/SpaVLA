from __future__ import annotations

import numpy as np
import pandas as pd

from annotator.scripts.build_droid_5hz_subset import (
    EpisodeBuildSpec,
    downsample_parquet_frame,
    expected_subset_length,
    remap_reference_frames,
    retained_source_frame_indices,
)


def _source_frame(length: int) -> pd.DataFrame:
    states = []
    for index in range(length):
        states.append(np.array([
            float(index), 0.0, 0.5, 0.0, 0.0, 0.1 * index, 0.0,
            index / max(length - 1, 1),
        ], dtype=np.float32))
    return pd.DataFrame({
        "observation.state": states,
        "action": [np.zeros(7, dtype=np.float32) for _ in range(length)],
        "timestamp": np.arange(length, dtype=np.float32) / 15.0,
        "frame_index": np.arange(length, dtype=np.int64),
        "episode_index": np.full(length, 99, dtype=np.int64),
        "index": np.arange(length, dtype=np.int64),
        "task_index": np.full(length, 7, dtype=np.int64),
    })


def test_15_to_5hz_frame_contract_drops_terminal_selected_state():
    assert expected_subset_length(7, 3) == 2
    assert expected_subset_length(8, 3) == 2
    assert expected_subset_length(9, 3) == 2
    assert expected_subset_length(10, 3) == 3
    np.testing.assert_array_equal(retained_source_frame_indices(7, 3), [0, 3])


def test_parquet_conversion_recomputes_delta_eef_and_contiguous_indices():
    spec = EpisodeBuildSpec(
        episode_index=2,
        source_episode_index=99,
        source_length=7,
        output_length=2,
        global_offset=11,
        task_index=4,
        source_task_index=7,
        expected_source_video_sizes={},
    )
    converted = downsample_parquet_frame(_source_frame(7), spec, factor=3)

    states = np.stack(converted["observation.state"].values)
    actions = np.stack(converted["action"].values)
    np.testing.assert_allclose(states[:, 0], [0.0, 3.0])
    np.testing.assert_allclose(actions[:, 0], [3.0, 3.0])
    np.testing.assert_allclose(actions[:, 5], [0.3, 0.3], atol=1e-6)
    np.testing.assert_allclose(actions[:, 6], [0.5, 1.0])
    assert converted["frame_index"].tolist() == [0, 1]
    assert converted["episode_index"].tolist() == [2, 2]
    assert converted["index"].tolist() == [11, 12]
    assert converted["task_index"].tolist() == [4, 4]
    assert converted["source_episode_index"].tolist() == [99, 99]
    assert converted["source_frame_index"].tolist() == [0, 3]


def test_reference_frames_map_to_nearest_retained_source_frame():
    assert remap_reference_frames(
        [0, 63, 127, 190], source_length=191, factor=3
    ) == [0, 21, 42, 62]
