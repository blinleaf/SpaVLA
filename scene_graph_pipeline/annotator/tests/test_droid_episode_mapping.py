from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from annotator.datasets.droid.episode_mapping import (
    DROIDEpisodeIDMap,
    DROIDEpisodeMappingError,
    build_v2_to_ipec_mapping,
    build_v3_to_ipec_mapping,
)


def _write_metadata(root: Path, rows: list[tuple[int, int]]) -> None:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(
        json.dumps({
            "total_episodes": len(rows),
            "chunks_size": 1000,
            "data_path": (
                "data/chunk-{episode_chunk:03d}/"
                "episode_{episode_index:06d}.parquet"
            ),
        })
    )
    with (root / "meta" / "episodes.jsonl").open("w") as stream:
        for episode_id, length in rows:
            stream.write(json.dumps({
                "episode_index": episode_id,
                "length": length,
                "tasks": [],
            }) + "\n")


def _write_episode(
    root: Path,
    episode_id: int,
    states: np.ndarray,
    *,
    task_index: int,
) -> None:
    path = (
        root
        / "data"
        / f"chunk-{episode_id // 1000:03d}"
        / f"episode_{episode_id:06d}.parquet"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "observation.state": [row.astype(np.float32) for row in states],
        "episode_index": np.full(len(states), episode_id, dtype=np.int64),
        "task_index": np.full(len(states), task_index, dtype=np.int64),
    }).to_parquet(path, index=False)


def _lineage_roots(tmp_path: Path) -> tuple[Path, Path]:
    ipec = tmp_path / "ipec"
    v2 = tmp_path / "v2"
    # factor=2 plus terminal-frame removal: 5 -> 2, 2 -> 0, 6 -> 2.
    _write_metadata(ipec, [(0, 5), (1, 2), (2, 6)])
    _write_metadata(v2, [(0, 2), (2, 2)])
    (v2 / "meta" / "dropped_episodes.json").write_text(
        json.dumps([{"episode_index": 1}])
    )
    return ipec, v2


def test_v2_to_ipec_mapping_proves_sparse_identity(tmp_path: Path):
    ipec, v2 = _lineage_roots(tmp_path)
    rows = build_v2_to_ipec_mapping(ipec, v2)

    assert [row["v2_episode_id"] for row in rows] == [0, 2]
    assert [row["ipec_episode_id"] for row in rows] == [0, 2]
    assert [row["v2_7_5fps_length"] for row in rows] == [2, 2]
    assert all(row["verified"] is True for row in rows)


def test_v2_to_ipec_mapping_rejects_wrong_length(tmp_path: Path):
    ipec, v2 = _lineage_roots(tmp_path)
    _write_metadata(v2, [(0, 3), (2, 2)])

    with pytest.raises(DROIDEpisodeMappingError, match="lineage check failed"):
        build_v2_to_ipec_mapping(ipec, v2)


def test_v3_dense_reindex_is_resolved_by_full_state_hash(tmp_path: Path):
    ipec, v2 = _lineage_roots(tmp_path)
    states_a = np.asarray([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    states_b = np.asarray([[1.1, 1.2], [1.3, 1.4]], dtype=np.float32)
    _write_episode(v2, 0, states_a, task_index=4)
    _write_episode(v2, 2, states_b, task_index=7)

    v3 = tmp_path / "v3"
    _write_metadata(v3, [(0, 2), (1, 2)])
    _write_episode(v3, 0, states_a, task_index=4)
    _write_episode(v3, 1, states_b, task_index=7)

    rows = build_v3_to_ipec_mapping(ipec, v2, v3, workers=1)
    assert [(row["v3_episode_id"], row["ipec_episode_id"]) for row in rows] == [
        (0, 0),
        (1, 2),
    ]
    assert {row["mapping_method"] for row in rows} == {
        "metadata_order_reindex+full_state_sha256"
    }


def test_v3_mapping_rejects_unmatched_content(tmp_path: Path):
    ipec, v2 = _lineage_roots(tmp_path)
    states_a = np.asarray([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    states_b = np.asarray([[1.1, 1.2], [1.3, 1.4]], dtype=np.float32)
    _write_episode(v2, 0, states_a, task_index=4)
    _write_episode(v2, 2, states_b, task_index=7)

    v3 = tmp_path / "v3"
    _write_metadata(v3, [(0, 2), (1, 2)])
    _write_episode(v3, 0, states_a, task_index=4)
    _write_episode(v3, 1, states_b + 3.0, task_index=7)

    with pytest.raises(DROIDEpisodeMappingError, match="unresolved or ambiguous"):
        build_v3_to_ipec_mapping(ipec, v2, v3, workers=1)


def test_bidirectional_mapping_filters_ipec_eligibility():
    mapping = DROIDEpisodeIDMap([
        {"v3_episode_id": 0, "ipec_episode_id": 0, "verified": True},
        {"v3_episode_id": 1, "ipec_episode_id": 2, "verified": True},
    ])

    assert mapping.to_ipec(1) == 2
    assert mapping.to_v3(0) == 0
    assert mapping.filter_v3_ids([2, 99]) == [1]
    with pytest.raises(KeyError, match="absent from v3"):
        mapping.to_v3(1)
