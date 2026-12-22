from __future__ import annotations

import json

import numpy as np
import pytest

from annotator.datasets.robointer.droid_evidence import (
    CAMERA_TO_VIEW,
    RoboInterDROIDEpisodeEvidence,
)
from annotator.datasets.robointer.segmentation import (
    RoboInterSegmentationError,
    RoboInterSegmentationStore,
)


def _write_asset(root, relative, masks):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, masks=masks)


def test_stream_reads_only_selected_binary_float_frames(tmp_path):
    root = tmp_path / "assets"
    relative = "OXE_DROID/data/ann_human/7/sam_mask/7_view.npz"
    masks = np.zeros((2, 9, 1, 180, 320), dtype=np.float64)
    masks[0, 0, 0, 10:14, 20:25] = 1.0
    masks[1, 6, 0, 30:35, 40:46] = 1.0
    _write_asset(root, relative, masks)
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"7_view": f"/{relative}"}))

    store = RoboInterSegmentationStore(mapping, root)
    stream = store.open_selected(
        "7_view", expected_source_frames=9, source_frame_indices=(0, 6),
    )
    assert stream is not None
    observations = list(stream)

    assert stream.track_count == 2
    assert len(observations) == 4
    assert all(item.mask.dtype == np.bool_ for item in observations)
    assert int(observations[0].mask.sum()) == 20
    assert int(observations[-1].mask.sum()) == 30
    assert stream.provenance()["streaming_decode"] is True


def test_stream_fails_closed_on_timeline_or_nonbinary_selected_value(tmp_path):
    root = tmp_path / "assets"
    relative = "OXE_DROID/data/ann_human/8/sam_mask/8_view.npz"
    masks = np.zeros((1, 8, 1, 180, 320), dtype=np.float64)
    masks[0, 3, 0, 1, 1] = 0.5
    _write_asset(root, relative, masks)
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"8_view": relative}))
    store = RoboInterSegmentationStore(mapping, root)

    with pytest.raises(RoboInterSegmentationError, match="timeline mismatch"):
        store.open_selected(
            "8_view", expected_source_frames=9, source_frame_indices=(3,),
        )
    stream = store.open_selected(
        "8_view", expected_source_frames=8, source_frame_indices=(3,),
    )
    assert stream is not None
    with pytest.raises(RoboInterSegmentationError, match="non-binary"):
        list(stream)


def test_episode_evidence_maps_reviewed_masks_with_exact_three_x_contract(
    tmp_path,
):
    root = tmp_path / "assets"
    mapping_values = {}
    for camera_name, view in CAMERA_TO_VIEW.items():
        key = f"96_{view}"
        relative = f"OXE_DROID/data/ann_human/96/sam_mask/{key}.npz"
        masks = np.zeros((1, 9, 1, 180, 320), dtype=bool)
        masks[0, 3, 0, 10:15, 20:25] = True
        _write_asset(root, relative, masks)
        mapping_values[key] = f"/{relative}"
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps(mapping_values))
    store = RoboInterSegmentationStore(mapping, root)
    quality = {"segmentation": "Primary"}
    record = {
        "episode_index": 0,
        "source_episode_index": 96,
        "source_num_frames": 9,
        "annotation_num_frames": 3,
        "downsample_contract": {
            "source_frame_stride": 3, "source_frame_phase": 0,
        },
        "views": {
            camera: {
                "view": view,
                "robointer_key": f"96_{view}",
                "quality": dict(quality),
            }
            for camera, view in CAMERA_TO_VIEW.items()
        },
    }
    raw = {index: {} for index in range(9)}
    evidence = RoboInterDROIDEpisodeEvidence(
        record,
        {camera: dict(raw) for camera in CAMERA_TO_VIEW},
        store,
    )

    observations, report = evidence.segmentation_masks_5hz(
        "ext1_cam", (1,), frame_count=3, source_stride=3, source_phase=0,
    )
    rows = list(observations)
    assert report["status"] == "available"
    assert report["selected_source_frame_indices"] == [3]
    assert rows[0]["frame_idx"] == 1
    assert rows[0]["source_frame_idx"] == 3
    assert int(rows[0]["mask"].sum()) == 25
