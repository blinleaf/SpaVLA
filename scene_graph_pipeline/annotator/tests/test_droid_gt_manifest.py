from __future__ import annotations

from pathlib import Path

from annotator.datasets.droid.episode_index import SparseEpisodeRecord
from annotator.scripts.build_droid_gt_manifest import (
    _load_annotation_dataset_contract,
    _reasoned_candidate,
)
from annotator.scripts.select_droid_backprojectable_episodes import (
    _static_rejection_reasons,
)


def _record() -> SparseEpisodeRecord:
    return SparseEpisodeRecord(
        episode_index=7,
        shard_index=0,
        record_index=7,
        record_offset=0,
        record_bytes=100,
        file_path=(
            "gs://x/r2d2-data-full/L/success/2024-01-01/demo/trajectory.h5"
        ),
        recording_folderpath="folder",
        num_steps=20,
    )


def _inputs(depth_root: Path, *, source2: str, metric2: str, quality2: float):
    episode_id = "episode-id"
    serials = {
        episode_id: {
            "ext1_cam_serial": "11",
            "ext2_cam_serial": "22",
            "wrist_cam_serial": "33",
        }
    }
    intrinsics = {
        episode_id: {
            "11": {"cameraMatrix": [400, 640, 400, 360]},
            "22": {"cameraMatrix": [400, 640, 400, 360]},
            "33": {"cameraMatrix": [500, 640, 500, 360]},
        }
    }
    superset = {
        episode_id: {
            "11": [0, 0, 0, 0, 0, 0],
            "11_source": "GT",
            "11_metric_type": "IoU",
            "11_quality_metric": 0.8,
            "22": [0, 0, 0, 0, 0, 0],
            "22_source": source2,
            "22_metric_type": metric2,
            "22_quality_metric": quality2,
        }
    }
    depth_dir = depth_root / "L/success/2024-01-01/demo"
    depth_dir.mkdir(parents=True)
    (depth_dir / "11.npz").touch()
    (depth_dir / "22.npz").touch()
    return {
        "path_to_id": {"L/success/2024-01-01/demo": episode_id},
        "serials_all": serials,
        "intrinsics_all": intrinsics,
        "superset_all": superset,
        "language_all": {
            episode_id: {"language_instruction1": "move the cup"}
        },
        "depth_root": depth_root,
        "min_extrinsic_quality": 0.55,
    }


def test_strict_candidate_requires_two_gt_iou_extrinsics(tmp_path: Path):
    row, reasons = _reasoned_candidate(
        _record(),
        {"tasks": ["move the cup"]},
        **_inputs(tmp_path, source2="GT", metric2="IoU", quality2=0.7),
    )
    assert reasons == []
    assert row["eligible"] is True
    assert row["candidate_status"] == "strict_gt_iou"
    assert row["min_gt_iou_quality"] == 0.7
    assert row["cameras"]["ext1_cam"]["role"] == "fixed_metric_anchor"
    assert row["cameras"]["ext1_cam"][
        "cam_to_base_pose_xyz_euler_xyz"
    ] == [0.0] * 6
    assert row["cameras"]["wrist_cam"]["role"] == "moving_rgb_auxiliary"
    assert row["cameras"]["wrist_cam"]["cam2base_present"] is False
    assert row["cameras"]["wrist_cam"]["metric_enabled"] is False


def test_predicted_metric_is_reviewed_not_compared_to_iou(tmp_path: Path):
    row, reasons = _reasoned_candidate(
        _record(),
        {"tasks": ["move the cup"]},
        **_inputs(
            tmp_path,
            source2="Pred",
            metric2="Reprojection_error",
            quality2=0.01,
        ),
    )
    assert reasons == ["ext2_cam:not_gt_iou"]
    assert row["eligible"] is False
    assert row["candidate_status"] == "geometry_review"
    assert row["min_gt_iou_quality"] is None


def test_candidate_enforces_sparse_downsample_contract(tmp_path: Path):
    inputs = _inputs(tmp_path, source2="GT", metric2="IoU", quality2=0.7)
    row, reasons = _reasoned_candidate(
        _record(),
        {"tasks": ["move the cup"]},
        annotation_episode={"episode_index": 7, "length": 9},
        success_episode_indices={7},
        min_annotation_frames=8,
        **inputs,
    )
    assert reasons == []
    assert row["annotation_num_frames"] == 9
    assert row["downsample_contract"]["source_frame_stride"] == 2

    _, reasons = _reasoned_candidate(
        _record(),
        {"tasks": ["move the cup"]},
        annotation_episode={"episode_index": 7, "length": 7},
        success_episode_indices={7},
        min_annotation_frames=8,
        **inputs,
    )
    assert "downsample_length_mismatch" in reasons
    assert "annotation_too_short" in reasons


def test_load_annotation_contract_preserves_sparse_indices(tmp_path: Path):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "info.json").write_text(
        '{"fps": 7.5, "total_episodes": 2}', encoding="utf-8"
    )
    (meta / "episodes.jsonl").write_text(
        '{"episode_index": 0, "length": 9}\n'
        '{"episode_index": 2, "length": 11}\n',
        encoding="utf-8",
    )
    (meta / "success_episodes.json").write_text(
        '{"total_success": 1, "episode_indices": [2]}', encoding="utf-8"
    )
    (meta / "dropped_episodes.json").write_text(
        '[{"episode_index": 1, "original_length": 2, "final_length": 0}]',
        encoding="utf-8",
    )
    episodes, success, dropped, info = _load_annotation_dataset_contract(tmp_path)
    assert set(episodes) == {0, 2}
    assert success == {2}
    assert dropped == {1}
    assert info["fps"] == 7.5


def test_backprojection_selector_always_rejects_failure_episode(tmp_path: Path):
    depth = tmp_path / "depth.npz"
    depth.touch()
    camera = {
        "depth_path": str(depth),
        "intrinsics_valid": True,
        "intrinsics": {"camera_matrix": [400, 640, 400, 360]},
        "cam_to_base_pose_xyz_euler_xyz": [0.0] * 6,
    }
    row = {
        "episode_index": 7,
        "episode_id": "episode-id",
        "episode_path": "LAB/failure/2024-01-01/demo",
        "outcome": "failure",
        "instruction": "move the cup",
        "cameras": {"ext1_cam": camera, "ext2_cam": camera},
    }
    reasons = _static_rejection_reasons(row, success_indices={7})
    assert "not_success" in reasons


def test_backprojection_selector_rejects_explicit_no_action(tmp_path: Path):
    depth = tmp_path / "depth.npz"
    depth.touch()
    camera = {
        "depth_path": str(depth),
        "intrinsics_valid": True,
        "intrinsics": {"camera_matrix": [400, 640, 400, 360]},
        "cam_to_base_pose_xyz_euler_xyz": [0.0] * 6,
    }
    row = {
        "episode_index": 7,
        "episode_id": "episode-id",
        "episode_path": "LAB/success/2024-01-01/demo",
        "outcome": "success",
        "instruction": "No action",
        "cameras": {"ext1_cam": camera, "ext2_cam": camera},
    }
    reasons = _static_rejection_reasons(row, success_indices={7})
    assert "no_action_language" in reasons
