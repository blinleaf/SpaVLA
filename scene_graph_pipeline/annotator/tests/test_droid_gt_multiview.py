from __future__ import annotations

import numpy as np
import pytest
import zipfile

from annotator.datasets.droid.gt_loader import (
    DROIDCandidateIndex,
    DROIDGTMultiViewLoader,
    DROIDPreflightRejected,
)
from annotator.datasets.droid.gt_multiview import (
    annotation_to_depth_index,
    expected_downsampled_length,
    gripper_depth_alignment,
    pose6_to_matrix,
    reproject_depth_consistency,
    scaled_intrinsic,
)
from annotator.utils.state_extractor import extract_eef_data, get_gripper_states
from annotator.utils.instruction_objects import (
    droid_instruction_has_multiple_operated_objects,
    droid_instruction_operates_label,
    parse_droid_instruction,
    resolve_droid_operated_labels,
)


def test_downsample_frame_contract():
    assert annotation_to_depth_index(0) == 0
    assert annotation_to_depth_index(17) == 34
    assert expected_downsampled_length(283) == 141
    assert expected_downsampled_length(240) == 119
    assert annotation_to_depth_index(17, stride=3) == 51
    assert annotation_to_depth_index(17, stride=3, phase=1) == 52
    assert expected_downsampled_length(283, stride=3) == 94


def test_corrupt_optional_wrist_depth_disables_only_wrist_metric(
    tmp_path, monkeypatch,
):
    corrupt = tmp_path / "wrist.npz"
    corrupt.write_bytes(b"corrupt optional wrist archive")
    loader = DROIDGTMultiViewLoader(tmp_path, tmp_path / "manifest.jsonl")

    def raise_bad_zip(_path):
        raise zipfile.BadZipFile("Bad CRC-32 for file 'depth.npy'")

    monkeypatch.setattr(
        "annotator.datasets.droid.gt_loader.np.load", raise_bad_zip,
    )
    wrist, report = loader._load_optional_wrist_camera({
        "episode_index": 7,
        "num_frames": 30,
        "annotation_num_frames": 10,
        "downsample_contract": {
            "source_frame_stride": 3,
            "source_frame_phase": 0,
        },
        "cameras": {
            "wrist_cam": {
                "depth_path": str(corrupt),
            },
        },
    })

    assert wrist is None
    assert report["status"] == "unavailable"
    assert report["metric_enabled"] is False
    assert report["rejection_reasons"] == [
        "wrist_metric_asset_unavailable:BadZipFile"
    ]


def test_identical_views_have_exact_depth_consistency():
    depth = np.full((18, 32), 1000, dtype=np.uint16)
    K = np.array([[20.0, 0.0, 15.5], [0.0, 20.0, 8.5], [0.0, 0.0, 1.0]])
    transform = np.eye(4)
    result = reproject_depth_consistency(
        depth,
        depth,
        K,
        K,
        transform,
        transform,
        sample_stride=1,
    )
    assert result["visible_correspondences"] == depth.size
    assert result["median_abs_error_m"] == 0.0
    assert result["p90_abs_error_m"] == 0.0
    assert result["inlier_02m"] == 1.0


def test_intrinsic_and_pose_conventions():
    K = scaled_intrinsic([400.0, 640.0, 404.0, 360.0])
    np.testing.assert_allclose(
        K,
        [[100.0, 0.0, 160.0], [0.0, 101.0, 90.0], [0.0, 0.0, 1.0]],
    )
    pose = pose6_to_matrix([1, 2, 3, 0, 0, 0])
    np.testing.assert_allclose(pose[:3, 3], [1, 2, 3])
    np.testing.assert_allclose(pose[:3, :3], np.eye(3))


def test_gripper_depth_alignment_requires_both_metric_values_to_agree():
    positions = np.tile([0.0, 0.0, 1.0], (6, 1))
    depth = np.full((12, 5, 5), 1000, dtype=np.uint16)
    K = np.array([[100.0, 0.0, 2.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]])
    result = gripper_depth_alignment(positions, depth, K, np.eye(4))
    assert result["passed"] is True
    assert result["required_last_depth_index"] == 10
    assert result["projected_in_bounds"] == 6
    assert result["inlier_fraction"] == 1.0
    assert result["median_abs_depth_error_m"] == 0.0


def test_gripper_depth_alignment_supports_5hz_three_i_contract():
    positions = np.tile([0.0, 0.0, 1.0], (4, 1))
    depth = np.full((12, 5, 5), 1500, dtype=np.uint16)
    depth[[0, 3, 6, 9], 2, 2] = 1000
    K = np.array([
        [100.0, 0.0, 2.0],
        [0.0, 100.0, 2.0],
        [0.0, 0.0, 1.0],
    ])
    result = gripper_depth_alignment(
        positions, depth, K, np.eye(4), depth_stride=3
    )
    assert result["passed"] is True
    assert result["depth_stride"] == 3
    assert result["depth_phase"] == 0
    assert result["required_last_depth_index"] == 9


def test_gripper_depth_alignment_uses_strict_greater_than_one_third():
    positions = np.tile([0.0, 0.0, 1.0], (3, 1))
    depth = np.full((6, 5, 5), 1500, dtype=np.uint16)
    depth[0, 2, 2] = 1000
    K = np.array([[100.0, 0.0, 2.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]])
    result = gripper_depth_alignment(positions, depth, K, np.eye(4))
    assert result["inlier_frames"] == 1
    assert result["inlier_fraction"] == pytest.approx(1.0 / 3.0)
    assert result["passed"] is False
    assert result["failure_reason"] == "gripper_depth_inlier_fraction_too_low"


def test_gripper_depth_alignment_fails_closed_on_short_depth():
    positions = np.tile([0.0, 0.0, 1.0], (4, 1))
    depth = np.full((6, 5, 5), 1000, dtype=np.uint16)
    K = np.eye(3)
    result = gripper_depth_alignment(positions, depth, K, np.eye(4))
    assert result["required_last_depth_index"] == 6
    assert result["depth_coverage_ok"] is False
    assert result["passed"] is False
    assert result["failure_reason"] == "depth_too_short_for_annotation"


def test_droid_lerobot_state_uses_xyz_euler_and_gripper():
    states = np.array([
        [0.4, -0.1, 0.5, 0.0, 0.0, np.pi / 2, 0.0, 0.75]
    ])
    positions, quaternions = extract_eef_data(states, "droid")
    np.testing.assert_allclose(positions, states[:, :3])
    np.testing.assert_allclose(
        quaternions[0], [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]
    )
    np.testing.assert_allclose(get_gripper_states(states, "droid"), [0.75])


def test_droid_instruction_parser_handles_phrasal_and_multistage_actions():
    parsed = parse_droid_instruction("Turn on the toaster")
    assert parsed.primary_target == "toaster"
    assert parsed.objects == ("toaster",)

    parsed = parse_droid_instruction(
        "Get the blue cup and stack it in the orange cup"
    )
    assert parsed.primary_target == "blue cup"
    assert parsed.operated_targets == ("blue cup",)
    assert parsed.references == ("orange cup",)

    parsed = parse_droid_instruction(
        "Pick up the blue block, put it in the drawer and close the drawer"
    )
    assert parsed.primary_target == "blue block"
    assert parsed.operated_targets == ("blue block", "drawer")
    assert parsed.objects == ("blue block", "drawer")

    parsed = parse_droid_instruction(
        "Put the blue block in the drawer and close it"
    )
    assert parsed.operated_targets == ("blue block", "drawer")
    assert parsed.action_clauses[-1]["target"] == "drawer"
    assert droid_instruction_has_multiple_operated_objects(
        "Put the blue block in the drawer and close it"
    )

    receptacle = parse_droid_instruction(
        "Put the yellow, green and orange objects in the scoop"
    )
    assert receptacle.references == ("scoop",)
    assert receptacle.action_clauses == ({
        "action": "put",
        "target": "yellow green and orange objects",
        "references": "scoop",
        "reference_relations": "in=scoop",
    },)

    articulated_reference = parse_droid_instruction(
        "Put the grey object and the plastic inside the open drawer then "
        "close the drawer"
    )
    assert articulated_reference.references == ("drawer",)
    assert articulated_reference.operated_targets[-1] == "drawer"

    directional_reference = parse_droid_instruction(
        "Place the colander on the counter top to the right of the spoon"
    )
    assert directional_reference.references == ("counter top", "spoon")
    assert directional_reference.operated_targets == ("colander",)

    duplicated_relation = parse_droid_instruction(
        "Put the fork in the in the pot"
    )
    assert duplicated_relation.references == ("pot",)


def test_droid_collective_target_resolution_does_not_promote_reference_count():
    instruction = (
        "Pick up the two cans on the right and put them inside the bin one by one"
    )
    objects = (
        "copper can", "silver can", "white bin", "wooden table",
    )
    assert droid_instruction_has_multiple_operated_objects(instruction)
    assert parse_droid_instruction(instruction).references == ("bin",)
    assert droid_instruction_operates_label("copper can", instruction)
    assert droid_instruction_operates_label("silver can", instruction)
    assert not droid_instruction_operates_label("white bin", instruction)
    assert resolve_droid_operated_labels(
        instruction, objects, "copper can",
    ) == ("copper can", "silver can")

    one_object = (
        "Remove the plate from the countertop and put it in the middle of "
        "the two plates in the dishwasher"
    )
    assert not droid_instruction_has_multiple_operated_objects(one_object)
    assert resolve_droid_operated_labels(
        one_object,
        ("white plate", "front plate", "rear plate", "dishwasher rack"),
        "white plate",
    ) == ("white plate",)


def test_droid_collective_target_resolution_handles_both_and_conjunctions():
    assert resolve_droid_operated_labels(
        "Close both doors to the cupboard",
        ("right cabinet door", "left cabinet door", "granite countertop"),
        "right cabinet door",
    ) == ("right cabinet door", "left cabinet door")
    assert droid_instruction_has_multiple_operated_objects(
        "Place the pencil and pen side by side"
    )
    assert droid_instruction_operates_label(
        "black pencil", "Place the pencil and pen side by side"
    )
    assert droid_instruction_operates_label(
        "red pen", "Place the pencil and pen side by side"
    )
    assert droid_instruction_has_multiple_operated_objects(
        "Align the wooden blocks"
    )


def test_droid_instruction_parser_strips_motion_adverbs():
    assert parse_droid_instruction(
        "Move the green cup slightly forward"
    ).primary_target == "green cup"


def test_droid_instruction_parser_strips_goal_state_and_subordinate_clauses():
    examples = {
        "Put the left pillow upside down": "left pillow",
        "Place the orange cup vertically upright": "orange cup",
        "Move the blue bottle closer to the brown one": "blue bottle",
        "Push the open drawer closed": "drawer",
        "Stack the three cups together": "three cups",
        "Place the pencil and pen side by side": "pencil and pen",
        "Fold the white towel four times over": "white towel",
        "Push the button twice": "button",
        "Push the bowl until it touches the cup": "bowl",
        "Turn the iron so that it faces the basket": "iron",
        "Pull out the rack of the dishwasher": "rack of the dishwasher",
        "Slide open the lid of the box": "lid of the box",
        "Press down twice on the yellow snack": "yellow snack",
        "Pull open in the top drawer of the chest": "top drawer of the chest",
    }
    for instruction, expected in examples.items():
        assert parse_droid_instruction(instruction).primary_target == expected


def test_candidate_index_is_sparse_and_fails_closed(tmp_path):
    manifest = tmp_path / "candidates.jsonl"
    manifest.write_text(
        '{"episode_index": 4, "eligible": true, "rejection_reasons": []}\n'
        '{"episode_index": 20, "eligible": true, "rejection_reasons": []}\n',
        encoding="utf-8",
    )
    index = DROIDCandidateIndex(manifest)
    assert index.episode_indices == (4, 20)
    assert index.select_range(5, 20) == (20,)
    with pytest.raises(DROIDPreflightRejected) as error:
        index.get(5)
    assert error.value.report["model_inference_started"] is False
    assert error.value.report["rejection_reasons"] == [
        "episode_not_in_approved_manifest"
    ]
