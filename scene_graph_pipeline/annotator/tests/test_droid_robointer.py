from __future__ import annotations

import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import lmdb

from annotator.datasets.robointer.droid_evidence import (
    CAMERA_TO_VIEW,
    DROIDRoboInterError,
    DROIDRoboInterIndex,
    INDEX_SCHEMA_VERSION,
    RoboInterDROIDEpisodeEvidence,
    manipulated_object_phrases,
    normalize_raw_trajectory_path,
    semantic_target_match,
    target_owns_subtask,
)
from annotator.datasets.robointer.reader import RoboInterLMDBReader
from annotator.scripts.build_droid_robointer_index import build_index_rows


def _quality(value="Primary"):
    return {
        "instruction_add": value,
        "substask": value,
        "primitive_skill": value,
        "segmentation": value,
        "object_box": value,
        "placement_proposal": value,
        "trace": value,
        "gripper_box": value,
        "contact_frame": value,
        "state_affordance": value,
        "affordance_box": value,
        "contact_points": value,
    }


def _index_record():
    return {
        "schema_version": INDEX_SCHEMA_VERSION,
        "episode_index": 0,
        "source_episode_index": 96,
        "source_path": "AUTOLab/success/day",
        "source_num_frames": 9,
        "annotation_num_frames": 3,
        "downsample_contract": {
            "source_frame_stride": 3,
            "source_frame_phase": 0,
        },
        "views": {
            camera: {
                "view": view,
                "robointer_key": f"96_{view}",
                "quality": _quality(),
            }
            for camera, view in CAMERA_TO_VIEW.items()
        },
        "join_method": "exact_test_join",
        "source_revision": {"revision": "test"},
    }


def _raw_timeline():
    result = {}
    for index in range(9):
        result[index] = {
            "substask": "put the rubber band on the cup",
            "primitive_skill": "place",
            "contact_frame": 4 if index <= 4 else -1,
            "state_affordance": [0.1, 0.2, 0.3, 0.0, 0.0, 0.0],
            "object_box": [[10, 20], [30, 40]],
            "placement_proposal": [[50, 60], [70, 80]],
            "affordance_box": [[20, 25], [28, 38]],
            "contact_points": [[22, 30], [26, 30]],
        }
    return result


def test_normalize_raw_path_and_semantic_aliases():
    assert normalize_raw_trajectory_path(
        "gs://bucket/r2d2-data-full/RAIL/success/day/trajectory.h5"
    ) == "RAIL/success/day"
    assert semantic_target_match(
        "tan elastic band", "put the rubber band on the cup"
    )
    assert semantic_target_match(
        "red white marker", "place the pen on the table"
    )
    assert semantic_target_match(
        "orange marker", "put the orange sharpie in the bag"
    )
    assert semantic_target_match(
        "white marker", "pick up the marker on the blue table"
    )
    assert semantic_target_match(
        "orange cup", "pick up the cup from the blue tray"
    )
    assert semantic_target_match(
        "blue striped towel", "pick up the blue and white towel"
    )
    assert semantic_target_match("toaster lever", "push the toaster switch")
    assert semantic_target_match(
        "third power switch", "press the third button on the left side"
    )
    assert semantic_target_match(
        "black rubber bung", "manipulate the rubber band around the cup"
    )
    assert semantic_target_match("blue foam block", "pick up the blue object")
    assert semantic_target_match(
        "white coffee pod", "put the k-cup into the black pot"
    )
    assert semantic_target_match(
        "green glue stick", "pick up the paper glue"
    )
    assert semantic_target_match("metal fork", "pick up the folk")
    assert semantic_target_match(
        "beige takeaway pack", "close the packaging box"
    )
    assert semantic_target_match(
        "peach cloth napkin", "pick up the cloth on the table"
    )
    assert semantic_target_match(
        "wooden spoon", "pick up the cooking spatula"
    )
    assert semantic_target_match(
        "banana plush", "put the banana plushy on the tray"
    )
    assert semantic_target_match("gray curtain panel", "pull the curtain")
    assert semantic_target_match(
        "black cap", "pick up the hat from the pile of hats"
    )
    assert semantic_target_match(
        "green pear plush", "pick up the pear-shaped toy"
    )
    assert semantic_target_match(
        "black elastic band", "transfer the elastic rubber to the object"
    )
    assert semantic_target_match("dark gray bowl", "pick up a deep grey bowl")
    assert semantic_target_match(
        "small brown packet", "pick up the packaging on the table"
    )
    assert semantic_target_match(
        "tiger plush toy", "pick up the tiger plushy from the table"
    )
    assert semantic_target_match(
        "faucet handle", "twist the tap switch counterclockwise"
    )
    assert semantic_target_match("garlic cloves", "pick up the garlic")
    assert not semantic_target_match(
        "blue cup", "pick up the orange cup"
    )
    assert not semantic_target_match(
        "white coffee pod", "put the green cup into the black pot"
    )
    assert not semantic_target_match(
        "green glue stick", "pick up the blue glue"
    )
    assert not semantic_target_match(
        "metal spoon", "pick up the cooking spatula"
    )
    assert not semantic_target_match("blue marker", "pick up the orange sharpie")
    assert not semantic_target_match("gray curtain panel", "pull the door panel")
    assert not semantic_target_match("white bottle cap", "pick up the white hat")
    assert not semantic_target_match("green pear plush", "pick up the apple toy")
    assert not semantic_target_match(
        "tiger plush toy", "pick up the lion plushy"
    )
    assert not semantic_target_match("faucet handle", "press the stove switch")
    assert not semantic_target_match(
        "middle power switch", "press the fourth button on the panel"
    )
    assert not semantic_target_match("garlic cloves", "pick up the onion")


def test_manipulated_object_box_owner_excludes_destination_mentions():
    assert manipulated_object_phrases(
        "place the fries in the orange cup", "place"
    ) == ("fry",)
    assert target_owns_subtask(
        "yellow fries", "place the fries in the orange cup", "place"
    )
    assert not target_owns_subtask(
        "orange cup", "place the fries in the orange cup", "place"
    )
    assert target_owns_subtask(
        "orange cup", "pour the fries from the orange cup into the pot", "pour"
    )
    assert target_owns_subtask(
        "white marker", "pick up the marker on the blue table", "pick"
    )
    assert target_owns_subtask(
        "white coffee pod", "put the k-cup into the black pot", "place"
    )
    assert target_owns_subtask(
        "green glue stick", "pick up the paper glue", "pick"
    )
    assert target_owns_subtask(
        "metal fork", "pick up the folk", "pick"
    )
    assert target_owns_subtask(
        "beige takeaway pack", "push the packaging box to the left", "push"
    )
    assert target_owns_subtask(
        "peach cloth napkin", "fold the cloth on the table", "fold"
    )
    assert target_owns_subtask(
        "wooden spoon", "place the cooking spatula in the pot", "place"
    )
    assert target_owns_subtask(
        "orange marker", "put the orange sharpie in the bag", "place"
    )
    assert target_owns_subtask(
        "gray curtain panel", "pull the curtain to the right", "pull"
    )
    assert target_owns_subtask(
        "black cap", "pick up the hat from the pile of hats", "pick"
    )
    assert target_owns_subtask(
        "green pear plush", "pick up the pear-shaped toy", "pick"
    )


def test_generic_object_boxes_require_one_chain_and_task_target_identity():
    raw = _raw_timeline()
    for row in raw.values():
        row["substask"] = "put the object into the small black pot"
        row["primitive_skill"] = "place"
    evidence = RoboInterDROIDEpisodeEvidence(
        _index_record(), {camera: raw for camera in CAMERA_TO_VIEW},
    )

    without_task = evidence.target_boxes_5hz(
        "white coffee pod", frame_count=3,
        source_stride=3, source_phase=0,
    )
    assert without_task == {"ext1_cam": {}, "ext2_cam": {}}

    with_task = evidence.target_boxes_5hz(
        "white coffee pod",
        task_instruction="Put the k-cup into the small black pot",
        frame_count=3, source_stride=3, source_phase=0,
    )
    assert all(len(frames) == 3 for frames in with_task.values())

    mixed = {index: dict(row) for index, row in raw.items()}
    mixed[8]["substask"] = "place the cup upright on the table"
    ambiguous = RoboInterDROIDEpisodeEvidence(
        _index_record(), {camera: mixed for camera in CAMERA_TO_VIEW},
    )
    rejected = ambiguous.target_boxes_5hz(
        "white coffee pod",
        task_instruction="Put the k-cup into the small black pot",
        frame_count=3, source_stride=3, source_phase=0,
    )
    assert rejected == {"ext1_cam": {}, "ext2_cam": {}}


def test_generic_item_boxes_require_one_target_owned_chain():
    raw = _raw_timeline()
    for row in raw.values():
        row["substask"] = "put the item on the chair arm"
        row["primitive_skill"] = "place"
    evidence = RoboInterDROIDEpisodeEvidence(
        _index_record(), {camera: raw for camera in CAMERA_TO_VIEW},
    )

    accepted = evidence.target_boxes_5hz(
        "yellow soft case",
        task_instruction="Place the yellow soft case on the chair's right arm",
        frame_count=3, source_stride=3, source_phase=0,
    )
    assert all(len(frames) == 3 for frames in accepted.values())

    rejected = evidence.target_boxes_5hz(
        "yellow soft case",
        task_instruction="Move the blue mug to the chair's right arm",
        frame_count=3, source_stride=3, source_phase=0,
    )
    assert rejected == {"ext1_cam": {}, "ext2_cam": {}}


def test_unlabeled_box_timeline_requires_exact_task_target():
    raw = _raw_timeline()
    for row in raw.values():
        row["substask"] = None
        row["primitive_skill"] = None
    evidence = RoboInterDROIDEpisodeEvidence(
        _index_record(), {camera: raw for camera in CAMERA_TO_VIEW},
    )

    accepted = evidence.target_boxes_5hz(
        "beige towel",
        task_instruction="Unfold the towel on the table",
        frame_count=3, source_stride=3, source_phase=0,
    )
    assert all(len(frames) == 3 for frames in accepted.values())

    rejected = evidence.target_boxes_5hz(
        "beige towel",
        task_instruction="Move the metal spoon on the table",
        frame_count=3, source_stride=3, source_phase=0,
    )
    assert rejected == {"ext1_cam": {}, "ext2_cam": {}}
    multi_action = evidence.target_boxes_5hz(
        "beige towel",
        task_instruction="Pick up the towel and place the spoon in the bowl",
        frame_count=3, source_stride=3, source_phase=0,
    )
    assert multi_action == {"ext1_cam": {}, "ext2_cam": {}}


def test_episode_evidence_maps_contact_and_boxes_to_exact_5hz_frames():
    raw = _raw_timeline()
    evidence = RoboInterDROIDEpisodeEvidence(
        _index_record(), {camera: raw for camera in CAMERA_TO_VIEW},
    )

    contacts = evidence.target_contact_frames_5hz(
        "tan elastic band", frame_count=3, source_stride=3, source_phase=0,
    )
    boxes = evidence.target_boxes_5hz(
        "tan elastic band", frame_count=3, source_stride=3, source_phase=0,
    )
    destination_proposals = evidence.target_destination_proposals_5hz(
        "tan elastic band", "brown cup",
        frame_count=3, source_stride=3, source_phase=0,
    )
    contact_points = evidence.target_contact_points_5hz(
        "tan elastic band", frame_count=3,
        source_stride=3, source_phase=0,
    )
    primitive_segments = evidence.target_primitive_segments_5hz(
        "tan elastic band", frame_count=3,
        source_stride=3, source_phase=0,
    )

    assert contacts == {"ext1_cam": (1,), "ext2_cam": (1,)}
    assert evidence.target_grasp_contact_frames_5hz(
        "tan elastic band", frame_count=3,
        source_stride=3, source_phase=0,
    ) == {"ext1_cam": (), "ext2_cam": ()}
    alignment = evidence.eef_contact_alignment(
        "tan elastic band",
        [[0.1, 0.2, 0.15]] * 3,
        [[1.0, 0.0, 0.0, 0.0]] * 3,
        source_stride=3,
        source_phase=0,
    )
    assert alignment["status"] == "passed"
    assert alignment["maximum_translation_error_m"] == 0.0
    assert contact_points == {
        "ext1_cam": {1: ((22.0, 30.0), (26.0, 30.0))},
        "ext2_cam": {1: ((22.0, 30.0), (26.0, 30.0))},
    }
    assert primitive_segments["ext1_cam"] == [{
        "source_start_frame": 0,
        "source_end_frame_inclusive": 8,
        "subtask": "put the rubber band on the cup",
        "primitive_skill": "place",
        "annotation_start_frame": 0,
        "annotation_end_frame_inclusive": 2,
    }]
    assert boxes["ext1_cam"] == {
        0: [10.0, 20.0, 30.0, 40.0],
        1: [10.0, 20.0, 30.0, 40.0],
        2: [10.0, 20.0, 30.0, 40.0],
    }
    assert destination_proposals["ext1_cam"] == {
        0: [50.0, 60.0, 70.0, 80.0],
        1: [50.0, 60.0, 70.0, 80.0],
        2: [50.0, 60.0, 70.0, 80.0],
    }
    assert evidence.target_destination_proposals_5hz(
        "tan elastic band", "wooden table",
        frame_count=3, source_stride=3, source_phase=0,
    ) == {"ext1_cam": {}, "ext2_cam": {}}
    assert evidence.target_destination_proposals_5hz(
        "tan elastic band", "blue rubber band",
        frame_count=3, source_stride=3, source_phase=0,
    ) == {"ext1_cam": {}, "ext2_cam": {}}
    provenance = evidence.provenance(
        target="tan elastic band", frame_count=3,
        source_stride=3, source_phase=0,
    )
    assert provenance["formal_input"] is True
    assert provenance["target_evidence"]["box_frame_count_by_camera"] == {
        "ext1_cam": 3, "ext2_cam": 3,
    }
    assert provenance["target_evidence"][
        "contact_points_5hz_by_camera"
    ]["ext1_cam"] == {
        "1": [[22.0, 30.0], [26.0, 30.0]],
    }


def test_transfer_primitive_exposes_only_semantically_bound_destination_roi():
    raw = _raw_timeline()
    for item in raw.values():
        item["substask"] = "transfer the rubber band to the brown cup"
        item["primitive_skill"] = "transfer"
    evidence = RoboInterDROIDEpisodeEvidence(
        _index_record(), {camera: raw for camera in CAMERA_TO_VIEW},
    )

    proposals = evidence.target_destination_proposals_5hz(
        "tan elastic band", "brown cup",
        task_instruction="Transfer the tan elastic band to the brown cup",
        frame_count=3, source_stride=3, source_phase=0,
    )

    expected = {
        0: [50.0, 60.0, 70.0, 80.0],
        1: [50.0, 60.0, 70.0, 80.0],
        2: [50.0, 60.0, 70.0, 80.0],
    }
    assert proposals == {"ext1_cam": expected, "ext2_cam": expected}
    assert evidence.target_destination_proposals_5hz(
        "tan elastic band", "blue bowl",
        task_instruction="Transfer the tan elastic band to the brown cup",
        frame_count=3, source_stride=3, source_phase=0,
    ) == {"ext1_cam": {}, "ext2_cam": {}}


def test_build_index_requires_exact_path_source_id_and_two_lmdb_keys():
    full_path = (
        "gs://xembodiment_data/r2d2/r2d2-data-full/"
        "AUTOLab/success/day/trajectory.h5"
    )
    source = [{
        "episode_index": 0,
        "source_episode_index": 96,
        "file_path": full_path,
        "num_frames": 9,
        "annotation_num_frames": 3,
        "downsample_contract": {
            "source_frame_stride": 3, "source_frame_phase": 0,
        },
    }]
    mapping_views = []
    keys = set()
    for view in CAMERA_TO_VIEW.values():
        key = f"96_{view}"
        keys.add(key)
        item = {"view": view, "id": key}
        item.update({f"Q_{field}": "Primary" for field in _quality()})
        mapping_views.append(item)

    rows, summary = build_index_rows(
        source, {full_path: mapping_views}, keys,
        source_revision={"revision": "test"},
    )

    assert rows[0]["source_path"] == "AUTOLab/success/day"
    assert rows[0]["source_episode_index"] == 96
    assert summary["episodes"] == 1
    assert summary["all_lmdb_keys_present"] is True


def test_runtime_index_fails_closed_on_manifest_identity_mismatch(tmp_path):
    lmdb_path = tmp_path / "annotations"
    environment = lmdb.open(str(lmdb_path), map_size=2**20)
    raw = _raw_timeline()
    with environment.begin(write=True) as transaction:
        for view in CAMERA_TO_VIEW.values():
            transaction.put(f"96_{view}".encode(), pickle.dumps(raw))
    environment.close()
    index_path = tmp_path / "index.jsonl"
    index_path.write_text(json.dumps(_index_record()) + "\n")
    index = DROIDRoboInterIndex(index_path, lmdb_path)
    try:
        evidence = index.get(0, expected_manifest={
            "source_episode_index": 96,
            "file_path": (
                "gs://bucket/r2d2-data-full/AUTOLab/success/day/trajectory.h5"
            ),
            "num_frames": 9,
        })
        assert evidence.source_episode_index == 96
        try:
            index.get(0, expected_manifest={
                "source_episode_index": 96,
                "file_path": (
                    "gs://bucket/r2d2-data-full/AUTOLab/success/other/"
                    "trajectory.h5"
                ),
                "num_frames": 9,
            })
        except DROIDRoboInterError as exc:
            assert "path mismatch" in str(exc)
        else:
            raise AssertionError("identity mismatch must fail closed")
    finally:
        index.close()


def test_lmdb_environment_is_shared_across_episode_worker_threads(tmp_path):
    lmdb_path = tmp_path / "annotations"
    environment = lmdb.open(str(lmdb_path), map_size=2**20)
    with environment.begin(write=True) as transaction:
        transaction.put(b"target", pickle.dumps({0: {"value": 7}}))
    environment.close()

    readers = [
        RoboInterLMDBReader(lmdb_path=lmdb_path, qsheet_path=None)
        for _ in range(8)
    ]
    barrier = Barrier(len(readers))

    def read(reader):
        barrier.wait()
        return reader.get_raw("target")

    try:
        with ThreadPoolExecutor(max_workers=len(readers)) as executor:
            results = list(executor.map(read, readers))
        assert results == [{0: {"value": 7}}] * len(readers)
        assert len({id(reader.env) for reader in readers}) == 1

        readers[0].close()
        assert readers[1].get_raw("target") == {0: {"value": 7}}
    finally:
        for reader in readers:
            reader.close()
