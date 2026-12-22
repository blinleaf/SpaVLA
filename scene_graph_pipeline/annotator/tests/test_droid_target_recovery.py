from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from annotator.datasets.droid.gt_loader import DROIDFixedCamera
from annotator.pipeline.droid_target_recovery import (
    merge_sam31_metric_masks_into_reviewed_target,
    recover_droid_target_from_metric_box_prompts,
)
from annotator.visualization.episode_objects import TrackedObjectInstance


class _BoxClient:
    def __init__(self) -> None:
        self.requests = []

    def segment_from_box_batch_primary(self, items):
        self.requests.extend(items)
        results = []
        for item in items:
            image = np.asarray(item["image"])
            height, width = image.shape[:2]
            x0, y0, x1, y1 = item["box_xyxy"]
            column = int(round((x0 + x1) / 2.0))
            row = int(round((y0 + y1) / 2.0))
            mask = np.zeros((height, width), dtype=bool)
            mask[
                max(0, row - 3):min(height, row + 3),
                max(0, column - 3):min(width, column + 3),
            ] = True
            results.append({
                "masks": np.asarray([mask]),
                "detection_scores": np.asarray([0.92]),
            })
        return results


def _camera(
    name: str, *, depth_mm: int = 1000, n_frames: int = 6,
) -> DROIDFixedCamera:
    return DROIDFixedCamera(
        name=name,
        image_key=name,
        serial=name,
        K=np.asarray([
            [100.0, 0.0, 32.0],
            [0.0, 100.0, 32.0],
            [0.0, 0.0, 1.0],
        ]),
        cam_to_base=np.eye(4),
        depth_mm=np.full((n_frames, 64, 64), depth_mm, dtype=np.uint16),
        timestamps_ns=np.arange(n_frames, dtype=np.int64),
        extrinsic_quality=0.95,
        source_frame_stride=1,
    )


def _call(
    *,
    first_depth_mm: int = 1000,
    second_depth_mm: int = 1000,
    instances_by_camera=None,
    wrist_valid: bool = True,
    eef_z_m: float = 1.0,
    eef_quaternions_wxyz=None,
):
    client = _BoxClient()
    images = {
        name: [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {
        "ext1_cam": _camera("ext1_cam", depth_mm=first_depth_mm),
        "ext2_cam": _camera("ext2_cam", depth_mm=second_depth_mm),
    }
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }
    wrist = [
        SimpleNamespace(
            valid=wrist_valid,
            center_base=np.asarray([0.0, 0.0, 1.0]),
        )
        for _ in range(6)
    ]
    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=wrist,
        eef_positions_base=np.tile(
            np.asarray([[0.0, 0.0, eef_z_m]]), (6, 1),
        ),
        eef_quaternions_wxyz=eef_quaternions_wxyz,
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera=(
            instances_by_camera
            if instances_by_camera is not None
            else {name: [] for name in cameras}
        ),
        requested_target="metal marker",
        expected_object_labels=("metal marker", "ceramic mug"),
    )
    return client, output, report


def test_box_prompt_masks_require_and_preserve_dual_fixed_gt_geometry():
    client, output, report = _call()

    assert report["status"] == "passed"
    assert report["evidence_mode"] == (
        "same_target_wrist_rgbd_plus_grasp_contact"
    )
    assert len(report["accepted_frame_indices"]) == 6
    assert len(client.requests) == 36
    assert output["ext1_cam"][0].instance_id == output["ext2_cam"][0].instance_id
    assert sum(mask is not None for mask in output["ext1_cam"][0].masks) == 6
    assert report["mask_pixels_synthesized"] is False
    assert report["metric_geometry_synthesized"] is False


def test_generic_contact_recovery_uses_cad_grasp_tcp_not_eef_origin():
    quaternions = np.tile(
        np.asarray([[1.0, 0.0, 0.0, 0.0]]), (6, 1),
    )

    _client, output, report = _call(
        first_depth_mm=1150,
        second_depth_mm=1150,
        wrist_valid=False,
        eef_z_m=1.0,
        eef_quaternions_wxyz=quaternions,
    )

    # The observed centre is 15 cm from the gripper-frame origin, which the
    # old 12 cm EEF-origin gate rejected, but exactly at the CAD grasp TCP.
    assert report["status"] == "passed"
    assert report["evidence_mode"] == "eef_contact_dual_fixed_rgbd"
    assert report["contact_workspace_reference"] == (
        "droid_franka_cad_grasp_tcp"
    )
    assert report["tcp_from_gripper_xyz_m"] == [0.0, 0.0, 0.15]
    assert output["ext1_cam"] and output["ext2_cam"]


def test_one_sparse_text_mask_does_not_suppress_metric_target_recovery():
    mask = np.zeros((64, 64), dtype=bool)
    mask[29:35, 29:35] = True
    sparse = {
        name: [TrackedObjectInstance(
            instance_id="metal_marker_01",
            label="metal marker",
            display_name="metal marker",
            masks=[mask.copy(), None, None, None, None, None],
            raw_masks=[mask.copy(), None, None, None, None, None],
            scores=[0.9, 0.0, 0.0, 0.0, 0.0, 0.0],
            semantic_confidence=0.9,
        )]
        for name in ("ext1_cam", "ext2_cam")
    }

    _client, output, report = _call(instances_by_camera=sparse)

    assert report["status"] == "passed"
    assert report["direct_frames_before"] == {
        "ext1_cam": 1, "ext2_cam": 1,
    }
    assert report["minimum_existing_direct_frames"] == 3
    assert all(
        sum(mask is not None for mask in output[name][0].raw_masks) == 6
        for name in output
    )


def test_sparse_asymmetric_fixed_masks_do_not_suppress_metric_recovery():
    mask = np.zeros((64, 64), dtype=bool)
    mask[29:35, 29:35] = True
    asymmetric = {
        "ext1_cam": [],
        "ext2_cam": [TrackedObjectInstance(
            instance_id="metal_marker_01",
            label="metal marker",
            display_name="metal marker",
            masks=[mask.copy()] * 4 + [None, None],
            raw_masks=[mask.copy()] * 4 + [None, None],
            scores=[0.9] * 4 + [0.0, 0.0],
            semantic_confidence=0.9,
        )],
    }

    client, output, report = _call(instances_by_camera=asymmetric)

    assert client.requests
    assert report["status"] == "passed"
    assert report["direct_frames_before"] == {
        "ext1_cam": 0, "ext2_cam": 4,
    }
    assert report["existing_direct_skip_contract"] == {
        "both_fixed_views_have_minimum_direct": False,
        "one_fixed_view_has_dense_direct": False,
    }
    assert output["ext1_cam"]


def test_one_dense_fixed_view_still_skips_redundant_metric_recovery():
    mask = np.zeros((64, 64), dtype=bool)
    mask[29:35, 29:35] = True
    dense = {
        "ext1_cam": [],
        "ext2_cam": [TrackedObjectInstance(
            instance_id="metal_marker_01",
            label="metal marker",
            display_name="metal marker",
            masks=[mask.copy()] * 6,
            raw_masks=[mask.copy()] * 6,
            scores=[0.9] * 6,
            semantic_confidence=0.9,
        )],
    }

    client, _output, report = _call(instances_by_camera=dense)

    assert client.requests == []
    assert report["reason"] == "direct_fixed_target_already_exists"
    assert report["dense_existing_direct_frames"] == 6
    assert report["existing_direct_skip_contract"] == {
        "both_fixed_views_have_minimum_direct": False,
        "one_fixed_view_has_dense_direct": True,
    }


def test_wrist_plus_one_agreeing_fixed_rgbd_is_enough_if_other_view_conflicts():
    _client, output, report = _call(second_depth_mm=1400)

    assert report["status"] == "passed"
    assert report["reason"] == "direct_sam_masks_fixed_wrist_rgbd_validated"
    assert report["eligible_fixed_cameras"] == ["ext1_cam"]
    assert len(output["ext1_cam"]) == 1
    assert output["ext2_cam"] == []


def test_box_prompt_rejects_when_both_fixed_depths_disagree_with_wrist():
    _client, output, report = _call(
        first_depth_mm=1400, second_depth_mm=1400,
    )

    assert report["status"] == "not_applied"
    assert report["reason"] == "metric_cross_view_box_support_insufficient"
    assert report["accepted_frame_indices"] == []
    assert report["candidate_rejection_counts"][
        "fixed_wrist_metric_disagreement"
    ] > 0
    assert output == {"ext1_cam": [], "ext2_cam": []}


def test_identity_bound_robointer_box_allows_one_direct_fixed_rgbd_view():
    client = _BoxClient()
    images = {
        name: [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {
        "ext1_cam": _camera("ext1_cam", depth_mm=1000),
        # Deliberately conflicts with the formally boxed view.  It must not
        # erase the direct Primary/Secondary RoboInter identity evidence.
        "ext2_cam": _camera("ext2_cam", depth_mm=1400),
    }
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[SimpleNamespace(valid=False) for _ in range(6)],
        # The unboxed view deliberately produces plausible generic EEF-crop
        # candidates at a conflicting depth. They must not veto the exact
        # identity-bound box in ext1.
        eef_positions_base=np.tile(np.asarray([[0.0, 0.0, 1.4]]), (6, 1)),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={name: [] for name in cameras},
        requested_target="metal marker",
        expected_object_labels=("metal marker", "ceramic mug"),
        external_box_prompts_by_camera={
            "ext1_cam": {
                index: [27.0, 27.0, 37.0, 37.0] for index in range(6)
            },
            "ext2_cam": {},
        },
        external_contact_points_by_camera={
            "ext1_cam": {2: [[32.0, 32.0]]},
            "ext2_cam": {},
        },
    )

    assert report["status"] == "passed"
    assert report["evidence_mode"] == "identity_bound_robointer_object_box"
    assert report["eligible_fixed_cameras"] == ["ext1_cam"]
    assert report["reason"] == (
        "direct_sam_masks_robointer_box_single_fixed_rgbd_validated"
    )
    assert output["ext2_cam"] == []
    assert "identity_bound_robointer_box_plus_droid_gt_depth" in (
        output["ext1_cam"][0].identity_flags
    )
    contact_sample = next(
        sample for sample in report["candidate_metric_samples"]
        if sample["camera"] == "ext1_cam" and sample["frame_idx"] == 2
    )
    assert contact_sample["contact_point_to_mask_distance_px"] == 0.0


def test_robointer_contact_point_rejects_wrong_box_prompt_mask():
    client = _BoxClient()
    images = {
        name: [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {name: _camera(name) for name in images}
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }
    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[SimpleNamespace(valid=False) for _ in range(6)],
        eef_positions_base=np.full((6, 3), np.nan),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={name: [] for name in cameras},
        requested_target="metal marker",
        expected_object_labels=("metal marker", "ceramic mug"),
        external_box_prompts_by_camera={
            "ext1_cam": {
                index: [27.0, 27.0, 37.0, 37.0] for index in range(6)
            },
            "ext2_cam": {},
        },
        external_contact_points_by_camera={
            "ext1_cam": {index: [[5.0, 5.0]] for index in range(6)},
            "ext2_cam": {},
        },
    )

    assert output == {"ext1_cam": [], "ext2_cam": []}
    assert report["status"] == "not_applied"
    assert report["candidate_rejection_counts"][
        "robointer_contact_point_mask_mismatch"
    ] == 6


def test_dense_robointer_boxes_skip_generic_other_view_crops():
    client = _BoxClient()
    images = {
        name: [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {name: _camera(name) for name in images}
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }
    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[SimpleNamespace(valid=False) for _ in range(6)],
        eef_positions_base=np.full((6, 3), np.nan),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={name: [] for name in cameras},
        requested_target="tan elastic band",
        expected_object_labels=("tan elastic band", "glass bottle"),
        external_box_prompts_by_camera={
            "ext1_cam": {
                index: [27.0, 27.0, 37.0, 37.0] for index in range(6)
            },
            "ext2_cam": {},
        },
        dense_external_box_prompts=True,
    )

    assert report["status"] == "passed"
    assert report["dense_external_box_prompts"] is True
    assert report["queried_frames"] == list(range(6))
    assert report["request_count"] == 6
    assert len(client.requests) == 6
    assert output["ext2_cam"] == []
    assert len(output["ext1_cam"][0].reference_frame_indices) == 6


def test_dense_mode_without_robointer_boxes_keeps_eef_box_requests():
    client = _BoxClient()
    images = {
        name: [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {name: _camera(name) for name in images}
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[SimpleNamespace(valid=False) for _ in range(6)],
        eef_positions_base=np.tile(
            np.asarray([[0.0, 0.0, 1.0]]), (6, 1),
        ),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={name: [] for name in cameras},
        requested_target="tan elastic band",
        expected_object_labels=("tan elastic band", "ceramic cup"),
        dense_external_box_prompts=True,
    )

    assert report["status"] == "passed"
    assert report["dense_external_box_prompts_requested"] is True
    assert report["dense_external_box_prompts"] is False
    assert report["evidence_mode"] == "eef_contact_dual_fixed_rgbd"
    assert report["request_count"] > 0
    assert len(client.requests) == report["request_count"]
    assert output["ext1_cam"] and output["ext2_cam"]


def test_formal_target_retains_distinct_same_semantic_objects():
    client = _BoxClient()
    images = {
        name: [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {name: _camera(name) for name in images}
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }
    distractor_mask = np.zeros((64, 64), dtype=bool)
    distractor_mask[5:11, 5:11] = True
    distractors = [
        TrackedObjectInstance(
            instance_id=f"tan_elastic_band_{index:02d}",
            label="tan elastic band",
            display_name="tan elastic band",
            masks=[distractor_mask.copy()] * 6,
            raw_masks=[distractor_mask.copy()] * 6,
            scores=[0.9] * 6,
            semantic_confidence=0.9,
        )
        for index in (1, 2)
    ]
    boxes = {
        name: {index: [27.0, 27.0, 37.0, 37.0] for index in range(6)}
        for name in cameras
    }

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[SimpleNamespace(valid=False) for _ in range(6)],
        eef_positions_base=np.full((6, 3), np.nan),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={
            "ext1_cam": list(distractors),
            "ext2_cam": [],
        },
        requested_target="tan elastic band",
        expected_object_labels=("tan elastic band", "ceramic cup"),
        external_box_prompts_by_camera=boxes,
    )

    assert report["status"] == "passed"
    assert len(output["ext1_cam"]) == 3
    authoritative_id = report[
        "authoritative_target_instance_ids_by_camera"
    ]["ext1_cam"]
    assert authoritative_id not in {
        "tan_elastic_band_01", "tan_elastic_band_02",
    }
    assert {
        instance.instance_id for instance in output["ext1_cam"]
    } == {
        "tan_elastic_band_01", "tan_elastic_band_02", authoritative_id,
    }
    assert report[
        "retained_same_semantic_competitor_ids_by_camera"
    ]["ext1_cam"] == ["tan_elastic_band_01", "tan_elastic_band_02"]
    assert report[
        "quarantined_same_semantic_instance_ids_by_camera"
    ] == {}


def test_identity_boxes_auto_dense_when_text_misses_both_fixed_views():
    n_frames = 20
    client = _BoxClient()
    images = {
        name: [
            np.zeros((64, 64, 3), dtype=np.uint8)
            for _ in range(n_frames)
        ]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {
        name: _camera(name, n_frames=n_frames) for name in images
    }
    schedules = {
        name: {
            "points_2d": np.tile(
                np.asarray([[32.0, 32.0]]), (n_frames, 1),
            ),
            "grasp_frame": 6,
            "release_frame": 15,
        }
        for name in cameras
    }
    boxes = {
        name: {
            index: [27.0, 27.0, 37.0, 37.0]
            for index in range(n_frames)
        }
        for name in cameras
    }

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[
            SimpleNamespace(valid=False) for _ in range(n_frames)
        ],
        eef_positions_base=np.full((n_frames, 3), np.nan),
        hand_masks_by_camera={
            name: [None] * n_frames for name in cameras
        },
        instances_by_camera={name: [] for name in cameras},
        requested_target="metal pot lid",
        expected_object_labels=("metal pot lid", "metal pot"),
        external_box_prompts_by_camera=boxes,
        maximum_frames=4,
    )

    assert report["status"] == "passed"
    assert report["dense_external_box_prompts"] is True
    assert report["dense_external_box_prompts_requested"] is False
    assert report["dense_external_box_prompts_auto_reason"] == (
        "target_absent_from_both_fixed_text_prompt_tracks"
    )
    assert report["queried_frames"] == list(range(n_frames))
    assert report["request_count"] == 2 * n_frames
    assert len(client.requests) == 2 * n_frames
    assert all(
        len(output[name][0].reference_frame_indices) == n_frames
        for name in cameras
    )


def test_single_reviewed_track_streams_all_exact_box_frames():
    n_frames = 20
    client = _BoxClient()
    images = {
        name: [
            np.zeros((64, 64, 3), dtype=np.uint8)
            for _ in range(n_frames)
        ]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {
        name: _camera(name, n_frames=n_frames) for name in images
    }
    schedules = {
        name: {
            "points_2d": np.tile(
                np.asarray([[32.0, 32.0]]), (n_frames, 1),
            ),
            "grasp_frame": 6,
            "release_frame": 15,
        }
        for name in cameras
    }
    boxes = {
        name: {
            index: [27.0, 27.0, 37.0, 37.0]
            for index in range(n_frames)
        }
        for name in cameras
    }
    initial_mask = np.zeros((64, 64), dtype=bool)
    initial_mask[29:35, 29:35] = True
    existing = {
        name: [TrackedObjectInstance(
            instance_id="metal_marker_01",
            label="metal marker",
            display_name="metal marker #1",
            masks=[initial_mask.copy(), *([None] * (n_frames - 1))],
            raw_masks=[initial_mask.copy(), *([None] * (n_frames - 1))],
            scores=[0.9, *([0.0] * (n_frames - 1))],
            semantic_confidence=0.9,
        )]
        for name in cameras
    }
    loader_calls = {}

    def load_masks(camera_name, frame_indices):
        loader_calls[camera_name] = list(frame_indices)
        rows = []
        for frame_index in frame_indices:
            mask = np.zeros((64, 64), dtype=bool)
            mask[29:35, 29:35] = True
            rows.append({
                "camera": camera_name,
                "frame_idx": frame_index,
                "source_frame_idx": frame_index,
                "track_index": 0,
                "mask": mask,
            })
        return rows, {"status": "available", "track_count": 1}

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[
            SimpleNamespace(valid=False) for _ in range(n_frames)
        ],
        eef_positions_base=np.full((n_frames, 3), np.nan),
        hand_masks_by_camera={
            name: [None] * n_frames for name in cameras
        },
        instances_by_camera=existing,
        requested_target="metal marker",
        expected_object_labels=("metal marker", "ceramic mug"),
        external_box_prompts_by_camera=boxes,
        external_mask_loader=load_masks,
        dense_reviewed_masks_by_camera={
            "ext1_cam": True, "ext2_cam": True,
        },
        maximum_frames=4,
    )

    assert report["status"] == "passed"
    assert report["dense_external_box_prompts"] is False
    assert loader_calls == {
        "ext1_cam": list(range(n_frames)),
        "ext2_cam": list(range(n_frames)),
    }
    assert report["official_requested_frame_indices_by_camera"] == loader_calls
    assert client.requests == []
    assert all(
        len(output[name][0].reference_frame_indices) == n_frames
        for name in cameras
    )


def test_reviewed_visibility_does_not_widen_metric_mask_timeline():
    n_frames = 10
    client = _BoxClient()
    images = {
        name: [
            np.zeros((64, 64, 3), dtype=np.uint8)
            for _ in range(n_frames)
        ]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {
        name: _camera(name, n_frames=n_frames) for name in images
    }
    # Both views agree for three frames, which is enough to establish the
    # target.  The reviewed segmentation remains valid afterward, but the
    # deliberately wrong second-view depth must never enter metric geometry.
    cameras["ext2_cam"].depth_mm[3:] = 1400
    schedules = {
        name: {
            "points_2d": np.tile(
                np.asarray([[32.0, 32.0]]), (n_frames, 1),
            ),
            "grasp_frame": 3,
            "release_frame": 8,
        }
        for name in cameras
    }
    boxes = {
        name: {
            index: [27.0, 27.0, 37.0, 37.0]
            for index in range(n_frames)
        }
        for name in cameras
    }

    def load_masks(camera_name, frame_indices):
        rows = []
        for frame_index in frame_indices:
            mask = np.zeros((64, 64), dtype=bool)
            mask[29:35, 29:35] = True
            rows.append({
                "camera": camera_name,
                "frame_idx": frame_index,
                "source_frame_idx": frame_index,
                "track_index": 0,
                "mask": mask,
            })
        return rows, {"status": "available", "track_count": 1}

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[
            SimpleNamespace(valid=False) for _ in range(n_frames)
        ],
        eef_positions_base=np.full((n_frames, 3), np.nan),
        hand_masks_by_camera={
            name: [None] * n_frames for name in cameras
        },
        instances_by_camera={name: [] for name in cameras},
        requested_target="metal marker",
        expected_object_labels=("metal marker", "ceramic mug"),
        external_box_prompts_by_camera=boxes,
        external_mask_loader=load_masks,
        dense_reviewed_masks_by_camera={
            "ext1_cam": True, "ext2_cam": True,
        },
        maximum_frames=4,
    )

    assert report["status"] == "passed"
    assert report["metric_masks_separated_from_visibility"] is True
    assert report["reviewed_visibility_frame_indices_by_camera"] == {
        "ext1_cam": list(range(n_frames)),
        "ext2_cam": list(range(n_frames)),
    }
    for camera_name in cameras:
        target = output[camera_name][0]
        assert sum(mask is not None for mask in target.raw_masks) == n_frames
        assert sum(mask is not None for mask in target.metric_masks) == 3
        assert target.recovery_diagnostics[
            "reviewed_direct_frame_indices"
        ] == list(range(n_frames))


def test_reviewed_target_visibility_survives_missing_depth():
    n_frames = 6
    client = _BoxClient()
    images = {
        name: [
            np.zeros((64, 64, 3), dtype=np.uint8)
            for _ in range(n_frames)
        ]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {
        name: _camera(name, depth_mm=0, n_frames=n_frames)
        for name in images
    }
    schedules = {
        name: {
            "points_2d": np.tile(
                np.asarray([[32.0, 32.0]]), (n_frames, 1),
            ),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }
    boxes = {
        name: {
            index: [27.0, 27.0, 37.0, 37.0]
            for index in range(n_frames)
        }
        for name in cameras
    }

    def load_masks(camera_name, frame_indices):
        rows = []
        for frame_index in frame_indices:
            mask = np.zeros((64, 64), dtype=bool)
            mask[29:35, 29:35] = True
            rows.append({
                "camera": camera_name,
                "frame_idx": frame_index,
                "source_frame_idx": frame_index,
                "track_index": 0,
                "mask": mask,
            })
        return rows, {"status": "available", "track_count": 1}

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[
            SimpleNamespace(valid=False) for _ in range(n_frames)
        ],
        eef_positions_base=np.full((n_frames, 3), np.nan),
        hand_masks_by_camera={
            name: [None] * n_frames for name in cameras
        },
        instances_by_camera={name: [] for name in cameras},
        requested_target="red pen",
        expected_object_labels=("red pen", "gray bowl"),
        external_box_prompts_by_camera=boxes,
        external_mask_loader=load_masks,
        dense_reviewed_masks_by_camera={
            "ext1_cam": True, "ext2_cam": True,
        },
    )

    assert report["status"] == "visibility_only"
    assert report["accepted_frame_indices"] == []
    assert report["reviewed_visibility_frame_indices_by_camera"] == {
        "ext1_cam": list(range(n_frames)),
        "ext2_cam": list(range(n_frames)),
    }
    assert client.requests == []
    for camera_name in cameras:
        target = output[camera_name][0]
        assert sum(mask is not None for mask in target.raw_masks) == n_frames
        assert sum(mask is not None for mask in target.metric_masks) == 0
        assert "reviewed_visibility_separate_from_metric_masks" in (
            target.identity_flags
        )
        assert "reviewed_mask_intersected_with_droid_gt_depth" not in (
            target.identity_flags
        )


def _visibility_target(mask_frames):
    n_frames = len(mask_frames)
    return TrackedObjectInstance(
        instance_id="red_pen_01",
        label="red pen",
        display_name="red pen",
        masks=[None if mask is None else mask.copy() for mask in mask_frames],
        raw_masks=[
            None if mask is None else mask.copy() for mask in mask_frames
        ],
        metric_masks=[None] * n_frames,
        scores=[1.0 if mask is not None else 0.0 for mask in mask_frames],
        identity_flags=[
            "robointer_human_reviewed_sam2_direct_mask",
            "reviewed_visibility_separate_from_metric_masks",
        ],
    )


def _sam31_target(instance_id, mask_frames):
    return TrackedObjectInstance(
        instance_id=instance_id,
        label="red pen",
        display_name="red pen",
        masks=[None if mask is None else mask.copy() for mask in mask_frames],
        raw_masks=[
            None if mask is None else mask.copy() for mask in mask_frames
        ],
        scores=[0.9 if mask is not None else 0.0 for mask in mask_frames],
        identity_confidence=0.8,
    )


def test_sam31_metric_masks_merge_without_replacing_reviewed_visibility():
    reviewed_mask = np.zeros((64, 64), dtype=bool)
    reviewed_mask[26:34, 20:42] = True
    sam_mask = np.zeros((64, 64), dtype=bool)
    sam_mask[25:35, 19:43] = True
    reviewed = _visibility_target([reviewed_mask] * 6)
    sam31 = _sam31_target("generic_red_pen_02", [sam_mask] * 6)

    report = merge_sam31_metric_masks_into_reviewed_target(
        [reviewed], [sam31], "red pen", n_frames=6,
    )

    assert report["status"] == "merged"
    assert report["filled_frame_indices"] == list(range(6))
    assert all(np.array_equal(mask, reviewed_mask) for mask in reviewed.raw_masks)
    assert all(np.array_equal(mask, sam_mask) for mask in reviewed.metric_masks)
    assert "sam31_metric_masks_pending_droid_gt_geometry_validation" in (
        reviewed.identity_flags
    )
    assert report["reviewed_mask_depth_used"] is False


def test_sam31_large_distractor_is_not_merged_into_reviewed_target():
    reviewed_mask = np.zeros((64, 64), dtype=bool)
    reviewed_mask[28:34, 28:36] = True
    distractor = np.zeros((64, 64), dtype=bool)
    distractor[4:60, 4:60] = True
    reviewed = _visibility_target([reviewed_mask] * 6)

    report = merge_sam31_metric_masks_into_reviewed_target(
        [reviewed],
        [_sam31_target("table_01", [distractor] * 6)],
        "red pen",
        n_frames=6,
    )

    assert report["status"] == "not_merged"
    assert report["reason"] == "no_persistent_sam31_alignment"
    assert all(mask is None for mask in reviewed.metric_masks)


def test_sam31_near_tied_tracks_are_rejected_as_ambiguous():
    reviewed_mask = np.zeros((64, 64), dtype=bool)
    reviewed_mask[26:34, 20:42] = True
    first = reviewed_mask.copy()
    second = reviewed_mask.copy()
    second[:, 20] = False
    reviewed = _visibility_target([reviewed_mask] * 6)

    report = merge_sam31_metric_masks_into_reviewed_target(
        [reviewed],
        [
            _sam31_target("red_pen_a", [first] * 6),
            _sam31_target("red_pen_b", [second] * 6),
        ],
        "red pen",
        n_frames=6,
    )

    assert report["status"] == "not_merged"
    assert report["reason"] == "multiple_sam31_tracks_near_tied"
    assert all(mask is None for mask in reviewed.metric_masks)


def test_identity_bound_boxes_enrich_existing_target_and_fill_other_view():
    client = _BoxClient()
    images = {
        name: [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {name: _camera(name) for name in images}
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }
    wrong = np.zeros((64, 64), dtype=bool)
    wrong[8:14, 8:14] = True
    existing = TrackedObjectInstance(
        instance_id="red_marker_01",
        label="red marker",
        display_name="red marker",
        masks=[wrong, None, None, None, None, None],
        raw_masks=[wrong.copy(), None, None, None, None, None],
        scores=[0.6, 0.0, 0.0, 0.0, 0.0, 0.0],
        first_visible_frame=0,
        last_visible_frame=0,
    )
    boxes = {
        name: {index: [27.0, 27.0, 37.0, 37.0] for index in range(6)}
        for name in cameras
    }

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[SimpleNamespace(valid=False) for _ in range(6)],
        eef_positions_base=np.full((6, 3), np.nan),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={"ext1_cam": [existing], "ext2_cam": []},
        requested_target="red marker",
        # Duplicate head nouns are deliberately present. Exact RoboInter
        # identity is stronger than the generic category-uniqueness gate.
        expected_object_labels=("red marker", "blue marker", "mug"),
        external_box_prompts_by_camera=boxes,
    )

    assert report["status"] == "passed"
    assert report["reason"] == (
        "direct_sam_masks_robointer_box_enriched_existing_target"
    )
    assert len(output["ext1_cam"]) == 1
    assert len(output["ext2_cam"]) == 1
    assert output["ext1_cam"][0].instance_id == "red_marker_01"
    assert output["ext2_cam"][0].instance_id == "red_marker_01"
    assert all(mask is not None for mask in output["ext1_cam"][0].raw_masks)
    assert report["target_instance_updates"]["ext1_cam"][
        "replaced_conflict_frame_indices"
    ] == [0]
    assert report["target_instance_updates"]["ext1_cam"][
        "filled_frame_indices"
    ] == [1, 2, 3, 4, 5]
    assert any(
        sample.get("requested_color_contradiction_advisory") is True
        for sample in report["candidate_metric_samples"]
    )


def test_reviewed_direct_masks_replace_box_requests_and_keep_metric_gates():
    client = _BoxClient()
    images = {
        name: [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {name: _camera(name) for name in images}
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }
    boxes = {
        name: {index: [27.0, 27.0, 37.0, 37.0] for index in range(6)}
        for name in cameras
    }

    def load_masks(camera_name, frame_indices):
        rows = []
        for frame_index in frame_indices:
            target = np.zeros((64, 64), dtype=bool)
            target[29:35, 29:35] = True
            distractor = np.zeros((64, 64), dtype=bool)
            distractor[4:10, 4:10] = True
            rows.extend((
                {
                    "camera": camera_name,
                    "frame_idx": frame_index,
                    "source_frame_idx": frame_index,
                    "track_index": 0,
                    "mask": target,
                },
                {
                    "camera": camera_name,
                    "frame_idx": frame_index,
                    "source_frame_idx": frame_index,
                    "track_index": 1,
                    "mask": distractor,
                },
            ))
        return rows, {"status": "available", "track_count": 2}

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[SimpleNamespace(valid=False) for _ in range(6)],
        eef_positions_base=np.full((6, 3), np.nan),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={name: [] for name in cameras},
        requested_target="metal marker",
        expected_object_labels=("metal marker", "ceramic mug"),
        external_box_prompts_by_camera=boxes,
        external_mask_loader=load_masks,
    )

    assert report["status"] == "passed"
    assert report["sam31_box_request_count"] == 0
    assert client.requests == []
    assert report["official_track_selection_by_camera"]["ext1_cam"][
        "selected_track_index"
    ] == 0
    assert report["accepted_segmentation_sources_by_camera"]["ext1_cam"] == [
        "robointer_human_reviewed_sam2_mask"
    ]
    assert "robointer_human_reviewed_sam2_direct_mask" in (
        output["ext1_cam"][0].identity_flags
    )


def test_reviewed_fixed_masks_are_not_vetoed_by_moving_wrist_surface():
    client = _BoxClient()
    images = {
        name: [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {name: _camera(name) for name in images}
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }
    boxes = {
        name: {index: [27.0, 27.0, 37.0, 37.0] for index in range(6)}
        for name in cameras
    }

    def load_masks(camera_name, frame_indices):
        rows = []
        for frame_index in frame_indices:
            mask = np.zeros((64, 64), dtype=bool)
            mask[29:35, 29:35] = True
            rows.append({
                "camera": camera_name,
                "frame_idx": frame_index,
                "source_frame_idx": frame_index,
                "track_index": 0,
                "mask": mask,
            })
        return rows, {"status": "available", "track_count": 1}

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[
            SimpleNamespace(valid=True, center_base=np.asarray([0.0, 0.0, 1.4]))
            for _ in range(6)
        ],
        eef_positions_base=np.full((6, 3), np.nan),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={name: [] for name in cameras},
        requested_target="metal marker",
        expected_object_labels=("metal marker", "ceramic mug"),
        external_box_prompts_by_camera=boxes,
        external_mask_loader=load_masks,
    )

    assert report["status"] == "passed"
    assert report["candidate_rejection_counts"].get(
        "fixed_wrist_metric_disagreement", 0,
    ) == 0
    assert output["ext1_cam"] and output["ext2_cam"]
    assert any(
        sample.get("wrist_metric_disagreement_advisory") is True
        for sample in report["candidate_metric_samples"]
    )


def test_large_reviewed_object_uses_extent_aware_identity_gate():
    client = _BoxClient()
    images = {
        name: [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {
        "ext1_cam": _camera("ext1_cam", depth_mm=1000),
        "ext2_cam": _camera("ext2_cam", depth_mm=1100),
    }
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }
    boxes = {
        name: {index: [8.0, 8.0, 56.0, 56.0] for index in range(6)}
        for name in cameras
    }

    def load_masks(camera_name, frame_indices):
        rows = []
        for frame_index in frame_indices:
            mask = np.zeros((64, 64), dtype=bool)
            mask[10:54, 10:54] = True
            rows.append({
                "camera": camera_name,
                "frame_idx": frame_index,
                "source_frame_idx": frame_index,
                "track_index": 0,
                "mask": mask,
            })
        return rows, {"status": "available", "track_count": 1}

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[SimpleNamespace(valid=False) for _ in range(6)],
        eef_positions_base=np.full((6, 3), np.nan),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={name: [] for name in cameras},
        requested_target="white towel",
        expected_object_labels=("white towel", "wooden table"),
        external_box_prompts_by_camera=boxes,
        external_mask_loader=load_masks,
    )

    assert report["status"] == "passed"
    assert output["ext1_cam"] and output["ext2_cam"]
    assert all(
        row["fixed_view_acceptance_mode"]
        == "reviewed_extent_aware_identity_agreement"
        for row in report["accepted_cross_view_pairs"]
    )
    assert all(
        row["fixed_view_center_error_m"] > report["maximum_metric_error_m"]
        for row in report["accepted_cross_view_pairs"]
    )


def test_reviewed_pair_uses_bounded_four_centimeter_identity_floor():
    client = _BoxClient()
    images = {
        name: [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {
        "ext1_cam": _camera("ext1_cam", depth_mm=1000),
        "ext2_cam": _camera("ext2_cam", depth_mm=1068),
    }
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }
    boxes = {
        name: {index: [27.0, 27.0, 37.0, 37.0] for index in range(6)}
        for name in cameras
    }

    def load_masks(camera_name, frame_indices):
        rows = []
        for frame_index in frame_indices:
            mask = np.zeros((64, 64), dtype=bool)
            mask[29:35, 28:36] = True
            rows.append({
                "camera": camera_name,
                "frame_idx": frame_index,
                "source_frame_idx": frame_index,
                "track_index": 0,
                "mask": mask,
            })
        return rows, {"status": "available", "track_count": 1}

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[SimpleNamespace(valid=False) for _ in range(6)],
        eef_positions_base=np.full((6, 3), np.nan),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={name: [] for name in cameras},
        requested_target="purple plush toy",
        expected_object_labels=("purple plush toy", "white bowl"),
        external_box_prompts_by_camera=boxes,
        external_mask_loader=load_masks,
    )

    assert report["status"] == "passed"
    assert report["maximum_metric_error_m"] == 0.032
    assert report["reviewed_pair_base_error_m"] == 0.040
    assert len(report["accepted_frame_indices"]) == 6
    assert output["ext1_cam"] and output["ext2_cam"]


def test_large_reviewed_assembly_is_not_relabelled_as_operated_part():
    client = _BoxClient()
    images = {
        name: [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {name: _camera(name) for name in images}
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }
    boxes = {
        name: {index: [4.0, 4.0, 60.0, 60.0] for index in range(6)}
        for name in cameras
    }

    def load_masks(camera_name, frame_indices):
        rows = []
        for frame_index in frame_indices:
            # Deliberately assembly-sized: a door mask paired with a box whose
            # metadata calls the manipulated part a door handle.
            mask = np.zeros((64, 64), dtype=bool)
            mask[10:54, 10:54] = True
            rows.append({
                "camera": camera_name,
                "frame_idx": frame_index,
                "source_frame_idx": frame_index,
                "track_index": 0,
                "mask": mask,
            })
        return rows, {"status": "available", "track_count": 1}

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[SimpleNamespace(valid=False) for _ in range(6)],
        eef_positions_base=np.full((6, 3), np.nan),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={name: [] for name in cameras},
        requested_target="black door handle",
        expected_object_labels=(
            "black door handle", "white door", "hardwood floor",
        ),
        task_instruction="Push the door handle down and open the door",
        external_box_prompts_by_camera=boxes,
        external_mask_loader=load_masks,
        dense_external_box_prompts=True,
    )

    assert report["status"] == "not_applied"
    assert report["reason"] == (
        "reviewed_mask_reassigned_to_articulated_parent"
    )
    assert report["target_box_identity_invalidated"] is True
    assert report["deferred_target_policy"] == "restore_text_prompt_sam31"
    assert client.requests == []
    assert {
        instance.label
        for instances in output.values()
        for instance in instances
    } == {"white door"}
    assert all(
        instances[0].instance_id == "white_door_01"
        and "articulated_part_parent_semantic_routing"
        in instances[0].identity_flags
        for instances in output.values()
    )


def test_boxless_single_reviewed_track_requires_color_and_dual_gt_geometry():
    client = _BoxClient()
    images = {
        name: [
            np.full((64, 64, 3), [255, 255, 0], dtype=np.uint8)
            for _ in range(6)
        ]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {name: _camera(name) for name in images}
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }

    def load_masks(camera_name, frame_indices):
        rows = []
        for frame_index in frame_indices:
            mask = np.zeros((64, 64), dtype=bool)
            mask[24:40, 24:40] = True
            rows.append({
                "camera": camera_name,
                "frame_idx": frame_index,
                "source_frame_idx": frame_index,
                "track_index": 0,
                "mask": mask,
            })
        return rows, {"status": "available", "track_count": 1}

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[SimpleNamespace(valid=False) for _ in range(6)],
        eef_positions_base=np.full((6, 3), np.nan),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={name: [] for name in cameras},
        requested_target="yellow banana bunch",
        expected_object_labels=("yellow banana bunch", "orange box"),
        external_mask_loader=load_masks,
        single_reviewed_track_candidates_by_camera={
            "ext1_cam": True, "ext2_cam": True,
        },
    )

    assert report["status"] == "passed"
    assert report["reason"] == (
        "reviewed_direct_masks_single_track_enriched_target"
    )
    assert client.requests == []
    assert len(report["accepted_cross_view_pairs"]) == 6
    assert report["accepted_segmentation_sources_by_camera"] == {
        "ext1_cam": ["robointer_human_reviewed_sam2_mask"],
        "ext2_cam": ["robointer_human_reviewed_sam2_mask"],
    }
    assert all(
        selection["selection_reason"]
        == "boxless_single_track_requested_color"
        for selection in report[
            "official_track_selection_by_camera"
        ].values()
    )
    assert all(
        sum(mask is not None for mask in instances[0].metric_masks) == 6
        and "identity_bound_single_reviewed_track_plus_droid_gt_depth"
        in instances[0].identity_flags
        and "box_is_visual_prompt_not_mask" not in instances[0].identity_flags
        for instances in output.values()
    )


def test_boxless_single_track_can_bind_peer_via_strict_cross_view_geometry():
    client = _BoxClient()
    images = {
        "ext1_cam": [
            np.full((64, 64, 3), [255, 255, 0], dtype=np.uint8)
            for _ in range(6)
        ],
        "ext2_cam": [
            np.full((64, 64, 3), [0, 0, 255], dtype=np.uint8)
            for _ in range(6)
        ],
    }
    cameras = {name: _camera(name) for name in images}
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }

    def load_masks(camera_name, frame_indices):
        rows = []
        for frame_index in frame_indices:
            mask = np.zeros((64, 64), dtype=bool)
            mask[24:40, 24:40] = True
            rows.append({
                "camera": camera_name,
                "frame_idx": frame_index,
                "source_frame_idx": frame_index,
                "track_index": 0,
                "mask": mask,
            })
        return rows, {"status": "available", "track_count": 1}

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[SimpleNamespace(valid=False) for _ in range(6)],
        eef_positions_base=np.full((6, 3), np.nan),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={name: [] for name in cameras},
        requested_target="yellow banana bunch",
        expected_object_labels=("yellow banana bunch", "orange box"),
        external_mask_loader=load_masks,
        single_reviewed_track_candidates_by_camera={
            "ext1_cam": True, "ext2_cam": True,
        },
    )

    assert report["status"] == "passed"
    assert len(report["accepted_cross_view_pairs"]) == 6
    assert all(
        row["fixed_view_acceptance_mode"]
        == "strict_peer_cross_view_identity_agreement"
        for row in report["accepted_cross_view_pairs"]
    )
    assert report["peer_cross_view_identity_promoted_cameras"] == [
        "ext2_cam"
    ]
    selections = report["official_track_selection_by_camera"]
    assert selections["ext1_cam"]["selection_reason"] == (
        "boxless_single_track_requested_color"
    )
    assert selections["ext2_cam"]["selection_reason"] == (
        "boxless_single_track_strict_peer_cross_view"
    )
    assert all(
        sum(mask is not None for mask in instances[0].metric_masks) == 6
        for instances in output.values()
    )


def test_boxless_peer_identity_refuses_cross_view_metric_disagreement():
    client = _BoxClient()
    images = {
        "ext1_cam": [
            np.full((64, 64, 3), [255, 255, 0], dtype=np.uint8)
            for _ in range(6)
        ],
        "ext2_cam": [
            np.full((64, 64, 3), [0, 0, 255], dtype=np.uint8)
            for _ in range(6)
        ],
    }
    cameras = {
        "ext1_cam": _camera("ext1_cam", depth_mm=1000),
        "ext2_cam": _camera("ext2_cam", depth_mm=1100),
    }
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }

    def load_masks(camera_name, frame_indices):
        rows = []
        for frame_index in frame_indices:
            mask = np.zeros((64, 64), dtype=bool)
            mask[24:40, 24:40] = True
            rows.append({
                "camera": camera_name,
                "frame_idx": frame_index,
                "source_frame_idx": frame_index,
                "track_index": 0,
                "mask": mask,
            })
        return rows, {"status": "available", "track_count": 1}

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[SimpleNamespace(valid=False) for _ in range(6)],
        eef_positions_base=np.full((6, 3), np.nan),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={name: [] for name in cameras},
        requested_target="yellow banana bunch",
        expected_object_labels=("yellow banana bunch", "orange box"),
        external_mask_loader=load_masks,
        single_reviewed_track_candidates_by_camera={
            "ext1_cam": True, "ext2_cam": True,
        },
    )

    assert report["status"] == "visibility_only"
    assert report["accepted_cross_view_pairs"] == []
    assert report["peer_cross_view_identity_promoted_cameras"] == []
    assert report["official_track_selection_by_camera"]["ext2_cam"][
        "selection_reason"
    ] == "boxless_single_track_identity_unverified"
    assert output["ext1_cam"]
    assert output["ext2_cam"] == []


def test_boxless_single_track_without_identity_signal_is_not_selected():
    client = _BoxClient()
    images = {
        name: [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {name: _camera(name) for name in images}
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }

    def load_masks(camera_name, frame_indices):
        rows = []
        for frame_index in frame_indices:
            mask = np.zeros((64, 64), dtype=bool)
            mask[24:40, 24:40] = True
            rows.append({
                "camera": camera_name,
                "frame_idx": frame_index,
                "source_frame_idx": frame_index,
                "track_index": 0,
                "mask": mask,
            })
        return rows, {"status": "available", "track_count": 1}

    output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[SimpleNamespace(valid=False) for _ in range(6)],
        eef_positions_base=np.full((6, 3), np.nan),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={name: [] for name in cameras},
        requested_target="banana bunch",
        expected_object_labels=("banana bunch", "orange box"),
        external_mask_loader=load_masks,
        single_reviewed_track_candidates_by_camera={
            "ext1_cam": True, "ext2_cam": True,
        },
    )

    assert report["status"] == "not_applied"
    assert all(not instances for instances in output.values())
    assert all(
        selection["selection_reason"]
        == "boxless_single_track_identity_unverified"
        for selection in report[
            "official_track_selection_by_camera"
        ].values()
    )
    assert not any(
        source == "robointer_human_reviewed_sam2_mask"
        for sources in report.get(
            "accepted_segmentation_sources_by_camera", {}
        ).values()
        for source in sources
    )


def test_boxless_reviewed_masks_are_not_loaded_without_preverified_candidate():
    client = _BoxClient()
    calls = []
    images = {
        name: [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
        for name in ("ext1_cam", "ext2_cam")
    }
    cameras = {name: _camera(name) for name in images}
    schedules = {
        name: {
            "points_2d": np.tile(np.asarray([[32.0, 32.0]]), (6, 1)),
            "grasp_frame": 2,
            "release_frame": 5,
        }
        for name in cameras
    }

    def load_masks(camera_name, frame_indices):
        calls.append((camera_name, tuple(frame_indices)))
        return [], {"status": "available", "track_count": 2}

    _output, report = recover_droid_target_from_metric_box_prompts(
        segmentation_client=client,
        images_by_camera=images,
        cameras=cameras,
        target_anchor_schedules=schedules,
        wrist_geometry=[SimpleNamespace(valid=False) for _ in range(6)],
        eef_positions_base=np.full((6, 3), np.nan),
        hand_masks_by_camera={name: [None] * 6 for name in cameras},
        instances_by_camera={name: [] for name in cameras},
        requested_target="yellow banana bunch",
        expected_object_labels=("yellow banana bunch", "orange box"),
        external_mask_loader=load_masks,
        single_reviewed_track_candidates_by_camera={
            "ext1_cam": False, "ext2_cam": False,
        },
    )

    assert calls == []
    assert report[
        "boxless_single_reviewed_track_candidates_by_camera"
    ] == {"ext1_cam": False, "ext2_cam": False}
