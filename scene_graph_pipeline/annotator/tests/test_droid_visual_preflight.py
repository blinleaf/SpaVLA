from __future__ import annotations

from dataclasses import replace
import numpy as np

from annotator.datasets.droid.gt_loader import DROIDFixedCamera
from annotator.pipeline.droid_visual_preflight import (
    project_droid_franka_hand,
    resolve_droid_fixed_camera_binding,
    validate_droid_visual_calibration,
)


def _camera(name: str) -> DROIDFixedCamera:
    return DROIDFixedCamera(
        name=name,
        image_key=name,
        serial=name,
        K=np.array([
            [120.0, 0.0, 160.0],
            [0.0, 120.0, 90.0],
            [0.0, 0.0, 1.0],
        ]),
        cam_to_base=np.eye(4),
        depth_mm=np.full((7, 180, 320), 1000, dtype=np.uint16),
        timestamps_ns=np.arange(7, dtype=np.int64),
        extrinsic_quality=0.9,
        source_frame_stride=1,
    )


class _MaskClient:
    def __init__(self, mask):
        self.mask = mask
        self.requests = []

    def detect_and_segment_batch_primary(self, requests):
        self.requests.extend(requests)
        return [
            {"masks": np.asarray([self.mask], dtype=bool)}
            for _request in requests
        ]


def _inputs():
    frames = [np.zeros((180, 320, 3), dtype=np.uint8) for _ in range(6)]
    cameras = {"ext1_cam": _camera("ext1_cam"), "ext2_cam": _camera("ext2_cam")}
    return {
        "images_by_camera": {
            "ext1_cam": frames,
            "ext2_cam": [frame.copy() for frame in frames],
        },
        "cameras": cameras,
        "eef_positions_base": np.tile([0.0, 0.0, 1.0], (6, 1)),
        "eef_quaternions_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (6, 1)),
    }


def test_visual_absolute_calibration_passes_supported_robot_masks():
    mask = np.zeros((180, 320), dtype=bool)
    mask[65:125, 135:185] = True
    client = _MaskClient(mask)
    report = validate_droid_visual_calibration(
        segmentation_client=client,
        reference_count=6,
        **_inputs(),
    )
    assert report["status"] == "passed"
    assert report["distance_threshold_policy"] == "fixed_pixels_at_320x180"
    assert report["distance_threshold_px"] == 8.0
    assert report["supported_frames"] == 6
    assert report["support_ratio"] == 1.0
    assert len(client.requests) == 12
    assert all(
        request["text_prompt"] == "robot arm"
        for request in client.requests
    )


def test_visual_absolute_calibration_rejects_common_base_frame_error():
    mask = np.zeros((180, 320), dtype=bool)
    mask[0:30, 0:40] = True
    report = validate_droid_visual_calibration(
        segmentation_client=_MaskClient(mask),
        reference_count=6,
        **_inputs(),
    )
    assert report["status"] == "rejected"
    assert report["observable_frames"] == 6
    assert report["supported_frames"] == 0
    assert report["rejection_reasons"] == [
        "eef_robot_visual_alignment_failed"
    ]


def test_visual_calibration_clamps_rounded_border_projection():
    inputs = _inputs()
    border_k = np.array([
        [120.0, 0.0, 319.6],
        [0.0, 120.0, 90.0],
        [0.0, 0.0, 1.0],
    ])
    inputs["cameras"] = {
        name: replace(camera, K=border_k.copy())
        for name, camera in inputs["cameras"].items()
    }
    mask = np.zeros((180, 320), dtype=bool)
    mask[65:125, 315:320] = True

    report = validate_droid_visual_calibration(
        segmentation_client=_MaskClient(mask),
        reference_count=6,
        **inputs,
    )

    assert report["status"] == "passed"
    assert report["supported_frames"] == 6


def test_franka_projection_produces_finite_hand_masks_without_moving_eef():
    inputs = _inputs()
    positions = inputs["eef_positions_base"]
    projection = project_droid_franka_hand(
        positions,
        inputs["eef_quaternions_wxyz"],
        np.linspace(0.0, 1.0, len(positions)),
        inputs["cameras"]["ext1_cam"],
    )
    np.testing.assert_allclose(
        projection.eef_points_2d,
        np.tile([160.0, 90.0], (len(positions), 1)),
    )
    assert projection.visible.tolist() == [True] * 6
    assert all(mask is not None and mask.any() for mask in projection.hand_masks)
    assert projection.provenance["metric_eef_trajectory_modified"] is False
    assert projection.provenance["cad_profile"]["profile_version"] == (
        "droid_franka_hand_cad_v2"
    )
    assert projection.provenance["cad_profile"]["urdf_sha256"] == (
        "c8473bed49742da76b48233ccd696e24b593c9d0473a90d9f4470c41b7a4ee8b"
    )


def test_fixed_camera_binding_resolves_swapped_rgb_streams():
    inputs = _inputs()
    cameras = dict(inputs["cameras"])
    shifted = np.eye(4)
    shifted[0, 3] = 0.5
    cameras["ext2_cam"] = replace(
        cameras["ext2_cam"], cam_to_base=shifted,
    )
    ext1_frames = [
        np.full((180, 320, 3), 1, dtype=np.uint8) for _ in range(6)
    ]
    ext2_frames = [
        np.full((180, 320, 3), 2, dtype=np.uint8) for _ in range(6)
    ]

    class BindingClient:
        def __init__(self):
            self.requests = []

        def detect_and_segment_batch_primary(self, requests):
            self.requests.extend(requests)
            output = []
            for request in requests:
                mask = np.zeros((180, 320), dtype=bool)
                # ext1 RGB belongs to shifted calibration (u=100); ext2 RGB
                # belongs to identity calibration (u=160).
                center = 100 if np.asarray(request["image"])[0, 0, 0] == 1 else 160
                mask[65:125, center - 20:center + 20] = True
                output.append({"masks": np.asarray([mask], dtype=bool)})
            return output

    client = BindingClient()
    report = resolve_droid_fixed_camera_binding(
        segmentation_client=client,
        images_by_camera={
            "ext1_cam": ext1_frames,
            "ext2_cam": ext2_frames,
        },
        cameras=cameras,
        eef_positions_base=inputs["eef_positions_base"],
        eef_quaternions_wxyz=inputs["eef_quaternions_wxyz"],
        reference_count=6,
    )

    assert report["status"] == "passed"
    assert report["selected_binding"] == "swapped"
    assert report["visual_to_calibration_camera"] == {
        "ext1_cam": "ext2_cam", "ext2_cam": "ext1_cam",
    }
    assert report["discrete_evidence_score_margin"] >= 2
    assert len(client.requests) == 24
    assert len({request["group_key"] for request in client.requests}) == 12


def test_fixed_camera_binding_rejects_indistinguishable_assignments():
    inputs = _inputs()
    mask = np.zeros((180, 320), dtype=bool)
    mask[65:125, 135:185] = True
    report = resolve_droid_fixed_camera_binding(
        segmentation_client=_MaskClient(mask),
        reference_count=6,
        **inputs,
    )
    assert report["status"] == "rejected"
    assert report["selected_binding"] is None
    assert "fixed_camera_rgb_depth_binding_ambiguous" in report[
        "rejection_reasons"
    ]


def test_fixed_camera_binding_uses_same_frame_rgb_depth_edges_for_sam_tie():
    inputs = _inputs()
    vertical_depth = np.full((6, 180, 320), 900, dtype=np.uint16)
    vertical_depth[:, :, 100:] = 1400
    horizontal_depth = np.full((6, 180, 320), 800, dtype=np.uint16)
    horizontal_depth[:, 110:, :] = 1500
    inputs["cameras"] = {
        "ext1_cam": replace(
            inputs["cameras"]["ext1_cam"], depth_mm=vertical_depth,
        ),
        "ext2_cam": replace(
            inputs["cameras"]["ext2_cam"], depth_mm=horizontal_depth,
        ),
    }
    # Deliberately swap the RGB streams relative to the serial/depth bundles.
    horizontal_rgb = np.zeros((180, 320, 3), dtype=np.uint8)
    horizontal_rgb[110:, :, :] = 255
    vertical_rgb = np.zeros((180, 320, 3), dtype=np.uint8)
    vertical_rgb[:, 100:, :] = 255
    inputs["images_by_camera"] = {
        "ext1_cam": [horizontal_rgb.copy() for _ in range(6)],
        "ext2_cam": [vertical_rgb.copy() for _ in range(6)],
    }
    broad_robot_mask = np.zeros((180, 320), dtype=bool)
    broad_robot_mask[:, 60:260] = True

    report = resolve_droid_fixed_camera_binding(
        segmentation_client=_MaskClient(broad_robot_mask),
        reference_count=6,
        **inputs,
    )

    assert report["status"] == "passed"
    assert report["selected_binding"] == "swapped"
    assert report["binding_evidence_source"] == "rgb_depth_edges_tiebreak"
    edge = report["rgb_depth_edge_evidence"]
    assert edge["status"] == "passed"
    assert edge["pairwise_win_fraction"] == 1.0
    assert edge["within_3px_fraction_margin"] >= 0.10


def test_fixed_camera_binding_accepts_two_robot_frames_with_decisive_edges():
    inputs = _inputs()
    vertical_depth = np.full((6, 180, 320), 900, dtype=np.uint16)
    vertical_depth[:, :, 100:] = 1400
    horizontal_depth = np.full((6, 180, 320), 800, dtype=np.uint16)
    horizontal_depth[:, 110:, :] = 1500
    inputs["cameras"] = {
        "ext1_cam": replace(
            inputs["cameras"]["ext1_cam"], depth_mm=vertical_depth,
        ),
        "ext2_cam": replace(
            inputs["cameras"]["ext2_cam"], depth_mm=horizontal_depth,
        ),
    }
    horizontal_rgb = np.zeros((180, 320, 3), dtype=np.uint8)
    horizontal_rgb[110:, :, :] = 255
    vertical_rgb = np.zeros((180, 320, 3), dtype=np.uint8)
    vertical_rgb[:, 100:, :] = 255
    inputs["images_by_camera"] = {
        "ext1_cam": [horizontal_rgb.copy() for _ in range(6)],
        "ext2_cam": [vertical_rgb.copy() for _ in range(6)],
    }

    class SparseClient:
        def detect_and_segment_batch_primary(self, requests):
            output = []
            for request in requests:
                frame_index = int(request["group_key"].split(":")[1])
                if frame_index in {0, 5}:
                    mask = np.zeros((180, 320), dtype=bool)
                    mask[:, 60:260] = True
                    masks = np.asarray([mask])
                else:
                    masks = np.empty((0, 180, 320), dtype=bool)
                output.append({"masks": masks})
            return output

    report = resolve_droid_fixed_camera_binding(
        segmentation_client=SparseClient(),
        reference_count=6,
        **inputs,
    )

    assert report["status"] == "passed"
    assert report["selected_binding"] == "swapped"
    assert report["absolute_support_mode"] == (
        "sparse_robot_cad_plus_rgb_depth_edges"
    )
    assert report["distance_threshold_px"] == 8.0


def test_fixed_camera_binding_accepts_two_per_view_robot_frames():
    inputs = _inputs()
    cameras = dict(inputs["cameras"])
    shifted = np.eye(4)
    shifted[0, 3] = 0.5
    cameras["ext2_cam"] = replace(
        cameras["ext2_cam"], cam_to_base=shifted,
    )
    inputs["cameras"] = cameras
    inputs["images_by_camera"] = {
        "ext1_cam": [
            np.full((180, 320, 3), 1, dtype=np.uint8) for _ in range(6)
        ],
        "ext2_cam": [
            np.full((180, 320, 3), 2, dtype=np.uint8) for _ in range(6)
        ],
    }

    class SparseBindingClient:
        def detect_and_segment_batch_primary(self, requests):
            output = []
            for request in requests:
                frame_index = int(request["group_key"].split(":")[1])
                if frame_index not in {0, 5}:
                    output.append({
                        "masks": np.empty((0, 180, 320), dtype=bool),
                    })
                    continue
                center = (
                    100
                    if np.asarray(request["image"])[0, 0, 0] == 1
                    else 160
                )
                mask = np.zeros((180, 320), dtype=bool)
                mask[65:125, center - 20:center + 20] = True
                output.append({"masks": np.asarray([mask])})
            return output

    report = resolve_droid_fixed_camera_binding(
        segmentation_client=SparseBindingClient(),
        reference_count=6,
        **inputs,
    )

    assert report["status"] == "passed"
    assert report["selected_binding"] == "swapped"
    assert report["absolute_support_mode"] == (
        "sparse_dual_camera_robot_cad"
    )
    assert report["distance_threshold_px"] == 8.0
