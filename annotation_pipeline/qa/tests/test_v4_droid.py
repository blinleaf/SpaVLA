from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from src.v4_config import InputConfigError, load_input_config
from src.v4_delivery import build_delivery
from src.v4_droid_source import CAMERA_STREAMS, _camera_side_snapshot, _droid_index, _episode_map, validated_frame_mapping
from src.v4_droid_visual import LAYOUT, decode_mapped_frames
from src.v4_prompt import prompt_path, render_system, render_user
from src.v4_run import _model_content
from src.v4_sources import EpisodeRef, load_source, parse_episode_refs, preflight, resolve_source
from src.v4_visual import build_storyboards


ROOT = Path(__file__).resolve().parents[1]


def mapping_fixture(n_frames=3, source_length=11, primary="ext1_cam"):
    row = {"episode_index": 0, "source_episode_index": 15, "source_episode_chunk": 0,
           "source_length_15fps": source_length, "length_5fps": n_frames,
           "source_frame_stride": 3, "source_frame_phase": 0, "drop_final_selected_frame": True}
    mapping = {"mapping_validated": True, "subset_episode_index": 0, "source_episode_index": 15,
               "source_fps": 15, "annotation_fps": 5, "source_frame_stride": 3, "source_frame_phase": 0,
               "drop_final_selected_frame": True, "annotation_frame_indices": list(range(n_frames)),
               "source_frame_indices": list(range(0, n_frames * 3, 3))}
    raw = {"dataset": "droid", "episode_idx": 0, "source_episode_idx": 15, "n_frames": n_frames,
           "camera": CAMERA_STREAMS[primary], "source_frame_mapping": mapping,
           "instruction": "Put the marker into the mug", "success": True, "scene_graph_v3": {}}
    return row, raw


def write_video(path, count=11):
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=15)
        stream.width, stream.height, stream.pix_fmt = 32, 24, "yuv420p"
        for idx in range(count):
            pixels = np.full((24, 32, 3), idx * 15, np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.fixture(params=["ext1_cam", "ext2_cam"])
def droid_source(tmp_path, request):
    row, raw = mapping_fixture(primary="ext2_cam")
    mapping_path = tmp_path / "subset/meta/source_episode_map.jsonl"
    mapping_path.parent.mkdir(parents=True)
    mapping_path.write_text(json.dumps(row) + "\n")
    shard = tmp_path / "graph/shards/shard_002"
    shard.mkdir(parents=True)
    (shard / "episode_000000_annotation.json").write_text(json.dumps(raw))
    (shard / "run_manifest.json").write_text(json.dumps({"dataset": "droid", "successful": [0]}))
    arrays = {"primary_camera": np.array("ext2_cam")}
    for camera, labels in (("ext1_cam", ["a", "b"]), ("ext2_cam", ["b", "a"]), ("wrist_cam", ["b"])):
        masks = np.zeros((len(labels), 3, 24, 32), dtype=bool)
        for i, label in enumerate(labels):
            x = 3 if label == "a" else 20
            masks[i, :, 8:13, x:x + 5] = True
        arrays.update({f"{camera}_labels": np.array(labels), f"{camera}_masks": masks,
                       f"{camera}_valid": np.ones((len(labels), 3), dtype=bool),
                       f"{camera}_metric_candidate_masks": ~masks})
        write_video(tmp_path / f"rgb/videos/chunk-000/observation.images.{CAMERA_STREAMS[camera]}/episode_000015.mp4")
    np.savez_compressed(shard / "episode_000000_hybrid_scene_graph_masks.npz", **arrays)
    left = request.param
    right = "ext2_cam" if left == "ext1_cam" else "ext1_cam"
    views, calibrated, bindings, serials = {}, {}, {}, {}
    for camera, side in ((left, "left"), (right, "right"), ("wrist_cam", "wrist")):
        physical = ("ext2_cam" if camera == "ext1_cam" else "ext1_cam") if side != "wrist" else None
        serial = f"serial-{camera}" if physical else None
        position = [0.4, 0.3 if side == "left" else -0.3, 0.3] if physical else None
        views[camera] = {"image_key": CAMERA_STREAMS[camera], "side": side,
                         "serial": serial, "calibration_camera": physical, "camera_center_base_m": position,
                         "video_original_15fps": str(tmp_path / f"rgb/videos/chunk-000/observation.images.{CAMERA_STREAMS[camera]}/episode_000015.mp4")}
        if physical:
            calibrated[physical] = {"serial": serial, "camera_center_base_m": position}
            bindings[camera], serials[camera] = physical, serial
    sides = {"artifact_type": "droid_camera_view_sides", "original_dataset_15fps": str(tmp_path / "rgb"),
             "convention": {"left_right_are_robot_relative": True},
             "provenance": {"source_episode_map_sha256": hashlib.sha256(mapping_path.read_bytes()).hexdigest()},
             "episodes": {"0": {"episode_idx": 0, "source_episode_idx": 15,
                 "annotation_sha256": hashlib.sha256((shard / "episode_000000_annotation.json").read_bytes()).hexdigest(),
                 "binding_status": "verified", "pair_status": "opposite_sides", "left_view": left, "right_view": right,
                 "views": views, "calibration_cameras": calibrated,
                 "binding_evidence": {"status": "passed", "publishable": True,
                                      "visual_to_calibration_camera": bindings, "selected_serials": serials}}}}
    (tmp_path / "sides.json").write_text(json.dumps(sides))
    yaml = tmp_path / "droid.yaml"
    yaml.write_text("version: 1\ndatasets:\n  droid:\n    lerobot_root: rgb\n"
                    "    scene_graph_root: graph\n    source_episode_map: subset/meta/source_episode_map.jsonl\n"
                    "    camera_view_sides: sides.json\n")
    return load_input_config(yaml), row, raw


def test_exact_original_id_and_three_view_routes(droid_source):
    cfg, _, _ = droid_source
    refs = parse_episode_refs("droid:0,droid:0")
    assert len(refs) == 1 and preflight(refs, inputs=cfg) == []
    paths = resolve_source(refs[0], cfg)
    assert paths.rgb_video.name == "episode_000015.mp4"
    assert paths.annotation.name == "episode_000000_annotation.json"
    assert paths.multiview["primary_camera"] == paths.multiview["view_assignment"]["left_view"]
    assert paths.camera == CAMERA_STREAMS[paths.multiview["primary_camera"]]
    assert paths.multiview["annotation_primary_camera"] == "ext2_cam"
    assert len(paths.multiview["videos"]) == 3
    with pytest.raises(InputConfigError, match="requires --config"):
        resolve_source(refs[0])


def test_real_63_frame_mapping_drops_original_video_tail():
    row, raw = mapping_fixture(63, 191)
    mapping = validated_frame_mapping(raw, row, 0)
    assert [mapping["source_frame_indices"][f] for f in (0, 31, 62)] == [0, 93, 186]
    assert mapping["source_frame_indices"][-1] != 190


@pytest.mark.parametrize("mutation", ["wrong_id", "wrong_count", "wrong_frame", "wrong_fps", "missing_map"])
def test_mapping_mismatch_is_input_error(mutation):
    row, raw = mapping_fixture()
    if mutation == "wrong_id": raw["source_episode_idx"] = 0
    elif mutation == "wrong_count": raw["n_frames"] = 4
    elif mutation == "wrong_frame": raw["source_frame_mapping"]["source_frame_indices"][1] = 4
    elif mutation == "wrong_fps": raw["source_frame_mapping"]["annotation_fps"] = 15
    else: raw.pop("source_frame_mapping")
    with pytest.raises(InputConfigError):
        validated_frame_mapping(raw, row, 0)


def test_camera_masks_join_by_id_not_row_and_use_published_masks(droid_source):
    cfg, _, _ = droid_source
    ep, masks, paths = load_source(EpisodeRef("droid", 0), cfg)
    with masks:
        assert masks.primary_camera == "ext2_cam"
        assert masks.mask("a", 0)[9, 4]
        assert masks.view("ext1_cam").mask("a", 0)[9, 4]
        assert masks.view("ext2_cam").mask("a", 0)[9, 4]
        assert not masks.view("ext2_cam").mask("a", 0)[0, 0]
        assert masks.view("wrist_cam").mask("a", 0) is None
        assert masks.mask("a", -1) is None


def test_missing_auxiliary_video_is_reported(droid_source):
    cfg, _, _ = droid_source
    paths = resolve_source(EpisodeRef("droid", 0), cfg)
    Path(paths.multiview["videos"]["wrist_cam"]["rgb_video"]).unlink()
    assert any("wrist_cam RGB video not found" in message for message in paths.errors())


def test_explicit_batch_does_not_require_unrelated_in_progress_shard_manifest(droid_source):
    from src.v4_droid_source import droid_successful_ids

    cfg, _, _ = droid_source
    paths = cfg.for_dataset("droid")
    pending = paths.scene_graph_root / "shards/shard_143"
    pending.mkdir()
    (pending / "episode_000099_annotation.json").write_text("{}")
    _droid_index.cache_clear()
    assert preflight(iter([EpisodeRef("droid", 0)]), inputs=cfg) == []
    # Full discovery must not silently swallow the unfinished shard.
    with pytest.raises(InputConfigError, match="invalid Droid success manifest"):
        droid_successful_ids(paths)


def test_explicit_batch_still_requires_its_own_success_manifest(droid_source):
    cfg, _, _ = droid_source
    paths = resolve_source(EpisodeRef("droid", 0), cfg)
    manifest = paths.annotation.parent / "run_manifest.json"
    manifest.write_text(json.dumps({"dataset": "droid", "successful": []}))
    assert any("absent from authoritative successful set" in e
               for e in preflight([EpisodeRef("droid", 0)], inputs=cfg))
    manifest.unlink()
    with pytest.raises(InputConfigError, match="invalid Droid success manifest"):
        preflight([EpisodeRef("droid", 0)], inputs=cfg)


def test_duplicate_annotation_and_source_map_are_not_silently_selected(droid_source):
    cfg, row, raw = droid_source
    roots = cfg.for_dataset("droid")
    other = roots.scene_graph_root / "shards/shard_003"
    other.mkdir()
    (other / "episode_000000_annotation.json").write_text(json.dumps(raw))
    _droid_index.cache_clear()
    with pytest.raises(InputConfigError, match="duplicate annotation"):
        resolve_source(EpisodeRef("droid", 0), cfg)
    roots.source_episode_map.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    _episode_map.cache_clear()
    with pytest.raises(InputConfigError, match="duplicate subset/source"):
        _episode_map(roots.source_episode_map)


def test_mosaic_has_nine_rgb_and_nine_camera_specific_sam_panels(droid_source, tmp_path):
    cfg, _, _ = droid_source
    ref = EpisodeRef("droid", 0)
    episode, masks, paths = load_source(ref, cfg)
    keyframes = [{"frame_idx": f, "purpose": purpose} for f, purpose in
                 ((0, "pre_action"), (1, "midpoint_auxiliary"), (2, "final"))]
    with masks:
        manifest = build_storyboards(episode, masks, paths, keyframes, tmp_path / "visual")
    assert manifest["images"]["paired_storyboard.jpg"]["grid"]["cols"] == 6
    assignment = paths.multiview["view_assignment"]
    assert manifest["images"]["paired_storyboard.jpg"]["grid"]["col_order"] == [
        f"{camera}_{kind}" for kind in ("rgb", "sam") for camera in assignment["camera_order"]]
    assert manifest["display_reference_camera"] == assignment["left_view"]
    assert manifest["direction_reference_frame"] == "robot_operating_frame"
    assert "primary_direction_camera" not in manifest
    assert manifest["mask_measurements_by_frame"] == manifest["mask_measurements_by_camera_and_frame"][assignment["left_view"]]
    assert manifest["temporal_roles"]["final"]["source_frame_idx"] == 6
    assert set(manifest["selected_rgb_by_camera_and_frame"]) == set(CAMERA_STREAMS)
    assert len(manifest["visible_tags_by_camera_and_frame"]["wrist_cam"][0]) == 1
    assert sum(image.get("uploaded", False) for image in manifest["images"].values()) == 1
    content = _model_content("droid", "test", [Path(manifest["images"]["paired_storyboard.jpg"]["path"])])
    assert [part["type"] for part in content] == ["text", "image_url"]
    assert content[1]["image_url"]["detail"] == "high"


def test_video_decoder_uses_source_frames_and_checks_actual_length(droid_source):
    cfg, _, _ = droid_source
    paths = resolve_source(EpisodeRef("droid", 0), cfg)
    mapping = paths.multiview["frame_mapping"]
    decoded = decode_mapped_frames(paths.rgb_video, [0, 3, 6], mapping)
    assert set(decoded) == {0, 3, 6}
    assert decoded[6].mean() > decoded[3].mean() + 30
    bad = {**mapping, "source_length_frames": 12}
    with pytest.raises(ValueError, match="decoded 11 frames"):
        decode_mapped_frames(paths.rgb_video, [0, 3, 6], bad)


def test_droid_prompt_is_standalone_and_existing_prompts_unchanged():
    for dataset, expected in (
        ("bridge", "1018cf232029bf74289ba9747f721b5617ac34316a1f8f97f2c6df42fc6e4dfe"),
        ("fractal", "7d225ae2bb489fb542c9b8ebc6dcfa16c2eb04fd5af6c5ee23dbd3d7056cba18"),
    ):
        assert hashlib.sha256(prompt_path(dataset).read_bytes()).hexdigest() == expected
    system = render_system("droid")
    assert LAYOUT in system
    assert "BRIDGE CAMERA AXES:" not in system and "FRACTAL CAMERA AXES:" not in system
    for rule in ("C0 >= 2", "C1 = 1", "ORDINAL GROUNDING", "center-to-center", "MID is auxiliary",
                 "RIGHT: front->left", "LEFT: front->right", "FRAME RULE", "moving WRIST"):
        assert rule in system
    assert prompt_path("droid") not in (prompt_path("bridge"), prompt_path("fractal"))


def test_droid_delivery_has_subset_and_original_ids_and_portable_videos(droid_source):
    cfg, _, _ = droid_source
    ref = EpisodeRef("droid", 0)
    paths = resolve_source(ref, cfg)
    record = {"dataset": "droid", "episode_idx": 0, "status": "dry_run", "source": paths.to_dict(),
              "input_config": cfg.for_record("droid"), "keyframes": [
                  {"frame_idx": 0, "purpose": "pre_action"},
                  {"frame_idx": 1, "purpose": "midpoint_auxiliary"},
                  {"frame_idx": 2, "purpose": "final"}]}
    delivered = build_delivery(record)
    validator = Draft202012Validator(json.loads((ROOT / "schemas/spatial_qa_delivery_v1.schema.json").read_text()))
    validator.validate(delivered)
    assert delivered["episode_idx"] == 0
    assert delivered["source"]["multiview"]["frame_mapping"]["source_episode_index"] == 15
    assert delivered["frames"]["source_video_indices"] == {"before": 0, "midpoint_auxiliary": 3, "after": 6}
    assert all(row["rgb_video"].startswith("videos/") for row in delivered["source"]["multiview"]["videos"].values())


def test_model_payload_has_view_scopes_not_pixel_centres(droid_source):
    cfg, _, _ = droid_source
    paths = resolve_source(EpisodeRef("droid", 0), cfg)
    plan = SimpleNamespace(ref=paths.ref, context={}, candidates=[])
    manifest = {"source": paths.to_dict(), "layout": LAYOUT,
                "visible_tags_by_camera_and_frame": {"ext1_cam": {0: [1, 2]}, "wrist_cam": {0: [2]}},
                "mask_measurements_by_camera_and_frame": {"ext1_cam": {0: [{"centroid_px": [9, 10]}]}}}
    payload = json.loads(render_user(plan, manifest))
    assert payload["multiview_evidence"]["display_reference_camera"] == paths.multiview["view_assignment"]["left_view"]
    assert payload["multiview_evidence"]["direction_reference_frame"] == "robot_operating_frame"
    assert "primary_direction_view" not in payload["multiview_evidence"]
    assert payload["multiview_evidence"]["upstream_annotation_camera"] == "ext2_cam"
    assert payload["multiview_evidence"]["camera_roles"]["wrist_cam"] == "moving_multiview_evidence"
    assert "centroid_px" not in json.dumps(payload)


def test_droid_runtime_has_no_left_camera_direction_lock():
    system = render_system("droid")
    for forbidden in ("primary direction reference", "DROID PRIMARY CAMERA AXES",
                      "LEFT VIEW is the original/default camera", "FRONT means view-far",
                      "BEHIND means view-near", "LEFT VIEW directional reference",
                      "Apply the LEFT VIEW tabletop axis", "relative to the LEFT VIEW camera",
                      "directions as LEFT VIEW directions", "dominant camera-view component"):
        assert forbidden not in system
    for required in ("ROBOT OPERATING FRAME", "robot's lateral axis", "all synchronized views",
                     "Physical distance is invariant across cameras", "virtual robot-side starting view",
                     "BOUNDED SCENE RESERVES", "C0 >= 2", "C1 = 1"):
        assert required in system


def test_droid_reserves_are_bounded_and_do_not_change_other_pools():
    from copy import deepcopy
    from src.v4_droid_policy import adapt_droid_pools
    from src.v4_rules import _assign_slots

    pools = {}
    for family, category in (("spatial_operation_instruction", "spatial_relative_reference"),
                             ("spatial_relation_qa", "spatial_relative_relation")):
        pools[(family, category)] = [
            {"task_family": family, "category": category, "subtype": "visual_simple",
             "frame_refs": {"kind": "single", "frames": [0]},
             "metric": {"distance_m": 0.123},
             "semantic_contract": {"generation_mode": "model_visual_relative",
                                   "requested_subcategory": "1.a_relation_simple",
                                   "instruction_goal": "Use camera-view axes."}}
        ]
    original = deepcopy(pools)
    end = deepcopy(pools[("spatial_relation_qa", "spatial_relative_relation")][0])
    end["frame_refs"]["frames"] = [20]
    adapted = adapt_droid_pools(pools, end)
    assert pools == original
    assert "camera-view" not in json.dumps(list(adapted.values()))
    scene = adapted[("spatial_relation_qa", "spatial_relative_relation")]
    assert [r["frame_refs"]["frames"] for r in scene[-4:]] == [[0], [0], [20], [20]]
    for rows in adapted.values():
        for row in rows:
            assert row["metric"] == {"distance_m": 0.123}
            assert row["semantic_contract"]["direction_reference_frame"] == "robot_operating_frame"
    for metric in [False, True]:
        candidates, _, quotas = _assign_slots(deepcopy(adapted), metric_geometry_usable=metric, dataset="droid")
        assert len({r["slot_id"] for r in candidates}) == len(candidates)
        assert quotas["request_caps"]["spatial_operation_instruction"]["spatial_relative_reference"] == 8
        assert quotas["request_caps"]["spatial_relation_qa"]["spatial_relative_relation"] == 10
        assert quotas["spatial_operation_instruction"]["overall"]["delivery_max"] == 6
        assert quotas["spatial_relation_qa"]["overall"]["max"] == 6
        for c in candidates:
            if c["semantic_contract"].get("reserve_only"):
                assert c["taxonomy"]["subcategory"] == "simple_relation"


@pytest.mark.parametrize("fault", ["null", "same_side", "unverified", "source_id", "video", "serial", "annotation_hash", "map_hash"])
def test_invalid_side_bindings_never_fall_back_to_camera_numbers(droid_source, fault):
    cfg, _, _ = droid_source
    path = cfg.for_dataset("droid").camera_view_sides
    data = json.loads(path.read_text()); row = data["episodes"]["0"]
    if fault == "null": row["left_view"] = None
    elif fault == "same_side": row["pair_status"] = "same_side"
    elif fault == "unverified": row["binding_status"] = "binding_not_verified"
    elif fault == "source_id": row["source_episode_idx"] = 16
    elif fault == "video": row["views"][row["left_view"]]["video_original_15fps"] = "wrong.mp4"
    elif fault == "serial": row["views"][row["left_view"]]["serial"] = "wrong"
    elif fault == "annotation_hash": row["annotation_sha256"] = "0" * 64
    else: data["provenance"]["source_episode_map_sha256"] = "0" * 64
    path.write_text(json.dumps(data)); _camera_side_snapshot.cache_clear()
    with pytest.raises(InputConfigError): resolve_source(EpisodeRef("droid", 0), cfg)
    assert preflight([EpisodeRef("droid", 0)], inputs=cfg)
