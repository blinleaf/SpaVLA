"""Droid-only joins: 5 Hz annotation IDs/frames -> original 15 Hz, three-view RGB.

No inference, depth reconstruction, mask projection, or semantic quality filtering.
Ambiguous IDs or frame mappings are input errors, never silently clamped/fallbacked.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .episode import MaskCache
from .v4_config import DatasetPaths, InputConfigError

if TYPE_CHECKING:
    from .v4_sources import EpisodeRef, SourcePaths


CAMERA_STREAMS = {
    "ext1_cam": "exterior_image_1_left",
    "ext2_cam": "exterior_image_2_left",
    "wrist_cam": "wrist_image_left",
}
PRIMARY_CAMERA = "ext1_cam"
_ANNOTATION = re.compile(r"^episode_(\d+)_annotation\.json$")


@lru_cache(maxsize=8)
def _episode_map(path: Path) -> tuple[dict[int, dict[str, Any]], str]:
    contents = path.read_bytes()
    rows: dict[int, dict[str, Any]] = {}
    source_ids: set[int] = set()
    for number, line in enumerate(contents.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        idx, source_idx = row.get("episode_index"), row.get("source_episode_index")
        if type(idx) is not int or type(source_idx) is not int or min(idx, source_idx) < 0:
            raise InputConfigError(f"{path}:{number}: invalid subset/source episode ID")
        if idx in rows or source_idx in source_ids:
            raise InputConfigError(f"{path}:{number}: duplicate subset/source episode ID")
        rows[idx] = row
        source_ids.add(source_idx)
    if not rows:
        raise InputConfigError(f"empty Droid source episode map: {path}")
    return rows, hashlib.sha256(contents).hexdigest()


@lru_cache(maxsize=8)
def _droid_index(root: Path, layout: str) -> dict[int, tuple[Path, Path]]:
    """Snapshot file membership once per process, not per episode on the network mount."""
    flat = (root / "annotations").is_dir() and (root / "masks").is_dir()
    shard_roots = [p for p in (root / "shards", root) if p.is_dir() and any(
        re.fullmatch(r"shard_\d+(?:_ep\d+_\d+)?", name) for name in os.listdir(p)
    )]
    if layout == "flat" or (layout == "auto" and flat and not shard_roots):
        if not flat:
            raise InputConfigError(f"Droid flat release needs annotations/ and masks/: {root}")
        directories = [(root / "annotations", root / "masks")]
    else:
        if (layout == "auto" and flat) or len(shard_roots) != 1:
            raise InputConfigError(f"Droid: ambiguous or missing scene graph layout: {root}")
        directories = [(shard_roots[0] / name, shard_roots[0] / name)
                       for name in sorted(os.listdir(shard_roots[0]))
                       if re.fullmatch(r"shard_\d+(?:_ep\d+_\d+)?", name)]
    result: dict[int, tuple[Path, Path]] = {}
    for annotation_dir, mask_dir in directories:
        for name in os.listdir(annotation_dir):
            match = _ANNOTATION.fullmatch(name)
            if not match:
                continue
            idx = int(match[1])
            if idx in result:
                raise InputConfigError(f"droid:{idx}: duplicate annotation across shards in {root}")
            stem = name.removesuffix("_annotation.json")
            result[idx] = (annotation_dir / name, mask_dir / f"{stem}_hybrid_scene_graph_masks.npz")
    return result


def droid_successful_ids(paths: DatasetPaths, *, episode_ids: set[int] | None = None) -> set[int]:
    """Validate selected shards for explicit runs; full discovery still checks all.

    A producer may have created another shard before publishing its manifest. That
    unrelated shard must not block an explicitly selected, already completed batch.
    Missing/malformed manifests for requested shards remain hard input errors.
    """
    index = _droid_index(paths.scene_graph_root, paths.scene_graph_layout)
    selected = index if episode_ids is None else {idx: index[idx] for idx in episode_ids if idx in index}
    success: set[int] = set()
    for directory in {annotation.parent for annotation, _ in selected.values()}:
        if directory.name == "annotations":
            success.update(idx for idx, (_, mask) in selected.items() if mask.is_file())
            continue
        manifest = directory / "run_manifest.json"
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            ids = payload["successful"]
            if payload.get("dataset") != "droid" or not isinstance(ids, list):
                raise ValueError("expected Droid successful-ID list")
            if any(type(idx) is not int for idx in ids):
                raise ValueError("successful IDs must be integers")
            success.update(idx for idx in ids if idx in index and index[idx][0].parent == directory)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise InputConfigError(f"invalid Droid success manifest {manifest}: {exc}") from exc
    return success


def validated_frame_mapping(
    raw: dict[str, Any], row: dict[str, Any], subset_idx: int,
) -> dict[str, Any]:
    """Require annotation's explicit map and the independent subset map to agree."""
    source_idx = row["source_episode_index"]
    integers = ("source_frame_stride", "source_frame_phase", "source_length_15fps", "length_5fps")
    if any(type(row.get(key)) is not int for key in integers):
        raise InputConfigError(f"droid:{subset_idx}: missing/inexact frame sampling metadata")
    stride, phase = row["source_frame_stride"], row["source_frame_phase"]
    length, n_frames = row["source_length_15fps"], row["length_5fps"]
    if stride != 3 or not 0 <= phase < stride or min(length, n_frames) <= 0:
        raise InputConfigError(f"droid:{subset_idx}: expected valid 15 Hz -> 5 Hz sampling")
    drop_final = row.get("drop_final_selected_frame")
    if type(drop_final) is not bool:
        raise InputConfigError(f"droid:{subset_idx}: tail-drop policy must be explicit")
    source_frames = list(range(phase, length, stride))
    if drop_final:
        source_frames = source_frames[:-1]
    checks = {
        "dataset": "droid", "episode_idx": subset_idx,
        "source_episode_idx": source_idx, "n_frames": len(source_frames),
    }
    if n_frames != len(source_frames) or any(raw.get(k) != v for k, v in checks.items()):
        raise InputConfigError(f"droid:{subset_idx}: annotation ID/camera/frame count disagrees with source map")
    if raw.get("camera") not in (CAMERA_STREAMS["ext1_cam"], CAMERA_STREAMS["ext2_cam"]):
        raise InputConfigError(f"droid:{subset_idx}: annotation primary camera must be a fixed exterior view")
    expected = {
        "mapping_validated": True, "subset_episode_index": subset_idx,
        "source_episode_index": source_idx, "source_fps": 15, "annotation_fps": 5,
        "source_frame_stride": stride, "source_frame_phase": phase,
        "drop_final_selected_frame": drop_final,
        "annotation_frame_indices": list(range(n_frames)), "source_frame_indices": source_frames,
    }
    declared = raw.get("source_frame_mapping") or {}
    if any(declared.get(key) != value for key, value in expected.items()):
        raise InputConfigError(f"droid:{subset_idx}: explicit annotation source_frame_mapping mismatch")
    chunk = row.get("source_episode_chunk")
    if type(chunk) is not int or chunk < 0:
        raise InputConfigError(f"droid:{subset_idx}: missing original video chunk")
    return {**expected, "source_episode_chunk": chunk, "source_length_frames": length,
            "annotation_length_frames": n_frames, "frame_indexing": "zero_based"}


@lru_cache(maxsize=8)
def _camera_side_snapshot(path: Path) -> tuple[dict[str, Any], str]:
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise InputConfigError(f"duplicate camera-view snapshot key: {key}")
            result[key] = value
        return result

    contents = path.read_bytes()
    payload = json.loads(contents, object_pairs_hook=unique_keys)
    if payload.get("artifact_type") != "droid_camera_view_sides" or not isinstance(payload.get("episodes"), dict):
        raise InputConfigError(f"invalid Droid camera_view_sides snapshot: {path}")
    if (payload.get("convention") or {}).get("left_right_are_robot_relative") is not True:
        raise InputConfigError("camera_view_sides must declare robot-relative camera sides")
    return payload, hashlib.sha256(contents).hexdigest()


def validated_view_sides(paths, raw, mapping, source_map_sha256, annotation_sha256):
    """Use verified VISUAL stream bindings, not physical calibration-camera numbering."""
    if paths.camera_view_sides is None:
        raise InputConfigError("Droid requires camera_view_sides; no numeric-camera-order fallback")
    snapshot, digest = _camera_side_snapshot(paths.camera_view_sides)
    idx = raw["episode_idx"]
    row = snapshot["episodes"].get(str(idx))
    if not isinstance(row, dict):
        raise InputConfigError(f"droid:{idx}: camera_view_sides_missing_episode; no left/right guessing")
    if row.get("binding_status") != "verified" or row.get("pair_status") != "opposite_sides":
        raise InputConfigError(
            f"droid:{idx}: camera_view_sides_unavailable: binding_status={row.get('binding_status')}, "
            f"pair_status={row.get('pair_status')}, reason={row.get('reason') or row.get('reasons')}; "
            "strict LEFT/RIGHT/WRIST input requires a verified opposite-side pair"
        )
    left, right = row.get("left_view"), row.get("right_view")
    if {left, right} != {"ext1_cam", "ext2_cam"}:
        raise InputConfigError(f"droid:{idx}: non-unique or null left_view/right_view")
    if row.get("episode_idx") != idx or row.get("source_episode_idx") != mapping["source_episode_index"]:
        raise InputConfigError(f"droid:{idx}: camera side snapshot episode ID mismatch")
    if row.get("annotation_sha256") != annotation_sha256:
        raise InputConfigError(f"droid:{idx}: camera side snapshot annotation hash mismatch; refresh binding snapshot")
    if (snapshot.get("provenance") or {}).get("source_episode_map_sha256") != source_map_sha256:
        raise InputConfigError(f"droid:{idx}: camera side snapshot source-episode map hash mismatch")
    evidence = row.get("binding_evidence") or {}
    if evidence.get("status") != "passed" or evidence.get("publishable") is not True:
        raise InputConfigError(f"droid:{idx}: camera side binding evidence is not publishable")
    view_metadata = {}
    for camera, side in ((left, "left"), (right, "right"), ("wrist_cam", "wrist")):
        view = (row.get("views") or {}).get(camera) or {}
        expected = Path("videos") / f"chunk-{mapping['source_episode_chunk']:03d}" / (
            f"observation.images.{CAMERA_STREAMS[camera]}") / f"episode_{mapping['source_episode_index']:06d}.mp4"
        try:
            relative = Path(view["video_original_15fps"]).relative_to(snapshot["original_dataset_15fps"])
        except (KeyError, ValueError, TypeError) as exc:
            raise InputConfigError(f"droid:{idx} {camera}: invalid camera side video path") from exc
        if relative != expected or view.get("image_key") != CAMERA_STREAMS[camera]:
            raise InputConfigError(f"droid:{idx} {camera}: camera side video/stream mismatch")
        if side != "wrist":
            calibration_camera = view.get("calibration_camera")
            calibrated = (row.get("calibration_cameras") or {}).get(calibration_camera) or {}
            if (view.get("side") != side or not view.get("serial")
                or view["serial"] != (evidence.get("selected_serials") or {}).get(camera)
                or calibration_camera != (evidence.get("visual_to_calibration_camera") or {}).get(camera)
                or view["serial"] != calibrated.get("serial")
                or view.get("camera_center_base_m") != calibrated.get("camera_center_base_m")):
                raise InputConfigError(f"droid:{idx} {camera}: camera side/serial/binding metadata mismatch")
        view_metadata[camera] = {key: view.get(key) for key in
                                 ("image_key", "side", "serial", "calibration_camera", "camera_center_base_m")}
    return {
        "policy": "verified_opposite_sides_only", "left_view": left, "right_view": right,
        "wrist_view": "wrist_cam", "camera_order": [left, right, "wrist_cam"],
        "binding_status": row["binding_status"], "pair_status": row["pair_status"],
        "side_reference_frame": "robot_base", "views": view_metadata,
        "snapshot_path": str(paths.camera_view_sides), "snapshot_sha256": digest,
        "snapshot_generated_at": snapshot.get("generated_at"), "annotation_sha256": annotation_sha256,
    }


def resolve_droid_source(ref: EpisodeRef, paths: DatasetPaths) -> SourcePaths:
    from .v4_sources import SourcePaths

    if paths.source_episode_map is None:
        raise InputConfigError("Droid requires source_episode_map")
    index = _droid_index(paths.scene_graph_root, paths.scene_graph_layout)
    if ref.episode_idx not in index:
        raise InputConfigError(f"{ref.key}: annotation not found in {paths.scene_graph_root}")
    rows, map_hash = _episode_map(paths.source_episode_map)
    if ref.episode_idx not in rows:
        raise InputConfigError(f"{ref.key}: absent from source_episode_map")
    annotation, masks = index[ref.episode_idx]
    annotation_bytes = annotation.read_bytes()
    raw = json.loads(annotation_bytes)
    mapping = validated_frame_mapping(raw, rows[ref.episode_idx], ref.episode_idx)
    assignment = validated_view_sides(paths, raw, mapping, map_hash,
                                      hashlib.sha256(annotation_bytes).hexdigest())
    primary_camera = assignment["left_view"]
    filename = f"episode_{mapping['source_episode_index']:06d}.mp4"
    chunk = f"chunk-{mapping['source_episode_chunk']:03d}"
    videos = {
        camera: {
            "camera": suffix,
            "rgb_video": str(paths.lerobot_root / "videos" / chunk / f"observation.images.{suffix}" / filename),
            "role": ("moving_multiview_evidence" if camera == "wrist_cam" else "fixed_multiview_evidence"),
        } for camera, suffix in CAMERA_STREAMS.items()
    }
    multiview = {
        "primary_camera": primary_camera, "primary_camera_scope": "first_display_column_only",
        "direction_reference_frame": "robot_operating_frame",
        "videos": videos, "frame_mapping": mapping,
        "view_assignment": assignment,
        "annotation_primary_camera": next(k for k, v in CAMERA_STREAMS.items() if v == raw["camera"]),
        "source_episode_map": str(paths.source_episode_map), "source_episode_map_sha256": map_hash,
    }
    return SourcePaths(ref, annotation, masks, Path(videos[primary_camera]["rgb_video"]),
                       CAMERA_STREAMS[primary_camera], multiview=multiview)


class _CameraMasks:
    def __init__(self, archive: Any, camera: str, n_frames: int):
        self.labels = [str(x) for x in archive[f"{camera}_labels"]]
        self._index = {iid: i for i, iid in enumerate(self.labels)}
        # Published masks only, never *_metric_candidate_masks. Load/decompress once.
        self._masks = archive[f"{camera}_masks"]
        self._valid = archive[f"{camera}_valid"]
        if len(self._index) != len(self.labels) or self._masks.ndim != 4:
            raise InputConfigError(f"Droid {camera}: duplicate labels or invalid mask dimensions")
        if self._masks.shape[:2] != (len(self.labels), n_frames) or self._valid.shape != self._masks.shape[:2]:
            raise InputConfigError(f"Droid {camera}: mask labels/frames/valid shape mismatch")
        if self._masks.dtype != np.bool_ or self._valid.dtype != np.bool_:
            raise InputConfigError(f"Droid {camera}: published masks/valid must be boolean")
        self.n_frames = n_frames
        self.frame_shape = tuple(self._masks.shape[2:])

    def mask(self, instance_id: str, frame_idx: int, *, amodal: bool = False):
        row = self._index.get(instance_id)
        if amodal or row is None or not 0 <= frame_idx < self.n_frames or not self._valid[row, frame_idx]:
            return None
        mask = self._masks[row, frame_idx]
        return mask if mask.any() else None


class DroidMaskCache(MaskCache):
    """Canonical ID join across cameras, with primary-view compatibility for the planner."""

    def __init__(self, path: Path, *, n_frames: int, primary_camera: str = PRIMARY_CAMERA):
        self._archive = np.load(path, allow_pickle=False)
        try:
            self.primary_camera = primary_camera
            if str(self._archive["primary_camera"].item()) != primary_camera:
                raise InputConfigError("Droid mask archive primary camera disagrees with annotation")
            self._views = {camera: _CameraMasks(self._archive, camera, n_frames) for camera in CAMERA_STREAMS}
            self.labels = sorted({iid for view in self._views.values() for iid in view.labels})
            self._index = {iid: i for i, iid in enumerate(self.labels)}
            self.declared = {}
        except Exception:
            self._archive.close()
            raise

    def view(self, camera: str) -> _CameraMasks:
        return self._views[camera]

    @property
    def n_frames(self) -> int:
        return self.view(self.primary_camera).n_frames

    @property
    def frame_shape(self) -> tuple[int, int]:
        return self.view(self.primary_camera).frame_shape

    def mask(self, instance_id: str, frame_idx: int, *, amodal: bool = False):
        return self.view(self.primary_camera).mask(instance_id, frame_idx, amodal=amodal)
