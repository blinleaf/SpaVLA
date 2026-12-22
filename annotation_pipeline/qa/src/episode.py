"""Load episode annotations and their segmentation masks.

The NPZ arrays use instance rows followed by frame indices. Resolve each row
through ``labels`` because the mask cache may contain additional instances.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from . import config


@dataclass(frozen=True)
class Episode:
    """One episode's authoritative JSON, pre-split into the parts we consume."""

    idx: int
    raw: dict[str, Any]

    @property
    def graph(self) -> dict[str, Any]:
        return self.raw.get("scene_graph_v3") or {}

    @property
    def instruction(self) -> str:
        return (self.raw.get("instruction") or "").strip()

    @property
    def n_frames(self) -> int:
        return int(self.raw.get("n_frames") or 0)

    @property
    def instances(self) -> dict[str, dict[str, Any]]:
        """Instances keyed by id. ``nodes`` is a compat alias we ignore."""
        return {
            inst["instance_id"]: inst
            for inst in (self.graph.get("instances") or [])
            if inst.get("instance_id")
        }

    @property
    def retained_ids(self) -> set[str]:
        policy = self.graph.get("annotation_policy") or {}
        return set(policy.get("retained_instance_ids") or [])

    @property
    def manipulated_ids(self) -> list[str]:
        return list(self.graph.get("manipulated_objects") or [])

    @property
    def validation(self) -> dict[str, Any]:
        return self.graph.get("manipulated_object_validation") or {}

    @property
    def selected_ids(self) -> list[str]:
        """Canonical list, falling back to the singular compat field."""
        validation = self.validation
        selected = validation.get("selected_instance_ids")
        if selected:
            return list(selected)
        single = validation.get("selected_instance_id")
        return [single] if single else []

    @property
    def action_class(self) -> str:
        return str(self.validation.get("action_class") or "")

    @property
    def active_segments(self) -> list[dict[str, Any]]:
        return list(self.graph.get("active_object_segments") or [])

    def snapshot(self, which: str) -> dict[str, Any] | None:
        snapshots = self.graph.get("snapshots")
        if not isinstance(snapshots, dict):
            # Rejection records write snapshots as a list; success graphs use a
            # dict. Treat anything else as "no snapshot".
            return None
        snap = snapshots.get(which)
        return snap if isinstance(snap, dict) else None

    @property
    def gripper_crossbar_m(self) -> float:
        """Published WidowX gripper width, the ruler task.md 1.1 proposes.

        task.md calls it "大约 10cm"; the annotation carries the exact figure at
        ``metric_calibration.robot_cad.extent_knots_m``. Measured identical
        (0.104569 m) on all 20 episodes, but read rather than hardcoded so a
        different robot profile cannot silently inherit WidowX's geometry.
        """
        knots = (
            (self.raw.get("metric_calibration") or {})
            .get("robot_cad", {})
            .get("extent_knots_m")
        )
        try:
            value = float(knots[0][1])
        except (TypeError, IndexError, ValueError):
            return config.GRIPPER_CROSSBAR_FALLBACK_M
        return value if math.isfinite(value) and value > 0 else (
            config.GRIPPER_CROSSBAR_FALLBACK_M
        )

    def first_motion_frame(self) -> int:
        """Frame at which manipulation starts, for bounding the "before" window.

        Prefers the first active_object_segment. Five episodes (10, 21, 25, 26,
        453) publish none, so fall back to the first frame at which the operated
        instance reports a moving/deforming motion segment, then to the whole
        episode.
        """
        starts = [
            int(seg["start_frame"])
            for seg in self.active_segments
            if seg.get("start_frame") is not None
        ]
        if starts:
            return min(starts)

        operated = set(self.selected_ids) | set(self.manipulated_ids)
        candidates: list[int] = []
        for inst_id in operated:
            inst = self.instances.get(inst_id) or {}
            for seg in inst.get("motion_segments") or []:
                if seg.get("state") in {"moving", "deforming"}:
                    candidates.append(int(seg.get("start_frame", 0)))
        if candidates:
            return min(candidates)
        return self.n_frames


def load_episode(episode_idx: int) -> Episode:
    path = config.annotation_path(episode_idx)
    with path.open() as stream:
        return Episode(idx=episode_idx, raw=json.load(stream))


class MaskCache:
    """Positional accessor over the stacked arrays in the mask npz."""

    def __init__(self, path: Path, declared: dict[str, Any] | None = None):
        self._archive = np.load(path, allow_pickle=False)
        self.labels = [str(label) for label in self._archive["labels"]]
        self._index = {label: i for i, label in enumerate(self.labels)}
        self.declared = declared or {}

    @property
    def n_frames(self) -> int:
        return int(self._archive["masks"].shape[1])

    @property
    def frame_shape(self) -> tuple[int, int]:
        masks = self._archive["masks"]
        return int(masks.shape[2]), int(masks.shape[3])

    def has(self, instance_id: str) -> bool:
        return instance_id in self._index

    def mask(self, instance_id: str, frame_idx: int, *, amodal: bool = False):
        """Boolean mask for one instance at one frame, or None if unavailable."""
        row = self._index.get(instance_id)
        if row is None:
            return None
        key = "amodal_masks" if amodal else "masks"
        valid_key = "amodal_valid" if amodal else "valid"
        if key not in self._archive:
            return None
        if frame_idx >= self._archive[key].shape[1]:
            return None
        if valid_key in self._archive and not self._archive[valid_key][row, frame_idx]:
            return None
        mask = self._archive[key][row, frame_idx]
        return mask if mask.any() else None

    def robot_mask(self, frame_idx: int):
        if "robot_occluder_masks" not in self._archive:
            return None
        if frame_idx >= self._archive["robot_occluder_masks"].shape[0]:
            return None
        valid = self._archive.get("robot_occluder_valid")
        if valid is not None and not valid[frame_idx]:
            return None
        mask = self._archive["robot_occluder_masks"][frame_idx]
        return mask if mask.any() else None

    def robot_area(self, frame_idx: int) -> int:
        mask = self.robot_mask(frame_idx)
        return int(mask.sum()) if mask is not None else 0

    def close(self) -> None:
        self._archive.close()

    def __enter__(self) -> MaskCache:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def load_mask_cache(episode: Episode) -> MaskCache:
    return MaskCache(
        config.mask_npz_path(episode.idx),
        declared=episode.raw.get("mask_cache") or {},
    )


def mask_centroid(mask) -> tuple[float, float] | None:
    """(x, y) centroid of a boolean mask, or None when empty."""
    if mask is None or not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean())


@lru_cache(maxsize=8)
def _decoded_video(path_str: str) -> tuple[np.ndarray, ...]:
    import av

    container = av.open(path_str)
    try:
        stream = container.streams.video[0]
        return tuple(
            frame.to_ndarray(format="rgb24") for frame in container.decode(stream)
        )
    finally:
        container.close()


def rgb_frames(episode_idx: int) -> tuple[np.ndarray, ...]:
    """All RGB frames of the original episode video.

    ``frame_idx`` in the annotation indexes this sequence directly: across the
    success20 sample ``n_frames``, the npz frame dimension and the decoded frame
    count agree on every episode, so no offset correction is needed.
    """
    return _decoded_video(str(config.rgb_video_path(episode_idx)))
