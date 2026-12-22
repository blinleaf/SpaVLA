"""Dataset-qualified input resolution for the spatial-QA V4 pipeline.

V3 was written for one flat Bridge release.  V4 deliberately keeps source lookup
separate from annotation logic so Bridge and Fractal can share every downstream
rule without pretending their on-disk layouts are the same.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from .episode import Episode, MaskCache
from .v4_config import DatasetPaths, InputConfig, InputConfigError


def _env_path(name: str, default: Path | str) -> Path:
    return Path(os.getenv(name, str(default))).expanduser()


BRIDGE_RELEASE = _env_path(
    "SPATIAL_QA_V4_BRIDGE_RELEASE",
    "graphs/bridge",
)
BRIDGE_ANNOTATION_ROOT = _env_path(
    "SPATIAL_QA_V4_BRIDGE_ANNOTATION_ROOT", BRIDGE_RELEASE / "annotations"
)
BRIDGE_MASK_ROOT = _env_path(
    "SPATIAL_QA_V4_BRIDGE_MASK_ROOT", BRIDGE_RELEASE / "masks"
)
BRIDGE_VIDEO_ROOT = _env_path(
    "SPATIAL_QA_V4_BRIDGE_VIDEO_ROOT",
    "data/bridge_orig_1.0.0_lerobot/videos",
)
BRIDGE_CAMERA = os.getenv("SPATIAL_QA_V4_BRIDGE_CAMERA", "image_0")

FRACTAL_RELEASE = _env_path(
    "SPATIAL_QA_V4_FRACTAL_RELEASE",
    "graphs/fractal",
)
FRACTAL_SHARD_ROOT = _env_path(
    "SPATIAL_QA_V4_FRACTAL_SHARD_ROOT",
    FRACTAL_RELEASE / "shards" / "fractal" / "single",
)
# The published fractal release is flat -- ``annotations/`` and ``masks/`` beside each
# other, the same shape bridge ships in -- while the upstream working tree it was cut
# from is sharded into ``shard_N_epLO_HI`` directories holding both file kinds.  Point
# these two at the flat release to read it directly; leave them unset and the sharded
# layout is used when present. An unmounted dataset resolves to a flat path.
FRACTAL_ANNOTATION_ROOT = (
    _env_path("SPATIAL_QA_V4_FRACTAL_ANNOTATION_ROOT", "")
    if os.getenv("SPATIAL_QA_V4_FRACTAL_ANNOTATION_ROOT")
    else (FRACTAL_RELEASE / "annotations" if (FRACTAL_RELEASE / "annotations").is_dir() or not FRACTAL_SHARD_ROOT.is_dir() else None)
)
FRACTAL_MASK_ROOT = (
    _env_path("SPATIAL_QA_V4_FRACTAL_MASK_ROOT", "")
    if os.getenv("SPATIAL_QA_V4_FRACTAL_MASK_ROOT")
    else (FRACTAL_RELEASE / "masks" if (FRACTAL_RELEASE / "annotations").is_dir() or not FRACTAL_SHARD_ROOT.is_dir() else None)
)
FRACTAL_VIDEO_ROOT = _env_path(
    "SPATIAL_QA_V4_FRACTAL_VIDEO_ROOT",
    "data/"
    "fractal20220817_data_0.1.0_lerobot/videos",
)
FRACTAL_CAMERA = os.getenv("SPATIAL_QA_V4_FRACTAL_CAMERA", "image")

DATASETS = ("bridge", "fractal", "droid")
_SHARD_RE = re.compile(r"^shard_\d+_ep(\d+)_(\d+)$")


@dataclass(frozen=True, order=True)
class EpisodeRef:
    dataset: str
    episode_idx: int

    @property
    def key(self) -> str:
        return f"{self.dataset}:{self.episode_idx}"

    @property
    def stem(self) -> str:
        return f"{self.dataset}_episode_{self.episode_idx:06d}"


@dataclass(frozen=True)
class SourcePaths:
    ref: EpisodeRef
    annotation: Path
    masks: Path
    rgb_video: Path
    camera: str
    multiview: dict[str, Any] | None = None

    def errors(self) -> list[str]:
        missing: list[str] = []
        for label, path in (
            ("annotation", self.annotation),
            ("mask cache", self.masks),
            ("RGB video", self.rgb_video),
        ):
            if not path.is_file():
                missing.append(f"{self.ref.key}: {label} not found: {path}")
        for camera, row in (self.multiview or {}).get("videos", {}).items():
            if not Path(row["rgb_video"]).is_file() and Path(row["rgb_video"]) != self.rgb_video:
                missing.append(f"{self.ref.key}: {camera} RGB video not found: {row['rgb_video']}")
        return missing

    def to_dict(self) -> dict[str, Any]:
        result = {
            "annotation": str(self.annotation),
            "masks": str(self.masks),
            "rgb_video": str(self.rgb_video),
            "camera": self.camera,
        }
        if self.multiview is not None:
            result["multiview"] = self.multiview
        return result


def parse_episode_refs(spec: str | None, *, default_dataset: str = "bridge") -> list[EpisodeRef]:
    """Parse comma/whitespace-separated refs; ``#`` starts a line comment."""
    if not spec:
        raise ValueError(
            "V4 requires --episodes or --episodes-file; implicit full-corpus runs "
            "are disabled"
        )
    refs: list[EpisodeRef] = []
    seen: set[EpisodeRef] = set()
    uncommented = "\n".join(line.partition("#")[0] for line in spec.splitlines())
    for raw in re.split(r"[,\s]+", uncommented):
        if not raw:
            continue
        if ":" in raw:
            dataset, raw_idx = raw.split(":", 1)
        else:
            dataset, raw_idx = default_dataset, raw
        dataset = dataset.lower()
        if dataset not in DATASETS:
            raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")
        try:
            idx = int(raw_idx)
        except ValueError as exc:
            raise ValueError(f"bad episode selector {raw!r}") from exc
        if idx < 0:
            raise ValueError(f"episode index must be non-negative: {raw!r}")
        ref = EpisodeRef(dataset, idx)
        if ref not in seen:
            refs.append(ref)
            seen.add(ref)
    if not refs:
        raise ValueError("--episodes selected no episodes")
    return refs


@lru_cache(maxsize=1)
def _fractal_shards() -> tuple[tuple[int, int, Path], ...]:
    rows: list[tuple[int, int, Path]] = []
    if FRACTAL_SHARD_ROOT.is_dir():
        for path in FRACTAL_SHARD_ROOT.iterdir():
            match = _SHARD_RE.match(path.name)
            if path.is_dir() and match:
                rows.append((int(match.group(1)), int(match.group(2)), path))
    return tuple(sorted(rows))


def _fractal_shard(episode_idx: int) -> Path:
    matches = [path for lo, hi, path in _fractal_shards() if lo <= episode_idx <= hi]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"fractal:{episode_idx}: expected exactly one shard range, found {len(matches)}"
        )
    return matches[0]


@lru_cache(maxsize=64)
def _configured_layout(paths: DatasetPaths) -> tuple[str, Path]:
    """Detect only documented release layouts; never fall back to another dataset."""
    root = paths.scene_graph_root
    if not root.is_dir():
        raise InputConfigError(f"{paths.dataset}: scene_graph_root not found: {root}")
    flat = (root / "annotations").is_dir() and (root / "masks").is_dir()
    shard_roots = []
    for candidate in (root / "shards" / paths.dataset / "single", root):
        if candidate.is_dir() and any(
            _SHARD_RE.fullmatch(name) for name in os.listdir(candidate)
        ):
            shard_roots.append(candidate)
    if paths.scene_graph_layout == "flat":
        if not flat:
            raise InputConfigError(f"{paths.dataset}: expected annotations/ and masks/ under {root}")
        return "flat", root
    if paths.scene_graph_layout == "auto" and flat:
        if shard_roots:
            raise InputConfigError(
                f"{paths.dataset}: both flat and sharded releases found; set scene_graph_layout"
            )
        return "flat", root
    if len(shard_roots) != 1:
        raise InputConfigError(
            f"{paths.dataset}: expected exactly one sharded release under {root}, "
            f"found {len(shard_roots)}; flat releases need annotations/ and masks/"
        )
    return "sharded", shard_roots[0]


@lru_cache(maxsize=64)
def _configured_shards(root: Path) -> tuple[tuple[int, int, Path], ...]:
    rows = []
    for path in root.iterdir():
        match = _SHARD_RE.fullmatch(path.name)
        if match and path.is_dir():
            lo, hi = int(match[1]), int(match[2])
            if hi < lo:
                raise InputConfigError(f"invalid shard interval: {path}")
            rows.append((lo, hi, path))
    return tuple(sorted(rows))


def resolve_source(ref: EpisodeRef, inputs: InputConfig | None = None) -> SourcePaths:
    if ref.dataset == "droid":
        from .v4_droid_source import resolve_droid_source

        if inputs is None:
            raise InputConfigError("droid requires --config with source_episode_map and explicit dataset roots")
        return resolve_droid_source(ref, inputs.for_dataset("droid"))
    if ref.dataset not in DATASETS:
        raise InputConfigError(f"unsupported dataset: {ref.dataset}")
    filename = f"episode_{ref.episode_idx:06d}"
    chunk = f"chunk-{ref.episode_idx // 1000:03d}"
    if inputs is not None:
        dataset = inputs.for_dataset(ref.dataset)
        mode, root = _configured_layout(dataset)
        if mode == "flat":
            annotation_dir, mask_dir = root / "annotations", root / "masks"
        else:
            matches = [p for lo, hi, p in _configured_shards(root) if lo <= ref.episode_idx <= hi]
            if len(matches) != 1:
                raise InputConfigError(
                    f"{ref.key}: expected exactly one shard range, found {len(matches)} in {root}"
                )
            annotation_dir = mask_dir = matches[0]
        return SourcePaths(
            ref=ref,
            annotation=annotation_dir / f"{filename}_annotation.json",
            masks=mask_dir / f"{filename}_hybrid_scene_graph_masks.npz",
            rgb_video=(dataset.lerobot_root / "videos" / chunk
                       / f"observation.images.{dataset.camera}" / f"{filename}.mp4"),
            camera=dataset.camera,
        )
    if ref.dataset == "bridge":
        return SourcePaths(
            ref=ref,
            annotation=BRIDGE_ANNOTATION_ROOT / f"{filename}_annotation.json",
            masks=BRIDGE_MASK_ROOT / f"{filename}_hybrid_scene_graph_masks.npz",
            rgb_video=(
                BRIDGE_VIDEO_ROOT
                / chunk
                / f"observation.images.{BRIDGE_CAMERA}"
                / f"{filename}.mp4"
            ),
            camera=BRIDGE_CAMERA,
        )
    if FRACTAL_ANNOTATION_ROOT is not None and FRACTAL_MASK_ROOT is not None:
        annotation_dir, mask_dir = FRACTAL_ANNOTATION_ROOT, FRACTAL_MASK_ROOT
    else:
        shard = _fractal_shard(ref.episode_idx)
        annotation_dir = mask_dir = shard
    return SourcePaths(
        ref=ref,
        annotation=annotation_dir / f"{filename}_annotation.json",
        masks=mask_dir / f"{filename}_hybrid_scene_graph_masks.npz",
        rgb_video=(
            FRACTAL_VIDEO_ROOT
            / chunk
            / f"observation.images.{FRACTAL_CAMERA}"
            / f"{filename}.mp4"
        ),
        camera=FRACTAL_CAMERA,
    )


def load_source(
    ref: EpisodeRef, inputs: InputConfig | None = None,
) -> tuple[Episode, MaskCache, SourcePaths]:
    paths = resolve_source(ref, inputs)
    errors = paths.errors()
    if errors:
        raise FileNotFoundError("; ".join(errors))
    with paths.annotation.open(encoding="utf-8") as stream:
        raw = json.load(stream)
    actual_dataset = str(raw.get("dataset") or ref.dataset).lower()
    if actual_dataset != ref.dataset:
        raise ValueError(
            f"{ref.key}: annotation dataset is {actual_dataset!r}, not {ref.dataset!r}"
        )
    if int(raw.get("episode_idx", ref.episode_idx)) != ref.episode_idx:
        raise ValueError(f"{ref.key}: annotation episode_idx does not match filename")
    episode = Episode(idx=ref.episode_idx, raw=raw)
    if ref.dataset == "droid":
        from .v4_droid_source import DroidMaskCache

        masks = DroidMaskCache(paths.masks, n_frames=episode.n_frames,
                               primary_camera=paths.multiview["annotation_primary_camera"])
    else:
        masks = MaskCache(paths.masks, declared=raw.get("mask_cache") or {})
    return episode, masks, paths


def _episode_ids_in(directory: Path, suffix: str) -> set[int]:
    """Episode ids of ``episode_NNNNNN<suffix>`` files directly under ``directory``.

    Deliberately ``os.listdir`` and not ``Path.glob``: glob stats every entry to decide
    whether it is a directory, and these releases hold 87k files on a network mount, so
    that is 87k round trips.  A fractal preflight spent over ten minutes here and had
    still not finished; one listdir plus string matching returns in seconds.
    """
    try:
        names = os.listdir(directory)
    except OSError:
        return set()
    return {
        int(name[8:14])
        for name in names
        if name.startswith("episode_") and name.endswith(suffix)
    }


def successful_episode_ids(dataset: str, inputs: InputConfig | None = None) -> set[int]:
    """Authoritative successful-ID sets used to guard future production runs."""
    if dataset == "droid":
        from .v4_droid_source import droid_successful_ids

        if inputs is None:
            raise InputConfigError("droid discovery requires --config")
        return droid_successful_ids(inputs.for_dataset(dataset))
    if inputs is not None:
        mode, root = _configured_layout(inputs.for_dataset(dataset))
        if mode == "flat":
            return _episode_ids_in(root / "annotations", "_annotation.json") & _episode_ids_in(
                root / "masks", "_hybrid_scene_graph_masks.npz"
            )
        successful: set[int] = set()
        for lo, hi, shard in _configured_shards(root):
            manifest = shard / "run_manifest.json"
            try:
                payload = json.loads(manifest.read_text(encoding="utf-8"))
                ids = payload["successful"]
                if not isinstance(ids, list) or any(type(idx) is not int for idx in ids):
                    raise ValueError("successful must be a list of integer episode IDs")
                if any(not lo <= idx <= hi for idx in ids):
                    raise ValueError("successful ID outside its shard interval")
                successful.update(ids)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                raise InputConfigError(f"{dataset}: invalid success manifest {manifest}: {exc}") from exc
        return successful
    if dataset == "bridge":
        return _episode_ids_in(
            BRIDGE_ANNOTATION_ROOT, "_annotation.json"
        ) & _episode_ids_in(
            BRIDGE_MASK_ROOT, "_hybrid_scene_graph_masks.npz"
        )
    if dataset != "fractal":
        raise ValueError(f"unknown dataset {dataset!r}")
    if FRACTAL_ANNOTATION_ROOT is not None and FRACTAL_MASK_ROOT is not None:
        # The flat release publishes no per-shard ``run_manifest.json``; it states the
        # same fact structurally instead, by shipping a mask only for a successful
        # episode.  So the intersection IS the successful set, as it is for bridge.
        return _episode_ids_in(
            FRACTAL_ANNOTATION_ROOT, "_annotation.json"
        ) & _episode_ids_in(
            FRACTAL_MASK_ROOT, "_hybrid_scene_graph_masks.npz"
        )
    successful: set[int] = set()
    for _, _, shard in _fractal_shards():
        manifest = shard / "run_manifest.json"
        if not manifest.is_file():
            continue
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        successful.update(int(idx) for idx in payload.get("successful") or [])
    return successful


def preflight(
    refs: Iterable[EpisodeRef], *, require_success_manifest: bool = True,
    inputs: InputConfig | None = None,
) -> list[str]:
    refs = list(refs)
    errors: list[str] = []
    success_by_dataset: dict[str, set[int]] = {}
    for ref in refs:
        try:
            paths = resolve_source(ref, inputs)
        except Exception as exc:  # source-range errors are already descriptive
            errors.append(str(exc))
            continue
        errors.extend(paths.errors())
        if require_success_manifest:
            # NOT ``setdefault``: its second argument is evaluated on every call, so
            # that spelling rebuilt the whole successful set once per episode.  With a
            # 10k-episode list on a network mount that alone was hours of preflight.
            if ref.dataset not in success_by_dataset:
                if ref.dataset == "droid" and inputs is not None:
                    from .v4_droid_source import droid_successful_ids

                    success_by_dataset[ref.dataset] = droid_successful_ids(
                        inputs.for_dataset("droid"),
                        episode_ids={r.episode_idx for r in refs if r.dataset == "droid"},
                    )
                else:
                    success_by_dataset[ref.dataset] = successful_episode_ids(ref.dataset, inputs)
            if ref.episode_idx not in success_by_dataset[ref.dataset]:
                errors.append(f"{ref.key}: absent from authoritative successful set")
    return errors
