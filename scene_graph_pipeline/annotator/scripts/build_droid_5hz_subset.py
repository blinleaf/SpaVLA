#!/usr/bin/env python3
"""Build a self-contained 5 Hz LeRobot subset from DROID's original 15 Hz data.

The subset is driven by a visual ``object_list.json``.  Source DROID episode
indices are sorted and deterministically remapped to the contiguous interval
``[0, N)``.  The mapping is written into ``meta/source_episode_map.jsonl`` and
is also embedded in the re-keyed object list and candidate seed manifest.

Frame contract
--------------

For a source trajectory with states ``s`` the retained observations are
``s[::3][:-1]``.  The final selected observation is dropped because it has no
next selected state from which to construct a delta-EEF action.  Therefore
subset frame ``i`` always maps to source RGB/GT-depth frame ``3*i``.

The builder is resumable.  Every parquet and video is written through a
same-directory temporary file and atomically renamed.  A destination whose
build plan does not match the requested source/object-list/factor is rejected
instead of being silently mixed with another conversion.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Iterable, Mapping, Sequence

import av
import numpy as np
import pandas as pd

from annotator.scripts.downsample_droid import compute_delta_eef


DEFAULT_SOURCE = Path(
    "data/droid_1.0.0_lerobot"
)
DEFAULT_OBJECT_LIST = Path(
    "data/droid_object_list_8007ep_20260829/object_list.json"
)
DEFAULT_CANDIDATE_MANIFEST = Path(
    "outputs/droid_backprojectable_dual_depth_20260828/"
    "droid_backprojectable_manifest.jsonl"
)
DEFAULT_DESTINATION = Path(
    "data/droid_object_list_8007ep_5hz_20260903"
)
CAMERAS = (
    "observation.images.exterior_image_1_left",
    "observation.images.exterior_image_2_left",
    "observation.images.wrist_image_left",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def _atomic_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        for row in rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            )
        temporary = Path(stream.name)
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_subset_length(source_length: int, factor: int = 3) -> int:
    """Length of ``source[::factor][:-1]``."""

    source_length = int(source_length)
    factor = int(factor)
    if source_length < 1 or factor < 1:
        raise ValueError("source_length and factor must be positive")
    return max(0, (source_length - 1) // factor)


def retained_source_frame_indices(
    source_length: int,
    factor: int = 3,
) -> np.ndarray:
    """Exact source indices retained by the observation/action contract."""

    length = expected_subset_length(source_length, factor)
    return np.arange(length, dtype=np.int64) * int(factor)


def remap_reference_frames(
    source_indices: Sequence[int],
    *,
    source_length: int,
    factor: int,
) -> list[int]:
    """Map source keyframes onto the nearest retained 5 Hz observation."""

    retained = retained_source_frame_indices(source_length, factor)
    if not len(retained):
        return []
    output = []
    for raw in source_indices:
        value = int(raw)
        nearest = int(np.argmin(np.abs(retained - value)))
        output.append(nearest)
    return sorted(set(output))


def _read_jsonl_index(path: Path, key: str) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            index = int(row[key])
            if index in rows:
                raise ValueError(f"duplicate {key}={index} at {path}:{line_number}")
            rows[index] = row
    return rows


def _video_path(root: Path, camera: str, episode_index: int) -> Path:
    return (
        root
        / "videos"
        / f"chunk-{episode_index // 1000:03d}"
        / camera
        / f"episode_{episode_index:06d}.mp4"
    )


def _parquet_path(root: Path, episode_index: int) -> Path:
    return (
        root
        / "data"
        / f"chunk-{episode_index // 1000:03d}"
        / f"episode_{episode_index:06d}.parquet"
    )


def _video_frame_count(path: Path) -> int:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        count = int(stream.frames or 0)
    return count


def _numeric_moments(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for key in (
        "observation.state",
        "action",
        "timestamp",
        "frame_index",
        "episode_index",
        "index",
        "task_index",
        "source_episode_index",
        "source_frame_index",
    ):
        if key not in frame:
            continue
        if key in {"observation.state", "action"}:
            values = np.stack(frame[key].values).astype(np.float64)
        else:
            values = np.asarray(frame[key].values, dtype=np.float64).reshape(-1, 1)
        result[key] = {
            "count": int(len(values)),
            "sum": values.sum(axis=0).tolist(),
            "sum_sq": np.square(values).sum(axis=0).tolist(),
            "min": values.min(axis=0).tolist(),
            "max": values.max(axis=0).tolist(),
        }
    return result


def downsample_parquet_frame(
    raw: pd.DataFrame,
    spec: "EpisodeBuildSpec",
    *,
    factor: int,
) -> pd.DataFrame:
    """Apply the observation/action/index contract to one source parquet."""

    if len(raw) != spec.source_length:
        raise ValueError(
            f"source parquet length {len(raw)} != {spec.source_length}"
        )
    retained = retained_source_frame_indices(spec.source_length, factor)
    sampled_with_terminal = raw.iloc[::factor].reset_index(drop=True)
    states = np.stack(
        sampled_with_terminal["observation.state"].values
    ).astype(np.float64)
    actions = compute_delta_eef(states)
    frame = sampled_with_terminal.iloc[:-1].copy().reset_index(drop=True)
    if len(frame) != spec.output_length or len(retained) != len(frame):
        raise AssertionError("internal downsample length mismatch")
    frame["action"] = [actions[index] for index in range(len(frame))]
    frame["frame_index"] = np.arange(len(frame), dtype=np.int64)
    frame["episode_index"] = np.full(
        len(frame), spec.episode_index, dtype=np.int64
    )
    frame["index"] = np.arange(
        spec.global_offset,
        spec.global_offset + len(frame),
        dtype=np.int64,
    )
    frame["task_index"] = np.full(
        len(frame), spec.task_index, dtype=np.int64
    )
    # Keep the provenance in every row as well as the compact episode mapping.
    # This makes accidental reindexing detectable without relying on filenames
    # or a positional join against another dataset.
    frame["source_episode_index"] = np.full(
        len(frame), spec.source_episode_index, dtype=np.int64
    )
    frame["source_frame_index"] = retained.astype(np.int64)
    return frame


@dataclass(frozen=True)
class EpisodeBuildSpec:
    episode_index: int
    source_episode_index: int
    source_length: int
    output_length: int
    global_offset: int
    task_index: int
    source_task_index: int
    expected_source_video_sizes: dict[str, int]


def _output_is_complete(
    destination: Path,
    spec: EpisodeBuildSpec,
) -> bool:
    parquet = _parquet_path(destination, spec.episode_index)
    if not parquet.is_file():
        return False
    try:
        frame = pd.read_parquet(parquet)
        if len(frame) != spec.output_length:
            return False
        if not np.all(np.asarray(frame["episode_index"]) == spec.episode_index):
            return False
        if not np.array_equal(
            np.asarray(frame["frame_index"]),
            np.arange(spec.output_length),
        ):
            return False
        for camera in CAMERAS:
            video = _video_path(destination, camera, spec.episode_index)
            if not video.is_file() or _video_frame_count(video) != spec.output_length:
                return False
    except Exception:
        return False
    return True


def _transcode_video(
    source: Path,
    destination: Path,
    *,
    factor: int,
    target_fps: float,
    output_frames: int,
    preset: str,
    crf: int,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.stem}.{os.getpid()}.tmp.mp4"
    )
    try:
        command = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-vf",
            (
                f"select='not(mod(n,{factor}))',"
                f"trim=end_frame={output_frames},"
                f"setpts=N/({target_fps:g}*TB)"
            ),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-r",
            f"{target_fps:g}",
            "-vsync",
            "cfr",
            str(temporary),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)
        if _video_frame_count(temporary) != output_frames:
            raise ValueError(
                f"transcoded frame count mismatch: {temporary}"
            )
        temporary.replace(destination)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _build_episode(
    payload: tuple[
        EpisodeBuildSpec,
        str,
        str,
        int,
        float,
        str,
        int,
    ]
) -> dict[str, Any]:
    spec, source_value, destination_value, factor, target_fps, preset, crf = payload
    source = Path(source_value)
    destination = Path(destination_value)
    started = time.perf_counter()
    try:
        if _output_is_complete(destination, spec):
            frame = pd.read_parquet(_parquet_path(destination, spec.episode_index))
            status = "resumed"
        else:
            source_parquet = _parquet_path(source, spec.source_episode_index)
            if not source_parquet.is_file():
                raise FileNotFoundError(f"missing source parquet: {source_parquet}")
            raw = pd.read_parquet(source_parquet)
            frame = downsample_parquet_frame(raw, spec, factor=factor)

            destination_parquet = _parquet_path(
                destination, spec.episode_index
            )
            destination_parquet.parent.mkdir(parents=True, exist_ok=True)
            temporary_parquet = destination_parquet.with_name(
                f".{destination_parquet.name}.{os.getpid()}.tmp.parquet"
            )
            try:
                frame.to_parquet(temporary_parquet, index=False)
                temporary_parquet.replace(destination_parquet)
            finally:
                try:
                    temporary_parquet.unlink()
                except FileNotFoundError:
                    pass

            for camera in CAMERAS:
                source_video = _video_path(
                    source, camera, spec.source_episode_index
                )
                expected_size = int(
                    spec.expected_source_video_sizes.get(camera, -1)
                )
                if not source_video.is_file():
                    raise FileNotFoundError(
                        f"missing source video: {source_video}"
                    )
                if expected_size >= 0 and source_video.stat().st_size != expected_size:
                    raise ValueError(
                        "source video fingerprint mismatch: "
                        f"{source_video} expected={expected_size} "
                        f"actual={source_video.stat().st_size}"
                    )
                target_video = _video_path(
                    destination, camera, spec.episode_index
                )
                if (
                    not target_video.is_file()
                    or _video_frame_count(target_video) != spec.output_length
                ):
                    _transcode_video(
                        source_video,
                        target_video,
                        factor=factor,
                        target_fps=target_fps,
                        output_frames=spec.output_length,
                        preset=preset,
                        crf=crf,
                    )
            status = "built"

        return {
            "episode_index": spec.episode_index,
            "source_episode_index": spec.source_episode_index,
            "status": status,
            "output_length": spec.output_length,
            "video_file_sizes": {
                camera: _video_path(
                    destination, camera, spec.episode_index
                ).stat().st_size
                for camera in CAMERAS
            },
            "moments": _numeric_moments(frame),
            "elapsed_seconds": time.perf_counter() - started,
            "error": None,
        }
    except Exception as exc:
        return {
            "episode_index": spec.episode_index,
            "source_episode_index": spec.source_episode_index,
            "status": "failed",
            "output_length": spec.output_length,
            "video_file_sizes": {},
            "moments": {},
            "elapsed_seconds": time.perf_counter() - started,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _merge_moments(
    results: Sequence[Mapping[str, Any]],
    source_stats: Mapping[str, Any],
) -> dict[str, Any]:
    stats = {
        camera: deepcopy(source_stats[camera])
        for camera in CAMERAS
        if camera in source_stats
    }
    keys = sorted({
        key for result in results for key in result.get("moments", {})
    })
    for key in keys:
        records = [
            result["moments"][key]
            for result in results
            if key in result.get("moments", {})
        ]
        count = sum(int(record["count"]) for record in records)
        total = np.sum(
            [np.asarray(record["sum"], dtype=np.float64) for record in records],
            axis=0,
        )
        total_sq = np.sum(
            [np.asarray(record["sum_sq"], dtype=np.float64) for record in records],
            axis=0,
        )
        minimum = np.min(
            [np.asarray(record["min"], dtype=np.float64) for record in records],
            axis=0,
        )
        maximum = np.max(
            [np.asarray(record["max"], dtype=np.float64) for record in records],
            axis=0,
        )
        mean = total / max(count, 1)
        variance = np.maximum(total_sq / max(count, 1) - np.square(mean), 0.0)
        stats[key] = {
            "mean": mean.tolist(),
            "std": np.sqrt(variance).tolist(),
            "max": maximum.tolist(),
            "min": minimum.tolist(),
        }
    stats["_provenance"] = {
        "numeric_features": "exact_over_all_subset_parquets",
        "image_features": "copied_from_original_15fps_droid_stats",
    }
    return stats


def _normalise_video_sizes(entry: Mapping[str, Any]) -> dict[str, int]:
    values = entry.get("video_file_sizes") or {}
    aliases = {
        CAMERAS[0]: "exterior_1",
        CAMERAS[1]: "exterior_2",
        CAMERAS[2]: "wrist",
    }
    return {
        camera: int(values.get(alias, -1))
        for camera, alias in aliases.items()
    }


def _load_plan(args: argparse.Namespace) -> tuple[
    list[EpisodeBuildSpec],
    dict[int, dict[str, Any]],
    dict[int, dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    source_info = json.loads(
        (args.source / "meta" / "info.json").read_text(encoding="utf-8")
    )
    source_fps = float(source_info.get("fps", 0.0))
    factor_float = source_fps / float(args.target_fps)
    factor = int(round(factor_float))
    if not math.isclose(factor_float, factor) or factor < 1:
        raise ValueError(
            f"source fps {source_fps} is not an integer multiple of "
            f"target fps {args.target_fps}"
        )
    if factor != args.factor:
        raise ValueError(
            f"requested factor {args.factor} disagrees with fps ratio {factor}"
        )

    object_list = json.loads(args.object_list.read_text(encoding="utf-8"))
    source_episodes = _read_jsonl_index(
        args.source / "meta" / "episodes.jsonl", "episode_index"
    )
    candidate_rows = _read_jsonl_index(
        args.candidate_manifest, "episode_index"
    )

    object_entries: dict[int, dict[str, Any]] = {}
    for key, raw in object_list.items():
        episode_index = int(raw.get("episode_index", str(key).rsplit("_", 1)[-1]))
        if key != f"episode_{episode_index:06d}":
            raise ValueError(f"object-list key/index mismatch: {key}")
        if episode_index in object_entries:
            raise ValueError(f"duplicate object-list episode {episode_index}")
        object_entries[episode_index] = dict(raw)
    source_ids = sorted(object_entries)
    if not source_ids:
        raise ValueError("object list is empty")
    missing_source = sorted(set(source_ids) - set(source_episodes))
    missing_candidates = sorted(set(source_ids) - set(candidate_rows))
    if missing_source or missing_candidates:
        raise ValueError(
            f"object list identity mismatch: missing_source={missing_source[:10]} "
            f"missing_candidates={missing_candidates[:10]}"
        )

    task_to_index: dict[str, int] = {}
    tasks: list[dict[str, Any]] = []
    mappings: list[dict[str, Any]] = []
    specs: list[EpisodeBuildSpec] = []
    offset = 0
    for new_index, source_index in enumerate(source_ids):
        entry = object_entries[source_index]
        source_episode = source_episodes[source_index]
        source_length = int(source_episode["length"])
        if int(entry.get("num_frames", source_length)) != source_length:
            raise ValueError(
                f"object-list/source length mismatch for episode {source_index}"
            )
        output_length = expected_subset_length(source_length, factor)
        if output_length < 1:
            raise ValueError(f"episode {source_index} becomes empty at 5 Hz")
        task = str(entry.get("task_instruction") or "").strip()
        if not task:
            raise ValueError(f"episode {source_index} has no object-list instruction")
        if task not in task_to_index:
            task_to_index[task] = len(tasks)
            tasks.append({"task_index": len(tasks), "task": task})
        task_index = task_to_index[task]
        source_task_index = int(entry.get("task_index", -1))
        spec = EpisodeBuildSpec(
            episode_index=new_index,
            source_episode_index=source_index,
            source_length=source_length,
            output_length=output_length,
            global_offset=offset,
            task_index=task_index,
            source_task_index=source_task_index,
            expected_source_video_sizes=_normalise_video_sizes(entry),
        )
        specs.append(spec)
        mappings.append({
            "episode_index": new_index,
            "source_episode_index": source_index,
            "source_episode_key": f"episode_{source_index:06d}",
            "source_episode_chunk": source_index // 1000,
            "source_length_15fps": source_length,
            "length_5fps": output_length,
            "source_frame_stride": factor,
            "source_frame_phase": 0,
            "drop_final_selected_frame": True,
            "task_index": task_index,
            "source_task_index": source_task_index,
        })
        offset += output_length
    return specs, object_entries, candidate_rows, tasks, mappings


def _write_metadata(
    args: argparse.Namespace,
    specs: Sequence[EpisodeBuildSpec],
    object_entries: Mapping[int, Mapping[str, Any]],
    candidate_rows: Mapping[int, Mapping[str, Any]],
    tasks: Sequence[Mapping[str, Any]],
    mappings: Sequence[Mapping[str, Any]],
    results: Sequence[Mapping[str, Any]],
) -> None:
    meta = args.destination / "meta"
    result_by_index = {int(row["episode_index"]): row for row in results}
    source_info = json.loads(
        (args.source / "meta" / "info.json").read_text(encoding="utf-8")
    )
    source_stats = json.loads(
        (args.source / "meta" / "stats.json").read_text(encoding="utf-8")
    )

    episodes = []
    rekeyed_objects: dict[str, dict[str, Any]] = {}
    candidate_seed = []
    for spec in specs:
        source_entry = deepcopy(object_entries[spec.source_episode_index])
        result = result_by_index[spec.episode_index]
        mapping = mappings[spec.episode_index]
        task = str(source_entry["task_instruction"]).strip()
        episodes.append({
            "episode_index": spec.episode_index,
            "tasks": [task],
            "length": spec.output_length,
            "source_episode_index": spec.source_episode_index,
        })

        source_reference_frames = list(source_entry.get("frame_indices") or ())
        source_entry.update({
            "episode_index": spec.episode_index,
            "episode_key": f"episode_{spec.episode_index:06d}",
            "episode_chunk": spec.episode_index // 1000,
            "episode_length": spec.output_length,
            "num_frames": spec.output_length,
            "task_index": spec.task_index,
            "data_path": (
                f"data/chunk-{spec.episode_index // 1000:03d}/"
                f"episode_{spec.episode_index:06d}.parquet"
            ),
            "video_paths": {
                "exterior_1": str(
                    _video_path(Path("."), CAMERAS[0], spec.episode_index)
                ).lstrip("./"),
                "exterior_2": str(
                    _video_path(Path("."), CAMERAS[1], spec.episode_index)
                ).lstrip("./"),
                "wrist": str(
                    _video_path(Path("."), CAMERAS[2], spec.episode_index)
                ).lstrip("./"),
            },
            "video_file_sizes": {
                "exterior_1": result["video_file_sizes"][CAMERAS[0]],
                "exterior_2": result["video_file_sizes"][CAMERAS[1]],
                "wrist": result["video_file_sizes"][CAMERAS[2]],
            },
            "frame_indices": remap_reference_frames(
                source_reference_frames,
                source_length=spec.source_length,
                factor=args.factor,
            ),
            "frame_timestamps_sec": [
                round(index / args.target_fps, 6)
                for index in remap_reference_frames(
                    source_reference_frames,
                    source_length=spec.source_length,
                    factor=args.factor,
                )
            ],
            "source_episode_index": spec.source_episode_index,
            "source_15fps": {
                "episode_index": spec.source_episode_index,
                "episode_length": spec.source_length,
                "frame_indices": source_reference_frames,
                "task_index": spec.source_task_index,
                "video_file_sizes": deepcopy(
                    object_entries[spec.source_episode_index].get(
                        "video_file_sizes"
                    ) or {}
                ),
            },
            "downsample_contract": {
                "source_fps": 15.0,
                "annotation_fps": float(args.target_fps),
                "source_frame_stride": int(args.factor),
                "source_frame_phase": 0,
                "drop_final_selected_frame": True,
                "frame_mapping": f"source_frame={args.factor}*frame_index",
            },
        })
        rekeyed_objects[f"episode_{spec.episode_index:06d}"] = source_entry

        candidate = deepcopy(candidate_rows[spec.source_episode_index])
        previous_validation = candidate.pop("extrinsic_validation", None)
        candidate.update({
            "episode_index": spec.episode_index,
            "source_episode_index": spec.source_episode_index,
            "annotation_num_frames": spec.output_length,
            "instruction": task,
            "instructions": list(dict.fromkeys([
                task,
                *(candidate.get("instructions") or ()),
            ])),
            "downsample_contract": {
                "source_fps": 15.0,
                "annotation_fps": float(args.target_fps),
                "source_frame_stride": int(args.factor),
                "source_frame_phase": 0,
                "drop_final_selected_frame": True,
            },
            "eligible": False,
            "candidate_status": "pending_5hz_dual_view_depth_revalidation",
            "calibration_tier": "pending_5hz_dual_view_depth_revalidation",
            "rejection_reasons": ["pending_5hz_dual_view_depth_revalidation"],
            "source_7_5fps_extrinsic_validation": previous_validation,
            "object_list": {
                "status": "available",
                "interaction_object": source_entry.get("interaction_object"),
                "interaction_object_matched": source_entry.get(
                    "interaction_object_matched"
                ),
                "prompt_version": source_entry.get("prompt_version"),
            },
        })
        candidate_seed.append(candidate)

    info = deepcopy(source_info)
    total_frames = sum(spec.output_length for spec in specs)
    info.update({
        "total_episodes": len(specs),
        "total_frames": total_frames,
        "total_tasks": len(tasks),
        "total_videos": len(specs) * len(CAMERAS),
        "total_chunks": math.ceil(len(specs) / int(info.get("chunks_size", 1000))),
        "fps": float(args.target_fps),
        "splits": {"train": f"0:{len(specs)}"},
        "source_dataset": str(args.source.resolve()),
        "source_fps": 15.0,
        "source_frame_stride": int(args.factor),
        "source_frame_phase": 0,
        "drop_final_selected_frame": True,
        "episode_index_semantics": "contiguous_subset_index",
        "source_episode_mapping": "meta/source_episode_map.jsonl",
        "object_list_path": "meta/object_list.json",
        "candidate_seed_manifest": "meta/droid_candidate_seed_manifest.jsonl",
    })
    for camera in CAMERAS:
        feature_info = info["features"][camera].setdefault("info", {})
        feature_info["video.fps"] = float(args.target_fps)
        feature_info["video.codec"] = "h264"
        feature_info["video.pix_fmt"] = "yuv420p"
    info["features"]["action"]["names"] = {
        "motors": [
            "dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"
        ]
    }
    for key in ("source_episode_index", "source_frame_index"):
        info["features"][key] = {
            "dtype": "int64",
            "shape": [1],
            "names": None,
        }

    _atomic_json(meta / "info.json", info)
    _atomic_jsonl(meta / "tasks.jsonl", tasks)
    _atomic_jsonl(meta / "episodes.jsonl", episodes)
    _atomic_jsonl(meta / "source_episode_map.jsonl", mappings)
    _atomic_json(meta / "object_list.json", rekeyed_objects)
    _atomic_jsonl(meta / "droid_candidate_seed_manifest.jsonl", candidate_seed)
    _atomic_json(
        meta / "success_episodes.json",
        {
            "description": "All episodes in the 8007-object-list 5 Hz DROID subset originate from the verified success cohort.",
            "total_success": len(specs),
            "total_episodes": len(specs),
            "episode_indices": list(range(len(specs))),
        },
    )
    _atomic_json(meta / "dropped_episodes.json", [])
    _atomic_json(meta / "stats.json", _merge_moments(results, source_stats))


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    specs, objects, candidates, tasks, mappings = _load_plan(args)
    args.destination.mkdir(parents=True, exist_ok=True)
    plan = {
        "schema_version": 1,
        "source": str(args.source.resolve()),
        "source_info_sha256": _sha256(args.source / "meta" / "info.json"),
        "object_list": str(args.object_list.resolve()),
        "object_list_sha256": _sha256(args.object_list),
        "candidate_manifest": str(args.candidate_manifest.resolve()),
        "candidate_manifest_sha256": _sha256(args.candidate_manifest),
        "target_fps": float(args.target_fps),
        "factor": int(args.factor),
        "episode_count": len(specs),
        "episode_mapping_sha256": hashlib.sha256(
            json.dumps(mappings, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    plan_path = args.destination / "meta" / "build_plan.json"
    if plan_path.is_file():
        previous = json.loads(plan_path.read_text(encoding="utf-8"))
        comparable = {key: previous.get(key) for key in plan}
        if comparable != plan:
            raise ValueError(
                f"destination contains a different build plan: {plan_path}"
            )
    else:
        _atomic_json(plan_path, {**plan, "created_at": _utc_now()})

    work = [
        (
            spec,
            str(args.source),
            str(args.destination),
            int(args.factor),
            float(args.target_fps),
            str(args.ffmpeg_preset),
            int(args.crf),
        )
        for spec in specs
    ]
    results = []
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for completed, result in enumerate(
            executor.map(_build_episode, work, chunksize=args.chunksize),
            start=1,
        ):
            results.append(result)
            if result["error"]:
                failures.append(result)
                print(
                    f"ERROR source_ep={result['source_episode_index']} "
                    f"subset_ep={result['episode_index']}: {result['error']}",
                    flush=True,
                )
            if completed % args.progress_every == 0 or completed == len(work):
                elapsed = time.perf_counter() - started
                progress = {
                    "status": "running" if completed < len(work) else "processed",
                    "updated_at": _utc_now(),
                    "completed": completed,
                    "total": len(work),
                    "failed": len(failures),
                    "elapsed_seconds": elapsed,
                    "episodes_per_second": completed / max(elapsed, 1e-9),
                }
                _atomic_json(
                    args.destination / "meta" / "build_progress.json",
                    progress,
                )
                print(
                    f"[{completed}/{len(work)}] failed={len(failures)} "
                    f"rate={progress['episodes_per_second']:.2f} ep/s",
                    flush=True,
                )
    if failures:
        _atomic_jsonl(
            args.destination / "meta" / "build_failures.jsonl", failures
        )
        raise RuntimeError(f"{len(failures)} episodes failed; rerun to resume")

    results.sort(key=lambda row: int(row["episode_index"]))
    _write_metadata(
        args, specs, objects, candidates, tasks, mappings, results
    )
    elapsed = time.perf_counter() - started
    summary = {
        **plan,
        "status": "complete",
        "completed_at": _utc_now(),
        "total_frames": sum(spec.output_length for spec in specs),
        "source_frames": sum(spec.source_length for spec in specs),
        "built": sum(row["status"] == "built" for row in results),
        "resumed": sum(row["status"] == "resumed" for row in results),
        "failed": 0,
        "elapsed_seconds": elapsed,
        "episodes_per_second": len(specs) / max(elapsed, 1e-9),
        "output_bytes": sum(
            sum(int(value) for value in row["video_file_sizes"].values())
            for row in results
        ) + sum(
            _parquet_path(args.destination, spec.episode_index).stat().st_size
            for spec in specs
        ),
        "artifacts": {
            "info": "meta/info.json",
            "episodes": "meta/episodes.jsonl",
            "tasks": "meta/tasks.jsonl",
            "stats": "meta/stats.json",
            "source_episode_map": "meta/source_episode_map.jsonl",
            "object_list": "meta/object_list.json",
            "candidate_seed_manifest": "meta/droid_candidate_seed_manifest.jsonl",
        },
    }
    _atomic_json(args.destination / "meta" / "build_summary.json", summary)
    _atomic_json(
        args.destination / "meta" / "build_progress.json",
        {
            "status": "complete",
            "updated_at": _utc_now(),
            "completed": len(specs),
            "total": len(specs),
            "failed": 0,
            "elapsed_seconds": elapsed,
            "episodes_per_second": summary["episodes_per_second"],
        },
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--object-list", type=Path, default=DEFAULT_OBJECT_LIST)
    parser.add_argument(
        "--candidate-manifest", type=Path, default=DEFAULT_CANDIDATE_MANIFEST
    )
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--target-fps", type=float, default=5.0)
    parser.add_argument("--factor", type=int, default=3)
    parser.add_argument(
        "--workers", type=int, default=min(24, os.cpu_count() or 1)
    )
    parser.add_argument("--chunksize", type=int, default=1)
    parser.add_argument("--ffmpeg-preset", default="veryfast")
    parser.add_argument("--crf", type=int, default=23)
    parser.add_argument("--progress-every", type=int, default=50)
    args = parser.parse_args(argv)
    for path in (args.source, args.object_list, args.candidate_manifest):
        if not path.exists():
            parser.error(f"required input does not exist: {path}")
    if args.target_fps <= 0 or args.factor < 1:
        parser.error("--target-fps and --factor must be positive")
    if args.workers < 1 or args.chunksize < 1 or args.progress_every < 1:
        parser.error("worker/progress values must be positive")
    if not 0 <= args.crf <= 51:
        parser.error("--crf must be in [0, 51]")
    return args


def main(argv: list[str] | None = None) -> int:
    summary = run(parse_args(argv))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
