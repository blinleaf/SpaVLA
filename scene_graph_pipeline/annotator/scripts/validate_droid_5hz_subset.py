#!/usr/bin/env python3
"""Validate the 8,007-episode DROID 15 Hz -> 5 Hz identity contract.

This is deliberately independent of the scene-graph loader. It verifies every
parquet and video and then decodes a deterministic cross-camera sample to make
sure the transcoded image at subset frame ``i`` really came from source frame
``3*i``. A dataset is publishable only when ``success`` is true.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import tempfile
from typing import Any, Iterable, Mapping

import av
import numpy as np
import pandas as pd

from annotator.scripts.build_droid_5hz_subset import (
    CAMERAS,
    DEFAULT_DESTINATION,
    DEFAULT_SOURCE,
    _parquet_path,
    _video_frame_count,
    _video_path,
    compute_delta_eef,
    expected_subset_length,
    retained_source_frame_indices,
)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def _same_vectors(first: Iterable[Any], second: Iterable[Any]) -> bool:
    one = np.stack(list(first)).astype(np.float64)
    two = np.stack(list(second)).astype(np.float64)
    return one.shape == two.shape and bool(np.allclose(
        one, two, rtol=1e-6, atol=1e-7, equal_nan=False
    ))


def _decode_indices(path: Path, indices: set[int]) -> dict[int, np.ndarray]:
    output: dict[int, np.ndarray] = {}
    if not indices:
        return output
    maximum = max(indices)
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in indices:
                output[index] = frame.to_ndarray(format="rgb24")
            if index >= maximum:
                break
    return output


def validate(args: argparse.Namespace) -> dict[str, Any]:
    dataset = args.dataset.resolve()
    source = args.source.resolve()
    info = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))
    mappings = _jsonl(dataset / "meta/source_episode_map.jsonl")
    episodes = _jsonl(dataset / "meta/episodes.jsonl")
    candidates = _jsonl(dataset / "meta/droid_candidate_seed_manifest.jsonl")
    objects = json.loads(
        (dataset / "meta/object_list.json").read_text(encoding="utf-8")
    )
    errors: list[str] = []
    warnings: list[str] = []
    count = int(info.get("total_episodes", -1))
    if not (
        count == len(mappings) == len(episodes) == len(candidates) == len(objects)
    ):
        errors.append("metadata_episode_count_mismatch")
    if float(info.get("fps", -1)) != 5.0:
        errors.append("dataset_fps_is_not_5hz")
    if int(info.get("source_frame_stride", -1)) != 3:
        errors.append("dataset_source_frame_stride_is_not_3")

    total_frames = 0
    for expected_index, mapping in enumerate(mappings):
        subset_index = int(mapping.get("episode_index", -1))
        source_index = int(mapping.get("source_episode_index", -1))
        if subset_index != expected_index:
            errors.append(f"episode_{expected_index}:noncontiguous_subset_identity")
            continue
        source_length = int(mapping["source_length_15fps"])
        expected_length = expected_subset_length(source_length, 3)
        if int(mapping["length_5fps"]) != expected_length:
            errors.append(f"episode_{subset_index}:mapping_length_mismatch")
        object_row = objects.get(f"episode_{subset_index:06d}") or {}
        candidate = candidates[expected_index]
        episode = episodes[expected_index]
        identity_values = {
            int(object_row.get("source_episode_index", -1)),
            int(candidate.get("source_episode_index", -1)),
            int(episode.get("source_episode_index", -1)),
            source_index,
        }
        if identity_values != {source_index}:
            errors.append(f"episode_{subset_index}:metadata_source_identity_mismatch")

        output_path = _parquet_path(dataset, subset_index)
        source_path = _parquet_path(source, source_index)
        if not output_path.is_file() or not source_path.is_file():
            errors.append(f"episode_{subset_index}:missing_parquet")
            continue
        output = pd.read_parquet(output_path)
        original = pd.read_parquet(source_path)
        retained = retained_source_frame_indices(len(original), 3)
        selected = original.iloc[retained]
        if len(output) != expected_length or len(retained) != expected_length:
            errors.append(f"episode_{subset_index}:parquet_length_mismatch")
            continue
        total_frames += len(output)
        if output["source_episode_index"].tolist() != [source_index] * len(output):
            errors.append(f"episode_{subset_index}:row_source_episode_mismatch")
        if not np.array_equal(output["source_frame_index"].to_numpy(), retained):
            errors.append(f"episode_{subset_index}:row_source_frame_mismatch")
        if not _same_vectors(
            output["observation.state"].values,
            selected["observation.state"].values,
        ):
            errors.append(f"episode_{subset_index}:state_mapping_mismatch")
        if not np.allclose(
            output["timestamp"].to_numpy(dtype=np.float64),
            selected["timestamp"].to_numpy(dtype=np.float64),
            rtol=1e-6,
            atol=1e-7,
        ):
            errors.append(f"episode_{subset_index}:timestamp_mapping_mismatch")
        sampled_states = np.stack(original.iloc[::3]["observation.state"].values)
        expected_actions = compute_delta_eef(sampled_states)
        if not _same_vectors(output["action"].values, expected_actions):
            errors.append(f"episode_{subset_index}:recomputed_action_mismatch")
        for camera in CAMERAS:
            path = _video_path(dataset, camera, subset_index)
            if not path.is_file():
                errors.append(f"episode_{subset_index}:{camera}:missing_video")
            elif _video_frame_count(path) != expected_length:
                errors.append(f"episode_{subset_index}:{camera}:video_length_mismatch")
        if len(errors) >= args.maximum_errors:
            break

    if total_frames != int(info.get("total_frames", -1)):
        errors.append("metadata_total_frames_mismatch")

    # Deterministic decoded-pixel audit across the full identity range and all
    # cameras. H.264 is lossy, so use a conservative MAE ceiling and separately
    # report how often neighbouring source frames were visually distinguishable.
    sample_count = min(max(args.video_sample_episodes, 0), len(mappings))
    rng = random.Random(args.seed)
    sample_ids = sorted(rng.sample(range(len(mappings)), sample_count))
    pixel_rows: list[dict[str, Any]] = []
    discriminative = 0
    exact_nearest = 0
    for subset_index in sample_ids:
        mapping = mappings[subset_index]
        source_index = int(mapping["source_episode_index"])
        length = int(mapping["length_5fps"])
        output_indices = sorted(set(
            int(round(value)) for value in np.linspace(
                0, max(length - 1, 0), min(args.frames_per_video, length)
            )
        ))
        source_indices = {3 * index for index in output_indices}
        neighbour_indices = {
            value + delta for value in source_indices for delta in (-1, 1)
            if 0 <= value + delta < int(mapping["source_length_15fps"])
        }
        for camera in CAMERAS:
            source_frames = _decode_indices(
                _video_path(source, camera, source_index),
                source_indices | neighbour_indices,
            )
            output_frames = _decode_indices(
                _video_path(dataset, camera, subset_index), set(output_indices)
            )
            for output_index in output_indices:
                source_frame = 3 * output_index
                if source_frame not in source_frames or output_index not in output_frames:
                    errors.append(
                        f"episode_{subset_index}:{camera}:sample_decode_missing"
                    )
                    continue
                converted = output_frames[output_index].astype(np.float32)
                expected = source_frames[source_frame].astype(np.float32)
                expected_mae = float(np.mean(np.abs(converted - expected)))
                alternatives = [
                    float(np.mean(np.abs(
                        converted - source_frames[source_frame + delta].astype(np.float32)
                    )))
                    for delta in (-1, 1)
                    if source_frame + delta in source_frames
                ]
                if expected_mae > args.maximum_pixel_mae:
                    errors.append(
                        f"episode_{subset_index}:{camera}:pixel_mapping_mae="
                        f"{expected_mae:.3f}"
                    )
                margin = (min(alternatives) - expected_mae) if alternatives else 0.0
                if alternatives and max(alternatives) - min(alternatives) > 0.05:
                    discriminative += 1
                    exact_nearest += int(margin >= -0.02)
                pixel_rows.append({
                    "episode_index": subset_index,
                    "source_episode_index": source_index,
                    "camera": camera,
                    "frame_index_5hz": output_index,
                    "source_frame_index_15hz": source_frame,
                    "expected_frame_mae": round(expected_mae, 4),
                    "nearest_neighbour_margin": round(margin, 4),
                })
    if discriminative and exact_nearest / discriminative < 0.95:
        errors.append("decoded_video_source_frame_identity_rate_below_95pct")
    if not discriminative and sample_count:
        warnings.append("decoded_video_sample_not_temporally_discriminative")

    errors = list(dict.fromkeys(errors))
    report = {
        "success": not errors,
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset),
        "source": str(source),
        "episodes_expected": count,
        "episodes_validated": min(len(mappings), count),
        "total_frames_validated": total_frames,
        "parquet_policy": "all_rows_exact_source_state_timestamp_and_recomputed_action",
        "video_policy": "all_frame_counts_plus_deterministic_decoded_pixel_sample",
        "video_sample_episode_indices": sample_ids,
        "video_sample_rows": len(pixel_rows),
        "video_sample_expected_mae_p50": (
            round(float(np.median([
                row["expected_frame_mae"] for row in pixel_rows
            ])), 4) if pixel_rows else None
        ),
        "temporally_discriminative_rows": discriminative,
        "expected_source_frame_nearest_rows": exact_nearest,
        "expected_source_frame_nearest_rate": (
            round(exact_nearest / discriminative, 6) if discriminative else None
        ),
        "errors": errors,
        "warnings": warnings,
    }
    _atomic_json(args.output or dataset / "meta/validation_report.json", report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--video-sample-episodes", type=int, default=32)
    parser.add_argument("--frames-per-video", type=int, default=4)
    parser.add_argument("--maximum-pixel-mae", type=float, default=12.0)
    parser.add_argument("--maximum-errors", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260903)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    report = validate(parse_args(argv))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
