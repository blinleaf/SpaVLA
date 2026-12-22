#!/usr/bin/env python3
"""Select DROID episodes with measured dual-view gripper/depth alignment."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq

from annotator.datasets.droid.gt_multiview import (
    gripper_depth_alignment,
    pose6_to_matrix,
    scaled_intrinsic,
)
from annotator.utils.instruction_objects import parse_droid_instruction


DEFAULT_MANIFEST_DIR = Path(
    "outputs/droid_gt_multiview_audit_20260828"
)
DEFAULT_MANIFESTS = (
    DEFAULT_MANIFEST_DIR / "droid_gt_multiview_candidates.jsonl",
    DEFAULT_MANIFEST_DIR / "droid_gt_multiview_geometry_review.jsonl",
)
DEFAULT_DATASET = Path(
    "data/droid_1.0.0_lerobot_7.5fps_v2"
)
FIXED_CAMERAS = ("ext1_cam", "ext2_cam")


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


def _atomic_lines(path: Path, values: Iterable[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        for value in values:
            stream.write(f"{value}\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_success_indices(dataset_dir: Path) -> set[int]:
    path = dataset_dir / "meta" / "success_episodes.json"
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    values = payload.get("episode_indices", ())
    return {int(value) for value in values}


def _load_pool(
    manifests: Sequence[Path],
) -> tuple[list[dict[str, Any]], dict[int, list[str]]]:
    rows: dict[int, dict[str, Any]] = {}
    sources: dict[int, list[str]] = {}
    for path in manifests:
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                episode_index = int(row["episode_index"])
                previous = rows.get(episode_index)
                if previous is not None and previous.get("episode_id") != row.get(
                    "episode_id"
                ):
                    raise ValueError(
                        f"conflicting episode identity for {episode_index}"
                    )
                rows[episode_index] = row
                sources.setdefault(episode_index, []).append(str(path))
    return [rows[index] for index in sorted(rows)], sources


def _static_rejection_reasons(
    row: Mapping[str, Any],
    *,
    success_indices: set[int],
) -> list[str]:
    reasons: list[str] = []
    episode_index = int(row["episode_index"])
    episode_path = str(row.get("episode_path") or "")
    if row.get("outcome") != "success" or "/success/" not in f"/{episode_path}/":
        reasons.append("not_success")
    if episode_index not in success_indices:
        reasons.append("not_in_annotation_dataset_success_index")
    if not str(row.get("instruction") or "").strip():
        reasons.append("missing_language")
    elif parse_droid_instruction(str(row["instruction"])).status == "no_action":
        reasons.append("no_action_language")
    if row.get("episode_id") is None:
        reasons.append("episode_id_unresolved")
    for camera_name in FIXED_CAMERAS:
        camera = row.get("cameras", {}).get(camera_name, {})
        depth_path = camera.get("depth_path")
        if not depth_path or not Path(depth_path).is_file():
            reasons.append(f"{camera_name}:missing_gt_depth")
        if not camera.get("intrinsics_valid") or not camera.get("intrinsics"):
            reasons.append(f"{camera_name}:invalid_intrinsics")
        pose = camera.get("cam_to_base_pose_xyz_euler_xyz")
        if not isinstance(pose, (list, tuple)) or len(pose) != 6:
            reasons.append(f"{camera_name}:missing_cam2base")
    return list(dict.fromkeys(reasons))


def _parquet_path(dataset_dir: Path, episode_index: int) -> Path:
    return (
        dataset_dir
        / "data"
        / f"chunk-{episode_index // 1000:03d}"
        / f"episode_{episode_index:06d}.parquet"
    )


def _frame_mapping(row: Mapping[str, Any]) -> tuple[int, int, float]:
    contract = row.get("downsample_contract") or {}
    stride = int(contract.get("source_frame_stride", 2))
    phase = int(contract.get("source_frame_phase", 0))
    annotation_fps = float(contract.get("annotation_fps", 7.5))
    if stride < 1 or phase < 0 or annotation_fps <= 0:
        raise ValueError("invalid_downsample_contract")
    return stride, phase, annotation_fps


def _audit_one(payload: tuple[dict[str, Any], str, float, float, int]) -> dict[str, Any]:
    row, dataset_value, maximum_error_m, minimum_fraction, minimum_frames = payload
    episode_index = int(row["episode_index"])
    started = time.perf_counter()
    try:
        parquet_path = _parquet_path(Path(dataset_value), episode_index)
        if not parquet_path.is_file():
            raise FileNotFoundError("missing_annotation_parquet")
        table = pq.read_table(parquet_path, columns=["observation.state"])
        states = np.asarray(
            table.column("observation.state").combine_chunks().to_pylist(),
            dtype=np.float64,
        )
        if states.ndim != 2 or states.shape[1] < 3:
            raise ValueError("invalid_observation_state")
        annotation_frames = int(row.get("annotation_num_frames") or len(states))
        if len(states) != annotation_frames:
            raise ValueError("parquet_manifest_length_mismatch")

        depth_stride, depth_phase, annotation_fps = _frame_mapping(row)
        camera_results: dict[str, Any] = {}
        reasons: list[str] = []
        for camera_name in FIXED_CAMERAS:
            camera = row["cameras"][camera_name]
            with np.load(camera["depth_path"], allow_pickle=False) as archive:
                if "depth" not in archive or "timestamps_ns" not in archive:
                    raise ValueError(f"{camera_name}:invalid_depth_archive")
                depth = np.asarray(archive["depth"])
                timestamps = np.asarray(archive["timestamps_ns"])
            if timestamps.shape != (len(depth),):
                raise ValueError(f"{camera_name}:depth_timestamp_length_mismatch")
            if len(timestamps) > 1 and not np.all(np.diff(timestamps) > 0):
                raise ValueError(f"{camera_name}:non_monotonic_depth_timestamps")
            intrinsics = camera["intrinsics"]
            K = scaled_intrinsic(
                intrinsics["camera_matrix"],
                source_size=(
                    int(intrinsics.get("source_width", 1280)),
                    int(intrinsics.get("source_height", 720)),
                ),
                target_size=(int(depth.shape[2]), int(depth.shape[1])),
            )
            cam_to_base = pose6_to_matrix(
                camera["cam_to_base_pose_xyz_euler_xyz"]
            )
            result = gripper_depth_alignment(
                states[:, :3],
                depth,
                K,
                cam_to_base,
                depth_stride=depth_stride,
                depth_phase=depth_phase,
                maximum_depth_error_m=maximum_error_m,
                minimum_inlier_fraction=minimum_fraction,
                minimum_tested_frames=minimum_frames,
            )
            result.update(
                {
                    "serial": camera.get("serial"),
                    "extrinsic_source": camera.get("extrinsic_source"),
                    "extrinsic_metric_type": camera.get("extrinsic_metric_type"),
                    "reported_extrinsic_quality": camera.get(
                        "extrinsic_quality"
                    ),
                }
            )
            camera_results[camera_name] = result
            if not result["passed"]:
                reasons.append(
                    f"{camera_name}:{result.get('failure_reason', 'depth_alignment_failed')}"
                )
        passed = not reasons and all(
            bool(camera_results[name]["passed"]) for name in FIXED_CAMERAS
        )
        return {
            "episode_index": episode_index,
            "episode_id": row.get("episode_id"),
            "episode_path": row.get("episode_path"),
            "outcome": row.get("outcome"),
            "source_episode_index": row.get("source_episode_index"),
            "annotation_fps": annotation_fps,
            "source_frame_stride": depth_stride,
            "source_frame_phase": depth_phase,
            "passed": passed,
            "rejection_reasons": reasons,
            "cameras": camera_results,
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as exc:
        return {
            "episode_index": episode_index,
            "episode_id": row.get("episode_id"),
            "episode_path": row.get("episode_path"),
            "outcome": row.get("outcome"),
            "passed": False,
            "rejection_reasons": [f"audit_exception:{type(exc).__name__}"],
            "audit_error": str(exc),
            "elapsed_seconds": time.perf_counter() - started,
        }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    rows, sources = _load_pool(args.manifests)
    if args.max_episodes is not None:
        rows = rows[: args.max_episodes]
    success_indices = _load_success_indices(args.dataset_dir)
    dataset_info = json.loads(
        (args.dataset_dir / "meta" / "info.json").read_text(encoding="utf-8")
    )
    row_by_index = {int(row["episode_index"]): row for row in rows}

    static_rejected: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for row in rows:
        reasons = _static_rejection_reasons(
            row, success_indices=success_indices
        )
        if reasons:
            static_rejected.append(
                {
                    "episode_index": int(row["episode_index"]),
                    "episode_id": row.get("episode_id"),
                    "episode_path": row.get("episode_path"),
                    "outcome": row.get("outcome"),
                    "passed": False,
                    "rejection_reasons": reasons,
                }
            )
        else:
            audit_rows.append(row)

    work = [
        (
            row,
            str(args.dataset_dir),
            float(args.maximum_depth_error_m),
            float(args.minimum_inlier_fraction),
            int(args.minimum_tested_frames),
        )
        for row in audit_rows
    ]
    if args.workers == 1:
        audited = [_audit_one(item) for item in work]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            audited = list(executor.map(_audit_one, work, chunksize=args.chunksize))
    results = sorted(
        [*static_rejected, *audited], key=lambda item: int(item["episode_index"])
    )

    accepted_results = [row for row in results if row["passed"]]
    rejected_results = [row for row in results if not row["passed"]]
    accepted_manifest: list[dict[str, Any]] = []
    for result in accepted_results:
        episode_index = int(result["episode_index"])
        source_row = dict(row_by_index[episode_index])
        source_row.update(
            {
                "eligible": True,
                "candidate_status": "dual_view_gripper_depth_verified",
                "calibration_tier": "dual_view_gripper_depth_verified",
                "rejection_reasons": [],
                "extrinsic_validation": {
                    "method": "dual_fixed_view_gripper_depth_alignment",
                    "gripper_point": "observation.cartesian_position[:3]",
                    "annotation_to_depth_frame": (
                        f"{result['source_frame_stride']}*i+"
                        f"{result['source_frame_phase']}"
                    ),
                    "source_frame_stride": int(
                        result["source_frame_stride"]
                    ),
                    "source_frame_phase": int(result["source_frame_phase"]),
                    "annotation_fps": float(result["annotation_fps"]),
                    "pixel_sampling": "nearest_exact_pixel",
                    "maximum_depth_error_m": float(
                        args.maximum_depth_error_m
                    ),
                    "minimum_inlier_fraction_exclusive": float(
                        args.minimum_inlier_fraction
                    ),
                    "both_fixed_views_required": True,
                    "cameras": result["cameras"],
                },
                "candidate_source_manifests": sources[episode_index],
            }
        )
        accepted_manifest.append(source_row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    accepted_path = args.output_dir / "droid_backprojectable_manifest.jsonl"
    rejected_path = args.output_dir / "droid_extrinsic_rejected.jsonl"
    result_path = args.output_dir / "droid_extrinsic_audit.jsonl"
    indices_json = args.output_dir / "droid_backprojectable_episode_indices.json"
    indices_txt = args.output_dir / "droid_backprojectable_episode_indices.txt"
    ids_json = args.output_dir / "droid_backprojectable_episode_ids.json"
    ids_txt = args.output_dir / "droid_backprojectable_episode_ids.txt"
    _atomic_jsonl(accepted_path, accepted_manifest)
    _atomic_jsonl(rejected_path, rejected_results)
    _atomic_jsonl(result_path, results)
    accepted_indices = [int(row["episode_index"]) for row in accepted_results]
    accepted_ids = [str(row["episode_id"]) for row in accepted_results]
    _atomic_json(indices_json, accepted_indices)
    _atomic_lines(indices_txt, accepted_indices)
    _atomic_json(ids_json, accepted_ids)
    _atomic_lines(ids_txt, accepted_ids)

    reason_counts = Counter(
        reason
        for row in rejected_results
        for reason in row.get("rejection_reasons", ())
    )
    elapsed = time.perf_counter() - started
    output_paths = {
        "accepted_manifest": accepted_path,
        "rejected_audit": rejected_path,
        "complete_audit": result_path,
        "episode_indices_json": indices_json,
        "episode_indices_txt": indices_txt,
        "episode_ids_json": ids_json,
        "episode_ids_txt": ids_txt,
    }
    summary = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "manifests": [str(path) for path in args.manifests],
            "dataset_dir": str(args.dataset_dir),
        },
        "contract": {
            "requires_raw_outcome_success": True,
            "requires_annotation_dataset_success_index": True,
            "failure_episodes_are_always_rejected": True,
            "requires_language": True,
            "requires_two_fixed_depth_streams": True,
            "requires_two_fixed_intrinsics_and_cam2base": True,
            "annotation_fps": float(dataset_info.get("fps", 0.0)),
            "annotation_to_same_camera_depth_frame": "per-row downsample contract",
            "gripper_point": "observation.cartesian_position[:3]",
            "pixel_sampling": "nearest_exact_pixel",
            "maximum_depth_error_m": float(args.maximum_depth_error_m),
            "minimum_inlier_fraction_exclusive": float(
                args.minimum_inlier_fraction
            ),
            "minimum_tested_frames_per_view": int(args.minimum_tested_frames),
            "both_fixed_views_must_pass": True,
            "metadata_gt_iou_is_diagnostic_not_a_hard_filter": True,
            "wrist_camera_used_for_extrinsic_validation": False,
        },
        "counts": {
            "input_pool": len(rows),
            "statically_rejected": len(static_rejected),
            "depth_audited": len(audited),
            "accepted": len(accepted_results),
            "rejected": len(rejected_results),
            "acceptance_rate": (
                len(accepted_results) / len(rows) if rows else 0.0
            ),
            "accepted_failure_episodes": sum(
                row.get("outcome") != "success" for row in accepted_results
            ),
            "rejection_reasons_nonexclusive": dict(reason_counts.most_common()),
        },
        "runtime": {
            "workers": int(args.workers),
            "chunksize": int(args.chunksize),
            "elapsed_seconds": elapsed,
            "episodes_per_second": len(rows) / elapsed if elapsed else 0.0,
        },
        "outputs": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in output_paths.items()
        },
    }
    _atomic_json(args.output_dir / "summary.json", summary)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=list(DEFAULT_MANIFESTS),
        help="Preflight manifests to union before measured extrinsic validation.",
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--maximum-depth-error-m", type=float, default=0.05)
    parser.add_argument(
        "--minimum-inlier-fraction", type=float, default=1.0 / 3.0
    )
    parser.add_argument("--minimum-tested-frames", type=int, default=3)
    parser.add_argument(
        "--workers", type=int, default=min(32, os.cpu_count() or 1)
    )
    parser.add_argument("--chunksize", type=int, default=4)
    parser.add_argument("--max-episodes", type=int)
    args = parser.parse_args(argv)
    if args.maximum_depth_error_m <= 0:
        parser.error("--maximum-depth-error-m must be positive")
    if not 0.0 <= args.minimum_inlier_fraction <= 1.0:
        parser.error("--minimum-inlier-fraction must be in [0, 1]")
    if args.minimum_tested_frames < 1:
        parser.error("--minimum-tested-frames must be positive")
    if args.workers < 1 or args.chunksize < 1:
        parser.error("--workers and --chunksize must be positive")
    if args.max_episodes is not None and args.max_episodes < 1:
        parser.error("--max-episodes must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    summary = run(parse_args(argv))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
