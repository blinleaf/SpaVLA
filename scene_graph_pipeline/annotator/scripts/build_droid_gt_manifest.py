#!/usr/bin/env python3
"""Build an identity-safe DROID GT-depth multi-view candidate manifest."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any, Iterable, Mapping

from annotator.datasets.droid.episode_index import (
    SparseEpisodeRecord,
    instruction_from_episode_metadata,
    load_lerobot_episode_metadata,
    scan_rlds_episode_index,
)


DEFAULT_RLDS = Path("data/OXE_RLDS/droid/1.0.0")
DEFAULT_LEROBOT = Path(
    "data/droid_1.0.0_lerobot"
)
DEFAULT_ANNOTATION_DATASET = Path(
    "data/"
    "droid_1.0.0_lerobot_7.5fps_v2"
)
DEFAULT_CALIBRATION = Path("data/droid_calibration")
DEFAULT_DEPTH = Path("data/droid_depth")


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def _atomic_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as stream:
        for row in rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            )
            count += 1
        temporary = Path(stream.name)
    temporary.replace(path)
    return count


def _load_cached_episode_index(
    path: Path,
    expected_lengths: list[int],
) -> list[SparseEpisodeRecord]:
    """Load a previously verified sparse index and recheck its join contract."""

    records: list[SparseEpisodeRecord] = []
    field_names = set(SparseEpisodeRecord.__dataclass_fields__)
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            values = {key: raw[key] for key in field_names}
            record = SparseEpisodeRecord(**values)
            expected_index = len(records)
            if record.episode_index != expected_index:
                raise ValueError(
                    f"cached index is non-contiguous on line {line_number}"
                )
            if expected_index >= len(expected_lengths) or record.num_steps != int(
                expected_lengths[expected_index]
            ):
                raise ValueError(
                    f"cached RLDS/LeRobot length mismatch at episode "
                    f"{expected_index}"
                )
            records.append(record)
    if len(records) != len(expected_lengths):
        raise ValueError(
            f"cached index has {len(records)} rows; expected "
            f"{len(expected_lengths)}"
        )
    return records


def _official_instructions(value: object) -> list[str]:
    if not isinstance(value, Mapping):
        return []
    result = []
    for key in (
        "language_instruction1",
        "language_instruction2",
        "language_instruction3",
    ):
        text = str(value.get(key, "")).strip()
        if text and text not in result:
            result.append(text)
    return result


def _load_annotation_dataset_contract(
    dataset_dir: Path,
) -> tuple[dict[int, dict[str, Any]], set[int], set[int], dict[str, Any]]:
    """Load and validate the locally produced 15 -> 7.5 fps contract.

    The conversion preserves original episode indices, selects source frames
    0, 2, 4, ... and removes the final selected row because it has no
    next-state delta action.  Consequently ``episodes.jsonl`` is sparse: the
    32 episodes whose converted length is zero are absent.
    """

    meta_dir = dataset_dir / "meta"
    info = _load_json(meta_dir / "info.json")
    if float(info.get("fps", -1)) != 7.5:
        raise ValueError(
            f"expected a 7.5 fps annotation dataset, got {info.get('fps')!r}"
        )

    episodes: dict[int, dict[str, Any]] = {}
    with (meta_dir / "episodes.jsonl").open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            episode_index = int(row["episode_index"])
            if episode_index in episodes:
                raise ValueError(
                    f"duplicate derived episode {episode_index} on line {line_number}"
                )
            episodes[episode_index] = row

    success_payload = _load_json(meta_dir / "success_episodes.json")
    success_indices = {
        int(value) for value in success_payload.get("episode_indices", [])
    }
    dropped_payload = _load_json(meta_dir / "dropped_episodes.json")
    dropped_indices = {int(row["episode_index"]) for row in dropped_payload}

    if success_indices - episodes.keys():
        raise ValueError("success_episodes.json references absent derived episodes")
    if episodes.keys() & dropped_indices:
        raise ValueError("dropped episodes unexpectedly exist in derived metadata")
    if int(info.get("total_episodes", -1)) != len(episodes):
        raise ValueError("derived info.json total_episodes is inconsistent")
    if int(success_payload.get("total_success", -1)) != len(success_indices):
        raise ValueError("success_episodes.json total_success is inconsistent")
    return episodes, success_indices, dropped_indices, info


def _camera_quality(
    superset: Mapping[str, object],
    serial: str,
) -> float | None:
    raw = superset.get(f"{serial}_quality_metric")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _is_pose(value: object) -> bool:
    if not isinstance(value, (list, tuple)) or len(value) != 6:
        return False
    try:
        return all(math.isfinite(float(item)) for item in value)
    except (TypeError, ValueError):
        return False


def _is_valid_intrinsics(value: object) -> bool:
    """Reject placeholder calibration entries such as all-zero matrices."""

    if not isinstance(value, Mapping):
        return False
    camera_matrix = value.get("cameraMatrix")
    if not isinstance(camera_matrix, (list, tuple)) or len(camera_matrix) != 4:
        return False
    try:
        fx, cx, fy, cy = (float(item) for item in camera_matrix)
    except (TypeError, ValueError):
        return False
    return (
        all(math.isfinite(item) for item in (fx, cx, fy, cy))
        and fx > 0
        and fy > 0
    )
def _reasoned_candidate(
    record: SparseEpisodeRecord,
    episode_metadata: Mapping[str, object],
    *,
    path_to_id: Mapping[str, str],
    serials_all: Mapping[str, object],
    intrinsics_all: Mapping[str, object],
    superset_all: Mapping[str, object],
    language_all: Mapping[str, object],
    depth_root: Path,
    min_extrinsic_quality: float,
    annotation_episode: Mapping[str, object] | None = None,
    success_episode_indices: set[int] | None = None,
    min_annotation_frames: int = 1,
) -> tuple[dict[str, Any], list[str]]:
    reasons: list[str] = []
    episode_path = record.episode_path
    episode_id = path_to_id.get(episode_path)
    if record.outcome != "success":
        reasons.append("not_success")
    elif (
        success_episode_indices is not None
        and record.episode_index not in success_episode_indices
    ):
        reasons.append("not_in_7.5fps_success_index")
    annotation_num_frames: int | None = None
    if annotation_episode is not None:
        annotation_num_frames = int(annotation_episode["length"])
        expected_length = max(0, (record.num_steps + 1) // 2 - 1)
        if annotation_num_frames != expected_length:
            reasons.append("downsample_length_mismatch")
        if annotation_num_frames < min_annotation_frames:
            reasons.append("annotation_too_short")
    elif success_episode_indices is not None:
        reasons.append("missing_7.5fps_episode")
    if episode_id is None:
        reasons.append("episode_id_unresolved")

    lerobot_instruction = instruction_from_episode_metadata(episode_metadata)
    official = _official_instructions(
        language_all.get(episode_id, {}) if episode_id else {}
    )
    instructions = official[:]
    if lerobot_instruction and lerobot_instruction not in instructions:
        instructions.append(lerobot_instruction)
    if not instructions:
        reasons.append("missing_language")

    serials = serials_all.get(episode_id, {}) if episode_id else {}
    intrinsics = intrinsics_all.get(episode_id, {}) if episode_id else {}
    superset = superset_all.get(episode_id, {}) if episode_id else {}
    if not isinstance(serials, Mapping):
        serials = {}
    if not isinstance(intrinsics, Mapping):
        intrinsics = {}
    if not isinstance(superset, Mapping):
        superset = {}

    cameras: dict[str, dict[str, Any]] = {}
    comparable_gt_iou_qualities: list[float] = []
    depth_dir = depth_root / episode_path
    for camera_name in ("ext1_cam", "ext2_cam"):
        serial = str(serials.get(f"{camera_name}_serial", "")).strip()
        intrinsics_entry = intrinsics.get(serial) if serial else None
        pose = superset.get(serial) if serial else None
        quality = _camera_quality(superset, serial) if serial else None
        source = superset.get(f"{serial}_source") if serial else None
        metric_type = superset.get(f"{serial}_metric_type") if serial else None
        depth_path = depth_dir / f"{serial}.npz" if serial else depth_dir
        camera = {
            "image_key": {
                "ext1_cam": "exterior_image_1_left",
                "ext2_cam": "exterior_image_2_left",
            }[camera_name],
            "role": "fixed_metric_anchor",
            "serial": serial or None,
            "depth_path": str(depth_path) if serial else None,
            "depth_exists": bool(serial and depth_path.is_file()),
            "intrinsics_present": isinstance(intrinsics_entry, Mapping),
            "intrinsics_valid": _is_valid_intrinsics(intrinsics_entry),
            "intrinsics": (
                {
                    "camera_matrix": [
                        float(item)
                        for item in intrinsics_entry.get("cameraMatrix", ())
                    ],
                    "source_width": int(intrinsics_entry.get("width", 1280)),
                    "source_height": int(intrinsics_entry.get("height", 720)),
                    "target_width": 320,
                    "target_height": 180,
                }
                if _is_valid_intrinsics(intrinsics_entry)
                else None
            ),
            "cam2base_present": _is_pose(pose),
            "cam_to_base_pose_xyz_euler_xyz": (
                [float(item) for item in pose] if _is_pose(pose) else None
            ),
            "extrinsic_quality": quality,
            "extrinsic_source": source,
            "extrinsic_metric_type": metric_type,
        }
        cameras[camera_name] = camera
        if not serial:
            reasons.append(f"{camera_name}:missing_serial")
        if not camera["depth_exists"]:
            reasons.append(f"{camera_name}:missing_gt_depth")
        if not camera["intrinsics_present"]:
            reasons.append(f"{camera_name}:missing_intrinsics")
        elif not camera["intrinsics_valid"]:
            reasons.append(f"{camera_name}:invalid_intrinsics")
        if not camera["cam2base_present"]:
            reasons.append(f"{camera_name}:missing_cam2base")
        if quality is None:
            reasons.append(f"{camera_name}:missing_extrinsic_quality")
        elif source != "GT" or metric_type != "IoU":
            # The superset mixes incomparable metrics: IoU and num_matches
            # increase with quality, while reprojection error decreases.  Only
            # official GT+IoU entries may pass the first strict cohort.  Pred
            # entries remain available in the geometry-review pool below.
            reasons.append(f"{camera_name}:not_gt_iou")
        elif quality < min_extrinsic_quality:
            reasons.append(f"{camera_name}:low_gt_iou")
            comparable_gt_iou_qualities.append(quality)
        else:
            comparable_gt_iou_qualities.append(quality)

    # The wrist camera moves with the end effector.  Require a valid serial and
    # intrinsic for auxiliary RGB evidence, but deliberately do not require or
    # publish a single wrist-to-base transform.  A static transform here would
    # silently corrupt the metric scene graph.
    wrist_serial = str(serials.get("wrist_cam_serial", "")).strip()
    wrist_intrinsics = intrinsics.get(wrist_serial) if wrist_serial else None
    wrist_depth_path = depth_dir / f"{wrist_serial}.npz" if wrist_serial else None
    cameras["wrist_cam"] = {
        "image_key": "wrist_image_left",
        "role": "moving_rgb_auxiliary",
        "serial": wrist_serial or None,
        "depth_path": str(wrist_depth_path) if wrist_depth_path else None,
        "depth_exists": bool(wrist_depth_path and wrist_depth_path.is_file()),
        "intrinsics_present": isinstance(wrist_intrinsics, Mapping),
        "intrinsics_valid": _is_valid_intrinsics(wrist_intrinsics),
        "intrinsics": (
            {
                "camera_matrix": [
                    float(item)
                    for item in wrist_intrinsics.get("cameraMatrix", ())
                ],
                "source_width": int(wrist_intrinsics.get("width", 1280)),
                "source_height": int(wrist_intrinsics.get("height", 720)),
                "target_width": 320,
                "target_height": 180,
            }
            if _is_valid_intrinsics(wrist_intrinsics)
            else None
        ),
        "cam2base_present": False,
        "cam_to_base_pose_xyz_euler_xyz": None,
        "metric_enabled": False,
    }
    if not wrist_serial:
        reasons.append("wrist_cam:missing_serial")
    if not isinstance(wrist_intrinsics, Mapping):
        reasons.append("wrist_cam:missing_intrinsics")
    elif not _is_valid_intrinsics(wrist_intrinsics):
        reasons.append("wrist_cam:invalid_intrinsics")

    calibration_review_reasons = {
        reason
        for reason in reasons
        if reason.endswith(":not_gt_iou") or reason.endswith(":low_gt_iou")
    }
    needs_geometry_review = bool(calibration_review_reasons) and len(
        calibration_review_reasons
    ) == len(reasons)

    row = {
        "episode_index": record.episode_index,
        "episode_id": episode_id,
        "episode_path": episode_path,
        "outcome": record.outcome,
        "num_frames": record.num_steps,
        "annotation_num_frames": annotation_num_frames,
        "downsample_contract": {
            "source_fps": 15.0,
            "annotation_fps": 7.5,
            "source_frame_stride": 2,
            "source_frame_phase": 0,
            "drop_final_selected_frame": True,
        },
        "file_path": record.file_path,
        "recording_folderpath": record.recording_folderpath,
        "instruction": instructions[0] if instructions else "",
        "instructions": instructions,
        "instruction_sources": {
            "official_sidecar": bool(official),
            "lerobot": bool(lerobot_instruction),
        },
        "calibration_tier": "cam2base_superset",
        "camera_roles": {
            "ext1_cam": "fixed_metric_anchor",
            "ext2_cam": "fixed_metric_anchor",
            "wrist_cam": "moving_rgb_auxiliary",
        },
        "min_gt_iou_quality": (
            min(comparable_gt_iou_qualities)
            if len(comparable_gt_iou_qualities) == 2
            else None
        ),
        "cameras": cameras,
        "eligible": not reasons,
        "candidate_status": (
            "strict_gt_iou"
            if not reasons
            else "geometry_review"
            if needs_geometry_review
            else "rejected"
        ),
        "rejection_reasons": reasons,
    }
    return row, reasons


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    episodes, expected_lengths = load_lerobot_episode_metadata(args.lerobot_dir)
    (
        annotation_episodes,
        success_episode_indices,
        dropped_episode_indices,
        annotation_info,
    ) = _load_annotation_dataset_contract(args.annotation_dataset_dir)

    episode_id_to_path = _load_json(args.calibration_dir / "episode_id_to_path.json")
    path_to_id = {str(path): str(episode_id) for episode_id, path in episode_id_to_path.items()}
    serials = _load_json(args.calibration_dir / "camera_serials.json")
    intrinsics = _load_json(args.calibration_dir / "intrinsics.json")
    superset = _load_json(
        args.calibration_dir / "cam2base_extrinsic_superset.json"
    )
    language = _load_json(
        args.calibration_dir / "droid_language_annotations.json"
    )

    index_path = args.output_dir / "droid_episode_index.jsonl"
    candidates_path = args.output_dir / "droid_gt_multiview_candidates.jsonl"
    review_path = args.output_dir / "droid_gt_multiview_geometry_review.jsonl"
    rejected_path = args.output_dir / "droid_gt_multiview_rejected.jsonl"
    reason_counts: Counter[str] = Counter()
    eligible_rows: list[dict[str, Any]] = []
    geometry_review_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    index_rows: list[dict[str, Any]] = []

    if index_path.is_file() and not args.rebuild_index:
        records: Iterable[SparseEpisodeRecord] = _load_cached_episode_index(
            index_path, expected_lengths
        )
        index_source = "reused_verified_cache"
    else:
        records = scan_rlds_episode_index(
            args.rlds_dir,
            expected_episode_lengths=expected_lengths,
        )
        index_source = "sparse_tfrecord_scan"

    scanned = 0
    outcome_counts: Counter[str] = Counter()
    raw_success_indices: set[int] = set()
    for record in records:
        scanned += 1
        outcome_counts[record.outcome] += 1
        if record.outcome == "success":
            raw_success_indices.add(record.episode_index)
        if index_source == "sparse_tfrecord_scan":
            index_rows.append(
                {
                    **asdict(record),
                    "episode_path": record.episode_path,
                    "outcome": record.outcome,
                    "episode_id": path_to_id.get(record.episode_path),
                }
            )
        row, reasons = _reasoned_candidate(
            record,
            episodes[record.episode_index],
            path_to_id=path_to_id,
            serials_all=serials,
            intrinsics_all=intrinsics,
            superset_all=superset,
            language_all=language,
            depth_root=args.depth_dir,
            min_extrinsic_quality=args.min_extrinsic_quality,
            annotation_episode=annotation_episodes.get(record.episode_index),
            success_episode_indices=success_episode_indices,
            min_annotation_frames=args.min_annotation_frames,
        )
        if reasons:
            reason_counts.update(reasons)
            if row["candidate_status"] == "geometry_review":
                geometry_review_rows.append(row)
            if len(rejected_rows) < args.rejected_sample_size:
                rejected_rows.append(row)
        else:
            eligible_rows.append(row)

    unexpected_success = success_episode_indices - raw_success_indices
    omitted_success = raw_success_indices - success_episode_indices
    expected_omitted_success = raw_success_indices & dropped_episode_indices
    if unexpected_success or omitted_success != expected_omitted_success:
        raise ValueError(
            "7.5 fps success index disagrees with RLDS outcome paths: "
            f"unexpected={len(unexpected_success)}, "
            f"omitted={len(omitted_success)}, "
            f"expected_dropped={len(expected_omitted_success)}"
        )

    if index_source == "sparse_tfrecord_scan":
        _atomic_jsonl(index_path, index_rows)
    _atomic_jsonl(candidates_path, eligible_rows)
    _atomic_jsonl(review_path, geometry_review_rows)
    _atomic_jsonl(rejected_path, rejected_rows)
    elapsed = time.perf_counter() - started
    summary = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "rlds_dir": str(args.rlds_dir),
            "lerobot_dir": str(args.lerobot_dir),
            "annotation_dataset_dir": str(args.annotation_dataset_dir),
            "calibration_dir": str(args.calibration_dir),
            "depth_dir": str(args.depth_dir),
        },
        "contract": {
            "rlds_lerobot_order_verified_for_every_episode": True,
            "episode_index_source": index_source,
            "requires_success_path": True,
            "requires_7.5fps_success_index": True,
            "requires_7.5fps_derived_episode": True,
            "minimum_annotation_frames": args.min_annotation_frames,
            "downsample_source_fps": 15.0,
            "downsample_annotation_fps": float(annotation_info["fps"]),
            "downsample_source_frame_stride": 2,
            "downsample_source_frame_phase": 0,
            "downsample_drops_final_selected_frame": True,
            "requires_language": True,
            "requires_two_external_gt_depth_streams": True,
            "requires_two_external_intrinsics": True,
            "requires_two_cam2base_superset_poses": True,
            "requires_gt_iou_extrinsics_for_strict_cohort": True,
            "min_gt_iou_quality": args.min_extrinsic_quality,
            "wrist_rgb_and_intrinsics_required": True,
            "wrist_gt_depth_required": False,
            "wrist_camera_role": "moving_rgb_auxiliary_only",
            "wrist_static_cam2base_forbidden": True,
        },
        "counts": {
            "scanned": scanned,
            "eligible": len(eligible_rows),
            "geometry_review": len(geometry_review_rows),
            "rejected": scanned - len(eligible_rows),
            "outcomes": dict(sorted(outcome_counts.items())),
            "raw_success": len(raw_success_indices),
            "derived_success": len(success_episode_indices),
            "dropped_zero_length": len(dropped_episode_indices),
            "dropped_zero_length_success": len(expected_omitted_success),
            "rejection_reasons_nonexclusive": dict(
                sorted(reason_counts.items(), key=lambda item: (-item[1], item[0]))
            ),
        },
        "elapsed_seconds": elapsed,
        "outputs": {
            "episode_index": str(index_path),
            "candidates": str(candidates_path),
            "geometry_review": str(review_path),
            "rejected_sample": str(rejected_path),
        },
    }
    _atomic_json(args.output_dir / "summary.json", summary)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rlds-dir", type=Path, default=DEFAULT_RLDS)
    parser.add_argument("--lerobot-dir", type=Path, default=DEFAULT_LEROBOT)
    parser.add_argument(
        "--annotation-dataset-dir",
        type=Path,
        default=DEFAULT_ANNOTATION_DATASET,
    )
    parser.add_argument(
        "--calibration-dir", type=Path, default=DEFAULT_CALIBRATION
    )
    parser.add_argument("--depth-dir", type=Path, default=DEFAULT_DEPTH)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--min-extrinsic-quality",
        type=float,
        default=0.55,
        help="Minimum per-camera GT IoU quality in the cam2base superset.",
    )
    parser.add_argument(
        "--min-annotation-frames",
        type=int,
        default=8,
        help="Reject converted episodes shorter than this many 7.5 fps frames.",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Ignore an existing verified episode index and rescan TFRecords.",
    )
    parser.add_argument(
        "--rejected-sample-size",
        type=int,
        default=200,
        help="Bounded diagnostic sample; the full index remains available.",
    )
    args = parser.parse_args(argv)
    if not 0.0 <= args.min_extrinsic_quality <= 1.0:
        parser.error("--min-extrinsic-quality must be in [0, 1]")
    if args.rejected_sample_size < 0:
        parser.error("--rejected-sample-size must be >= 0")
    if args.min_annotation_frames < 1:
        parser.error("--min-annotation-frames must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = build_manifest(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
