#!/usr/bin/env python3
"""Recover identity-bound DROID wrist hand-eye priors from raw metadata.

The released RLDS/LeRobot conversion omits ``observation/camera_extrinsics``.
Raw DROID metadata retains the wrist camera-to-base pose at source frame zero.
Because the 8,007-episode 5 Hz corpus explicitly preserves source frame zero,
the constant physical mount transform is recovered as::

    T_eef_wrist = inv(T_base_eef(frame=0)) @ T_base_wrist(frame=0)

Every join key is checked before a transform is published.  Rejected rows stay
in the output with structured reasons so a network or identity failure can
never silently attach another episode's calibration.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any, Iterable, Mapping
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import pyarrow.parquet as pq

from annotator.datasets.droid.gt_multiview import pose6_to_matrix


DEFAULT_DATASET = Path(
    "data/droid_object_list_8007ep_5hz_20260903"
)
DEFAULT_SEED_MANIFEST = DEFAULT_DATASET / "meta/droid_candidate_seed_manifest.jsonl"
DEFAULT_OUTPUT = DEFAULT_DATASET / "meta/droid_wrist_hand_eye.jsonl"
RAW_ROOT = "https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1"
VERSION = "droid_raw_metadata_wrist_hand_eye_v1"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _atomic_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as stream:
        for row in rows:
            stream.write(json.dumps(
                row, ensure_ascii=False, allow_nan=False, sort_keys=True
            ))
            stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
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


def _metadata_url(row: Mapping[str, Any]) -> str:
    episode_path = quote(str(row["episode_path"]), safe="/")
    episode_id = quote(str(row["episode_id"]), safe="")
    return f"{RAW_ROOT}/{episode_path}/metadata_{episode_id}.json"


def _download_json(url: str, *, timeout_s: float, retries: int) -> tuple[dict, str]:
    error: Exception | None = None
    for attempt in range(max(1, int(retries))):
        try:
            request = Request(url, headers={"User-Agent": "spavla-droid/1.0"})
            with urlopen(request, timeout=float(timeout_s)) as response:
                content = response.read()
            return json.loads(content), hashlib.sha256(content).hexdigest()
        except Exception as exc:  # Each row records the final typed failure.
            error = exc
            if attempt + 1 < retries:
                time.sleep(min(2.0, 0.25 * (2 ** attempt)))
    assert error is not None
    raise error


def _episode_parquet(
    dataset: Path,
    info: Mapping[str, Any],
    episode_index: int,
) -> Path:
    chunk = int(episode_index) // int(info.get("chunks_size", 1000))
    return dataset / str(info["data_path"]).format(
        episode_chunk=chunk,
        episode_index=int(episode_index),
    )


def _first_eef_pose(
    dataset: Path,
    info: Mapping[str, Any],
    row: Mapping[str, Any],
) -> tuple[np.ndarray, list[str]]:
    reasons: list[str] = []
    path = _episode_parquet(dataset, info, int(row["episode_index"]))
    table = pq.read_table(
        path,
        columns=[
            "observation.state",
            "frame_index",
            "source_episode_index",
            "source_frame_index",
        ],
    )
    if table.num_rows < 1:
        raise ValueError("empty subset episode")
    first = table.slice(0, 1).to_pydict()
    if int(first["frame_index"][0]) != 0:
        reasons.append("subset_first_frame_index_not_zero")
    if int(first["source_frame_index"][0]) != 0:
        reasons.append("subset_first_source_frame_not_zero")
    if int(first["source_episode_index"][0]) != int(row["source_episode_index"]):
        reasons.append("subset_source_episode_index_mismatch")
    state = np.asarray(first["observation.state"][0], dtype=np.float64)
    if state.shape != (8,) or not np.isfinite(state).all():
        reasons.append("subset_first_robot_state_invalid")
        return np.full(6, np.nan), reasons
    return state[:6], reasons


def _identity_reasons(
    row: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> list[str]:
    reasons: list[str] = []
    # Released metadata calls the already-composed episode ID ``uuid``.  Keep
    # compatibility with early metadata that stored only the short UUID.
    raw_uuid = str(metadata.get("uuid", ""))
    composed_id = (
        raw_uuid if "+" in raw_uuid else "+".join((
            str(metadata.get("lab", "")),
            raw_uuid,
            str(metadata.get("timestamp", "")),
        ))
    )
    if composed_id != str(row["episode_id"]):
        reasons.append("raw_metadata_episode_id_mismatch")
    if metadata.get("success") is not True:
        reasons.append("raw_metadata_not_success")
    if str(metadata.get("wrist_cam_serial")) != str(
        row["cameras"]["wrist_cam"]["serial"]
    ):
        reasons.append("raw_metadata_wrist_serial_mismatch")
    for role, key in (("ext1_cam", "ext1_cam_serial"), ("ext2_cam", "ext2_cam_serial")):
        if str(metadata.get(key)) != str(row["cameras"][role]["serial"]):
            reasons.append(f"raw_metadata_{role}_serial_mismatch")
    expected_hdf5 = "/".join(str(row["episode_path"]).split("/")[1:])
    expected_hdf5 += "/trajectory.h5"
    if str(metadata.get("hdf5_path")) != expected_hdf5:
        reasons.append("raw_metadata_episode_path_mismatch")
    try:
        raw_length = int(metadata["trajectory_length"])
        converted_length = int(row["num_frames"])
        if raw_length not in {converted_length, converted_length + 1}:
            reasons.append("raw_metadata_trajectory_length_mismatch")
    except (KeyError, TypeError, ValueError):
        reasons.append("raw_metadata_trajectory_length_invalid")
    return reasons


def _build_one(
    row: Mapping[str, Any],
    *,
    dataset: Path,
    info: Mapping[str, Any],
    timeout_s: float,
    retries: int,
) -> dict[str, Any]:
    episode_index = int(row["episode_index"])
    url = _metadata_url(row)
    base: dict[str, Any] = {
        "version": VERSION,
        "episode_index": episode_index,
        "source_episode_index": int(row["source_episode_index"]),
        "episode_id": str(row["episode_id"]),
        "episode_path": str(row["episode_path"]),
        "wrist_serial": str(row["cameras"]["wrist_cam"]["serial"]),
        "source_url": url,
        "status": "rejected",
        "rejection_reasons": [],
    }
    try:
        eef_pose, reasons = _first_eef_pose(dataset, info, row)
        metadata, content_sha256 = _download_json(
            url, timeout_s=timeout_s, retries=retries
        )
        base["robot_serial"] = str(metadata.get("robot_serial", ""))
        reasons.extend(_identity_reasons(row, metadata))
        wrist_pose = np.asarray(
            metadata.get("wrist_cam_extrinsics"), dtype=np.float64
        )
        if wrist_pose.shape != (6,) or not np.isfinite(wrist_pose).all():
            reasons.append("raw_metadata_wrist_pose_invalid")
        if reasons:
            return {
                **base,
                "metadata_sha256": content_sha256,
                "rejection_reasons": list(dict.fromkeys(reasons)),
            }
        base_from_eef = pose6_to_matrix(eef_pose)
        base_from_wrist = pose6_to_matrix(wrist_pose)
        eef_from_wrist = np.linalg.inv(base_from_eef) @ base_from_wrist
        translation_norm = float(np.linalg.norm(eef_from_wrist[:3, 3]))
        determinant = float(np.linalg.det(eef_from_wrist[:3, :3]))
        if not 0.03 <= translation_norm <= 0.25:
            reasons.append("raw_metadata_hand_eye_translation_implausible")
        if not math.isclose(determinant, 1.0, abs_tol=1e-5):
            reasons.append("raw_metadata_hand_eye_rotation_invalid")
        if reasons:
            return {
                **base,
                "metadata_sha256": content_sha256,
                "rejection_reasons": list(dict.fromkeys(reasons)),
            }
        return {
            **base,
            "status": "passed",
            "rejection_reasons": [],
            "metadata_sha256": content_sha256,
            "raw_trajectory_length": int(metadata["trajectory_length"]),
            "converted_source_length": int(row["num_frames"]),
            "source_frame_used": 0,
            "first_eef_pose_xyz_euler_xyz": eef_pose.tolist(),
            "first_wrist_cam_to_base_pose_xyz_euler_xyz": wrist_pose.tolist(),
            "eef_from_wrist": eef_from_wrist.tolist(),
            "translation_norm_m": translation_norm,
            "rotation_determinant": determinant,
            "transform_semantics": (
                "p_base=T_base_eef(frame)*T_eef_wrist*p_wrist"
            ),
            "source_contract": (
                "raw_metadata_first_wrist_pose_plus_exact_subset_source_frame_0"
            ),
        }
    except Exception as exc:
        return {
            **base,
            "rejection_reasons": [
                f"raw_metadata_hand_eye_build_failed:{type(exc).__name__}"
            ],
            "error": str(exc),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--seed-manifest", type=Path, default=DEFAULT_SEED_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--episode-start", type=int, default=0)
    parser.add_argument("--episode-end", type=int, default=None)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--timeout-seconds", type=float, default=20.0)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    info = json.load((args.dataset / "meta/info.json").open(encoding="utf-8"))
    seed_rows = _read_jsonl(args.seed_manifest)
    selected = [
        row for row in seed_rows
        if int(row["episode_index"]) >= int(args.episode_start)
        and (args.episode_end is None
             or int(row["episode_index"]) <= int(args.episode_end))
    ]
    existing = {}
    if args.output.is_file() and not args.no_resume:
        existing = {
            int(row["episode_index"]): row for row in _read_jsonl(args.output)
        }
    pending = [row for row in selected if int(row["episode_index"]) not in existing]
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = {
            executor.submit(
                _build_one,
                row,
                dataset=args.dataset,
                info=info,
                timeout_s=float(args.timeout_seconds),
                retries=max(1, int(args.retries)),
            ): int(row["episode_index"])
            for row in pending
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            existing[int(record["episode_index"])] = record
            if completed % 250 == 0:
                # Keep a durable resume point during the long network pass.
                # Every checkpoint is atomically replaced, so a retry cannot
                # observe a partially written identity/calibration sidecar.
                _atomic_jsonl(
                    args.output,
                    (existing[index] for index in sorted(existing)),
                )
                print(f"completed={completed}/{len(pending)}", flush=True)

    rows = [existing[index] for index in sorted(existing)]
    _atomic_jsonl(args.output, rows)
    selected_indices = {int(row["episode_index"]) for row in selected}
    selected_results = [row for row in rows if int(row["episode_index"]) in selected_indices]
    reasons = Counter(
        reason
        for row in selected_results
        for reason in row.get("rejection_reasons", [])
    )
    summary = {
        "version": VERSION,
        "dataset": str(args.dataset),
        "seed_manifest": str(args.seed_manifest),
        "output": str(args.output),
        "selected_rows": len(selected),
        "newly_processed_rows": len(pending),
        "passed": sum(row.get("status") == "passed" for row in selected_results),
        "rejected": sum(row.get("status") != "passed" for row in selected_results),
        "rejection_reasons": dict(sorted(reasons.items())),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    _atomic_json(args.output.with_suffix(".summary.json"), summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
