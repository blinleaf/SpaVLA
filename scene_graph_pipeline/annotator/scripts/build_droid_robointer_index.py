#!/usr/bin/env python3
"""Build the exact 5 Hz DROID-subset to RoboInter production index."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping, Sequence

import lmdb

from annotator.datasets.robointer.droid_evidence import (
    CAMERA_TO_VIEW,
    INDEX_SCHEMA_VERSION,
    normalize_raw_trajectory_path,
)


DEFAULT_DATASET = Path(
    "data/droid_object_list_8007ep_5hz_20260903"
)
DEFAULT_ROBOINTER_ROOT = Path(
    "data/annotations_bridge_fractal_droid"
)
QUALITY_FIELDS = (
    "instruction_add", "substask", "primitive_skill", "segmentation",
    "object_box", "placement_proposal", "trace", "gripper_box",
    "contact_frame", "state_affordance", "affordance_box", "contact_points",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "episode_index" not in row:
                raise ValueError(f"missing episode_index at {path}:{line_number}")
            rows.append(row)
    return rows


def _source_revision(path: Path) -> dict[str, Any]:
    metadata = path / (
        "robointer_lmdb/.cache/huggingface/download/"
        "Annotation_pure/annotations/data.mdb.metadata"
    )
    lines = metadata.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError(f"invalid Hugging Face metadata: {metadata}")
    data_path = (
        path / "robointer_lmdb" / "Annotation_pure" / "annotations"
        / "data.mdb"
    )
    return {
        "repository": "InternRobotics/RoboInter-Data",
        "revision": lines[0].strip(),
        "annotation_lmdb_lfs_sha256": lines[1].strip(),
        # Hashing a 35 GB LMDB at every DLC startup would create a large I/O
        # bubble. The immutable HF revision/LFS digest is provenance, while
        # the exact file size is cheap to enforce at runtime.
        "annotation_lmdb_size_bytes": int(data_path.stat().st_size),
    }


def build_index_rows(
    subset_rows: Sequence[Mapping[str, Any]],
    raw_path_mapping: Mapping[str, Sequence[Mapping[str, Any]]],
    lmdb_keys: set[str],
    *,
    source_revision: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build fail-closed index rows from already loaded source structures."""

    normalized_mapping: dict[str, tuple[str, Sequence[Mapping[str, Any]]]] = {}
    for full_path, values in raw_path_mapping.items():
        normalized = normalize_raw_trajectory_path(full_path)
        if normalized in normalized_mapping:
            raise ValueError(f"duplicate normalized RoboInter path: {normalized}")
        normalized_mapping[normalized] = (str(full_path), values)

    result = []
    seen_subset: set[int] = set()
    quality_counts = {field: Counter() for field in QUALITY_FIELDS}
    for source in subset_rows:
        episode_index = int(source["episode_index"])
        if episode_index in seen_subset:
            raise ValueError(f"duplicate subset episode {episode_index}")
        seen_subset.add(episode_index)
        source_episode_index = int(source["source_episode_index"])
        source_path = normalize_raw_trajectory_path(
            source.get("file_path") or source.get("episode_path")
        )
        if source_path not in normalized_mapping:
            raise ValueError(
                f"subset episode {episode_index} has no RoboInter raw-path match"
            )
        full_path, mapped_views = normalized_mapping[source_path]
        by_view = {str(item.get("view")): item for item in mapped_views}
        if set(by_view) != set(CAMERA_TO_VIEW.values()):
            raise ValueError(
                f"subset episode {episode_index} does not have exactly two "
                "canonical RoboInter fixed views"
            )
        views = {}
        for camera_name, view_name in CAMERA_TO_VIEW.items():
            item = by_view[view_name]
            key = str(item.get("id") or "")
            match = re.match(r"^(\d+)_", key)
            if match is None or int(match.group(1)) != source_episode_index:
                raise ValueError(
                    f"RoboInter key/source identity mismatch for episode "
                    f"{episode_index}: {key} vs {source_episode_index}"
                )
            if key not in lmdb_keys:
                raise ValueError(f"RoboInter LMDB key is missing: {key}")
            quality = {
                field: item.get(f"Q_{field}") for field in QUALITY_FIELDS
            }
            for field, value in quality.items():
                quality_counts[field][str(value)] += 1
            views[camera_name] = {
                "view": view_name,
                "robointer_key": key,
                "quality": quality,
            }
        contract = dict(source.get("downsample_contract") or {})
        result.append({
            "schema_version": INDEX_SCHEMA_VERSION,
            "episode_index": episode_index,
            "source_episode_index": source_episode_index,
            "source_path": source_path,
            "source_file_path": full_path,
            "source_num_frames": int(source["num_frames"]),
            "annotation_num_frames": int(source["annotation_num_frames"]),
            "downsample_contract": contract,
            "views": views,
            "join_method": (
                "exact_normalized_raw_trajectory_path+source_episode_id+"
                "two_lmdb_keys"
            ),
            "source_revision": dict(source_revision),
        })
    result.sort(key=lambda row: int(row["episode_index"]))
    if [row["episode_index"] for row in result] != list(range(len(result))):
        raise ValueError("formal DROID subset index must be contiguous from zero")
    summary = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "status": "passed",
        "episodes": len(result),
        "views": 2 * len(result),
        "all_raw_paths_matched": True,
        "all_lmdb_keys_present": True,
        "all_source_ids_matched": True,
        "source_revision": dict(source_revision),
        "quality_counts_by_view": {
            field: dict(counter) for field, counter in quality_counts.items()
        },
    }
    return result, summary


def _atomic_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--source-manifest", type=Path,
        help="Defaults to DATASET/meta/droid_candidate_seed_manifest.jsonl",
    )
    parser.add_argument(
        "--robointer-root", type=Path, default=DEFAULT_ROBOINTER_ROOT,
    )
    parser.add_argument(
        "--output", type=Path,
        help="Defaults to DATASET/meta/droid_robointer_index.jsonl",
    )
    args = parser.parse_args()

    source_manifest = args.source_manifest or (
        args.dataset_root / "meta" / "droid_candidate_seed_manifest.jsonl"
    )
    output = args.output or (
        args.dataset_root / "meta" / "droid_robointer_index.jsonl"
    )
    mapping_path = (
        args.robointer_root / "robointer_meta"
        / "RoboInter_Data_RawPath_Qmapping.json"
    )
    lmdb_path = (
        args.robointer_root / "robointer_lmdb"
        / "Annotation_pure" / "annotations"
    )
    for required in (source_manifest, mapping_path, lmdb_path / "data.mdb"):
        if not required.exists():
            raise FileNotFoundError(required)

    subset_rows = _load_jsonl(source_manifest)
    with mapping_path.open("r", encoding="utf-8") as stream:
        raw_mapping = json.load(stream)
    environment = lmdb.open(
        str(lmdb_path), readonly=True, lock=False, readahead=False,
        meminit=False,
    )
    try:
        with environment.begin(buffers=True) as transaction:
            cursor = transaction.cursor()
            lmdb_keys = {
                bytes(key).decode("utf-8")
                for key in cursor.iternext(values=False)
            }
        rows, summary = build_index_rows(
            subset_rows, raw_mapping, lmdb_keys,
            source_revision=_source_revision(args.robointer_root),
        )
    finally:
        environment.close()

    _atomic_jsonl(output, rows)
    summary_path = output.with_suffix(".summary.json")
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{summary_path.name}.", suffix=".tmp",
        dir=summary_path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(summary, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, summary_path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    print(json.dumps({
        "output": str(output.resolve()),
        "summary": str(summary_path.resolve()),
        **summary,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
