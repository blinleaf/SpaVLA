#!/usr/bin/env python3
"""Build audited DROID v2/v3 <-> IPEC episode identity tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping

from annotator.datasets.droid.episode_mapping import (
    MAPPING_SCHEMA_VERSION,
    build_v2_to_ipec_mapping,
    build_v3_to_ipec_mapping,
    load_episode_metadata,
)


DEFAULT_IPEC = Path(
    "data/droid_1.0.0_lerobot"
)
DEFAULT_V2 = Path(
    "data/"
    "droid_1.0.0_lerobot_7.5fps_v2"
)
DEFAULT_OUTPUT = Path("outputs/droid_episode_id_mapping_20260828")


def _atomic_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return count


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _atomic_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty mapping CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_candidate_manifest(path: Path) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            episode_id = int(row["episode_index"])
            if episode_id in result:
                raise ValueError(
                    f"duplicate IPEC candidate {episode_id} at {path}:{line_number}"
                )
            if row.get("eligible") is True and not row.get("rejection_reasons"):
                result[episode_id] = row
    return result


def _remap_candidates(
    candidates: Mapping[int, Mapping[str, Any]],
    mapping: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for identity in mapping:
        ipec_id = int(identity["ipec_episode_id"])
        source = candidates.get(ipec_id)
        if source is None:
            continue
        row = dict(source)
        row.update({
            "episode_index": int(identity["v3_episode_id"]),
            "v3_episode_index": int(identity["v3_episode_id"]),
            "v2_episode_index": int(identity["v2_episode_id"]),
            "ipec_episode_index": ipec_id,
            "episode_id_mapping_schema": MAPPING_SCHEMA_VERSION,
            "episode_id_mapping_verified": True,
        })
        result.append(row)
    result.sort(key=lambda row: int(row["episode_index"]))
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ipec-root", type=Path, default=DEFAULT_IPEC)
    parser.add_argument("--v2-root", type=Path, default=DEFAULT_V2)
    parser.add_argument(
        "--v3-root",
        type=Path,
        default=None,
        help="Training v3 root. If omitted, only the v2/IPEC baseline is built.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--state-decimals", type=int, default=6)
    parser.add_argument(
        "--candidate-manifest",
        type=Path,
        default=None,
        help="Optional IPEC candidate manifest to remap into v3 episode IDs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    v2_rows = build_v2_to_ipec_mapping(args.ipec_root, args.v2_root)
    ipec_metadata = load_episode_metadata(args.ipec_root)
    ipec_episode_count = len(ipec_metadata)
    v2_jsonl = args.output_dir / "droid_v2_to_ipec_episode_map.jsonl"
    v2_csv = args.output_dir / "droid_v2_to_ipec_episode_map.csv"
    _atomic_jsonl(v2_jsonl, v2_rows)
    _atomic_csv(v2_csv, v2_rows)
    mapped_ipec_ids = {int(row["ipec_episode_id"]) for row in v2_rows}
    dropped_rows = [
        {
            "schema_version": MAPPING_SCHEMA_VERSION,
            "ipec_episode_id": row.episode_id,
            "ipec_15fps_length": row.length,
            "v2_episode_id": None,
            "reason": "zero_length_after_2x_downsample_and_terminal_drop",
            "verified": True,
        }
        for row in ipec_metadata
        if row.episode_id not in mapped_ipec_ids
    ]
    dropped_jsonl = args.output_dir / "droid_ipec_not_in_v2.jsonl"
    _atomic_jsonl(dropped_jsonl, dropped_rows)

    summary: dict[str, Any] = {
        "schema_version": MAPPING_SCHEMA_VERSION,
        "status": "v2_baseline_only",
        "ipec_root": str(args.ipec_root.resolve()),
        "v2_root": str(args.v2_root.resolve()),
        "v2_mapped_episodes": len(v2_rows),
        "v2_dropped_ipec_episodes": ipec_episode_count - len(v2_rows),
        "v2_mapping_jsonl": str(v2_jsonl),
        "v2_mapping_jsonl_sha256": _sha256(v2_jsonl),
        "v2_mapping_csv": str(v2_csv),
        "v2_mapping_csv_sha256": _sha256(v2_csv),
        "ipec_not_in_v2_jsonl": str(dropped_jsonl),
        "ipec_not_in_v2_jsonl_sha256": _sha256(dropped_jsonl),
        "v3_mapping_generated": False,
    }

    if args.v3_root is not None:
        v3_rows = build_v3_to_ipec_mapping(
            args.ipec_root,
            args.v2_root,
            args.v3_root,
            workers=args.workers,
            state_decimals=args.state_decimals,
        )
        v3_jsonl = args.output_dir / "droid_v3_to_ipec_episode_map.jsonl"
        v3_csv = args.output_dir / "droid_v3_to_ipec_episode_map.csv"
        inverse_path = args.output_dir / "droid_ipec_to_v3_episode_map.json"
        _atomic_jsonl(v3_jsonl, v3_rows)
        _atomic_csv(v3_csv, v3_rows)
        _atomic_json(
            inverse_path,
            {
                str(row["ipec_episode_id"]): int(row["v3_episode_id"])
                for row in v3_rows
            },
        )
        summary.update({
            "status": "v3_mapping_verified",
            "v3_root": str(args.v3_root.resolve()),
            "v3_mapped_episodes": len(v3_rows),
            "v3_mapping_generated": True,
            "v3_mapping_jsonl": str(v3_jsonl),
            "v3_mapping_jsonl_sha256": _sha256(v3_jsonl),
            "v3_mapping_csv": str(v3_csv),
            "v3_mapping_csv_sha256": _sha256(v3_csv),
            "ipec_to_v3_json": str(inverse_path),
            "ipec_to_v3_json_sha256": _sha256(inverse_path),
            "state_quantization_decimals": args.state_decimals,
        })
        if args.candidate_manifest is not None:
            candidates = _read_candidate_manifest(args.candidate_manifest)
            remapped = _remap_candidates(candidates, v3_rows)
            output = args.output_dir / "droid_v3_gt_candidates.jsonl"
            _atomic_jsonl(output, remapped)
            summary.update({
                "input_ipec_candidates": len(candidates),
                "mapped_v3_candidates": len(remapped),
                "v3_candidate_manifest": str(output),
                "v3_candidate_manifest_sha256": _sha256(output),
            })
    elif args.candidate_manifest is not None:
        raise ValueError("--candidate-manifest requires --v3-root")

    summary_path = args.output_dir / "summary.json"
    _atomic_json(summary_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
