"""Merge episode QA from ZIP deliveries without extracting their visualizations.

Original files/pools are immutable. Exact same-ID QA duplicates are deduplicated;
any conflicting same-ID content or episode metadata fails before publication.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import zipfile

from scripts.data.prepare_robot_spatial_delivery import canonical_text, digest, normalize_qa, SCHEMA


def join_episode(rows, row, *, source_dataset="fractal"):
    episode = row["episode_id"]
    if episode not in rows:
        rows[episode] = row
        return {"new_episodes": 1, "new_qa": len(row["qa_2_1"]) + len(row["qa_2_2"])}
    old = rows[episode]
    for key in ("dataset", "episode_length", "frames", "video", "parquet"):
        if old[key] != row[key]:
            raise ValueError(f"Episode metadata conflict: {episode}/{key}")
    if canonical_text(old["original_instruction"]) != canonical_text(row["original_instruction"]):
        raise ValueError(f"Instruction conflict: {episode}")
    counts = Counter(overlap_episodes=1)
    # Validate all conflicts first; do not partially mutate the episode on failure.
    additions = {}
    for field in ("qa_2_1", "qa_2_2"):
        existing = {qa["id"]: qa for qa in old[field]}
        additions[field] = []
        for qa in row[field]:
            if qa["id"] in existing:
                if qa != existing[qa["id"]]:
                    raise ValueError(f"QA conflict: {episode}/{qa['id']}")
                counts["exact_duplicate_qa"] += 1
            else:
                additions[field].append(qa)
                counts["new_qa"] += 1
    previous = old["source"]
    sources = list(previous.get("deliveries", [copy.deepcopy(previous)]))
    if "qa_source_indices" in previous:
        owners = copy.deepcopy(previous["qa_source_indices"])
    else:
        owners = {q["id"]: [0] for field in ("qa_2_1", "qa_2_2") for q in old[field]}
    next_source = len(sources)
    sources.append(row["source"])
    for field in ("qa_2_1", "qa_2_2"):
        old[field].extend(additions[field])
        for qa in row[field]:
            owners.setdefault(qa["id"], []).append(next_source)
    old["source"] = {"episode_key": f"{source_dataset}:{episode}", "deliveries": sources,
                     "qa_source_indices": owners}
    return dict(counts)


def merge(*, base_pool=None, archives, dataset_root, output,
          source_dataset="fractal", video_key="observation.images.image"):
    if source_dataset not in {"fractal", "bridge"}:
        raise ValueError("source_dataset must be fractal or bridge")
    base_pool = Path(base_pool).resolve() if base_pool is not None else None
    root, output = map(lambda p: Path(p).resolve(), (dataset_root, output))
    incomplete = output.with_name(output.name + ".incomplete")
    if output.exists() or incomplete.exists():
        raise FileExistsError(output)
    info_path, metadata_path = root / "meta/info.json", root / "meta/episodes.jsonl"
    info = json.loads(info_path.read_text())
    if "features" in info and info["features"].get(video_key, {}).get("dtype") != "video":
        raise ValueError(f"Unknown/non-video camera: {video_key}")
    metadata = {d["episode_index"]: d for d in map(json.loads, metadata_path.open())}
    train_begin, train_end = map(int, info["splits"]["train"].split(":"))

    def validate(row):
        episode = row["episode_id"]
        if type(episode) is not int or not train_begin <= episode < train_end:
            raise ValueError(f"Invalid/non-train episode {episode}")
        local = metadata[episode]
        if row["schema_version"] != SCHEMA or row["dataset"] != root.name:
            raise ValueError(f"Wrong dataset/schema: {episode}")
        if row["episode_length"] != local["length"]:
            raise ValueError(f"Episode length mismatch: {episode}")
        if canonical_text(row["original_instruction"]) not in {canonical_text(t) for t in local["tasks"]}:
            raise ValueError(f"Local instruction mismatch: {episode}")
        frames = row["frames"]
        if frames["indexing"] != "zero_based" or frames["before"] != 0 or frames["after"] != local["length"] - 1:
            raise ValueError(f"Frame contract mismatch: {episode}")
        for frame in (frames["before"], frames["midpoint_auxiliary"], frames["after"]):
            if type(frame) is not int or not 0 <= frame < local["length"]:
                raise ValueError(f"Invalid frame index: {episode}/{frame}")
        chunk = episode // info["chunks_size"]
        expected = {
            "video": info["video_path"].format(episode_chunk=chunk, episode_index=episode, video_key=video_key),
            "parquet": info["data_path"].format(episode_chunk=chunk, episode_index=episode),
        }
        for key, value in expected.items():
            if row[key] != value or not (root / value).is_file():
                raise ValueError(f"Missing/misaligned {key}: {episode}")
        seen = set()
        for field, family in (("qa_2_1", "2.1"), ("qa_2_2", "2.2")):
            for qa in row[field]:
                if qa["id"] in seen or qa.get("accepted") is not True or qa["family"] != family:
                    raise ValueError(f"Invalid/duplicate QA: {episode}/{qa['id']}")
                seen.add(qa["id"])
                if normalize_qa(qa, local["length"]) != qa:
                    raise ValueError(f"Normalized QA mismatch: {episode}/{qa['id']}")
                if family == "2.2" and qa["frame_indices"] != [0]:
                    raise ValueError(f"2.2 requires frame 0: {episode}/{qa['id']}")

    rows, reports, rejected, empty_deliveries = {}, [], [], []
    base_sha = None
    if base_pool is not None:
        base_manifest = json.loads((base_pool / "manifest.json").read_text())
        base_file = base_pool / "episodes.jsonl"
        base_sha = digest(base_file)
        if base_sha != base_manifest["files"]["episodes"]["sha256"]:
            raise ValueError("Base episode pool fingerprint changed")
        with base_file.open() as stream:
            for row in map(json.loads, stream):
                validate(row)
                if row["episode_id"] in rows:
                    raise ValueError("Duplicate base episode")
                rows[row["episode_id"]] = row
    initial_count = len(rows)
    for path in sorted(map(lambda p: Path(p).resolve(), archives)):
        print(f"[merge] checking {path.name}", flush=True)
        before = path.stat()
        fingerprint = digest(path)
        counts, seen = Counter(), set()
        with zipfile.ZipFile(path) as archive:
            members = sorted(n for n in archive.namelist() if f"/annotations/{source_dataset}/episode_" in "/" + n and n.endswith("_spatial_qa.json"))
            if not members or len(members) != len(set(members)):
                raise ValueError(f"Missing/duplicate annotation members: {path}")
            for member in members:
                parts = PurePosixPath(member)
                if parts.is_absolute() or ".." in parts.parts:
                    raise ValueError(f"Unsafe member path: {member}")
                payload = archive.read(member)  # zipfile also checks this member's CRC.
                obj = json.loads(payload)
                episode = obj["episode_idx"]
                if (obj["schema_version"] != "spatial_qa_delivery_v1" or obj["dataset"] != source_dataset
                        or type(episode) is not int or obj["episode_key"] != f"{source_dataset}:{episode}" or episode in seen
                        or parts.name != f"episode_{episode:06d}_spatial_qa.json"):
                    raise ValueError(f"Invalid delivery identity: {member}")
                camera = obj["source"]["lerobot"].get("camera")
                if camera is not None and camera != video_key.rsplit(".", 1)[-1]:
                    raise ValueError(f"Delivery camera mismatch: {member}/{camera}")
                seen.add(episode)
                counts["episode_files"] += 1
                if obj.get("success") is not True:
                    if obj["qa_pairs"]:
                        raise ValueError(f"Failed delivery unexpectedly has QA: {member}")
                    empty_deliveries.append({"archive": str(path), "member": member,
                        "episode_id": episode, "status": obj.get("status"), "error": obj.get("error"),
                        "sha256": hashlib.sha256(payload).hexdigest()})
                    counts["empty_failed_records"] += 1
                    continue
                local = metadata[episode]
                family_rows = {"2.1": [], "2.2": []}
                for qa in obj["qa_pairs"]:
                    if qa.get("accepted") is not True:
                        rejected.append({"archive": str(path), "member": member, "qa": qa, "reason": "not_accepted"})
                        continue
                    normalized = normalize_qa(qa, local["length"])
                    family_rows[normalized["family"]].append(normalized)
                    counts[normalized["family"]] += 1
                row = {"schema_version": SCHEMA, "dataset": root.name, "episode_id": episode,
                    "episode_length": local["length"], "original_instruction": obj["original_instruction"],
                    "frames": obj["frames"], "qa_2_1": family_rows["2.1"], "qa_2_2": family_rows["2.2"],
                    "video": obj["source"]["lerobot"]["video"],
                    "parquet": info["data_path"].format(episode_chunk=episode // info["chunks_size"], episode_index=episode),
                    "source": {"delivery_archive": str(path), "archive_sha256": fingerprint,
                        "delivery_member": member, "sha256": hashlib.sha256(payload).hexdigest(),
                        "episode_key": obj["episode_key"], "upstream": obj["source"]}}
                validate(row)
                counts.update(join_episode(rows, row, source_dataset=source_dataset))
            indexes = [n for n in archive.namelist() if n.count("/") == 1 and n.endswith("/merged_index.json")]
            for index in indexes:
                declared = json.loads(archive.read(index))["records"]
                if {r["episode_key"] for r in declared} != {f"{source_dataset}:{e}" for e in seen}:
                    raise ValueError(f"Merged index mismatch: {path}/{index}")
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Archive changed while being read: {path}")
        report = {"archive": str(path), "sha256": fingerprint, "counts": dict(counts)}
        reports.append(report)
        print(json.dumps(report), flush=True)

    counts, categories, formats = Counter(), Counter(), Counter()
    incomplete.mkdir(parents=True)
    files = {}
    def write_jsonl(name, records):
        target = incomplete / name
        with target.open("x") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        return {"path": str(output / name), "sha256": digest(target), "size_bytes": target.stat().st_size}

    ordered = [rows[k] for k in sorted(rows)]
    for row in ordered:
        validate(row)
        counts["episodes"] += 1
        counts["episodes_with_both"] += bool(row["qa_2_1"] and row["qa_2_2"])
        for field, family in (("qa_2_1", "2.1"), ("qa_2_2", "2.2")):
            counts[f"episodes_with_{family}"] += bool(row[field])
            counts[family] += len(row[field])
            for qa in row[field]:
                categories[f"{family}/{qa['category']}/{qa['subtype']}"] += 1
                formats[f"{family}/{qa['format']}"] += 1
    files["episodes"] = write_jsonl("episodes.jsonl", ordered)
    for field, family in (("qa_2_1", "2.1"), ("qa_2_2", "2.2")):
        files[family] = write_jsonl(f"{field}.jsonl", (
            {"episode_id": row["episode_id"], "original_instruction": row["original_instruction"], "qa": qa, "source": row["source"]}
            for row in ordered for qa in row[field]))
    files["rejected"] = write_jsonl("rejected.jsonl", rejected)
    manifest = {"schema_version": "robot_spatial_pool_manifest_v1", "dataset_root": str(root),
        "source_dataset": source_dataset, "video_key": video_key,
        "base_pool": str(base_pool) if base_pool is not None else None, "base_episodes_sha256": base_sha, "base_episode_count": initial_count,
        "new_episode_count": len(rows) - initial_count, "deliveries": reports,
        "empty_failed_deliveries": empty_deliveries,
        "empty_failed_episodes_recovered": sum(record["episode_id"] in rows for record in empty_deliveries),
        "merge_policy": "union by episode and QA id; exact duplicates once; conflicts fail, never overwrite",
        "counts": dict(counts), "categories": dict(sorted(categories.items())), "formats": dict(formats),
        "rejected_qa": len(rejected), "files": files,
        "local_metadata": {"episodes_sha256": digest(metadata_path), "info_sha256": digest(info_path)},
        "image_processing": "none; original LeRobot videos retained, delivery visualizations unused",
        "runtime_sampling_policy": "selected by runtime config; missing 2.1 -> type1; 2.2 standalone frame-0 VQA",
        "validation": "all episode metadata, train split, QA structure/options/evidence, local video/parquet paths checked; semantic label correctness not inferred"}
    (incomplete / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    os.replace(incomplete, output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-pool", help="Optional existing normalized pool; omit for initial ZIP import")
    parser.add_argument("--source-dataset", choices=("fractal", "bridge"), default="fractal")
    parser.add_argument("--video-key", default="observation.images.image")
    parser.add_argument("--archive", action="append", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = merge(base_pool=args.base_pool, archives=args.archive, dataset_root=args.dataset_root, output=args.output,
                   source_dataset=args.source_dataset, video_key=args.video_key)
    print(json.dumps({"counts": report["counts"], "rejected_qa": report["rejected_qa"], "output": args.output}, indent=2))
