"""Normalize episode-level 2.1/2.2 QA without rewriting source files or images.

The delivery's old index can lag behind a merge. Enumerate actual episode JSON
files and compare them to merged_index.json, then join to local LeRobot metadata.
This produces an annotation pool, not a decision about runtime image selection.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


SCHEMA = "robot_spatial_episode_v1"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def canonical_text(text: str) -> str:
    return " ".join(text.lower().split())


def normalize_qa(qa: dict, episode_length: int) -> dict:
    """Keep targets verbatim; add separate, complete choice prompts if needed."""
    family = str(qa.get("id", ""))[:3]
    if family not in {"2.1", "2.2"}:
        raise ValueError(f"unsupported QA id {qa.get('id')!r}")
    for key in ("question", "answer", "category", "subtype", "task_family"):
        if not isinstance(qa.get(key), str) or not qa[key].strip():
            raise ValueError(f"missing/non-text {key}")
    if any(token in qa["question"] or token in qa["answer"] for token in
           ("<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|vision_start|>")):
        raise ValueError("raw text contains chat/visual control tokens")
    frames = qa.get("frame_indices")
    if not isinstance(frames, list) or not frames:
        raise ValueError("missing evidence frames")
    if any(type(frame) is not int or not 0 <= frame < episode_length for frame in frames):
        raise ValueError(f"evidence frames out of bounds: {frames!r}")
    expected_family = ("spatial_operation_instruction" if family == "2.1"
                       else "spatial_relation_qa")
    if qa["task_family"] != expected_family:
        raise ValueError("QA id and task_family disagree")
    options = qa.get("options", [])
    if not isinstance(options, list):
        raise ValueError("options must be a list")
    prompt = qa["question"]
    if qa.get("format") == "single_choice":
        if not 2 <= len(options) <= 4:
            raise ValueError("single-choice QA requires 2--4 options")
        labels = [option.get("label") for option in options]
        if labels != list("ABCD"[:len(options)]):
            raise ValueError(f"invalid/duplicate option labels: {labels!r}")
        if qa["answer"] not in labels:
            raise ValueError("single-choice target must name an existing option")
        if any(not isinstance(option.get("text"), str) or not option["text"].strip()
               for option in options):
            raise ValueError("empty option text")
        prompt += "\n" + "\n".join(f"{o['label']}. {o['text']}" for o in options)
        prompt += "\nAnswer with the option letter only."
    elif options:
        raise ValueError("non-choice QA unexpectedly contains options")
    elif qa.get("format") not in {"instruction", "direct_answer"}:
        raise ValueError(f"unsupported QA format {qa.get('format')!r}")
    return {**qa, "family": family, "training_question": prompt}


def prepare(source: Path, dataset_root: Path, output: Path) -> dict:
    source, dataset_root, output = source.resolve(), dataset_root.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory; refusing to overwrite {output}")
    info_path = dataset_root / "meta/info.json"
    episodes_path = dataset_root / "meta/episodes.jsonl"
    info = json.loads(info_path.read_text())
    episodes = {}
    with episodes_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            episode_id = int(row["episode_index"])
            if episode_id in episodes:
                raise ValueError(f"duplicate local episode {episode_id}")
            episodes[episode_id] = row
    annotation_paths = sorted((source / "annotations/fractal").glob("episode_*_spatial_qa.json"))
    if not annotation_paths:
        raise ValueError(f"No episode annotations found under {source}")
    merged = json.loads((source / "merged_index.json").read_text())
    declared_keys = {record["episode_key"] for record in merged["records"]}
    rows, rejected = [], []
    files_fingerprint = hashlib.sha256()
    seen = set()
    counts, categories, formats, evidence = Counter(), Counter(), Counter(), Counter()
    for path in annotation_paths:
        content = path.read_bytes()
        sha = hashlib.sha256(content).hexdigest()
        files_fingerprint.update(f"{path.relative_to(source)}\0{sha}\n".encode())
        obj = json.loads(content)
        episode_id = obj["episode_idx"]
        key = obj["episode_key"]
        if key in seen or type(episode_id) is not int or key != f"fractal:{episode_id}":
            raise ValueError(f"invalid/duplicate episode identity in {path}")
        seen.add(key)
        if obj.get("schema_version") != "spatial_qa_delivery_v1":
            raise ValueError(f"unsupported delivery schema in {path}")
        metadata = episodes.get(episode_id)
        if metadata is None:
            raise ValueError(f"local dataset missing episode {episode_id}")
        length = int(metadata["length"])
        original = obj["original_instruction"]
        if canonical_text(original) not in {canonical_text(t) for t in metadata["tasks"]}:
            raise ValueError(f"original instruction differs from local episode {episode_id}")
        frames = obj["frames"]
        if frames["indexing"] != "zero_based" or frames["before"] != 0 or frames["after"] != length - 1:
            raise ValueError(f"episode frame contract differs for {episode_id}")
        chunk = episode_id // int(info["chunks_size"])
        video_relative = info["video_path"].format(
            episode_chunk=chunk, episode_index=episode_id,
            video_key="observation.images.image",
        )
        parquet_relative = info["data_path"].format(episode_chunk=chunk, episode_index=episode_id)
        for relative in (video_relative, parquet_relative):
            if not (dataset_root / relative).is_file():
                raise FileNotFoundError(dataset_root / relative)
        source_video = obj["source"]["lerobot"]["video"]
        if source_video != video_relative:
            raise ValueError(f"source/local video mapping differs for {episode_id}")
        family_rows = {"2.1": [], "2.2": []}
        qa_ids = set()
        for qa in obj["qa_pairs"]:
            if qa.get("accepted") is not True:
                rejected.append({"episode_id": episode_id, "qa": qa, "reason": "not_accepted"})
                continue
            if qa["id"] in qa_ids:
                raise ValueError(f"duplicate QA id {episode_id}/{qa['id']}")
            qa_ids.add(qa["id"])
            try:
                normalized = normalize_qa(qa, length)
            except (TypeError, ValueError, KeyError) as error:
                rejected.append({"episode_id": episode_id, "qa": qa, "reason": str(error)})
                continue
            family = normalized["family"]
            family_rows[family].append(normalized)
            counts[family] += 1
            categories[f"{family}/{qa['category']}/{qa['subtype']}"] += 1
            formats[f"{family}/{qa['format']}"] += 1
            frame_label = ("start_only" if qa["frame_indices"] == [0] else
                           "includes_start" if 0 in qa["frame_indices"] else "without_start")
            evidence[f"{family}/{frame_label}"] += 1
        counts["episodes"] += 1
        if family_rows["2.1"] and family_rows["2.2"]:
            counts["episodes_with_both"] += 1
        for family in family_rows:
            if family_rows[family]:
                counts[f"episodes_with_{family}"] += 1
        rows.append({
            "schema_version": SCHEMA, "dataset": dataset_root.name,
            "episode_id": episode_id, "episode_length": length,
            "original_instruction": original, "frames": frames,
            "qa_2_1": family_rows["2.1"], "qa_2_2": family_rows["2.2"],
            "video": video_relative, "parquet": parquet_relative,
            "source": {"delivery_file": str(path), "sha256": sha,
                       "episode_key": key, "upstream": obj["source"]},
        })
    if seen != declared_keys:
        raise ValueError(f"merged index mismatch: files_only={seen-declared_keys}, index_only={declared_keys-seen}")
    rows.sort(key=lambda row: row["episode_id"])
    output.mkdir(parents=True)

    def write_jsonl(name, items):
        path = output / name
        with path.open("x") as stream:
            for item in items:
                stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        return {"path": str(path), "sha256": digest(path), "size_bytes": path.stat().st_size}

    files = {"episodes": write_jsonl("episodes.jsonl", rows)}
    for family, field in (("2.1", "qa_2_1"), ("2.2", "qa_2_2")):
        files[family] = write_jsonl(f"qa_{family.replace('.', '_')}.jsonl", (
            {"episode_id": row["episode_id"], "original_instruction": row["original_instruction"],
             "qa": qa, "source": row["source"]} for row in rows for qa in row[field]
        ))
    files["rejected"] = write_jsonl("rejected.jsonl", rejected)
    report = {
        "schema_version": "robot_spatial_pool_manifest_v1",
        "source_root": str(source), "dataset_root": str(dataset_root),
        "source_files_sha256": files_fingerprint.hexdigest(),
        "local_metadata": {"episodes_sha256": digest(episodes_path), "info_sha256": digest(info_path)},
        "counts": dict(counts), "categories": dict(sorted(categories.items())),
        "formats": dict(formats), "evidence_frames": dict(evidence),
        "rejected_qa": len(rejected), "files": files,
        "old_index_episodes": len(json.loads((source / "annotations/index.json").read_text())["episodes"]),
        "image_processing": "none; original LeRobot videos retained",
        "runtime_image_policy": "not_selected_by_data_preparation",
        "runtime_sampling_policy": "not_selected_by_data_preparation",
        "action_horizon": "runtime_chunk_size; episode QA is not a chunk displacement label",
    }
    with (output / "manifest.json").open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = prepare(args.source, args.dataset_root, args.output)
    print(json.dumps({"counts": report["counts"], "rejected_qa": report["rejected_qa"],
                      "manifest": str(args.output / "manifest.json")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
