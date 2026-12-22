"""Export robot 2.2 as frame-0, CE-only VQA; Fractal defaults are preserved."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import zipfile

import av
import numpy as np
from PIL import Image

from .data_processor import _json_record_text_cost
from .vqa_source_builder import write_exposure_ordinals
from .zip_image_store import build_zip_stored_index


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def decode_frame0(video):
    """Decode the actual first frame, without image resize, flip or recompression."""
    with av.open(str(video), timeout=30.0) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        frame = next(container.decode(video=0), None)
        if frame is None or frame.pts is None or frame.pts != 0:
            raise ValueError(f"Video does not begin with a decodable timestamp-0 frame: {video}")
        return frame.to_ndarray(format="rgb24")


def qa22_record(episode, qa, member, *, source_dataset="fractal"):
    if source_dataset not in {"fractal", "bridge"}:
        raise ValueError("source_dataset must be fractal or bridge")
    if qa.get("accepted") is not True or qa.get("family") != "2.2" or qa.get("frame_indices") != [0]:
        raise ValueError("Standalone 2.2 VQA requires an accepted, frame-0 QA")
    for key in ("training_question", "question", "answer", "category", "subtype", "id"):
        if not isinstance(qa.get(key), str) or not qa[key].strip():
            raise ValueError(f"2.2 VQA is missing {key}")
    if any(token in qa["training_question"] or token in qa["answer"]
           for token in ("<image>", "<video>", "<|im_start|>", "<|im_end|>")):
        raise ValueError("2.2 VQA contains unexpected conversation/image control tokens")
    options = qa.get("options", [])
    if qa.get("format") == "single_choice":
        if [o["label"] for o in options] != list("ABCD"[:len(options)]) or not 2 <= len(options) <= 4:
            raise ValueError("2.2 choice labels must be consecutive A-D")
        if qa["answer"] not in [o["label"] for o in options]:
            raise ValueError("2.2 choice answer does not name an option")
        if any(f"{o['label']}. {o['text']}" not in qa["training_question"] for o in options):
            raise ValueError("2.2 training question lost option text")
    return {
        "id": f"{source_dataset}:{episode['episode_id']}:{qa['id']}",
        "image": [member],
        "conversations": [{"from": "human", "value": "<image>\n" + qa["training_question"]},
                          {"from": "gpt", "value": qa["answer"]}],
        "_spavla_source": f"{source_dataset}_qa22/{qa['category']}/{qa['subtype']}",
        "_spavla_capability": qa["category"],
        "_spavla_task_type": qa["subtype"],
        "_spavla_supervision": "vqa_ce_only",
        "_spavla_provenance": {"dataset": episode["dataset"], "episode_id": episode["episode_id"],
                               "qa_id": qa["id"], "frame_index": 0, "video": episode["video"],
                               "source": episode["source"], "metric": qa.get("metric"),
                               "original_question": qa["question"], "options": options},
    }


def export_qa22_vqa(*, episode_jsonl, dataset_root, output_dir, workers=4, seed=20260908,
                   source_dataset="fractal", video_key="observation.images.image"):
    if source_dataset not in {"fractal", "bridge"}:
        raise ValueError("source_dataset must be fractal or bridge")
    source = Path(episode_jsonl).expanduser().resolve()
    root = Path(dataset_root).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    incomplete = output.with_name(output.name + ".incomplete")
    if output.exists() or incomplete.exists():
        raise FileExistsError(f"Refusing to overwrite export or unfinished export: {output}")
    if workers < 1 or workers > 16:
        raise ValueError("workers must be between 1 and 16")
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    if "features" in info and info["features"].get(video_key, {}).get("dtype") != "video":
        raise ValueError(f"Unknown/non-video camera: {video_key}")
    train_start, train_end = map(int, info["splits"]["train"].split(":"))
    episodes, seen = [], set()
    with source.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("schema_version") != "robot_spatial_episode_v1" or row["dataset"] != root.name:
                raise ValueError("2.2 export input does not match normalized episode schema/dataset")
            episode = row["episode_id"]
            if type(episode) is not int or not train_start <= episode < train_end or episode in seen:
                raise ValueError(f"Invalid, duplicate or non-train episode {episode}")
            seen.add(episode)
            if row["qa_2_2"]:
                video = (root / row["video"]).resolve()
                # This V3 dataset intentionally symlinks videos to the original
                # OXE corpus. Validate the logical episode path below, not
                # containment of its resolved physical storage path.
                if Path(row["video"]).is_absolute() or ".." in Path(row["video"]).parts or not video.is_file():
                    raise ValueError(f"Invalid video source for episode {episode}")
                if row["video"] != info["video_path"].format(
                        episode_chunk=episode // info["chunks_size"], episode_index=episode,
                        video_key=video_key):
                    raise ValueError(f"Video episode mismatch for {episode}")
                episodes.append(row)
    if not episodes:
        raise ValueError("No 2.2 QA available for standalone VQA")

    def encode(episode):
        rgb = decode_frame0(root / episode["video"])
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Invalid decoded RGB frame")
        height, width = rgb.shape[:2]
        if not width / 3 <= height <= width * 3:
            raise ValueError("Frame-0 aspect ratio violates existing [1/3, 3] sample contract")
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="PNG")
        payload = buffer.getvalue()
        with Image.open(io.BytesIO(payload)) as restored:
            if not np.array_equal(np.asarray(restored.convert("RGB")), rgb):
                raise ValueError("PNG round trip changed source pixels")
        return episode, payload, {"width": width, "height": height,
                                  "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()}

    incomplete.mkdir(parents=True)
    counts, subtypes, formats = Counter(), Counter(), Counter()
    row_ids = set()
    with ExitStack() as stack:
        archive = stack.enter_context(zipfile.ZipFile(incomplete / "images.zip", "w", compression=zipfile.ZIP_STORED))
        image_audit = stack.enter_context((incomplete / "image_audit.jsonl").open("w"))
        handles = {}
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        # Bound memory: do not enqueue/retain the entire decoded image corpus.
        for start in range(0, len(episodes), workers * 4):
            for episode, image_payload, image_meta in pool.map(encode, episodes[start:start + workers * 4]):
                member = f"frames/episode_{episode['episode_id']:06d}_frame_000000.png"
                archive.writestr(member, image_payload)
                image_audit.write(json.dumps({"episode_id": episode["episode_id"], "frame_index": 0,
                    "video": episode["video"], "member": member, **image_meta}) + "\n")
                for qa in episode["qa_2_2"]:
                    record = qa22_record(episode, qa, member, source_dataset=source_dataset)
                    if record["id"] in row_ids:
                        raise ValueError(f"Duplicate 2.2 QA ID: {record['id']}")
                    row_ids.add(record["id"])
                    category = qa["category"]
                    if category not in {"spatial_relative_relation", "spatial_distance", "complex_spatial_reasoning"}:
                        raise ValueError(f"Unknown 2.2 category {category}")
                    if category not in handles:
                        handles[category] = tuple(stack.enter_context((incomplete / f"{category}.{suffix}").open("wb"))
                            for suffix in ("unique.jsonl", "unique.offsets.u64", "unique.image_counts.u8", "unique.text_costs.u16"))
                    rows, offsets, images, text = handles[category]
                    offsets.write(struct.pack("<Q", rows.tell()))
                    rows.write((json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
                    images.write(b"\x01")
                    text.write(struct.pack("<H", min(_json_record_text_cost(record), 65535)))
                    counts[category] += 1
                    subtypes[f"{category}/{qa['subtype']}"] += 1
                    formats[qa["format"]] += 1
            if start % (workers * 4 * 32) == 0 or start + workers * 4 >= len(episodes):
                print(f"[qa22-vqa] episodes={min(start + workers * 4, len(episodes))}/{len(episodes)}, QA={sum(counts.values())}", flush=True)

    index_meta = build_zip_stored_index(str(incomplete / "images.zip"), incomplete / "images_zip_index.sqlite3")
    capabilities = {}
    for category, count in sorted(counts.items()):
        exposure_name = f"{category}.exposure_ordinals.u32"
        exposure_sha = write_exposure_ordinals(incomplete / exposure_name, population=count, count=count, seed=seed)
        capabilities[category] = {
            "unique_rows": count, "target_exposures": count,
            "unique_jsonl": f"{category}.unique.jsonl", "unique_offsets": f"{category}.unique.offsets.u64",
            "unique_image_counts": f"{category}.unique.image_counts.u8",
            "unique_text_costs": f"{category}.unique.text_costs.u16",
            "exposure_ordinals": exposure_name, "exposure_ordinals_sha256": exposure_sha,
        }
    manifest = {
        "schema_version": 1, "reader": "indexed_qwen_jsonl", "source": output.name,
        "source_namespace": source_dataset, "video_key": video_key,
        "source_annotation": str(source), "source_sha256": _sha256(source),
        "source_dataset": str(root), "source_video_root": str((root / "videos").resolve()),
        "source_info_sha256": _sha256(info_path),
        "source_split": "train", "media_root": str(output),
        "image_archive_index": "images_zip_index.sqlite3", "image_archive": "images.zip",
        "image_archive_sha256": _sha256(incomplete / "images.zip"), "image_archive_metadata": index_meta,
        "base_episodes": len(episodes), "unique_rows": sum(counts.values()), "target_exposures": sum(counts.values()),
        "capabilities": capabilities, "subtypes": dict(sorted(subtypes.items())), "formats": dict(formats),
        "supervision": "CE_only; no action target/state/instruction follow-up",
        "image_policy": "exact decoded frame 0; one image per QA; lossless PNG; no resize/flip",
        "sampling_policy": "one exposure per delivered QA; no action-window expansion",
        "validation": {"all_png_rgb_round_trips_exact": True, "all_evidence_frames_zero": True,
                       "all_episodes_in_source_train_split": True,
                       "benchmark_content_dedup": "not_run_by_this_export"},
    }
    manifest["artifact_sha256"] = {p.name: _sha256(p) for p in sorted(incomplete.iterdir()) if p.is_file()}
    (incomplete / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    os.replace(incomplete, output)
    return manifest
