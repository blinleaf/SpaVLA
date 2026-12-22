"""Build RefCOCO/RefCOCOg grounding rows with Qwen-normalized boxes."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow.parquet as pq

from .data_processor import _json_record_text_cost
from .sat_builder import _extension
from .vqa_catalog import (
    classify_referring_expression,
    exact_duplicate_digest,
    load_and_validate_mix,
)
from .vqa_source_builder import write_exposure_ordinals
from .zip_image_store import build_zip_stored_index


_UINT64 = struct.Struct("<Q")
_UINT16 = struct.Struct("<H")


def normalize_xyxy_box(
    box: list[float], *, width: float, height: float
) -> tuple[int, int, int, int]:
    if len(box) != 4 or width <= 0 or height <= 0:
        raise ValueError(f"invalid box/image size: box={box}, width={width}, height={height}")
    x1, y1, x2, y2 = map(float, box)
    if x2 < x1 or y2 < y1:
        raise ValueError(f"box is not xyxy: {box}")
    values = (
        round(1000 * x1 / width),
        round(1000 * y1 / height),
        round(1000 * x2 / width),
        round(1000 * y2 / height),
    )
    return tuple(max(0, min(1000, int(value))) for value in values)


def _grounding_record(
    *, record_id: str, image: str, expression: str, box: tuple[int, int, int, int], source: str
) -> dict[str, Any]:
    x1, y1, x2, y2 = box
    return {
        "id": record_id,
        "image": [image],
        "conversations": [
            {
                "from": "human",
                "value": (
                    f'<image>\nLocate "{expression}" in the image. Return only its '
                    "bounding box with coordinates normalized to 0-1000."
                ),
            },
            {
                "from": "gpt",
                "value": f"<|box_start|>({x1},{y1}),({x2},{y2})<|box_end|>",
            },
        ],
        "_spavla_source": source,
        "_spavla_capability": classify_referring_expression(expression),
    }


def _open_capability_handles(root: Path, capabilities):
    return {
        capability: (
            (root / f"{capability}.unique.jsonl").open("wb", buffering=8 << 20),
            (root / f"{capability}.unique.offsets.u64").open("wb", buffering=8 << 20),
            (root / f"{capability}.unique.image_counts.u8").open("wb", buffering=8 << 20),
            (root / f"{capability}.unique.text_costs.u16").open("wb", buffering=8 << 20),
        )
        for capability in capabilities
    }


def _write_record(handles, counts, seen, record):
    digest = exact_duplicate_digest(record)
    if digest in seen:
        return False
    seen.add(digest)
    capability = record["_spavla_capability"]
    rows, offsets, images, text = handles[capability]
    offset = rows.tell()
    payload = (
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    rows.write(payload)
    offsets.write(_UINT64.pack(offset))
    images.write(b"\x01")
    text.write(_UINT16.pack(min(_json_record_text_cost(record), 65535)))
    counts[capability] += 1
    return True


def _finish_capabilities(incomplete, targets, counts, config, source_name):
    result = {}
    for capability, target in targets.items():
        population = int(counts[capability])
        seed = int.from_bytes(
            hashlib.sha256(
                f"{config['seed']}\0{source_name}\0{capability}".encode("utf-8")
            ).digest()[:8],
            "little",
        )
        exposure = incomplete / f"{capability}.exposure_ordinals.u32"
        exposure_sha = write_exposure_ordinals(
            exposure, population=population, count=target, seed=seed
        )
        result[capability] = {
            "unique_rows": population,
            "target_exposures": target,
            "oversample_factor": target / population,
            "selection_seed": seed,
            "exposure_ordinals": exposure.name,
            "exposure_ordinals_sha256": exposure_sha,
            "unique_jsonl": f"{capability}.unique.jsonl",
            "unique_offsets": f"{capability}.unique.offsets.u64",
            "unique_image_counts": f"{capability}.unique.image_counts.u8",
            "unique_text_costs": f"{capability}.unique.text_costs.u16",
        }
    return result


def _close_handles(handles):
    for group in handles.values():
        for handle in group:
            handle.close()
    handles.clear()


def build_refcoco_source(config_path, output_dir=None, *, progress_every=10_000):
    config_path = Path(config_path).expanduser().resolve()
    config = load_and_validate_mix(config_path)
    source = config["sources"]["refcoco"]
    root = Path(source["root"]).expanduser().resolve()
    output = Path(
        output_dir or Path(config["output_root"]) / "sources" / "refcoco"
    ).expanduser().resolve()
    incomplete = output.with_name(output.name + ".incomplete")
    if output.exists() or incomplete.exists():
        raise FileExistsError(f"RefCOCO output/incomplete already exists: {output}")
    incomplete.mkdir(parents=True)
    archives = incomplete / "archives"
    archives.mkdir()
    targets = {str(key): int(value) for key, value in source["capabilities"].items()}
    handles = _open_capability_handles(incomplete, targets)
    counts: Counter[str] = Counter()
    seen_records: set[bytes] = set()
    seen_images: set[bytes] = set()
    input_rows = duplicates = 0
    input_files = []
    try:
        parquet_paths = sorted(root.glob(source["train_glob"]))
        if not parquet_paths:
            raise FileNotFoundError(f"no RefCOCO train shards below {root}")
        for file_index, path in enumerate(parquet_paths):
            archive_path = archives / f"{file_index:03d}_{path.stem}.zip"
            file_rows = new_images = 0
            with zipfile.ZipFile(
                archive_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True
            ) as archive:
                for batch in pq.ParquetFile(path).iter_batches(
                    batch_size=100,
                    columns=("question_id", "question", "image", "bbox", "image_size"),
                ):
                    for row in batch.to_pylist():
                        input_rows += 1
                        file_rows += 1
                        payload = row["image"].get("bytes")
                        if not payload:
                            raise ValueError(f"missing RefCOCO image bytes in {path}")
                        image_digest = hashlib.sha256(payload).digest()
                        member = f"images/{image_digest.hex()}{_extension(payload)}"
                        if image_digest not in seen_images:
                            archive.writestr(member, payload)
                            seen_images.add(image_digest)
                            new_images += 1
                        raw_box = json.loads(row["bbox"])
                        width, height = map(float, row["image_size"])
                        record = _grounding_record(
                            record_id=f"refcoco:{row['question_id']}",
                            image=member,
                            expression=str(row["question"]),
                            box=normalize_xyxy_box(raw_box, width=width, height=height),
                            source="refcoco",
                        )
                        if not _write_record(handles, counts, seen_records, record):
                            duplicates += 1
                        if progress_every and input_rows % int(progress_every) == 0:
                            print(
                                f"[refcoco] input={input_rows} unique={len(seen_records)} "
                                f"images={len(seen_images)}",
                                flush=True,
                            )
            stat = path.stat()
            input_files.append(
                {
                    "path": str(path),
                    "rows": file_rows,
                    "size_bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "archive": str(archive_path.relative_to(incomplete)),
                    "archive_new_members": new_images,
                }
            )
        _close_handles(handles)
        archive_metadata = build_zip_stored_index(
            str(archives / "*.zip"), incomplete / "images_zip_index.sqlite3"
        )
        capability_result = _finish_capabilities(
            incomplete, targets, counts, config, "refcoco"
        )
        manifest = {
            "schema_version": 1,
            "source": "refcoco",
            "reader": "indexed_qwen_jsonl",
            "allowed_split": "train",
            "media_root": str(output),
            "image_archive_index": "images_zip_index.sqlite3",
            "image_archive_metadata": archive_metadata,
            "box_format": "qwen_normalized_0_1000_xyxy",
            "input_files": input_files,
            "input_rows": input_rows,
            "unique_rows": len(seen_records),
            "exact_duplicates_removed": duplicates,
            "unique_images": len(seen_images),
            "target_exposures": sum(targets.values()),
            "capabilities": capability_result,
        }
        (incomplete / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        os.replace(incomplete, output)
        return manifest
    except BaseException:
        _close_handles(handles)
        raise

def build_refcocog_source(config_path, output_dir=None, *, progress_every=10_000):
    config_path = Path(config_path).expanduser().resolve()
    config = load_and_validate_mix(config_path)
    source = config["sources"]["refcocog"]
    annotation = Path(source["annotation"]).expanduser().resolve()
    media_root = Path(source["media_root"]).expanduser().resolve()
    archive = media_root / "coco/train2014.zip"
    output = Path(
        output_dir or Path(config["output_root"]) / "sources" / "refcocog"
    ).expanduser().resolve()
    incomplete = output.with_name(output.name + ".incomplete")
    if output.exists() or incomplete.exists():
        raise FileExistsError(f"RefCOCOg output/incomplete already exists: {output}")
    incomplete.mkdir(parents=True)
    targets = {str(key): int(value) for key, value in source["capabilities"].items()}
    handles = _open_capability_handles(incomplete, targets)
    counts: Counter[str] = Counter()
    seen_records: set[bytes] = set()
    referenced_images: set[str] = set()
    input_rows = duplicates = sentence_rows = 0
    try:
        with zipfile.ZipFile(archive) as zip_handle:
            available_members = {
                info.filename for info in zip_handle.infolist() if not info.is_dir()
            }
        parquet = pq.ParquetFile(annotation)
        for batch in parquet.iter_batches(
            batch_size=1000,
            columns=(
                "split",
                "sentences",
                "image_path",
                "bbox",
                "raw_image_info",
                "ann_id",
                "ref_id",
            ),
        ):
            for row in batch.to_pylist():
                input_rows += 1
                if str(row["split"]) not in {"train", "train2014"}:
                    raise ValueError(f"non-train RefCOCOg row in train parquet: {row['split']}")
                member = PurePosixPath(str(row["image_path"]))
                if member.parts and member.parts[0] == "coco":
                    member = PurePosixPath(*member.parts[1:])
                member_name = member.as_posix()
                if member_name not in available_members:
                    raise FileNotFoundError(f"RefCOCOg image absent from archive: {member_name}")
                referenced_images.add(member_name)
                image_info = json.loads(row["raw_image_info"])
                box = normalize_xyxy_box(
                    list(row["bbox"]),
                    width=float(image_info["width"]),
                    height=float(image_info["height"]),
                )
                sentences = list(row["sentences"] or [])
                if not sentences:
                    raise ValueError(f"RefCOCOg ref_id={row['ref_id']} has no sentences")
                for variant, sentence in enumerate(sentences):
                    expression = str(sentence.get("sent") or sentence.get("raw") or "").strip()
                    if not expression:
                        continue
                    record = _grounding_record(
                        record_id=(
                            f"refcocog:{row['ref_id']}:{sentence.get('sent_id', variant)}"
                        ),
                        image=member_name,
                        expression=expression,
                        box=box,
                        source="refcocog",
                    )
                    sentence_rows += 1
                    if not _write_record(handles, counts, seen_records, record):
                        duplicates += 1
                if progress_every and input_rows % int(progress_every) == 0:
                    print(
                        f"[refcocog] objects={input_rows} sentence_rows={sentence_rows} "
                        f"unique={len(seen_records)}",
                        flush=True,
                    )
        _close_handles(handles)
        archive_metadata = build_zip_stored_index(
            str(archive),
            incomplete / "images_zip_index.sqlite3",
            allow_external_archives=True,
        )
        capability_result = _finish_capabilities(
            incomplete, targets, counts, config, "refcocog"
        )
        stat = annotation.stat()
        manifest = {
            "schema_version": 1,
            "source": "refcocog",
            "reader": "indexed_qwen_jsonl",
            "allowed_split": "train",
            "source_annotation": str(annotation),
            "source_size_bytes": stat.st_size,
            "source_mtime_ns": stat.st_mtime_ns,
            "media_root": str(output),
            "external_image_archive": str(archive),
            "image_archive_index": "images_zip_index.sqlite3",
            "image_archive_metadata": archive_metadata,
            "box_format": "qwen_normalized_0_1000_xyxy",
            "sentence_policy": "all_train_sentences_catalogued_once_then_shuffled_cycles",
            "input_object_rows": input_rows,
            "input_sentence_rows": sentence_rows,
            "unique_rows": len(seen_records),
            "exact_duplicates_removed": duplicates,
            "referenced_images": len(referenced_images),
            "target_exposures": sum(targets.values()),
            "capabilities": capability_result,
        }
        (incomplete / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        os.replace(incomplete, output)
        return manifest
    except BaseException:
        _close_handles(handles)
        raise
