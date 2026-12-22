"""Convert VST-500K retained categories to indexed, inode-safe Qwen rows."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import struct
import zipfile
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .data_processor import _json_record_text_cost
from .sat_builder import _extension
from .vqa_catalog import (
    exact_duplicate_digest,
    load_and_validate_mix,
    normalize_composite_choice_answers,
    qwen_record_eligibility,
    record_question_answer,
)
from .vqa_source_builder import write_exposure_ordinals
from .vst_bbox import normalize_vst_bbox_record, parse_vst_image_metadata
from .zip_image_store import build_zip_stored_index


_UINT64 = struct.Struct("<Q")
_UINT16 = struct.Struct("<H")
_CATEGORY_TO_CAPABILITY = {
    "si_distance": "distance",
    "si_depth_comparison": "depth_comparison",
    "si_measurement": "measurement",
    "mi_camera_motion": "camera_motion",
    "mi_correspondence": "correspondence",
    "mi_object_object_relation": "object_relation",
}


def _metadata_fingerprint(path: Path, parquet: pq.ParquetFile) -> dict[str, Any]:
    stat = path.stat()
    row_groups = [
        int(parquet.metadata.row_group(index).num_rows)
        for index in range(parquet.num_row_groups)
    ]
    payload = json.dumps(
        [path.name, stat.st_size, stat.st_mtime_ns, parquet.metadata.num_rows, row_groups],
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "rows": int(parquet.metadata.num_rows),
        "row_groups": len(row_groups),
        "metadata_sha256": hashlib.sha256(payload).hexdigest(),
    }


def _mark_record(
    row: dict[str, Any],
    members: list[str],
    capability: str,
    record_id: str,
    *,
    image_payloads: list[bytes] | None = None,
) -> dict[str, Any]:
    record = {
        "id": str(row.get("id") or record_id),
        "image": members,
        "conversations": _normalize_conversations(
            row["conversations"], image_count=len(members)
        ),
        "_spavla_source": "vst",
        "_spavla_capability": capability,
        "_spavla_raw_type": row.get("type"),
        "_spavla_data_source": row.get("data_source"),
    }
    raw_metadata = row.get("meta_info")
    if raw_metadata not in (None, ""):
        record["_spavla_vst_image_metadata"] = parse_vst_image_metadata(
            raw_metadata, image_count=len(members)
        )
    if image_payloads is not None:
        record, _ = normalize_vst_bbox_record(record, image_payloads)
    return record


def _normalize_conversations(
    conversations: list[dict[str, Any]], *, image_count: int
) -> list[dict[str, Any]]:
    """Convert VST's raw Qwen pad markers to the repository's ``<image>`` ABI.

    Single-image VST rows usually omit a media marker entirely, while
    multi-image rows use ``<|image_pad|>``. The generic dataset contract accepts
    neither: it requires exactly one ``<image>`` marker per ordered image. Keep
    the original text and add/replace only those serialization markers.
    """

    normalized = []
    first_human = None
    for index, raw in enumerate(conversations or []):
        turn = dict(raw)
        value = str(turn.get("value", ""))
        value = (
            value.replace("<|vision_start|>", "")
            .replace("<|vision_end|>", "")
            .replace("<|image_pad|>", "<image>")
        )
        turn["value"] = value
        if first_human is None and str(turn.get("from", "")).casefold() in {
            "human",
            "user",
        }:
            first_human = index
        normalized.append(turn)
    marker_count = sum(str(turn.get("value", "")).count("<image>") for turn in normalized)
    if marker_count == 0 and image_count and first_human is not None:
        normalized[first_human]["value"] = (
            "<image>" * int(image_count) + "\n" + normalized[first_human]["value"]
        )
    return normalized


def _read_archive_index_metadata(index_path: Path) -> tuple[dict[str, int], dict[str, int]]:
    connection = sqlite3.connect(f"file:{index_path}?mode=ro", uri=True)
    try:
        metadata = {
            str(key): int(json.loads(value))
            for key, value in connection.execute("SELECT key, value FROM metadata")
        }
        members = {
            str(relative_path): int(member_count)
            for relative_path, member_count in connection.execute(
                "SELECT relative_path, member_count FROM archives ORDER BY archive_id"
            )
        }
    finally:
        connection.close()
    return metadata, members


class _ReuseArchive:
    def writestr(self, member: str, payload: bytes) -> None:
        del member, payload


def build_vst_source(
    config_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    progress_every: int = 10_000,
    reuse_completed_archives: bool = False,
) -> dict[str, Any]:
    config_path = Path(config_path).expanduser().resolve()
    config = load_and_validate_mix(config_path)
    source = config["sources"]["vst"]
    root = Path(source["root"]).expanduser().resolve()
    output = Path(
        output_dir or Path(config["output_root"]) / "sources" / "vst"
    ).expanduser().resolve()
    incomplete = output.with_name(output.name + ".incomplete")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite completed source: {output}")
    if incomplete.exists() and not reuse_completed_archives:
        raise FileExistsError(
            f"incomplete source exists: {incomplete}; audit it before retrying"
        )
    if incomplete.exists():
        if (incomplete / "manifest.json").exists():
            raise FileExistsError(
                f"refusing archive reuse when an incomplete manifest exists: {incomplete}"
            )
        if not (incomplete / "images_zip_index.sqlite3").is_file():
            raise FileNotFoundError(
                f"archive reuse requires images_zip_index.sqlite3 in {incomplete}"
            )
    else:
        incomplete.mkdir(parents=True)
    archives_dir = incomplete / "archives"
    if reuse_completed_archives:
        if not archives_dir.is_dir():
            raise FileNotFoundError(archives_dir)
    else:
        archives_dir.mkdir()

    targets = {str(key): int(value) for key, value in source["capabilities"].items()}
    if set(targets) != set(_CATEGORY_TO_CAPABILITY.values()):
        raise ValueError("VST capability config does not match retained categories")
    handles = {}
    counts: Counter[str] = Counter()
    image_counts: dict[str, Counter[int]] = {
        capability: Counter() for capability in targets
    }
    answer_formats: Counter[str] = Counter()
    composite_choice_answers_reduced = 0
    rejection_counts: Counter[str] = Counter()
    seen_records: set[bytes] = set()
    seen_images: set[bytes] = set()
    input_files = []
    input_rows = eligible_rows = 0

    try:
        for capability in targets:
            handles[capability] = (
                (incomplete / f"{capability}.unique.jsonl").open("wb", buffering=8 << 20),
                (incomplete / f"{capability}.unique.offsets.u64").open("wb", buffering=8 << 20),
                (incomplete / f"{capability}.unique.image_counts.u8").open("wb", buffering=8 << 20),
                (incomplete / f"{capability}.unique.text_costs.u16").open("wb", buffering=8 << 20),
            )

        files = []
        for category, capability in _CATEGORY_TO_CAPABILITY.items():
            category_files = sorted((root / category).glob("*.parquet"))
            if not category_files:
                raise FileNotFoundError(f"no parquet files in {root / category}")
            files.extend((category, capability, path) for path in category_files)

        reused_metadata = reused_member_counts = None
        if reuse_completed_archives:
            reused_metadata, reused_member_counts = _read_archive_index_metadata(
                incomplete / "images_zip_index.sqlite3"
            )
            if int(reused_metadata.get("archive_count", -1)) != len(files):
                raise ValueError(
                    "existing VST archive count does not match the retained parquet set"
                )

        for file_index, (category, capability, parquet_path) in enumerate(files):
            parquet = pq.ParquetFile(parquet_path)
            fingerprint = _metadata_fingerprint(parquet_path, parquet)
            archive_path = archives_dir / f"{file_index:04d}_{parquet_path.stem}.zip"
            row_in_file = 0
            archive_members = 0
            archive_context = (
                nullcontext(_ReuseArchive())
                if reuse_completed_archives
                else zipfile.ZipFile(
                    archive_path,
                    "w",
                    compression=zipfile.ZIP_STORED,
                    allowZip64=True,
                )
            )
            with archive_context as archive:
                row_columns = [
                    name
                    for name in (
                        "id",
                        "images",
                        "conversations",
                        "type",
                        "data_source",
                        "meta_info",
                    )
                    if name in parquet.schema_arrow.names
                ]
                for batch in parquet.iter_batches(
                    batch_size=10,
                    columns=row_columns,
                ):
                    for row in batch.to_pylist():
                        input_rows += 1
                        current_row = row_in_file
                        row_in_file += 1
                        images = list(row.get("images") or [])
                        members = []
                        image_payloads = []
                        missing_image = False
                        for image in images:
                            payload = image.get("bytes") if isinstance(image, dict) else None
                            if not payload:
                                missing_image = True
                                break
                            image_digest = hashlib.sha256(payload).digest()
                            image_payloads.append(payload)
                            member = f"images/{image_digest.hex()}{_extension(payload)}"
                            if image_digest not in seen_images:
                                archive.writestr(member, payload)
                                seen_images.add(image_digest)
                                archive_members += 1
                            members.append(member)
                        if missing_image:
                            rejection_counts["missing_embedded_image"] += 1
                            continue
                        record = _mark_record(
                            row,
                            members,
                            capability,
                            f"{category}:{parquet_path.stem}:{current_row}",
                            image_payloads=image_payloads,
                        )
                        record, reduced = normalize_composite_choice_answers(record)
                        composite_choice_answers_reduced += reduced
                        accepted, reason, image_count = qwen_record_eligibility(
                            record,
                            max_images=int(config["stream"]["max_images"]),
                            reject_video=True,
                        )
                        if not accepted:
                            rejection_counts[reason] += 1
                            continue
                        eligible_rows += 1
                        digest = exact_duplicate_digest(record)
                        if digest in seen_records:
                            rejection_counts["exact_duplicate"] += 1
                            continue
                        seen_records.add(digest)
                        rows_handle, offsets_handle, images_handle, text_handle = handles[
                            capability
                        ]
                        offset = rows_handle.tell()
                        payload = (
                            json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                            + "\n"
                        ).encode("utf-8")
                        rows_handle.write(payload)
                        offsets_handle.write(_UINT64.pack(offset))
                        images_handle.write(bytes((image_count,)))
                        text_handle.write(
                            _UINT16.pack(min(_json_record_text_cost(record), 65535))
                        )
                        counts[capability] += 1
                        image_counts[capability][image_count] += 1
                        _, answer = record_question_answer(record)
                        if "<think>" in answer and "<answer>" in answer:
                            answer_formats["think_answer"] += 1
                        elif len(answer.split()) == 1:
                            answer_formats["single_token_or_word"] += 1
                        else:
                            answer_formats["direct_text"] += 1
                        if progress_every and len(seen_records) % int(progress_every) == 0:
                            print(
                                f"[vst] unique_rows={len(seen_records)} input={input_rows} "
                                f"unique_images={len(seen_images)}",
                                flush=True,
                            )
            if reuse_completed_archives:
                relative_archive = str(archive_path.relative_to(incomplete))
                expected_members = reused_member_counts.get(relative_archive)
                if expected_members != archive_members:
                    raise ValueError(
                        f"reused archive member count mismatch for {relative_archive}: "
                        f"index={expected_members}, rebuilt={archive_members}"
                    )
            input_files.append(
                {
                    "category": category,
                    "capability": capability,
                    "path": str(parquet_path),
                    **fingerprint,
                    "archive": str(archive_path.relative_to(incomplete)),
                    "archive_new_members": archive_members,
                }
            )
            print(
                f"[vst] file={file_index + 1}/{len(files)} {parquet_path.name} "
                f"rows={row_in_file} new_images={archive_members}",
                flush=True,
            )

        for group in handles.values():
            for handle in group:
                handle.close()
        handles.clear()
        if reuse_completed_archives:
            zip_metadata = reused_metadata
            if int(zip_metadata.get("entry_count", -1)) != len(seen_images):
                raise ValueError(
                    "reused VST image index does not cover the rebuilt content set"
                )
        else:
            zip_metadata = build_zip_stored_index(
                str(archives_dir / "*.zip"),
                incomplete / "images_zip_index.sqlite3",
                progress=lambda message: print(f"[vst] {message}", flush=True),
            )
        capability_results = {}
        for capability, target in targets.items():
            population = int(counts[capability])
            seed = int.from_bytes(
                hashlib.sha256(
                    f"{config['seed']}\0vst\0{capability}".encode("utf-8")
                ).digest()[:8],
                "little",
            )
            exposure = incomplete / f"{capability}.exposure_ordinals.u32"
            exposure_sha = write_exposure_ordinals(
                exposure, population=population, count=target, seed=seed
            )
            capability_results[capability] = {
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
                "image_count_distribution": {
                    str(key): image_counts[capability][key]
                    for key in sorted(image_counts[capability])
                },
            }
        manifest = {
            "schema_version": 1,
            "source": "vst",
            "reader": "indexed_qwen_jsonl",
            "input_files": input_files,
            "input_fingerprint_strength": "path_size_mtime_parquet_metadata",
            "excluded_categories": list(source.get("exclude_categories", [])),
            "media_root": str(output),
            "image_archive_index": "images_zip_index.sqlite3",
            "image_archive_metadata": zip_metadata,
            "input_rows": input_rows,
            "eligible_rows": eligible_rows,
            "unique_rows": len(seen_records),
            "unique_images": len(seen_images),
            "rejections": dict(sorted(rejection_counts.items())),
            "answer_formats": dict(sorted(answer_formats.items())),
            "answer_normalization": {
                "contract": "composite_choice_to_letter_v1",
                "assistant_turns_changed": composite_choice_answers_reduced,
            },
            "target_exposures": sum(targets.values()),
            "capabilities": capability_results,
        }
        (incomplete / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(incomplete, output)
        return manifest
    except BaseException:
        for group in handles.values():
            for handle in group:
                try:
                    handle.close()
                except OSError:
                    pass
        raise
