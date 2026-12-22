"""Build SAT-v2 without eval rows, answer-position bias, or image inodes."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import struct
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .data_processor import _json_record_text_cost
from .vqa_catalog import exact_duplicate_digest, load_and_validate_mix, normalize_text
from .vqa_source_builder import write_exposure_ordinals
from .zip_image_store import build_zip_stored_index


_UINT64 = struct.Struct("<Q")
_UINT16 = struct.Struct("<H")
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _file_sha256(path: Path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _extension(payload: bytes) -> str:
    if payload.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if payload.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    if payload.startswith(b"RIFF") and payload[8:12] == b"WEBP":
        return ".webp"
    raise ValueError("unsupported SAT embedded image format")


def _category(split: str, question_type: str) -> str | None:
    if split == "static":
        return "static_relation_maintenance"
    mapping = {
        "perspective": "perspective",
        "goal_aim": "goal_aim",
        "action_sequence": "action_sequence",
        "action_consequence": "action_consequence",
        "obj_movement": "object_movement",
    }
    return mapping.get(str(question_type))


def _cyclic_option_orders(option_count: int, limit: int, seed_material: bytes):
    if option_count <= 1 or option_count > len(_LETTERS):
        raise ValueError(f"SAT option count must be in [2, {len(_LETTERS)}]")
    start = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "little") % option_count
    for variant in range(min(int(limit), option_count)):
        shift = (start + variant) % option_count
        yield tuple((index + shift) % option_count for index in range(option_count))


def build_sat_source(
    config_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    progress_every: int = 10_000,
) -> dict[str, Any]:
    config_path = Path(config_path).expanduser().resolve()
    config = load_and_validate_mix(config_path)
    source = config["sources"]["sat"]
    root = Path(source["root"]).expanduser().resolve()
    output = Path(
        output_dir or Path(config["output_root"]) / "sources" / "sat"
    ).expanduser().resolve()
    incomplete = output.with_name(output.name + ".incomplete")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite completed source: {output}")
    if incomplete.exists():
        raise FileExistsError(
            f"incomplete source exists: {incomplete}; audit it before retrying"
        )
    incomplete.mkdir(parents=True)
    archives_dir = incomplete / "archives"
    archives_dir.mkdir()

    targets = {str(key): int(value) for key, value in source["capabilities"].items()}
    handles = {}
    counts: Counter[str] = Counter()
    raw_counts: Counter[str] = Counter()
    skipped_question_types: Counter[str] = Counter()
    option_audit: Counter[str] = Counter()
    image_counts: dict[str, Counter[int]] = {
        capability: Counter() for capability in targets
    }
    seen_records: set[bytes] = set()
    seen_images: set[str] = set()
    input_records = kept_raw_records = 0
    input_files = []
    max_variants = int(source.get("option_permutations_per_row", 1))

    try:
        for capability in targets:
            handles[capability] = (
                (incomplete / f"{capability}.unique.jsonl").open("wb", buffering=8 << 20),
                (incomplete / f"{capability}.unique.offsets.u64").open("wb", buffering=8 << 20),
                (incomplete / f"{capability}.unique.image_counts.u8").open("wb", buffering=8 << 20),
                (incomplete / f"{capability}.unique.text_costs.u16").open("wb", buffering=8 << 20),
            )

        files = [
            *(('static', path) for path in sorted(root.glob(source["static_glob"]))),
            *(('train', path) for path in sorted(root.glob(source["train_glob"]))),
        ]
        if not files:
            raise FileNotFoundError(f"no SAT parquet files below {root}")
        for file_index, (split, parquet_path) in enumerate(files):
            archive_path = archives_dir / f"{file_index:03d}_{parquet_path.stem}.zip"
            file_rows = 0
            with zipfile.ZipFile(
                archive_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True
            ) as archive:
                parquet = pq.ParquetFile(parquet_path)
                for batch in parquet.iter_batches(
                    batch_size=128,
                    columns=("images", "question", "answers", "correct_answer", "question_type"),
                ):
                    for row in batch.to_pylist():
                        input_records += 1
                        file_rows += 1
                        capability = _category(split, str(row["question_type"]))
                        if capability is None:
                            skipped_question_types[str(row["question_type"])] += 1
                            continue
                        raw_counts[capability] += 1
                        images = list(row["images"] or [])
                        if not 1 <= len(images) <= int(config["stream"]["max_images"]):
                            raise ValueError(
                                f"SAT row has invalid image count {len(images)} in {parquet_path}"
                            )
                        members = []
                        for image in images:
                            payload = image.get("bytes") if isinstance(image, dict) else None
                            if not payload:
                                raise ValueError(f"SAT image has no embedded bytes in {parquet_path}")
                            image_digest = hashlib.sha256(payload).hexdigest()
                            member = f"images/{image_digest}{_extension(payload)}"
                            if image_digest not in seen_images:
                                archive.writestr(member, payload)
                                seen_images.add(image_digest)
                            members.append(member)

                        raw_answers = [str(value) for value in row["answers"]]
                        correct = str(row["correct_answer"])
                        # SAT contains rows such as [A, B, C, D, A]. Shuffling
                        # those verbatim makes one semantic answer map to two
                        # letters. Collapse normalized duplicates first.
                        answers = []
                        seen_answer_text = set()
                        for value in raw_answers:
                            key = normalize_text(value)
                            if key in seen_answer_text:
                                continue
                            seen_answer_text.add(key)
                            answers.append(value)
                        if len(answers) != len(raw_answers):
                            option_audit["rows_with_duplicate_options"] += 1
                            option_audit["duplicate_options_removed"] += len(raw_answers) - len(answers)
                        if len(answers) < 2:
                            option_audit["degenerate_rows_dropped"] += 1
                            continue
                        correct_key = normalize_text(correct)
                        matching = [
                            index
                            for index, value in enumerate(answers)
                            if normalize_text(value) == correct_key
                        ]
                        if len(matching) != 1:
                            raise ValueError(
                                f"SAT correct answer must match exactly one option, got {matching}"
                            )
                        correct_index = matching[0]
                        material = (
                            f"{config['seed']}\0{parquet_path.name}\0{file_rows}\0{row['question']}"
                        ).encode("utf-8")
                        for variant, order in enumerate(
                            _cyclic_option_orders(len(answers), max_variants, material)
                        ):
                            shuffled = [answers[index] for index in order]
                            answer_position = order.index(correct_index)
                            option_text = "\n".join(
                                f"{_LETTERS[index]}. {value}"
                                for index, value in enumerate(shuffled)
                            )
                            prompt = (
                                "".join("<image>" for _ in members)
                                + f"\n{row['question']}\nOptions:\n{option_text}\n"
                                + "Answer with only the option letter."
                            )
                            record = {
                                "id": f"sat:{split}:{parquet_path.stem}:{file_rows - 1}:p{variant}",
                                "image": members,
                                "conversations": [
                                    {"from": "human", "value": prompt},
                                    {"from": "gpt", "value": _LETTERS[answer_position]},
                                ],
                                "_spavla_source": "sat",
                                "_spavla_capability": capability,
                            }
                            digest = exact_duplicate_digest(record)
                            if digest in seen_records:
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
                            images_handle.write(bytes((len(members),)))
                            text_handle.write(
                                _UINT16.pack(min(_json_record_text_cost(record), 65535))
                            )
                            counts[capability] += 1
                            image_counts[capability][len(members)] += 1
                        kept_raw_records += 1
                        if progress_every and kept_raw_records % int(progress_every) == 0:
                            print(
                                f"[sat] raw_kept={kept_raw_records} input={input_records} "
                                f"variants={sum(counts.values())}",
                                flush=True,
                            )
            input_files.append(
                {
                    "split": split,
                    "path": str(parquet_path),
                    "rows": file_rows,
                    "sha256": _file_sha256(parquet_path),
                    "archive": str(archive_path.relative_to(incomplete)),
                }
            )

        for group in handles.values():
            for handle in group:
                handle.close()
        handles.clear()
        zip_metadata = build_zip_stored_index(
            str(archives_dir / "*.zip"),
            incomplete / "images_zip_index.sqlite3",
            progress=lambda message: print(f"[sat] {message}", flush=True),
        )
        capability_results = {}
        for capability, target in targets.items():
            population = int(counts[capability])
            seed = int.from_bytes(
                hashlib.sha256(
                    f"{config['seed']}\0sat\0{capability}".encode("utf-8")
                ).digest()[:8],
                "little",
            )
            exposure = incomplete / f"{capability}.exposure_ordinals.u32"
            exposure_sha = write_exposure_ordinals(
                exposure, population=population, count=target, seed=seed
            )
            capability_results[capability] = {
                "raw_rows": int(raw_counts[capability]),
                "unique_option_variants": population,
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
            "source": "sat",
            "reader": "indexed_qwen_jsonl",
            "input_files": input_files,
            "allowed_splits": ["train", "static"],
            "explicitly_excluded_splits": ["validation", "val", "test"],
            "media_root": str(output),
            "image_archive_index": "images_zip_index.sqlite3",
            "image_archive_metadata": zip_metadata,
            "input_rows": input_records,
            "kept_raw_rows": kept_raw_records,
            "unique_images": len(seen_images),
            "unique_option_variants": len(seen_records),
            "option_policy": {
                "strategy": "seeded_cyclic_rotation",
                "max_variants_per_raw_row": max_variants,
                "correct_answer_remapped": True,
            },
            "skipped_question_types": dict(sorted(skipped_question_types.items())),
            "option_audit": dict(sorted(option_audit.items())),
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
