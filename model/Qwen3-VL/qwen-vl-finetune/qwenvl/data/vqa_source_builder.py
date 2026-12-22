"""Build capability-stratified, indexed Qwen-JSONL sources."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from .data_processor import _json_record_text_cost
from .sensenova_bbox import normalize_sensenova_bbox_record
from .vqa_catalog import (
    choice_contract_issues,
    classify_mindcube,
    classify_sensenova,
    classify_spar_task,
    exact_duplicate_digest,
    load_and_validate_mix,
    normalize_qwen_bbox_tokens,
    normalize_composite_choice_answers,
    qwen_record_eligibility,
    record_question_answer,
)


_UINT64 = struct.Struct("<Q")
_UINT16 = struct.Struct("<H")


def _classifier(
    source_name: str,
    record: dict[str, Any],
    question: str,
    *,
    image_count: int,
) -> str:
    if source_name == "sensenova":
        return classify_sensenova(question)
    if source_name == "spar":
        return classify_spar_task(
            str(record.get("type", "")), question, image_count=image_count
        )
    if source_name == "mindcube":
        return classify_mindcube(str(record.get("id", "")))
    raise ValueError(f"no Qwen-JSONL classifier for source {source_name!r}")


def _mark_capability(record: Any, source_name: str, capability: str) -> Any:
    parts = record if isinstance(record, list) else [record]
    marked = []
    for raw in parts:
        part = dict(raw)
        part["_spavla_source"] = source_name
        part["_spavla_capability"] = capability
        marked.append(part)
    return marked if isinstance(record, list) else marked[0]


def write_exposure_ordinals(
    path: Path, *, population: int, count: int, seed: int
) -> str:
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    digest = hashlib.sha256()
    if count == 0:
        path.write_bytes(b"")
        return digest.hexdigest()
    if population <= 0:
        raise ValueError(f"cannot draw {count} rows from empty capability")
    rng = np.random.default_rng(int(seed))
    remaining = int(count)
    with path.open("wb", buffering=8 << 20) as handle:
        while remaining:
            take = min(int(population), remaining)
            ordinals = rng.permutation(population).astype("<u4", copy=False)[:take]
            payload = ordinals.tobytes()
            handle.write(payload)
            digest.update(payload)
            remaining -= take
    return digest.hexdigest()


def build_qwen_jsonl_source(
    config_path: str | Path,
    source_name: str,
    output_dir: str | Path | None = None,
    *,
    progress_every: int = 100_000,
) -> dict[str, Any]:
    config_path = Path(config_path).expanduser().resolve()
    config = load_and_validate_mix(config_path)
    source = config["sources"][source_name]
    if source.get("reader") != "qwen_jsonl":
        raise ValueError(
            f"source {source_name} uses reader={source.get('reader')}, expected qwen_jsonl"
        )
    source_path = Path(source["annotation"]).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    output = (
        Path(output_dir or Path(config["output_root"]) / "sources" / source_name)
        .expanduser()
        .resolve()
    )
    incomplete = output.with_name(output.name + ".incomplete")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite completed source: {output}")
    if incomplete.exists():
        raise FileExistsError(
            f"incomplete source exists: {incomplete}; audit it before retrying"
        )
    incomplete.mkdir(parents=True)

    capabilities = {
        str(key): int(value) for key, value in source["capabilities"].items()
    }
    excluded_capabilities = {
        str(value) for value in source.get("excluded_capabilities", [])
    }
    replay_only_capabilities = {
        str(value) for value in source.get("replay_only_capabilities", [])
    }
    handles: dict[str, tuple[BinaryIO, BinaryIO, BinaryIO, BinaryIO]] = {}
    counts: Counter[str] = Counter()
    image_distributions: dict[str, Counter[int]] = {
        capability: Counter() for capability in capabilities
    }
    rejection_counts: Counter[str] = Counter()
    bbox_normalization: Counter[str] = Counter()
    sensenova_prompt_boxes = 0
    composite_choice_answers_reduced = 0
    answer_formats: Counter[str] = Counter()
    seen: set[bytes] = set()
    source_hasher = hashlib.sha256()
    total = eligible = duplicates = 0
    stream = config["stream"]

    try:
        for capability in capabilities:
            handles[capability] = (
                (incomplete / f"{capability}.unique.jsonl").open(
                    "wb", buffering=8 << 20
                ),
                (incomplete / f"{capability}.unique.offsets.u64").open(
                    "wb", buffering=8 << 20
                ),
                (incomplete / f"{capability}.unique.image_counts.u8").open(
                    "wb", buffering=8 << 20
                ),
                (incomplete / f"{capability}.unique.text_costs.u16").open(
                    "wb", buffering=8 << 20
                ),
            )

        with source_path.open("rb", buffering=8 << 20) as source_handle:
            for line_number, line in enumerate(source_handle, 1):
                source_hasher.update(line)
                if not line.strip():
                    continue
                total += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"invalid JSON in {source_path}:{line_number}"
                    ) from exc
                record, reduced = normalize_composite_choice_answers(record)
                composite_choice_answers_reduced += reduced
                if bool(source.get("normalize_bbox_tokens", False)):
                    try:
                        record, bbox_stats = normalize_qwen_bbox_tokens(record)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"invalid bbox markup in {source_path}:{line_number}: {exc}"
                        ) from exc
                    bbox_normalization.update(bbox_stats)
                accepted, reason, image_count = qwen_record_eligibility(
                    record,
                    max_images=int(stream["max_images"]),
                    reject_video=bool(stream["reject_video"]),
                )
                if not accepted:
                    rejection_counts[reason] += 1
                    continue
                choice_issues = {
                    issue_name
                    for part in (record if isinstance(record, list) else [record])
                    for issue_name, _ in choice_contract_issues(part)
                }
                if choice_issues:
                    for issue_name in choice_issues:
                        rejection_counts[f"choice_contract:{issue_name}"] += 1
                    continue
                eligible += 1
                question, answer = record_question_answer(record)
                capability = _classifier(
                    source_name, record, question, image_count=image_count
                )
                if capability in excluded_capabilities:
                    rejection_counts[f"excluded_capability:{capability}"] += 1
                    continue
                if capability not in capabilities:
                    raise ValueError(
                        f"classifier emitted undeclared capability {capability!r} "
                        f"for {source_name} row {line_number}"
                    )
                marked = _mark_capability(record, source_name, capability)
                if source_name == "sensenova":
                    marked, converted_boxes = normalize_sensenova_bbox_record(marked)
                    sensenova_prompt_boxes += converted_boxes
                digest = exact_duplicate_digest(marked)
                if digest in seen:
                    duplicates += 1
                    continue
                seen.add(digest)
                rows_handle, offsets_handle, images_handle, text_handle = handles[
                    capability
                ]
                offset = rows_handle.tell()
                payload = (
                    json.dumps(marked, ensure_ascii=False, separators=(",", ":")) + "\n"
                ).encode("utf-8")
                rows_handle.write(payload)
                offsets_handle.write(_UINT64.pack(offset))
                images_handle.write(bytes((image_count,)))
                text_handle.write(
                    _UINT16.pack(min(_json_record_text_cost(marked), 65535))
                )
                counts[capability] += 1
                image_distributions[capability][image_count] += 1
                if "<think>" in answer and "<answer>" in answer:
                    answer_formats["think_answer"] += 1
                elif len(answer.split()) == 1:
                    answer_formats["single_token_or_word"] += 1
                else:
                    answer_formats["direct_text"] += 1
                if progress_every and len(seen) % int(progress_every) == 0:
                    print(
                        f"[vqa-source] {source_name}: total={total} eligible={eligible} "
                        f"unique={len(seen)} counts={dict(counts)}",
                        flush=True,
                    )

        for group in handles.values():
            for handle in group:
                handle.close()
        handles.clear()

        capability_results: dict[str, Any] = {}
        for capability, target in capabilities.items():
            population = int(counts[capability])
            catalog_target = 0 if capability in replay_only_capabilities else target
            seed = int.from_bytes(
                hashlib.sha256(
                    f"{config['seed']}\0{source_name}\0{capability}".encode("utf-8")
                ).digest()[:8],
                "little",
            )
            exposure_path = incomplete / f"{capability}.exposure_ordinals.u32"
            exposure_sha = write_exposure_ordinals(
                exposure_path,
                population=population,
                count=catalog_target,
                seed=seed,
            )
            capability_results[capability] = {
                "unique_rows": population,
                "target_exposures": catalog_target,
                "configured_final_exposures": target,
                "replay_only": capability in replay_only_capabilities,
                "oversample_factor": (
                    catalog_target / population if population else 0.0
                ),
                "selection_seed": seed,
                "exposure_ordinals": exposure_path.name,
                "exposure_ordinals_sha256": exposure_sha,
                "unique_jsonl": f"{capability}.unique.jsonl",
                "unique_offsets": f"{capability}.unique.offsets.u64",
                "unique_image_counts": f"{capability}.unique.image_counts.u8",
                "unique_text_costs": f"{capability}.unique.text_costs.u16",
                "image_count_distribution": {
                    str(key): image_distributions[capability][key]
                    for key in sorted(image_distributions[capability])
                },
            }

        manifest = {
            "schema_version": 1,
            "source": source_name,
            "reader": "indexed_qwen_jsonl",
            "source_annotation": str(source_path),
            "source_sha256": source_hasher.hexdigest(),
            "media_root": str(Path(source["media_root"]).expanduser().resolve()),
            "image_archive_index": source.get("image_archive_index"),
            "max_images": int(stream["max_images"]),
            "total_rows": total,
            "eligible_rows": eligible,
            "unique_rows": len(seen),
            "duplicate_rows": duplicates,
            "rejections": dict(sorted(rejection_counts.items())),
            "bbox_normalization": {
                "enabled": bool(source.get("normalize_bbox_tokens", False)),
                "format": source.get("box_format"),
                **dict(sorted(bbox_normalization.items())),
            },
            "sensenova_prompt_boxes_converted": sensenova_prompt_boxes,
            "answer_normalization": {
                "contract": "composite_choice_to_letter_v1",
                "assistant_turns_changed": composite_choice_answers_reduced,
            },
            "answer_formats": dict(sorted(answer_formats.items())),
            "target_exposures": sum(
                target
                for capability, target in capabilities.items()
                if capability not in replay_only_capabilities
            ),
            "configured_final_target_exposures": sum(capabilities.values()),
            "replay_only_capabilities": sorted(replay_only_capabilities),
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
