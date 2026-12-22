"""Build the physically unique replay pool used by Stage-B co-training."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .data_processor import _json_record_text_cost
from .sensenova_bbox import normalize_sensenova_bbox_record
from .spar_markers import (
    normalize_spar_marker_coordinates,
    normalize_spar_prompt_record,
    validate_spar_marker_record,
)
from .vqa_catalog import (
    allocate_largest_remainder,
    choice_contract_issues,
    exact_duplicate_digest,
    load_and_validate_mix,
    normalize_qwen_bbox_tokens,
    normalize_composite_choice_answers,
    qwen_record_eligibility,
)


_UINT64 = struct.Struct("<Q")


def _file_sha256(path: Path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _iter_records(path: Path) -> Iterator[Any]:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"invalid JSON at {path}:{line_number}"
                        ) from exc
        return
    if path.suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        if not isinstance(value, list):
            raise ValueError(f"legacy JSON source must contain a list: {path}")
        yield from value
        return
    raise ValueError(f"unsupported legacy source format: {path}")


def _absolutize_media(record: Any, media_root: Path) -> Any:
    """Copy one Qwen record and make every image path self-contained."""

    is_list = isinstance(record, list)
    parts = record if is_list else [record]
    result = []
    for raw_part in parts:
        if not isinstance(raw_part, Mapping):
            raise TypeError(f"record part must be a mapping, got {type(raw_part)}")
        part = dict(raw_part)
        for key in ("image", "images"):
            values = part.get(key)
            if not values:
                continue
            singular = isinstance(values, str)
            values = [values] if singular else list(values)
            absolute = []
            for value in values:
                path = Path(str(value)).expanduser()
                if not path.is_absolute():
                    path = media_root / path
                absolute.append(str(path.resolve()))
            part[key] = absolute[0] if singular else absolute
        result.append(part)
    return result if is_list else result[0]


def _source_group(name: str) -> str:
    if name.startswith("llava"):
        return "llava"
    return name


def _mark_source(record: Any, source_name: str) -> Any:
    is_list = isinstance(record, list)
    parts = record if is_list else [record]
    marked = []
    for raw in parts:
        part = dict(raw)
        part["_spavla_source"] = _source_group(source_name)
        marked.append(part)
    return marked if is_list else marked[0]


def _bounded_proportional_allocation(
    total: int, populations: list[int], caps: list[int]
) -> list[int]:
    """Largest-remainder allocation with source/population upper bounds."""

    if len(populations) != len(caps):
        raise ValueError("populations and caps must have equal length")
    limits = [
        min(int(population), int(cap)) for population, cap in zip(populations, caps)
    ]
    if sum(limits) < int(total):
        raise ValueError(
            f"only {sum(limits)} unique rows fit source caps, need {total} replay rows"
        )

    result = [0] * len(populations)
    active = {index for index, limit in enumerate(limits) if limit > 0}
    remaining = int(total)
    while remaining:
        indexes = sorted(active)
        proposal = allocate_largest_remainder(
            remaining, [populations[index] for index in indexes]
        )
        saturated = False
        for index, count in zip(indexes, proposal):
            room = limits[index] - result[index]
            take = min(room, count)
            result[index] += take
            remaining -= take
            if take < count or result[index] == limits[index]:
                active.discard(index)
                saturated = True
        if not saturated:
            break
        if not active and remaining:
            raise AssertionError("bounded allocation exhausted all sources")
    if sum(result) != int(total):
        # The no-saturation branch allocated the full remaining amount.
        raise AssertionError(f"allocation produced {sum(result)}, expected {total}")
    return result


def build_legacy_replay(
    config_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    progress_every: int = 100_000,
) -> dict[str, Any]:
    config_path = Path(config_path).expanduser().resolve()
    config = load_and_validate_mix(config_path)
    output = Path(output_dir or Path(config["output_root"]) / "legacy_v4_replay")
    output = output.expanduser().resolve()
    incomplete = output.with_name(output.name + ".incomplete")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite completed replay: {output}")
    if incomplete.exists():
        raise FileExistsError(
            f"incomplete replay already exists: {incomplete}; audit it before retrying"
        )
    incomplete.mkdir(parents=True)

    stream = config["stream"]
    max_images = int(stream["max_images"])
    reject_video = bool(stream["reject_video"])
    global_digests: set[bytes] = set()
    source_results: list[dict[str, Any]] = []

    try:
        for source in config["legacy_v4_replay"]["sources"]:
            name = str(source["name"])
            source_path = Path(source["path"]).expanduser().resolve()
            media_root = Path(source["media_root"]).expanduser().resolve()
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            if not media_root.exists():
                raise FileNotFoundError(media_root)

            rows_path = incomplete / f"{name}.unique.jsonl"
            offsets_path = incomplete / f"{name}.unique.offsets.u64"
            rejection_counts: Counter[str] = Counter()
            bbox_normalization: Counter[str] = Counter()
            composite_choice_answers_reduced = 0
            spar_marker_rejection_examples: list[dict[str, Any]] = []
            image_counts: Counter[int] = Counter()
            total = eligible = unique = within_or_cross_duplicate = 0
            source_seen: set[bytes] = set()

            with rows_path.open(
                "wb", buffering=8 << 20
            ) as rows_handle, offsets_path.open(
                "wb", buffering=8 << 20
            ) as offsets_handle:
                for total, raw_record in enumerate(_iter_records(source_path), 1):
                    record = _absolutize_media(raw_record, media_root)
                    record = _mark_source(record, name)
                    record, reduced = normalize_composite_choice_answers(record)
                    composite_choice_answers_reduced += reduced
                    if _source_group(name) == "sensenova":
                        record, converted = normalize_sensenova_bbox_record(record)
                        if converted:
                            bbox_normalization["sensenova_unit_boxes_converted"] += converted
                    if _source_group(name) == "spar":
                        is_list = isinstance(record, list)
                        parts = record if is_list else [record]
                        canonical_parts = []
                        for part in parts:
                            part, clamped = normalize_spar_marker_coordinates(part)
                            if clamped:
                                bbox_normalization[
                                    "spar_marker_projected_edge_coordinates_clamped"
                                ] += clamped
                            canonical_parts.append(normalize_spar_prompt_record(part))
                        record = canonical_parts if is_list else canonical_parts[0]
                    if bool(source.get("normalize_bbox_tokens", False)):
                        try:
                            record, bbox_stats = normalize_qwen_bbox_tokens(
                                record,
                                max_clamp_delta=(
                                    25.0 if _source_group(name) == "spar" else 10.0
                                ),
                            )
                        except (TypeError, ValueError) as exc:
                            raise ValueError(
                                f"invalid bbox markup in {source_path} row {total}: {exc}"
                            ) from exc
                        bbox_normalization.update(bbox_stats)
                    accepted, reason, image_count = qwen_record_eligibility(
                        record, max_images=max_images, reject_video=reject_video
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
                    max_text_cost = source.get("max_text_cost")
                    if (
                        max_text_cost is not None
                        and _json_record_text_cost(record) > int(max_text_cost)
                    ):
                        rejection_counts["over_text_cost"] += 1
                        continue
                    parts = record if isinstance(record, list) else [record]
                    invalid_spar_marker = False
                    for part in parts:
                        if _source_group(name) != "spar":
                            continue
                        part_images = part.get("image") or part.get("images") or []
                        if isinstance(part_images, str):
                            part_images = [part_images]
                        try:
                            # Validate every SPAR row, not only tasks already in
                            # the renderer table. Otherwise an unsupported task
                            # such as spatial_imagination_map_mv silently skips
                            # the check and enters the replay pool unrendered.
                            validate_spar_marker_record(part, len(part_images))
                        except (TypeError, ValueError, AssertionError) as exc:
                            rejection_counts["spar_marker_contract"] += 1
                            if len(spar_marker_rejection_examples) < 10:
                                spar_marker_rejection_examples.append(
                                    {
                                        "id": str(part.get("id", "")),
                                        "type": str(part.get("type", "")),
                                        "reason": str(exc),
                                    }
                                )
                            invalid_spar_marker = True
                            break
                    if invalid_spar_marker:
                        continue
                    eligible += 1
                    digest = exact_duplicate_digest(record)
                    if digest in source_seen or digest in global_digests:
                        within_or_cross_duplicate += 1
                        continue
                    source_seen.add(digest)
                    global_digests.add(digest)
                    image_counts[image_count] += 1
                    offset = rows_handle.tell()
                    payload = (
                        json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    ).encode("utf-8")
                    rows_handle.write(payload)
                    offsets_handle.write(_UINT64.pack(offset))
                    unique += 1
                    if progress_every and unique % int(progress_every) == 0:
                        print(
                            f"[legacy-replay] {name}: total={total} eligible={eligible} "
                            f"unique={unique}",
                            flush=True,
                        )

            source_results.append(
                {
                    "name": name,
                    "source_group": _source_group(name),
                    "source_path": str(source_path),
                    "source_sha256": _file_sha256(source_path),
                    "media_root": str(media_root),
                    "declared_occurrences": int(source["declared_occurrences"]),
                    "max_text_cost": (
                        int(source["max_text_cost"])
                        if source.get("max_text_cost") is not None
                        else None
                    ),
                    "total_rows": total,
                    "eligible_rows": eligible,
                    "unique_rows": unique,
                    "duplicate_rows": within_or_cross_duplicate,
                    "rejections": dict(sorted(rejection_counts.items())),
                    "bbox_normalization": {
                        "enabled": bool(source.get("normalize_bbox_tokens", False)),
                        "format": source.get("box_format"),
                        **dict(sorted(bbox_normalization.items())),
                    },
                    "answer_normalization": {
                        "contract": "composite_choice_to_letter_v1",
                        "assistant_turns_changed": (
                            composite_choice_answers_reduced
                        ),
                    },
                    "spar_marker_rejection_examples": spar_marker_rejection_examples,
                    "image_counts": {
                        str(key): image_counts[key] for key in sorted(image_counts)
                    },
                    "unique_jsonl": rows_path.name,
                    "unique_offsets": offsets_path.name,
                    "unique_jsonl_sha256": _file_sha256(rows_path),
                }
            )
            print(
                f"[legacy-replay] completed {name}: eligible={eligible} unique={unique} "
                f"duplicates={within_or_cross_duplicate}",
                flush=True,
            )

        final_source_targets = {
            name: int(source["target_samples"])
            for name, source in config["sources"].items()
        }
        grouped_sources: dict[str, list[int]] = {}
        for index, result in enumerate(source_results):
            grouped_sources.setdefault(result["source_group"], []).append(index)

        populations = [int(result["unique_rows"]) for result in source_results]
        # If multiple historical files feed one final source (the two LLaVA
        # pools), split that final cap proportionally only after global replay
        # allocation. Giving every file the whole cap would weaken the contract.
        per_file_caps = [0] * len(source_results)
        for group, indexes in grouped_sources.items():
            cap = final_source_targets[group]
            allocations = allocate_largest_remainder(
                cap, [populations[index] for index in indexes]
            )
            for index, allocation in zip(indexes, allocations):
                per_file_caps[index] = allocation

        replay_total = int(stream["legacy_v4_unique_replay_samples"])
        available_unique_rows = sum(
            min(population, cap) for population, cap in zip(populations, per_file_caps)
        )
        selection_total = min(replay_total, available_unique_rows)
        shortfall = replay_total - selection_total
        shortfall_policy = str(
            config["legacy_v4_replay"].get("unique_shortfall_policy", "error")
        )
        if shortfall and shortfall_policy != "fill_from_new_capability_catalogs":
            raise ValueError(
                f"only {available_unique_rows} unique rows fit source caps, need "
                f"{replay_total}; set an explicit non-duplication shortfall policy"
            )
        selections = _bounded_proportional_allocation(
            selection_total, populations, per_file_caps
        )
        seed = int(config["seed"])
        for source_index, (result, selected_count) in enumerate(
            zip(source_results, selections)
        ):
            offsets = np.memmap(
                incomplete / result["unique_offsets"], dtype="<u8", mode="r"
            )
            rng_seed = int.from_bytes(
                hashlib.sha256(
                    f"{seed}\0legacy-v4\0{result['name']}".encode("utf-8")
                ).digest()[:8],
                "little",
            )
            rng = np.random.default_rng(rng_seed)
            selected_ordinals = rng.choice(
                len(offsets), size=int(selected_count), replace=False
            )
            selected_offsets = np.asarray(offsets[selected_ordinals], dtype="<u8")
            selected_path = incomplete / f"{result['name']}.selected.offsets.u64"
            selected_offsets.tofile(selected_path)
            result.update(
                {
                    "selection_seed": rng_seed,
                    "selected_rows": int(selected_count),
                    "selected_offsets": selected_path.name,
                    "selected_offsets_sha256": _file_sha256(selected_path),
                }
            )

        manifest = {
            "schema_version": 1,
            "contract": "unique_v4_replay",
            "config_path": str(config_path),
            "config_sha256": _file_sha256(config_path),
            "duplicate_key": stream["exact_duplicate_key"],
            "max_images": max_images,
            "reject_video": reject_video,
            "requested_rows": replay_total,
            "selected_rows": sum(result["selected_rows"] for result in source_results),
            "unique_shortfall_rows": shortfall,
            "unique_shortfall_policy": shortfall_policy if shortfall else "not_needed",
            "available_unique_rows_within_source_caps": available_unique_rows,
            "unique_pool_rows": sum(result["unique_rows"] for result in source_results),
            "sources": source_results,
        }
        if manifest["selected_rows"] != selection_total:
            raise AssertionError(
                "replay selection did not meet the non-duplicated count"
            )
        manifest_path = incomplete / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(incomplete, output)
        return manifest
    except BaseException:
        # Keep the incomplete directory for forensic inspection; silently
        # deleting several GB after a failed audit would hide the failure.
        raise
