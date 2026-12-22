"""Build an indexed SPAR catalog directly from the official task JSONLs.

Historical flattened exports can bypass SPAR's runtime marker renderer and one
May export also contains corrupted black/yellow-box variants. This builder
deliberately reads the official ``<backend>/qa_jsonl/train/<task>/<format>``
files, preserves point/box and image-index fields, and validates the marker
contract before a row can enter the formal catalog.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO, Iterator

from .data_processor import _json_record_text_cost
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
    record_question_answer,
)
from .vqa_source_builder import write_exposure_ordinals


_UINT64 = struct.Struct("<Q")
_UINT16 = struct.Struct("<H")
_BACKENDS = ("scannet", "scannetpp", "structured3d")


def _official_files(root: Path, tasks: set[str]) -> Iterator[tuple[str, str, Path]]:
    found: Counter[str] = Counter()
    for backend in _BACKENDS:
        train_root = root / backend / "qa_jsonl" / "train"
        if not train_root.is_dir():
            raise FileNotFoundError(train_root)
        for task in sorted(tasks):
            task_root = train_root / task
            if not task_root.is_dir():
                continue
            # Some released trees contain a second copy of the complete task
            # hierarchy nested under ``view_change_infer``. Recursive globbing
            # therefore attributes e.g. appearance_order rows to
            # view_change_infer. Only the official direct
            # ``<task>/<answer-format>/*.jsonl`` layer is part of this task.
            for answer_format_root in sorted(task_root.iterdir()):
                if not answer_format_root.is_dir():
                    continue
                for path in sorted(answer_format_root.glob("*.jsonl")):
                    found[task] += 1
                    yield backend, task, path
    missing = tasks.difference(found)
    if missing:
        raise FileNotFoundError(
            f"official SPAR task JSONLs are missing for: {sorted(missing)}"
        )


def _backend_from_path(value: str) -> str | None:
    normalized = value.replace("\\", "/")
    for backend in _BACKENDS:
        if f"/{backend}/images/" in normalized or normalized.startswith(
            f"spar/{backend}/images/"
        ):
            return backend
    return None


def _load_excluded_ids(path: Path | None) -> set[tuple[str, str]]:
    """Load historical SPAR geometry IDs to prevent old/new scene duplication."""

    if path is None:
        return set()
    result: set[tuple[str, str]] = set()
    with path.open("rb", buffering=8 << 20) as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid exclusion JSON at {path}:{line_number}") from exc
            images = row.get("image") or row.get("images") or []
            if isinstance(images, str):
                images = [images]
            backend = _backend_from_path(str(images[0])) if images else None
            record_id = str(row.get("id", ""))
            if backend and record_id:
                result.add((backend, record_id))
    return result


def _canonical_record(
    raw: dict[str, Any], *, backend: str, task: str
) -> tuple[dict[str, Any], dict[str, int]]:
    explicit_task = str(raw.get("type", "")).strip()
    if explicit_task != task:
        raise ValueError(
            f"SPAR directory/type mismatch: directory={task!r}, row={explicit_task!r}"
        )
    images = raw.get("image") or raw.get("images") or []
    if isinstance(images, str):
        images = [images]
    if not images:
        raise ValueError(f"SPAR {task} row {raw.get('id')!r} has no image")
    canonical_images = []
    for value in images:
        image = str(value).replace("\\", "/")
        if Path(image).is_absolute():
            expected = f"/{backend}/images/"
            if expected not in image:
                raise ValueError(
                    f"SPAR {backend} row references another backend: {image!r}"
                )
            image = image[image.index(expected) + 1 :]
        elif image.startswith(f"spar/{backend}/images/"):
            pass
        elif image.startswith(f"{backend}/images/"):
            image = f"spar/{image}"
        else:
            image = f"spar/{backend}/images/{image.lstrip('/')}"
        canonical_images.append(image)

    result = {key: value for key, value in raw.items() if key != "depth"}
    result.pop("images", None)
    result["image"] = canonical_images
    conversations = []
    marker_count = 0
    first_human = None
    for index, raw_turn in enumerate(raw.get("conversations", []) or []):
        turn = dict(raw_turn)
        value = str(turn.get("value", ""))
        marker_count += value.count("<image>")
        if first_human is None and str(turn.get("from", "")).casefold() in {
            "human",
            "user",
        }:
            first_human = index
        turn["value"] = value
        conversations.append(turn)
    if marker_count == 0:
        if first_human is None:
            raise ValueError(f"SPAR {task} row has no human turn")
        prefix = "<image>" * len(canonical_images)
        conversations[first_human]["value"] = (
            prefix + "\n" + conversations[first_human]["value"]
        )
    elif marker_count != len(canonical_images):
        raise ValueError(
            f"SPAR {task} placeholder/image mismatch: {marker_count} vs "
            f"{len(canonical_images)}"
        )
    result["conversations"] = conversations
    result["_spavla_source"] = "spar"
    result["_spavla_capability"] = task
    result["_spavla_backend"] = backend
    result, marker_clamped = normalize_spar_marker_coordinates(result)
    result = normalize_spar_prompt_record(result)
    # SPAR's answer boxes and its visual-marker boxes come from the same
    # projected coordinates. The release contains a narrow audited edge drift
    # of [-11, 1021], so apply the same SPAR-only tolerance to both paths.
    # Other datasets keep the stricter generic tolerance.
    result, bbox_stats = normalize_qwen_bbox_tokens(
        result, max_clamp_delta=25.0
    )
    if marker_clamped:
        bbox_stats = dict(bbox_stats)
        bbox_stats["spar_marker_projected_edge_coordinates_clamped"] = marker_clamped
    validate_spar_marker_record(result, len(canonical_images))
    return result, bbox_stats


def build_spar_source(
    config_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    progress_every: int = 100_000,
) -> dict[str, Any]:
    config_path = Path(config_path).expanduser().resolve()
    config = load_and_validate_mix(config_path)
    source = config["sources"]["spar"]
    root = Path(source.get("official_root") or source["media_root"]).expanduser().resolve()
    output = Path(
        output_dir or Path(config["output_root"]) / "sources" / "spar_official_v1"
    ).expanduser().resolve()
    incomplete = output.with_name(output.name + ".incomplete")
    if output.exists() or incomplete.exists():
        raise FileExistsError(f"SPAR output/incomplete already exists: {output}")
    incomplete.mkdir(parents=True)

    targets = {str(key): int(value) for key, value in source["capabilities"].items()}
    pool_multiplier = float(source.get("catalog_pool_multiplier", 1.0))
    if pool_multiplier < 1.0:
        raise ValueError("SPAR catalog_pool_multiplier must be >= 1")
    replay_only = {str(value) for value in source.get("replay_only_capabilities", [])}
    excluded_ids_path = source.get("exclude_geometry_ids_from")
    excluded_ids = _load_excluded_ids(
        Path(excluded_ids_path).expanduser().resolve() if excluded_ids_path else None
    )
    handles: dict[str, tuple[BinaryIO, BinaryIO, BinaryIO, BinaryIO]] = {}
    counts: Counter[str] = Counter()
    distributions: dict[str, Counter[int]] = {
        task: Counter() for task in targets
    }
    answer_formats: Counter[str] = Counter()
    composite_choice_answers_reduced = 0
    rejection_counts: Counter[str] = Counter()
    bbox_normalization: Counter[str] = Counter()
    seen: set[bytes] = set()
    source_hasher = hashlib.sha256()
    input_files = []
    total_rows = eligible_rows = 0

    try:
        for task in targets:
            handles[task] = (
                (incomplete / f"{task}.unique.jsonl").open("wb", buffering=8 << 20),
                (incomplete / f"{task}.unique.offsets.u64").open("wb", buffering=8 << 20),
                (incomplete / f"{task}.unique.image_counts.u8").open("wb", buffering=8 << 20),
                (incomplete / f"{task}.unique.text_costs.u16").open("wb", buffering=8 << 20),
            )

        files = list(_official_files(root, set(targets)))
        files_by_task: dict[str, list[tuple[str, str, Path]]] = {
            task: [] for task in targets
        }
        for item in files:
            files_by_task[item[1]].append(item)
        file_caps: dict[Path, int] = {}
        for task, task_files in files_by_task.items():
            pool_target = int(math.ceil(targets[task] * pool_multiplier))
            if pool_target < len(task_files):
                raise ValueError(
                    f"SPAR pool target {pool_target} for {task} is smaller than "
                    f"its {len(task_files)} official files"
                )
            allocations = allocate_largest_remainder(
                pool_target - len(task_files),
                [max(1, path.stat().st_size) for _, _, path in task_files],
            )
            for (_, _, path), allocation in zip(task_files, allocations):
                file_caps[path] = int(allocation) + 1
        for file_index, (backend, task, path) in enumerate(files, 1):
            file_hash = hashlib.sha256()
            file_rows = file_kept = 0
            file_cap = file_caps[path]
            scan_complete = True
            with path.open("rb", buffering=8 << 20) as source_handle:
                for line_number, line in enumerate(source_handle, 1):
                    if file_kept >= file_cap:
                        scan_complete = False
                        break
                    source_hasher.update(line)
                    file_hash.update(line)
                    if not line.strip():
                        continue
                    total_rows += 1
                    file_rows += 1
                    try:
                        raw = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"invalid SPAR JSON at {path}:{line_number}") from exc
                    record_id = str(raw.get("id", ""))
                    if (backend, record_id) in excluded_ids:
                        rejection_counts["historical_geometry_id"] += 1
                        continue
                    try:
                        record, bbox_stats = _canonical_record(
                            raw, backend=backend, task=task
                        )
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"invalid SPAR marker contract at {path}:{line_number}: {exc}"
                        ) from exc
                    bbox_normalization.update(bbox_stats)
                    record, reduced = normalize_composite_choice_answers(record)
                    composite_choice_answers_reduced += reduced
                    accepted, reason, image_count = qwen_record_eligibility(
                        record,
                        max_images=int(config["stream"]["max_images"]),
                        reject_video=bool(config["stream"]["reject_video"]),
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
                    eligible_rows += 1
                    digest = exact_duplicate_digest(record)
                    if digest in seen:
                        rejection_counts["exact_duplicate"] += 1
                        continue
                    seen.add(digest)
                    rows, offsets, image_counts, text_costs = handles[task]
                    offset = rows.tell()
                    payload = (
                        json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    ).encode("utf-8")
                    rows.write(payload)
                    offsets.write(_UINT64.pack(offset))
                    image_counts.write(bytes((image_count,)))
                    text_costs.write(
                        _UINT16.pack(min(_json_record_text_cost(record), 65535))
                    )
                    counts[task] += 1
                    distributions[task][image_count] += 1
                    file_kept += 1
                    _, answer = record_question_answer(record)
                    if "<think>" in answer and "<answer>" in answer:
                        answer_formats["think_answer"] += 1
                    elif len(answer.split()) == 1:
                        answer_formats["single_token_or_word"] += 1
                    else:
                        answer_formats["direct_text"] += 1
                    if progress_every and len(seen) % int(progress_every) == 0:
                        print(
                            f"[spar-official] unique={len(seen)} input={total_rows} "
                            f"task={task}",
                            flush=True,
                        )
            input_files.append(
                {
                    "backend": backend,
                    "task": task,
                    "path": str(path),
                    "file_size": path.stat().st_size,
                    "accepted_row_cap": file_cap,
                    "rows": file_rows,
                    "kept_rows": file_kept,
                    "scan_complete": scan_complete,
                    "scanned_prefix_sha256": file_hash.hexdigest(),
                }
            )
            print(
                f"[spar-official] file={file_index}/{len(files)} task={task} "
                f"rows={file_rows} kept={file_kept}",
                flush=True,
            )

        for group in handles.values():
            for handle in group:
                handle.close()
        handles.clear()

        capability_results = {}
        for task, configured_target in targets.items():
            population = int(counts[task])
            target = 0 if task in replay_only else configured_target
            if target and population <= 0:
                raise ValueError(
                    f"official SPAR bounded scan produced no eligible {task} rows "
                    f"for target {target}"
                )
            seed = int.from_bytes(
                hashlib.sha256(
                    f"{config['seed']}\0spar\0{task}".encode("utf-8")
                ).digest()[:8],
                "little",
            )
            exposure = incomplete / f"{task}.exposure_ordinals.u32"
            exposure_sha = write_exposure_ordinals(
                exposure, population=population, count=target, seed=seed
            )
            capability_results[task] = {
                "unique_rows": population,
                "target_exposures": target,
                "configured_final_exposures": configured_target,
                "replay_only": task in replay_only,
                "oversample_factor": target / population if population else 0.0,
                "selection_seed": seed,
                "exposure_ordinals": exposure.name,
                "exposure_ordinals_sha256": exposure_sha,
                "unique_jsonl": f"{task}.unique.jsonl",
                "unique_offsets": f"{task}.unique.offsets.u64",
                "unique_image_counts": f"{task}.unique.image_counts.u8",
                "unique_text_costs": f"{task}.unique.text_costs.u16",
                "image_count_distribution": {
                    str(key): distributions[task][key]
                    for key in sorted(distributions[task])
                },
            }

        manifest = {
            "schema_version": 1,
            "source": "spar",
            "reader": "indexed_qwen_jsonl",
            "contract": "official_task_jsonl_with_runtime_marker_rendering",
            "official_root": str(root),
            "input_files": input_files,
            "source_sha256": source_hasher.hexdigest(),
            "source_hash_scope": "concatenated_scanned_prefixes",
            "catalog_pool_multiplier": pool_multiplier,
            "catalog_sampling": (
                "file-size-proportional accepted-row caps across every official "
                "backend/task/answer-format JSONL"
            ),
            "media_root": str(Path(source["media_root"]).expanduser().resolve()),
            "image_archive_index": None,
            "max_images": int(config["stream"]["max_images"]),
            "total_rows": total_rows,
            "eligible_rows": eligible_rows,
            "unique_rows": len(seen),
            "excluded_geometry_ids": len(excluded_ids),
            "exclude_geometry_ids_from": str(excluded_ids_path or ""),
            "rejections": dict(sorted(rejection_counts.items())),
            "bbox_normalization": dict(sorted(bbox_normalization.items())),
            "answer_formats": dict(sorted(answer_formats.items())),
            "answer_normalization": {
                "contract": "composite_choice_to_letter_v1",
                "assistant_turns_changed": composite_choice_answers_reduced,
            },
            "target_exposures": sum(
                target for task, target in targets.items() if task not in replay_only
            ),
            "configured_final_target_exposures": sum(targets.values()),
            "replay_only_capabilities": sorted(replay_only),
            "capabilities": capability_results,
        }
        (incomplete / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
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
