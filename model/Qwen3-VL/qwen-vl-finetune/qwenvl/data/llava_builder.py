"""Build the canonical, capability-balanced LLaVA-OneVision subset."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from .data_processor import (
    IMAGE_TOKEN_INDEX,
    _build_messages,
    _json_record_text_cost,
    aligned_image_visual_tokens,
)
from .vqa_catalog import (
    choice_contract_issues,
    classify_llava_filename,
    exact_duplicate_digest,
    load_and_validate_mix,
    normalize_composite_choice_answers,
    qwen_record_eligibility,
    record_media,
    record_question_answer,
)
from .vqa_source_builder import write_exposure_ordinals


_UINT64 = struct.Struct("<Q")
_UINT16 = struct.Struct("<H")


def _file_sha256(path: Path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _mark(record: Any, capability: str, filename: str) -> Any:
    parts = record if isinstance(record, list) else [record]
    marked = []
    for raw in parts:
        part = dict(raw)
        part["_spavla_source"] = "llava"
        part["_spavla_capability"] = capability
        part["_spavla_collection"] = filename
        marked.append(part)
    return marked if isinstance(record, list) else marked[0]


def _resolve_image_paths(record: Any, media_root: Path) -> list[Path]:
    paths = []
    for value in record_media(record, "image", "images"):
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = media_root / path
        paths.append(path.resolve())
    return paths


def _nonvisual_token_upper_bound(record: Any, image_count: int) -> int:
    """Conservative byte-level bound used to avoid needless tokenization.

    Qwen's byte-level tokenizer cannot emit more ordinary text tokens than
    UTF-8 bytes.  The fixed allowance covers role/chat delimiters and the two
    non-pad vision delimiters per image.  Rows near the limit are still
    tokenized exactly; this bound is only a fast safe-path.
    """

    parts = record if isinstance(record, list) else [record]
    turns = [turn for part in parts for turn in part.get("conversations", []) or []]
    text_bytes = sum(
        len(
            str(turn.get("value", ""))
            .replace("<image>", "")
            .replace("<video>", "")
            .encode("utf-8")
        )
        for turn in turns
    )
    return text_bytes + 16 * len(turns) + 8 * int(image_count) + 32


def _make_exact_nonvisual_counter(
    processor_path: str | Path,
) -> Callable[[Any, Path], int]:
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(processor_path))

    def count(record: Any, media_root: Path) -> int:
        messages, _, _ = _build_messages(record, media_root)
        rendered = processor.apply_chat_template(messages, tokenize=False)
        ids = processor.tokenizer(rendered, add_special_tokens=False).input_ids
        return len(ids) - ids.count(IMAGE_TOKEN_INDEX)

    return count


def build_llava_source(
    config_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    progress_every: int = 50_000,
    exact_nonvisual_counter: Callable[[Any, Path], int] | None = None,
) -> dict[str, Any]:
    config_path = Path(config_path).expanduser().resolve()
    config = load_and_validate_mix(config_path)
    source = config["sources"]["llava"]
    annotation_root = Path(source["annotation_root"]).expanduser().resolve()
    media_root = Path(source["media_root"]).expanduser().resolve()
    output = Path(
        output_dir or Path(config["output_root"]) / "sources" / "llava"
    ).expanduser().resolve()
    incomplete = output.with_name(output.name + ".incomplete")
    if output.exists() or incomplete.exists():
        raise FileExistsError(f"LLaVA output/incomplete already exists: {output}")
    incomplete.mkdir(parents=True)
    targets = {str(key): int(value) for key, value in source["capabilities"].items()}
    collections = {
        str(capability): [str(name) for name in names]
        for capability, names in source["collections"].items()
    }
    if set(collections) != set(targets):
        raise ValueError("LLaVA collection groups do not equal capability targets")
    filenames = [name for names in collections.values() for name in names]
    if len(filenames) != len(set(filenames)):
        raise ValueError("a LLaVA canonical file appears in multiple capabilities")
    aspect_contract = source.get("prefiltered_aspect_ratio")
    if aspect_contract:
        aspect_files = {
            str(value) for value in aspect_contract.get("collections", [])
        }
        unknown_aspect_files = aspect_files.difference(filenames)
        if unknown_aspect_files:
            raise ValueError(
                "aspect-ratio contract names unselected collections: "
                f"{sorted(unknown_aspect_files)}"
            )
        if any(not name.endswith("_filtered_filtered.json") for name in aspect_files):
            raise ValueError(
                "prefiltered aspect-ratio collections must use the historical "
                "*_filtered_filtered.json artifacts"
            )
    max_text_cost = int(source["max_text_cost"])
    sequence_budget = source.get("aligned_sequence_budget")
    if sequence_budget:
        model_max_length = int(sequence_budget["model_max_length"])
        vggt_target_width = int(sequence_budget.get("vggt_target_width", 518))
        processor_path = Path(sequence_budget["processor_path"]).expanduser().resolve()
        budget_capabilities = {
            str(value)
            for value in sequence_budget.get("capabilities", targets)
        }
        unknown_budget_capabilities = budget_capabilities.difference(targets)
        if unknown_budget_capabilities:
            raise ValueError(
                "aligned sequence budget names unknown capabilities: "
                f"{sorted(unknown_budget_capabilities)}"
            )
        if model_max_length <= 0 or vggt_target_width <= 0:
            raise ValueError("aligned sequence budget values must be positive")
    else:
        model_max_length = vggt_target_width = 0
        processor_path = None
        budget_capabilities = set()
    handles = {
        capability: (
            (incomplete / f"{capability}.unique.jsonl").open("wb", buffering=8 << 20),
            (incomplete / f"{capability}.unique.offsets.u64").open("wb", buffering=8 << 20),
            (incomplete / f"{capability}.unique.image_counts.u8").open("wb", buffering=8 << 20),
            (incomplete / f"{capability}.unique.text_costs.u16").open("wb", buffering=8 << 20),
        )
        for capability in targets
    }
    counts: Counter[str] = Counter()
    image_counts: dict[str, Counter[int]] = {
        capability: Counter() for capability in targets
    }
    answer_formats: Counter[str] = Counter()
    composite_choice_answers_reduced = 0
    rejections: Counter[str] = Counter()
    seen: set[bytes] = set()
    input_rows = eligible_rows = duplicates = 0
    budget_fast_path_rows = budget_exact_rows = 0
    max_kept_visual_tokens = max_kept_exact_tokens = 0
    budget_rejection_examples: list[dict[str, Any]] = []
    input_files = []
    try:
        for capability, names in collections.items():
            for filename in names:
                path = annotation_root / filename
                if not path.is_file():
                    raise FileNotFoundError(path)
                classified = classify_llava_filename(filename)
                if classified != capability:
                    raise ValueError(
                        f"LLaVA filename classifier maps {filename} to {classified}, "
                        f"but config places it in {capability}"
                    )
                with path.open("r", encoding="utf-8") as handle:
                    records = json.load(handle)
                if not isinstance(records, list):
                    raise ValueError(f"LLaVA file must contain a list: {path}")
                file_kept = 0
                for row_index, record in enumerate(records):
                    input_rows += 1
                    record, reduced = normalize_composite_choice_answers(record)
                    composite_choice_answers_reduced += reduced
                    accepted, reason, image_count = qwen_record_eligibility(
                        record,
                        max_images=int(config["stream"]["max_images"]),
                        reject_video=bool(config["stream"]["reject_video"]),
                    )
                    if not accepted:
                        rejections[reason] += 1
                        continue
                    choice_issues = {
                        name for part in (record if isinstance(record, list) else [record])
                        for name, _ in choice_contract_issues(part)
                    }
                    if choice_issues:
                        for name in choice_issues:
                            rejections[f"choice_contract:{name}"] += 1
                        continue
                    text_cost = _json_record_text_cost(record)
                    if text_cost > max_text_cost:
                        rejections["over_text_cost"] += 1
                        continue
                    eligible_rows += 1
                    digest = exact_duplicate_digest(record)
                    if digest in seen:
                        duplicates += 1
                        continue
                    if capability in budget_capabilities:
                        # Exact tokenization is needed only for rows whose
                        # byte-level upper bound approaches the model limit.
                        image_paths = _resolve_image_paths(record, media_root)
                        visual_tokens = 0
                        try:
                            for image_path in image_paths:
                                with Image.open(image_path) as image:
                                    visual_tokens += aligned_image_visual_tokens(
                                        *image.size,
                                        vggt_target_width=vggt_target_width,
                                    )
                        except (FileNotFoundError, OSError, ValueError) as exc:
                            rejections["missing_or_unreadable_image"] += 1
                            if len(budget_rejection_examples) < 20:
                                budget_rejection_examples.append(
                                    {
                                        "id": str(record.get("id", row_index)),
                                        "collection": filename,
                                        "reason": "missing_or_unreadable_image",
                                        "detail": str(exc),
                                    }
                                )
                            continue
                        upper_bound = _nonvisual_token_upper_bound(record, image_count)
                        if visual_tokens + upper_bound <= model_max_length:
                            budget_fast_path_rows += 1
                            total_tokens = None
                        elif visual_tokens >= model_max_length:
                            total_tokens = visual_tokens
                        else:
                            if exact_nonvisual_counter is None:
                                exact_nonvisual_counter = _make_exact_nonvisual_counter(
                                    processor_path
                                )
                            nonvisual_tokens = exact_nonvisual_counter(record, media_root)
                            total_tokens = visual_tokens + nonvisual_tokens
                            budget_exact_rows += 1
                            max_kept_exact_tokens = max(
                                max_kept_exact_tokens,
                                total_tokens if total_tokens <= model_max_length else 0,
                            )
                        if total_tokens is not None and total_tokens > model_max_length:
                            rejections["over_aligned_sequence_budget"] += 1
                            if len(budget_rejection_examples) < 20:
                                budget_rejection_examples.append(
                                    {
                                        "id": str(record.get("id", row_index)),
                                        "collection": filename,
                                        "reason": "over_aligned_sequence_budget",
                                        "visual_tokens": visual_tokens,
                                        "total_tokens": total_tokens,
                                    }
                                )
                            continue
                        max_kept_visual_tokens = max(
                            max_kept_visual_tokens, visual_tokens
                        )
                    seen.add(digest)
                    marked = _mark(record, capability, filename)
                    rows, offsets, images, text = handles[capability]
                    offset = rows.tell()
                    payload = (
                        json.dumps(marked, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    ).encode("utf-8")
                    rows.write(payload)
                    offsets.write(_UINT64.pack(offset))
                    images.write(bytes((image_count,)))
                    text.write(_UINT16.pack(text_cost))
                    counts[capability] += 1
                    image_counts[capability][image_count] += 1
                    _, answer = record_question_answer(record)
                    if "<think>" in answer and "<answer>" in answer:
                        answer_formats["think_answer"] += 1
                    elif len(answer.split()) == 1:
                        answer_formats["single_token_or_word"] += 1
                    else:
                        answer_formats["direct_text"] += 1
                    file_kept += 1
                    if progress_every and len(seen) % int(progress_every) == 0:
                        print(
                            f"[llava] unique={len(seen)} input={input_rows} "
                            f"counts={dict(counts)}",
                            flush=True,
                        )
                input_files.append(
                    {
                        "capability": capability,
                        "path": str(path),
                        "sha256": _file_sha256(path),
                        "rows": len(records),
                        "kept_unique_rows": file_kept,
                    }
                )
                del records
        for group in handles.values():
            for handle in group:
                handle.close()
        handles.clear()
        capability_results = {}
        for capability, target in targets.items():
            population = int(counts[capability])
            seed = int.from_bytes(
                hashlib.sha256(
                    f"{config['seed']}\0llava\0{capability}".encode("utf-8")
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
            "source": "llava",
            "reader": "indexed_qwen_jsonl",
            "canonical_files_only": True,
            "prefiltered_aspect_ratio": aspect_contract,
            "media_root": str(media_root),
            "image_archive_index": None,
            "max_text_cost": max_text_cost,
            "aligned_sequence_budget": (
                {
                    "enabled": True,
                    "model_max_length": model_max_length,
                    "vggt_target_width": vggt_target_width,
                    "processor_path": str(processor_path),
                    "capabilities": sorted(budget_capabilities),
                    "fast_path_rows": budget_fast_path_rows,
                    "exact_tokenized_rows": budget_exact_rows,
                    "max_kept_visual_tokens": max_kept_visual_tokens,
                    "max_kept_exact_total_tokens": max_kept_exact_tokens,
                    "rejection_examples": budget_rejection_examples,
                }
                if sequence_budget
                else {"enabled": False}
            ),
            "input_files": input_files,
            "input_rows": input_rows,
            "eligible_rows_before_dedup": eligible_rows,
            "unique_rows": len(seen),
            "exact_duplicates_removed": duplicates,
            "rejections": dict(sorted(rejections.items())),
            "answer_formats": dict(sorted(answer_formats.items())),
            "answer_normalization": {
                "contract": "composite_choice_to_letter_v1",
                "assistant_turns_changed": composite_choice_answers_reduced,
            },
            "target_exposures": sum(targets.values()),
            "capabilities": capability_results,
        }
        (incomplete / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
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
