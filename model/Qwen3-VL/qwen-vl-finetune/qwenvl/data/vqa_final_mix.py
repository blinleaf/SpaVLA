"""Finalize the exact Stage-B VQA stream without copying annotation rows.

The historical v4 replay stores physically unique rows and selected byte
offsets.  The current capability catalogs store unique rows plus exposure
ordinals.  This module converts the replay to the latter representation and
then writes one composite indexed manifest whose total remains exactly the
configured VQA budget: replay rows replace, rather than add to, each source's
allocation.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .data_processor import _json_record_text_cost
from .vqa_catalog import (
    allocate_largest_remainder,
    classify_llava_filename,
    classify_mindcube,
    classify_sensenova,
    classify_spar,
    classify_spar_task,
    load_and_validate_mix,
    normalize_text,
    qwen_record_eligibility,
    record_media,
    record_question_answer,
)
from .vqa_source_builder import write_exposure_ordinals


_UINT16 = struct.Struct("<H")
_UINT64 = struct.Struct("<Q")


def _validate_source_manifest_contract(
    source_name: str,
    source_config: dict[str, Any],
    source_manifest: dict[str, Any],
    source_manifest_path: Path,
) -> None:
    """Reject a valid-looking catalog built with the wrong semantic ABI."""

    manifest_source = str(source_manifest.get("source", ""))
    if manifest_source != source_name:
        raise ValueError(
            f"{source_manifest_path} declares source {manifest_source!r}, "
            f"expected {source_name!r}"
        )
    if (
        source_name == "spar"
        and str(source_config.get("reader", "")) == "spar_official_jsonl"
        and source_manifest.get("contract")
        != "official_task_jsonl_with_runtime_marker_rendering"
    ):
        raise ValueError(
            f"{source_manifest_path} is not an official marker-aware SPAR "
            "catalog; flattened SPAR rows cannot satisfy colored-marker prompts"
        )


def _sha256_file(path: Path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _resolve(root: Path, value: str | os.PathLike[str] | None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _atomic_array(path: Path, values: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    if path.exists() or temporary.exists():
        raise FileExistsError(path if path.exists() else temporary)
    np.asarray(values).tofile(temporary)
    os.replace(temporary, path)


def resolve_legacy_replay_media(
    indexed_manifest_path: str | os.PathLike[str],
    recovery_manifests: dict[str, str | os.PathLike[str]],
    output_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve unavailable legacy images against verified q0 source catalogs.

    Historical annotation rows and their Q/A are retained byte-for-byte apart
    from the image field.  A replacement is accepted only when the recovery
    catalog has exactly one q0 row with the same base-scene id and identical
    conversations.  This is intentionally stricter than filename rewriting:
    a stale or semantically different catalog fails before training starts.
    """

    indexed_path = Path(indexed_manifest_path).expanduser().resolve()
    with indexed_path.open() as handle:
        indexed = json.load(handle)
    if indexed.get("contract") != "unique_v4_replay_index":
        raise ValueError(f"not an indexed replay manifest: {indexed_path}")
    root = indexed_path.parent
    resolved_path = (
        Path(output_path or root / "indexed_manifest.media_resolved.json")
        .expanduser()
        .resolve()
    )
    if resolved_path.exists():
        raise FileExistsError(resolved_path)
    if resolved_path.parent != root:
        raise ValueError("resolved replay manifest must remain beside replay files")

    result = json.loads(json.dumps(indexed))
    resolved_sources: dict[str, Any] = {}
    created: list[Path] = []
    try:
        for source_group, manifest_value in recovery_manifests.items():
            recovery_path = Path(manifest_value).expanduser().resolve()
            with recovery_path.open() as handle:
                recovery = json.load(handle)
            if recovery.get("reader") != "indexed_qwen_jsonl":
                raise ValueError(f"not an indexed recovery source: {recovery_path}")
            recovery_root = recovery_path.parent
            recovered_media_root = str(_resolve(recovery_root, recovery["media_root"]))
            recovered_image_index = recovery.get("image_archive_index")
            if recovered_image_index:
                recovered_image_index = str(
                    _resolve(recovery_root, recovered_image_index)
                )

            q0_by_scene: dict[str, dict[str, Any]] = {}
            for raw in recovery["capabilities"].values():
                rows_path = _resolve(recovery_root, raw["unique_jsonl"])
                assert rows_path is not None
                with rows_path.open("r", encoding="utf-8") as rows:
                    for line_number, line in enumerate(rows, 1):
                        candidate = json.loads(line)
                        candidate_id = str(candidate.get("id", ""))
                        if not candidate_id.endswith(":q0"):
                            continue
                        scene_id = str(
                            candidate.get("_spavla_base_scene")
                            or candidate_id.removesuffix(":q0")
                        )
                        if scene_id in q0_by_scene:
                            raise ValueError(
                                f"duplicate recovery q0 scene {scene_id!r} in {rows_path}"
                            )
                        q0_by_scene[scene_id] = candidate

            matched_capabilities = 0
            matched_rows = 0
            for capability, raw in list(result["capabilities"].items()):
                if str(raw["source_group"]) != str(source_group):
                    continue
                matched_capabilities += 1
                source_rows = _resolve(root, raw["unique_jsonl"])
                assert source_rows is not None
                output_rows = root / f"{capability}.media_resolved.unique.jsonl"
                output_offsets = (
                    root / f"{capability}.media_resolved.unique.offsets.u64"
                )
                rows_tmp = output_rows.with_name(
                    f".{output_rows.name}.tmp.{os.getpid()}"
                )
                offsets_tmp = output_offsets.with_name(
                    f".{output_offsets.name}.tmp.{os.getpid()}"
                )
                for path in (output_rows, output_offsets, rows_tmp, offsets_tmp):
                    if path.exists():
                        raise FileExistsError(path)
                created.extend((rows_tmp, offsets_tmp))
                count = 0
                with source_rows.open("r", encoding="utf-8") as source, rows_tmp.open(
                    "wb", buffering=8 << 20
                ) as rows_handle, offsets_tmp.open(
                    "wb", buffering=8 << 20
                ) as offsets_handle:
                    for line_number, line in enumerate(source, 1):
                        record = json.loads(line)
                        if not isinstance(record, dict):
                            raise ValueError(
                                f"media recovery only supports dict rows: "
                                f"{source_rows}:{line_number}"
                            )
                        scene_id = str(record.get("id", "")).split(":", 1)[0]
                        candidate = q0_by_scene.get(scene_id)
                        if candidate is None:
                            raise KeyError(f"no recovery q0 row for scene {scene_id!r}")
                        if record.get("conversations") != candidate.get(
                            "conversations"
                        ):
                            raise ValueError(
                                f"recovery Q/A mismatch for scene {scene_id!r}"
                            )
                        candidate_images = candidate.get("image") or candidate.get(
                            "images"
                        )
                        if (
                            not isinstance(candidate_images, list)
                            or not candidate_images
                        ):
                            raise ValueError(
                                f"recovery row has no images for scene {scene_id!r}"
                            )
                        legacy_images = record.get("image") or record.get("images")
                        if not isinstance(legacy_images, list) or len(
                            legacy_images
                        ) != len(candidate_images):
                            raise ValueError(
                                f"recovery image-count mismatch for scene {scene_id!r}"
                            )
                        image_key = "image" if "image" in record else "images"
                        record[image_key] = list(candidate_images)
                        offsets_handle.write(_UINT64.pack(rows_handle.tell()))
                        rows_handle.write(
                            (
                                json.dumps(
                                    record,
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                )
                                + "\n"
                            ).encode("utf-8")
                        )
                        count += 1
                if count != int(raw["unique_rows"]):
                    raise ValueError(
                        f"resolved {count} rows for {capability}, expected "
                        f"{raw['unique_rows']}"
                    )
                os.replace(rows_tmp, output_rows)
                os.replace(offsets_tmp, output_offsets)
                created.extend((output_rows, output_offsets))
                raw.update(
                    {
                        "unique_jsonl": output_rows.name,
                        "unique_offsets": output_offsets.name,
                        "media_root": recovered_media_root,
                        "image_archive_index": recovered_image_index,
                        "media_recovery_manifest": str(recovery_path),
                        "media_recovery_manifest_sha256": _sha256_file(recovery_path),
                        "media_recovery_rows": count,
                        "media_recovery_match": "base_scene_id_plus_exact_q0_conversations",
                    }
                )
                matched_rows += count
            if matched_capabilities == 0:
                raise KeyError(
                    f"replay has no capability for recovery source {source_group!r}"
                )
            resolved_sources[str(source_group)] = {
                "recovery_manifest": str(recovery_path),
                "recovery_manifest_sha256": _sha256_file(recovery_path),
                "capabilities": matched_capabilities,
                "rows": matched_rows,
            }

        result["contract"] = "unique_v4_replay_index_media_resolved"
        result["unresolved_parent_manifest"] = str(indexed_path)
        result["unresolved_parent_manifest_sha256"] = _sha256_file(indexed_path)
        result["media_resolutions"] = resolved_sources
        temporary = resolved_path.with_name(f".{resolved_path.name}.tmp.{os.getpid()}")
        temporary.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, resolved_path)
        return resolved_path
    except BaseException:
        for path in created:
            if path.exists():
                path.unlink()
        raise


def _build_unique_metadata(
    rows_path: Path,
    *,
    expected_rows: int,
    max_images: int,
    reject_video: bool,
    images_path: Path,
    text_path: Path,
    reasoning_path: Path,
) -> int:
    images_tmp = images_path.with_name(f".{images_path.name}.tmp.{os.getpid()}")
    text_tmp = text_path.with_name(f".{text_path.name}.tmp.{os.getpid()}")
    reasoning_tmp = reasoning_path.with_name(
        f".{reasoning_path.name}.tmp.{os.getpid()}"
    )
    for path in (
        images_path,
        text_path,
        reasoning_path,
        images_tmp,
        text_tmp,
        reasoning_tmp,
    ):
        if path.exists():
            raise FileExistsError(path)
    count = reasoning_count = 0
    try:
        with rows_path.open("rb", buffering=8 << 20) as rows, images_tmp.open(
            "wb", buffering=8 << 20
        ) as images, text_tmp.open("wb", buffering=8 << 20) as text, reasoning_tmp.open(
            "wb", buffering=8 << 20
        ) as reasoning:
            for line_number, line in enumerate(rows, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                accepted, reason, image_count = qwen_record_eligibility(
                    record, max_images=max_images, reject_video=reject_video
                )
                if not accepted:
                    raise ValueError(
                        f"replay unique row became ineligible at "
                        f"{rows_path}:{line_number}: {reason}"
                    )
                images.write(bytes((image_count,)))
                text.write(_UINT16.pack(min(_json_record_text_cost(record), 65535)))
                _, answer = record_question_answer(record)
                is_reasoning = int("<think>" in answer and "<answer>" in answer)
                reasoning.write(bytes((is_reasoning,)))
                reasoning_count += is_reasoning
                count += 1
        if count != int(expected_rows):
            raise ValueError(
                f"{rows_path} contains {count} rows, expected {expected_rows}"
            )
        os.replace(images_tmp, images_path)
        os.replace(text_tmp, text_path)
        os.replace(reasoning_tmp, reasoning_path)
        return reasoning_count
    except BaseException:
        for path in (images_tmp, text_tmp, reasoning_tmp):
            if path.exists():
                path.unlink()
        raise


def finalize_legacy_replay_index(
    replay_dir: str | os.PathLike[str],
) -> dict[str, Any]:
    """Add mmap metadata/ordinals and emit an IndexedJsonlSequence manifest."""

    root = Path(replay_dir).expanduser().resolve()
    replay_manifest_path = root / "manifest.json"
    indexed_manifest_path = root / "indexed_manifest.json"
    if indexed_manifest_path.exists():
        raise FileExistsError(indexed_manifest_path)
    with replay_manifest_path.open() as handle:
        replay = json.load(handle)
    if replay.get("contract") != "unique_v4_replay":
        raise ValueError(f"not a unique v4 replay manifest: {replay_manifest_path}")

    capabilities: dict[str, Any] = {}
    for source in replay["sources"]:
        name = str(source["name"])
        unique_rows = int(source["unique_rows"])
        selected_rows = int(source["selected_rows"])
        rows_path = root / source["unique_jsonl"]
        offsets_path = root / source["unique_offsets"]
        selected_offsets_path = root / source["selected_offsets"]
        images_path = root / f"{name}.unique.image_counts.u8"
        text_path = root / f"{name}.unique.text_costs.u16"
        reasoning_path = root / f"{name}.unique.reasoning_flags.u8"
        ordinals_path = root / f"{name}.selected.ordinals.u32"

        unique_offsets = np.memmap(offsets_path, dtype="<u8", mode="r")
        # np.memmap rejects a valid empty file; a replay source may receive a
        # zero-row bounded allocation in small fixtures or future mixes.
        selected_offsets = np.fromfile(selected_offsets_path, dtype="<u8")
        if len(unique_offsets) != unique_rows or len(selected_offsets) != selected_rows:
            raise ValueError(f"replay array length mismatch for {name}")
        ordinals = np.searchsorted(unique_offsets, selected_offsets)
        if np.any(ordinals >= unique_rows) or not np.array_equal(
            np.asarray(unique_offsets[ordinals]), np.asarray(selected_offsets)
        ):
            raise ValueError(
                f"selected replay offsets are not unique-row offsets: {name}"
            )
        if unique_rows > np.iinfo(np.uint32).max:
            raise ValueError(f"replay source {name} exceeds uint32 ordinals")
        _atomic_array(ordinals_path, ordinals.astype("<u4"))
        reasoning_rows = _build_unique_metadata(
            rows_path,
            expected_rows=unique_rows,
            max_images=int(replay["max_images"]),
            reject_video=bool(replay["reject_video"]),
            images_path=images_path,
            text_path=text_path,
            reasoning_path=reasoning_path,
        )
        reasoning_flags = np.memmap(reasoning_path, dtype="u1", mode="r")
        selected_reasoning = int(reasoning_flags[ordinals].sum())
        capabilities[f"legacy_v4__{name}"] = {
            "source_group": str(source["source_group"]),
            "unique_rows": unique_rows,
            "target_exposures": selected_rows,
            "unique_jsonl": rows_path.name,
            "unique_offsets": offsets_path.name,
            "unique_image_counts": images_path.name,
            "unique_text_costs": text_path.name,
            "unique_reasoning_flags": reasoning_path.name,
            "unique_reasoning_rows": reasoning_rows,
            "selected_reasoning_exposures": selected_reasoning,
            "exposure_ordinals": ordinals_path.name,
            "media_root": "/",
            "selection_seed": int(source["selection_seed"]),
        }

    manifest = {
        "schema_version": 1,
        "reader": "indexed_qwen_jsonl",
        "contract": "unique_v4_replay_index",
        "source": "legacy_v4_replay",
        "replay_manifest": str(replay_manifest_path),
        "replay_manifest_sha256": _sha256_file(replay_manifest_path),
        "media_root": "/",
        "image_archive_index": None,
        "unique_rows": sum(
            int(value["unique_rows"]) for value in capabilities.values()
        ),
        "target_exposures": sum(
            int(value["target_exposures"]) for value in capabilities.values()
        ),
        "capabilities": capabilities,
    }
    if manifest["target_exposures"] != int(replay["selected_rows"]):
        raise AssertionError("indexed replay changed the non-duplicated replay count")
    temporary = indexed_manifest_path.with_name(
        f".{indexed_manifest_path.name}.tmp.{os.getpid()}"
    )
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, indexed_manifest_path)
    return manifest


def _absolute_capability(
    manifest_path: Path,
    source_manifest: dict[str, Any],
    raw: dict[str, Any],
) -> dict[str, Any]:
    root = manifest_path.parent
    result = {
        key: str(_resolve(root, raw[key]))
        for key in (
            "unique_jsonl",
            "unique_offsets",
            "unique_image_counts",
            "unique_text_costs",
        )
    }
    result["media_root"] = str(
        _resolve(root, raw.get("media_root") or source_manifest["media_root"])
    )
    image_index = raw.get("image_archive_index") or source_manifest.get(
        "image_archive_index"
    )
    result["image_archive_index"] = (
        str(_resolve(root, image_index)) if image_index else None
    )
    if raw.get("unique_reasoning_flags"):
        result["unique_reasoning_flags"] = str(
            _resolve(root, raw["unique_reasoning_flags"])
        )
    return result


def _classify_legacy_replay_record(
    source_name: str,
    record: Any,
    declared_capabilities: set[str] | None = None,
) -> str:
    """Map one historical row into the current source capability taxonomy."""

    question, answer = record_question_answer(record)
    if source_name == "sensenova":
        return classify_sensenova(question)
    if source_name == "spar":
        parts = record if isinstance(record, list) else [record]
        type_name = " ".join(str(part.get("type", "")) for part in parts)
        try:
            task = classify_spar_task(
                type_name,
                question,
                image_count=len(record_media(record, "image", "images")),
            )
        except ValueError:
            coarse = classify_spar(type_name, question)
            if declared_capabilities is not None and coarse in declared_capabilities:
                return coarse
            raise
        if declared_capabilities is None or task in declared_capabilities:
            return task
        # Backwards compatibility for old manifests/tests that still declare
        # the five coarse SPAR buckets. Formal v3 uses the exact task above.
        coarse = classify_spar(type_name, question)
        return coarse if coarse in declared_capabilities else task
    if source_name == "mindcube":
        parts = record if isinstance(record, list) else [record]
        record_id = " ".join(str(part.get("id", "")) for part in parts)
        return classify_mindcube(record_id)
    if source_name == "embspatial":
        normalized_question = normalize_text(question)
        normalized_answer = normalize_text(answer)
        if any(
            phrase in normalized_question
            for phrase in ("shortest distance", "closest", "nearest")
        ):
            return "close"
        if any(
            phrase in normalized_question
            for phrase in ("greatest distance", "farthest", "furthest")
        ):
            return "far"
        for capability, pattern in (
            ("left", r"\bleft\b"),
            ("right", r"\bright\b"),
            ("above", r"\b(?:above|over)\b"),
            ("under", r"\b(?:under|below|beneath)\b"),
        ):
            if re.search(pattern, normalized_answer):
                return capability
        raise ValueError(
            "cannot classify legacy EmbSpatial answer: "
            f"question={question!r}, answer={answer!r}"
        )
    if source_name == "llava":
        images = record_media(record, "image", "images")
        # The current builder classifies the annotation collection filename.
        # Legacy rows do not retain that filename, but their content-preserving
        # media path includes the collection directory/prefix.  Join all path
        # components so neither directory-only nor basename-only identifiers
        # are lost before applying the same classifier.
        media_identity = "__".join(Path(images[0]).parts) if images else ""
        capability = classify_llava_filename(media_identity) if images else None
        # The old v4 files also contain image_textualization, ShareGPT4V-SAM,
        # and VQARAD. They are retention/general-VQA rows, not weak geometry
        # buckets, and were intentionally omitted from the new strict catalog.
        return capability or "general_vqa"
    raise ValueError(
        f"legacy replay capability reconciliation is unsupported for {source_name!r}"
    )


def _reconcile_legacy_replay_entry(
    *,
    capability_key: str,
    raw: dict[str, Any],
    replay_path: Path,
    replay_manifest: dict[str, Any],
    source_name: str,
    source_config: dict[str, Any],
    retained_before: Counter[str],
    output_dir: Path,
) -> tuple[dict[str, Any], Counter[str], Counter[str]]:
    """Cap old exposures per capability and materialize a deterministic schedule.

    The original replay schedule is already a deterministic shuffled selection
    of physically unique rows.  We classify the unique JSONL sequentially (no
    random multi-GB seeks), then retain the earliest scheduled rows that still
    fit each current capability budget.  New catalogs fill the exact deficits.
    """

    capability_names = list(source_config["capabilities"])
    excluded_capability_names = sorted(
        {str(name) for name in source_config.get("excluded_capabilities", [])}
    )
    classified_capability_names = capability_names + excluded_capability_names
    capability_to_id = {
        name: index for index, name in enumerate(classified_capability_names)
    }
    if len(classified_capability_names) > 255:
        raise ValueError(
            "legacy capability reconciliation supports at most 255 buckets"
        )

    source_root = replay_path.parent
    rows_path = _resolve(source_root, raw["unique_jsonl"])
    schedule_path = _resolve(source_root, raw["exposure_ordinals"])
    if rows_path is None or schedule_path is None:
        raise ValueError(f"{capability_key} has incomplete replay files")
    population = int(raw["unique_rows"])
    original_target = int(raw["target_exposures"])
    schedule = np.memmap(schedule_path, dtype="<u4", mode="r")
    if len(schedule) != original_target:
        raise ValueError(
            f"{capability_key} schedule has {len(schedule)} exposures, "
            f"expected {original_target}"
        )
    if len(schedule) and int(schedule.max()) >= population:
        raise ValueError(f"{capability_key} schedule ordinal is out of range")

    stem = hashlib.sha256(capability_key.encode("utf-8")).hexdigest()[:12]
    class_ids_path = output_dir / f"legacy-{stem}.capability_ids.u8"
    class_ids = np.memmap(class_ids_path, dtype="u1", mode="w+", shape=(population,))
    pool_counts: Counter[str] = Counter()
    row_count = 0
    with rows_path.open("rb", buffering=8 << 20) as rows:
        for row_count, line in enumerate(rows, start=1):
            record = json.loads(line)
            capability = _classify_legacy_replay_record(
                source_name, record, set(classified_capability_names)
            )
            if capability not in capability_to_id:
                raise ValueError(
                    f"{capability_key} replay classifier emitted undeclared "
                    f"capability {capability!r}"
                )
            class_ids[row_count - 1] = capability_to_id[capability]
            pool_counts[capability] += 1
    if row_count != population:
        raise ValueError(
            f"{capability_key} contains {row_count} unique rows, expected {population}"
        )
    class_ids.flush()

    selected_ids = np.asarray(class_ids[schedule])
    keep = np.zeros(len(schedule), dtype=bool)
    observed: Counter[str] = Counter()
    retained: Counter[str] = Counter()
    for capability in capability_names:
        capability_id = capability_to_id[capability]
        positions = np.flatnonzero(selected_ids == capability_id)
        observed[capability] = len(positions)
        remaining_budget = max(
            0,
            int(source_config["capabilities"][capability])
            - int(retained_before[capability]),
        )
        take = min(len(positions), remaining_budget)
        keep[positions[:take]] = True
        retained[capability] = take

    # Explicitly excluded tasks are known and intentionally omitted from the
    # new mix.  They must not be mistaken for an unknown classifier result,
    # but they also must never consume a declared capability budget.
    excluded_selected = {
        capability: int(
            np.count_nonzero(selected_ids == capability_to_id[capability])
        )
        for capability in excluded_capability_names
    }
    excluded_pool = {
        capability: int(pool_counts[capability])
        for capability in excluded_capability_names
    }

    retained_schedule = np.asarray(schedule[keep], dtype="<u4")
    filtered_schedule_path = output_dir / f"legacy-{stem}.ordinals.u32"
    retained_schedule.tofile(filtered_schedule_path)
    schedule_sha = _sha256_file(filtered_schedule_path)

    selected_reasoning = 0
    reasoning_flags_path = raw.get("unique_reasoning_flags")
    if reasoning_flags_path:
        resolved_flags = _resolve(source_root, reasoning_flags_path)
        if resolved_flags is None:
            raise ValueError(f"{capability_key} reasoning flags are missing")
        flags = np.memmap(resolved_flags, dtype="u1", mode="r")
        if len(flags) != population:
            raise ValueError(
                f"{capability_key} has {len(flags)} reasoning flags for "
                f"{population} rows"
            )
        selected_reasoning = int(flags[retained_schedule].sum())

    copied = dict(raw)
    copied.update(_absolute_capability(replay_path, replay_manifest, raw))
    copied.update(
        {
            "target_exposures": int(len(retained_schedule)),
            "original_target_exposures": original_target,
            "exposure_ordinals": filtered_schedule_path.name,
            "exposure_ordinals_sha256": schedule_sha,
            "selected_reasoning_exposures": selected_reasoning,
            "mix_role": "legacy_v4_replay",
            "legacy_capability_reconciliation": {
                "contract": "cap_replay_then_fill_exact_capability_deficits",
                "source": source_name,
                # ``capability_ids`` uses this complete order. Excluded
                # capabilities remain visible in the forensic artifact even
                # though none of their exposures are retained.
                "capability_order": classified_capability_names,
                "declared_capabilities": capability_names,
                "excluded_capabilities": excluded_capability_names,
                "unique_pool_counts": {
                    name: int(pool_counts[name]) for name in capability_names
                },
                "excluded_unique_pool_counts": excluded_pool,
                "selected_before_cap": dict(observed),
                "selected_after_cap": dict(retained),
                "selected_excluded_capability_exposures": excluded_selected,
                "dropped_exposures": int(original_target - len(retained_schedule)),
                "capability_ids": class_ids_path.name,
                "capability_ids_sha256": _sha256_file(class_ids_path),
            },
        }
    )
    return copied, observed, retained


def audit_legacy_replay_reconciliation(
    config_path: str | os.PathLike[str],
    replay_index_manifest: str | os.PathLike[str],
) -> dict[str, Any]:
    """Compute capability-capped replay counts without materializing a mix.

    This preflight intentionally performs the same row classifier and selected
    schedule lookup as ``build_final_vqa_mix``. It lets a formal config pin the
    observed reconciled count before the much larger final schedule is built.
    """

    config_path = Path(config_path).expanduser().resolve()
    config = load_and_validate_mix(config_path)
    replay_path = Path(replay_index_manifest).expanduser().resolve()
    with replay_path.open() as handle:
        replay = json.load(handle)
    if replay.get("contract") not in {
        "unique_v4_replay_index",
        "unique_v4_replay_index_media_resolved",
    }:
        raise ValueError(f"not an indexed replay manifest: {replay_path}")

    retained_by_source: dict[str, Counter[str]] = {}
    source_reports: dict[str, Any] = {}
    total_original = total_retained = 0
    for capability_key, raw in replay["capabilities"].items():
        source_name = str(raw["source_group"])
        source_config = config["sources"].get(source_name)
        if source_config is None:
            raise KeyError(f"replay source {source_name!r} is absent from the mix")
        original_target = int(raw["target_exposures"])
        total_original += original_target
        if not bool(source_config.get("reconcile_legacy_replay_capabilities", False)):
            total_retained += original_target
            report = source_reports.setdefault(
                source_name,
                {"original_exposures": 0, "retained_exposures": 0, "entries": []},
            )
            report["original_exposures"] += original_target
            report["retained_exposures"] += original_target
            report["entries"].append(
                {
                    "capability_key": capability_key,
                    "original_exposures": original_target,
                    "retained_exposures": original_target,
                    "reconciled": False,
                }
            )
            continue

        capability_names = list(source_config["capabilities"])
        excluded_names = sorted(
            {str(name) for name in source_config.get("excluded_capabilities", [])}
        )
        classified_names = capability_names + excluded_names
        capability_to_id = {
            name: index for index, name in enumerate(classified_names)
        }
        if len(classified_names) > 255:
            raise ValueError("replay reconciliation supports at most 255 buckets")

        rows_path = _resolve(replay_path.parent, raw["unique_jsonl"])
        schedule_path = _resolve(replay_path.parent, raw["exposure_ordinals"])
        if rows_path is None or schedule_path is None:
            raise ValueError(f"{capability_key} has incomplete replay files")
        population = int(raw["unique_rows"])
        class_ids = np.empty(population, dtype="u1")
        pool_counts: Counter[str] = Counter()
        row_count = 0
        with rows_path.open("rb", buffering=8 << 20) as rows:
            for row_count, line in enumerate(rows, start=1):
                capability = _classify_legacy_replay_record(
                    source_name,
                    json.loads(line),
                    set(classified_names),
                )
                if capability not in capability_to_id:
                    raise ValueError(
                        f"{capability_key} emitted undeclared capability {capability!r}"
                    )
                class_ids[row_count - 1] = capability_to_id[capability]
                pool_counts[capability] += 1
        if row_count != population:
            raise ValueError(
                f"{rows_path} contains {row_count} rows, expected {population}"
            )
        schedule = np.memmap(schedule_path, dtype="<u4", mode="r")
        if len(schedule) != original_target:
            raise ValueError(
                f"{capability_key} schedule has {len(schedule)} rows, "
                f"expected {original_target}"
            )
        selected_ids = class_ids[schedule]
        retained_before = retained_by_source.setdefault(source_name, Counter())
        observed: Counter[str] = Counter()
        retained: Counter[str] = Counter()
        for capability in capability_names:
            count = int(
                np.count_nonzero(selected_ids == capability_to_id[capability])
            )
            observed[capability] = count
            remaining = max(
                0,
                int(source_config["capabilities"][capability])
                - int(retained_before[capability]),
            )
            retained[capability] = min(count, remaining)
        retained_before.update(retained)
        retained_count = sum(retained.values())
        total_retained += retained_count
        report = source_reports.setdefault(
            source_name,
            {"original_exposures": 0, "retained_exposures": 0, "entries": []},
        )
        report["original_exposures"] += original_target
        report["retained_exposures"] += retained_count
        report["entries"].append(
            {
                "capability_key": capability_key,
                "original_exposures": original_target,
                "retained_exposures": retained_count,
                "dropped_exposures": original_target - retained_count,
                "observed": dict(observed),
                "retained": dict(retained),
                "excluded_selected": {
                    name: int(
                        np.count_nonzero(selected_ids == capability_to_id[name])
                    )
                    for name in excluded_names
                },
                "unique_pool_counts": dict(pool_counts),
                "reconciled": True,
            }
        )

    return {
        "schema_version": 1,
        "contract": "legacy_replay_capability_reconciliation_audit",
        "config_path": str(config_path),
        "config_sha256": _sha256_file(config_path),
        "replay_index_manifest": str(replay_path),
        "replay_index_manifest_sha256": _sha256_file(replay_path),
        "original_exposures": total_original,
        "retained_exposures": total_retained,
        "dropped_exposures": total_original - total_retained,
        "sources": source_reports,
    }


def _bounded_allocation(total: int, weights: list[float], caps: list[int]) -> list[int]:
    if len(weights) != len(caps):
        raise ValueError("weights and caps must have equal length")
    if int(total) < 0 or sum(int(cap) for cap in caps) < int(total):
        raise ValueError(f"cannot allocate {total} within caps {caps}")
    result = [0] * len(caps)
    active = {index for index, cap in enumerate(caps) if int(cap) > 0}
    remaining = int(total)
    while remaining:
        indexes = sorted(active)
        if not indexes:
            raise AssertionError("bounded allocation exhausted its capacity")
        active_weights = [float(weights[index]) for index in indexes]
        if sum(active_weights) <= 0:
            active_weights = [float(caps[index] - result[index]) for index in indexes]
        proposal = allocate_largest_remainder(remaining, active_weights)
        progress = 0
        for index, proposed in zip(indexes, proposal):
            room = int(caps[index]) - result[index]
            take = min(room, int(proposed))
            result[index] += take
            remaining -= take
            progress += take
            if result[index] == int(caps[index]):
                active.discard(index)
        if progress == 0:
            # Largest remainder can assign zero to small active groups while a
            # saturated group receives the proposal. Remove saturation above,
            # then retry; reaching here without removing anything is a bug.
            raise AssertionError("bounded allocation made no progress")
    return result


def _reasoning_flags(
    rows_path: Path, expected_rows: int, output_path: Path
) -> tuple[np.memmap, int]:
    temporary = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    if output_path.exists() or temporary.exists():
        raise FileExistsError(output_path if output_path.exists() else temporary)
    count = reasoning_count = 0
    try:
        with rows_path.open("rb", buffering=8 << 20) as rows, temporary.open(
            "wb", buffering=8 << 20
        ) as flags:
            for line in rows:
                if not line.strip():
                    continue
                _, answer = record_question_answer(json.loads(line))
                value = int("<think>" in answer and "<answer>" in answer)
                flags.write(bytes((value,)))
                reasoning_count += value
                count += 1
        if count != int(expected_rows):
            raise ValueError(
                f"{rows_path} contains {count} rows, expected {expected_rows}"
            )
        os.replace(temporary, output_path)
        return np.memmap(output_path, dtype="u1", mode="r"), reasoning_count
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def _write_pool_cycles(path: Path, pools: list[tuple[np.ndarray, int, int]]) -> str:
    """Write exact shuffled cycles from explicit ordinal pools.

    Each tuple is ``(eligible_ordinals, exposure_count, seed)``.  Reasoning and
    direct-answer pools are written separately so their counts are exact; the
    distributed sampler shuffles the resulting dataset positions every epoch.
    """

    digest = hashlib.sha256()
    with path.open("wb", buffering=8 << 20) as handle:
        for ordinal_pool, count, seed in pools:
            remaining = int(count)
            if remaining and len(ordinal_pool) == 0:
                raise ValueError(f"cannot draw {remaining} rows from an empty stratum")
            rng = np.random.default_rng(int(seed))
            while remaining:
                take = min(len(ordinal_pool), remaining)
                chosen = ordinal_pool[rng.permutation(len(ordinal_pool))[:take]]
                payload = np.asarray(chosen, dtype="<u4").tobytes()
                handle.write(payload)
                digest.update(payload)
                remaining -= take
    return digest.hexdigest()


def build_final_vqa_mix(
    config_path: str | os.PathLike[str],
    replay_index_manifest: str | os.PathLike[str],
    output_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Build one exact VQA manifest with replay replacing source exposures."""

    config_path = Path(config_path).expanduser().resolve()
    config = load_and_validate_mix(config_path)
    replay_path = Path(replay_index_manifest).expanduser().resolve()
    with replay_path.open() as handle:
        replay = json.load(handle)
    if replay.get("contract") not in {
        "unique_v4_replay_index",
        "unique_v4_replay_index_media_resolved",
    }:
        raise ValueError(f"not an indexed replay manifest: {replay_path}")

    output = (
        Path(output_dir or Path(config["output_root"]) / "candidate_vqa")
        .expanduser()
        .resolve()
    )
    incomplete = output.with_name(output.name + ".incomplete")
    if output.exists() or incomplete.exists():
        raise FileExistsError(output if output.exists() else incomplete)
    incomplete.mkdir(parents=True)

    replay_by_source: dict[str, int] = {}
    replay_reasoning_by_source: dict[str, int] = {}
    replay_capabilities_by_source: dict[str, Counter[str]] = {}
    replay_observed_by_source: dict[str, Counter[str]] = {}
    replay_original_by_source: dict[str, int] = {}
    final_capabilities: dict[str, Any] = {}
    for capability, raw in replay["capabilities"].items():
        source_group = str(raw["source_group"])
        source_config = config["sources"].get(source_group)
        if source_config is None:
            raise KeyError(
                f"legacy replay source {source_group!r} is absent from current mix"
            )
        replay_original_by_source[source_group] = replay_original_by_source.get(
            source_group, 0
        ) + int(raw["target_exposures"])
        reconcile = bool(
            source_config.get("reconcile_legacy_replay_capabilities", False)
        )
        if reconcile:
            retained_before = replay_capabilities_by_source.setdefault(
                source_group, Counter()
            )
            copied, observed, retained = _reconcile_legacy_replay_entry(
                capability_key=capability,
                raw=raw,
                replay_path=replay_path,
                replay_manifest=replay,
                source_name=source_group,
                source_config=source_config,
                retained_before=retained_before,
                output_dir=incomplete,
            )
            retained_before.update(retained)
            replay_observed_by_source.setdefault(source_group, Counter()).update(
                observed
            )
        else:
            copied = dict(raw)
            copied.update(_absolute_capability(replay_path, replay, raw))
            copied["mix_role"] = "legacy_v4_replay"
            copied["exposure_ordinals"] = str(
                _resolve(replay_path.parent, raw["exposure_ordinals"])
            )
        replay_by_source[source_group] = replay_by_source.get(source_group, 0) + int(
            copied["target_exposures"]
        )
        replay_reasoning_by_source[source_group] = replay_reasoning_by_source.get(
            source_group, 0
        ) + int(copied.get("selected_reasoning_exposures", 0))
        final_capabilities[capability] = copied

    source_allocations: dict[str, Any] = {}
    try:
        for source_name, source_config in config["sources"].items():
            source_manifest_path = (
                Path(
                    source_config.get("catalog_manifest")
                    or Path(config["output_root"])
                    / "sources"
                    / source_name
                    / "manifest.json"
                )
                .expanduser()
                .resolve()
            )
            with source_manifest_path.open() as handle:
                source_manifest = json.load(handle)
            if source_manifest.get("reader") != "indexed_qwen_jsonl":
                raise ValueError(f"not an indexed source: {source_manifest_path}")
            _validate_source_manifest_contract(
                source_name,
                source_config,
                source_manifest,
                source_manifest_path,
            )

            final_target = int(source_config["target_samples"])
            configured_catalog_target = source_manifest.get(
                "configured_final_target_exposures"
            )
            if (
                configured_catalog_target is not None
                and int(configured_catalog_target) != final_target
            ):
                raise ValueError(
                    f"{source_manifest_path} was built for final target "
                    f"{configured_catalog_target}, expected {final_target}"
                )
            expected_replay_only = set(
                source_config.get("replay_only_capabilities", [])
            )
            catalog_replay_only = set(
                source_manifest.get("replay_only_capabilities", [])
            )
            if catalog_replay_only != expected_replay_only:
                raise ValueError(
                    f"{source_manifest_path} replay-only capabilities "
                    f"{sorted(catalog_replay_only)} != config "
                    f"{sorted(expected_replay_only)}"
                )
            replay_count = int(replay_by_source.get(source_name, 0))
            new_target = final_target - replay_count
            if new_target < 0:
                raise ValueError(
                    f"legacy replay contributes {replay_count} {source_name} rows, "
                    f"above its final source budget {final_target}"
                )
            capability_names = list(source_config["capabilities"])
            if bool(source_config.get("reconcile_legacy_replay_capabilities", False)):
                replay_capability_counts = replay_capabilities_by_source.get(
                    source_name, Counter()
                )
                new_counts = [
                    int(source_config["capabilities"][name])
                    - int(replay_capability_counts[name])
                    for name in capability_names
                ]
                if any(count < 0 for count in new_counts):
                    raise ValueError(
                        f"legacy replay exceeds a {source_name} capability "
                        f"budget: replay={dict(replay_capability_counts)}"
                    )
                if sum(new_counts) != new_target:
                    raise ValueError(
                        f"{source_name} capability deficits sum to "
                        f"{sum(new_counts)}, expected new target {new_target}"
                    )
            else:
                replay_capability_counts = Counter()
                new_counts = allocate_largest_remainder(
                    new_target,
                    [
                        int(source_config["capabilities"][name])
                        for name in capability_names
                    ],
                )
            reasoning_fraction = source_config.get("reasoning_fraction")
            reasoning_target = None
            reasoning_counts = [0] * len(capability_names)
            reasoning_metadata: dict[str, tuple[np.memmap, int, Path]] = {}
            if reasoning_fraction is not None:
                fraction = float(reasoning_fraction)
                if not 0.0 <= fraction <= 1.0:
                    raise ValueError(
                        f"reasoning_fraction for {source_name} must be in [0,1]"
                    )
                desired_final = int(round(final_target * fraction))
                replay_reasoning = int(replay_reasoning_by_source.get(source_name, 0))
                reasoning_target = min(
                    new_target, max(0, desired_final - replay_reasoning)
                )
                reasoning_weights = []
                for capability_name, cap in zip(capability_names, new_counts):
                    raw = source_manifest["capabilities"][capability_name]
                    population = int(
                        raw.get("unique_rows", raw.get("unique_option_variants", 0))
                    )
                    paths = _absolute_capability(
                        source_manifest_path, source_manifest, raw
                    )
                    flag_path = incomplete / (
                        f"{source_name}__{capability_name}.reasoning_flags.u8"
                    )
                    flags, reasoning_rows = _reasoning_flags(
                        Path(paths["unique_jsonl"]), population, flag_path
                    )
                    reasoning_metadata[capability_name] = (
                        flags,
                        reasoning_rows,
                        flag_path,
                    )
                    reasoning_weights.append(
                        float(cap) * reasoning_rows / max(population, 1)
                    )
                reasoning_counts = _bounded_allocation(
                    reasoning_target,
                    reasoning_weights,
                    [int(value) for value in new_counts],
                )
            allocation = {}
            replay_only_capabilities = set(
                source_config.get("replay_only_capabilities", [])
            )
            for capability_index, (capability_name, count) in enumerate(
                zip(capability_names, new_counts)
            ):
                if capability_name not in source_manifest["capabilities"]:
                    raise KeyError(
                        f"{source_manifest_path} lacks capability {capability_name}"
                    )
                raw = source_manifest["capabilities"][capability_name]
                population = int(
                    raw.get("unique_rows", raw.get("unique_option_variants", 0))
                )
                if capability_name in replay_only_capabilities and int(count) != 0:
                    raise ValueError(
                        f"{source_name}/{capability_name} is replay-only, but the "
                        f"legacy replay is short by {count} exposures"
                    )
                seed = int.from_bytes(
                    hashlib.sha256(
                        f"{config['seed']}\0final-new\0{source_name}\0"
                        f"{capability_name}".encode("utf-8")
                    ).digest()[:8],
                    "little",
                )
                schedule_name = f"{source_name}__{capability_name}.ordinals.u32"
                schedule_path = incomplete / schedule_name
                reasoning_count = int(reasoning_counts[capability_index])
                if reasoning_fraction is None:
                    schedule_sha = write_exposure_ordinals(
                        schedule_path, population=population, count=count, seed=seed
                    )
                    reasoning_rows = None
                    reasoning_flags_path = None
                else:
                    flags, reasoning_rows, reasoning_flags_path = reasoning_metadata[
                        capability_name
                    ]
                    reasoning_ordinals = np.flatnonzero(flags).astype("<u4")
                    direct_ordinals = np.flatnonzero(flags == 0).astype("<u4")
                    schedule_sha = _write_pool_cycles(
                        schedule_path,
                        [
                            (reasoning_ordinals, reasoning_count, seed ^ 0xA11CE),
                            (
                                direct_ordinals,
                                int(count) - reasoning_count,
                                seed ^ 0xD1EEC7,
                            ),
                        ],
                    )
                key = f"new__{source_name}__{capability_name}"
                mix_role = (
                    "priority"
                    if capability_name
                    in set(source_config.get("priority_capabilities", []))
                    else "maintenance"
                )
                final_capabilities[key] = {
                    "source_group": source_name,
                    "capability": capability_name,
                    "unique_rows": population,
                    "target_exposures": int(count),
                    "exposure_ordinals": schedule_name,
                    "exposure_ordinals_sha256": schedule_sha,
                    "selection_seed": seed,
                    "reasoning_exposures": reasoning_count,
                    "mix_role": mix_role,
                    **(
                        {
                            "unique_reasoning_rows": int(reasoning_rows),
                            "unique_reasoning_flags": reasoning_flags_path.name,
                        }
                        if reasoning_flags_path is not None
                        else {}
                    ),
                    **_absolute_capability(source_manifest_path, source_manifest, raw),
                }
                allocation[capability_name] = {
                    "configured_full_source_exposures": int(
                        source_config["capabilities"][capability_name]
                    ),
                    "new_exposures": int(count),
                    "legacy_replay_exposures": int(
                        replay_capability_counts[capability_name]
                    ),
                    "final_exposures": int(count)
                    + int(replay_capability_counts[capability_name]),
                    "unique_pool_rows": population,
                    "new_oversample_factor": (
                        count / population if population else 0.0
                    ),
                    "reasoning_exposures": reasoning_count,
                    "mix_role": mix_role,
                }
            source_allocations[source_name] = {
                "final_target": final_target,
                "legacy_v4_unique_replay": replay_count,
                "legacy_v4_original_unique_replay": int(
                    replay_original_by_source.get(source_name, replay_count)
                ),
                "legacy_v4_dropped_by_capability_cap": int(
                    replay_original_by_source.get(source_name, replay_count)
                    - replay_count
                ),
                "legacy_capability_exposures": dict(
                    replay_capabilities_by_source.get(source_name, Counter())
                ),
                "legacy_observed_capability_exposures": dict(
                    replay_observed_by_source.get(source_name, Counter())
                ),
                "new_capability_exposures": new_target,
                "legacy_reasoning_exposures": int(
                    replay_reasoning_by_source.get(source_name, 0)
                ),
                "new_reasoning_exposures": (
                    int(reasoning_target) if reasoning_target is not None else None
                ),
                "configured_reasoning_fraction": reasoning_fraction,
                "priority_capabilities": list(
                    source_config.get("priority_capabilities", [])
                ),
                "maintenance_capabilities": list(
                    source_config.get("maintenance_capabilities", [])
                ),
                "capabilities": allocation,
                "source_manifest": str(source_manifest_path),
                "source_manifest_sha256": _sha256_file(source_manifest_path),
            }

        manifest = {
            "schema_version": 1,
            "reader": "indexed_qwen_jsonl",
            "contract": "stage2_vqa_exact_mix_v1",
            "source": "vqa_3d_cotrain_stage2_20260830",
            "config_path": str(config_path),
            "config_sha256": _sha256_file(config_path),
            "replay_index_manifest": str(replay_path),
            "replay_index_manifest_sha256": _sha256_file(replay_path),
            "media_root": "/",
            "image_archive_index": None,
            "max_images": int(config["stream"]["max_images"]),
            "target_exposures": sum(
                int(value["target_exposures"]) for value in final_capabilities.values()
            ),
            "unique_rows": sum(
                int(value["unique_rows"]) for value in final_capabilities.values()
            ),
            "legacy_v4_unique_replay_exposures": int(sum(replay_by_source.values())),
            "legacy_v4_original_unique_replay_exposures": int(
                replay["target_exposures"]
            ),
            "legacy_v4_requested_replay_exposures": int(
                config["stream"]["legacy_v4_unique_replay_samples"]
            ),
            "legacy_v4_dropped_by_capability_caps": int(
                int(replay["target_exposures"]) - sum(replay_by_source.values())
            ),
            "source_allocations": source_allocations,
            "capabilities": final_capabilities,
        }
        manifest["exposure_roles"] = {
            role: sum(
                int(values["target_exposures"])
                for values in final_capabilities.values()
                if values.get("mix_role") == role
            )
            for role in ("priority", "maintenance", "legacy_v4_replay")
        }
        expected = int(config["stream"]["vqa_samples"])
        if manifest["target_exposures"] != expected:
            raise AssertionError(
                f"final VQA mix has {manifest['target_exposures']} rows, expected {expected}"
            )
        expected_replay = int(
            config["stream"].get(
                "legacy_v4_capability_reconciled_samples",
                config["stream"]["legacy_v4_unique_replay_samples"],
            )
        )
        if manifest["legacy_v4_unique_replay_exposures"] != expected_replay:
            raise AssertionError(
                "capability-reconciled replay has "
                f"{manifest['legacy_v4_unique_replay_exposures']} exposures, "
                f"expected {expected_replay}"
            )
        for source_name, values in source_allocations.items():
            if int(values["legacy_v4_unique_replay"]) + int(
                values["new_capability_exposures"]
            ) != int(values["final_target"]):
                raise AssertionError(f"source allocation drifted for {source_name}")
            if bool(
                config["sources"][source_name].get(
                    "reconcile_legacy_replay_capabilities", False
                )
            ):
                for capability_name, capability in values["capabilities"].items():
                    configured = int(
                        config["sources"][source_name]["capabilities"][capability_name]
                    )
                    if int(capability["final_exposures"]) != configured:
                        raise AssertionError(
                            f"{source_name}/{capability_name} final exposure "
                            f"count {capability['final_exposures']} != {configured}"
                        )
        (incomplete / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(incomplete, output)
        return manifest
    except BaseException:
        # Preserve an incomplete exact schedule for forensic inspection.  The
        # caller must remove it explicitly after auditing a failure.
        raise
