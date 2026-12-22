"""Build unused SPAR and SenseNova pools without mutating a formal dataset.

The input formal manifest is an *exposure schedule*, not merely a collection
of unique-row files.  A row is considered used only when it is reachable from
one of that manifest's declared SPAR/SenseNova schedules.  The builders below
then create the stable complement in separate indexed-JSONL directories.

SPAR task labels come from the official ``type`` field.  SenseNova does not
publish an equivalent field, so its labels are the strict-v3 capability
classifier outputs already materialized in the audited source catalog.  Every
written row records that distinction explicitly.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Iterator

import numpy as np

from .data_processor import _json_record_text_cost
from .spar_builder import _backend_from_path, _canonical_record, _official_files
from .spar_markers import SPAR_DRAW_FUNCTIONS
from .vqa_catalog import (
    choice_contract_issues,
    normalize_composite_choice_answers,
    normalize_text,
    qwen_record_eligibility,
    record_media,
    record_question_answer,
)
from .vqa_source_builder import write_exposure_ordinals


_UINT64 = struct.Struct("<Q")
_UINT16 = struct.Struct("<H")
_FILE_FIELDS = (
    "unique_jsonl",
    "unique_offsets",
    "unique_image_counts",
    "unique_text_costs",
    "exposure_ordinals",
)


def _resolve(root: Path, value: str | os.PathLike[str]) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=8 << 20) as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_media_identity(value: Any, source: str) -> str:
    path = normalize_text(str(value)).replace("\\", "/")
    if source == "spar":
        for backend in ("scannet", "scannetpp", "structured3d"):
            marker = f"/{backend}/images/"
            if marker in f"/{path.lstrip('/')}":
                suffix = f"/{path.lstrip('/')}".split(marker, 1)[1]
                return f"{backend}/images/{suffix}"
        return path
    if source == "sensenova":
        rooted = f"/{path.lstrip('/')}"
        if "/images/" in rooted:
            return f"images/{rooted.split('/images/', 1)[1]}"
        parts = [part for part in path.split("/") if part]
        # The May 800K extraction omits the literal ``images/`` directory but
        # retains the same shard/file member names as the 8M stored-ZIP corpus.
        if len(parts) >= 2:
            return f"images/{parts[-2]}/{parts[-1]}"
    return path


def source_content_digest(record: Any, source: str) -> bytes:
    """Hash source-canonical media identity plus normalized question/answer."""

    images = [
        _canonical_media_identity(value, source)
        for value in record_media(record, "image", "images")
    ]
    question, answer = record_question_answer(record)
    payload = json.dumps(
        [str(source), images, question, answer],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).digest()


def _spar_identity(record: dict[str, Any]) -> tuple[str, str, str] | None:
    images = record_media(record, "image", "images")
    backend = str(record.get("_spavla_backend") or "").strip()
    if not backend and images:
        backend = str(_backend_from_path(str(images[0])) or "")
    task = str(record.get("type") or record.get("_spavla_capability") or "").strip()
    record_id = str(record.get("id", "")).strip()
    if backend and task and record_id:
        return backend, task, record_id
    return None


def _sensenova_identity(record: dict[str, Any]) -> tuple[str] | None:
    record_id = record.get("id")
    if record_id is None or str(record_id).strip() == "":
        return None
    return (str(record_id),)


@dataclass
class FormalUsedRows:
    """Small in-memory index of unique rows reachable by a formal schedule."""

    content_digests: dict[str, set[bytes]] = field(
        default_factory=lambda: {"spar": set(), "sensenova": set()}
    )
    identities: dict[str, set[tuple[str, ...]]] = field(
        default_factory=lambda: {"spar": set(), "sensenova": set()}
    )
    capabilities: dict[str, dict[str, int]] = field(default_factory=dict)

    def contains(self, source: str, record: dict[str, Any]) -> str | None:
        identity: tuple[str, ...] | None
        if source == "spar":
            identity = _spar_identity(record)
        elif source == "sensenova":
            identity = _sensenova_identity(record)
        else:
            raise ValueError(f"unsupported remainder source: {source!r}")
        if identity is not None and identity in self.identities[source]:
            return "formal_exposure_identity"
        if source_content_digest(record, source) in self.content_digests[source]:
            return "formal_exposure_content"
        return None


def _selected_records(
    manifest_root: Path, raw: dict[str, Any]
) -> Iterator[dict[str, Any]]:
    schedule_path = _resolve(manifest_root, raw["exposure_ordinals"])
    offsets_path = _resolve(manifest_root, raw["unique_offsets"])
    rows_path = _resolve(manifest_root, raw["unique_jsonl"])
    ordinals = np.fromfile(schedule_path, dtype="<u4")
    expected = int(raw["target_exposures"])
    if ordinals.size != expected:
        raise ValueError(
            f"formal schedule size mismatch: {schedule_path} has {ordinals.size}, "
            f"expected {expected}"
        )
    if not ordinals.size:
        return
    ordinals = np.unique(ordinals)
    unique_rows = int(raw.get("unique_rows", raw.get("unique_option_variants", 0)))
    if int(ordinals[-1]) >= unique_rows:
        raise ValueError(
            f"formal schedule ordinal {int(ordinals[-1])} exceeds {unique_rows}: "
            f"{schedule_path}"
        )
    offsets = np.memmap(offsets_path, dtype="<u8", mode="r")
    if offsets.size != unique_rows:
        raise ValueError(
            f"formal offsets size mismatch: {offsets_path} has {offsets.size}, "
            f"expected {unique_rows}"
        )
    with rows_path.open("rb", buffering=8 << 20) as handle:
        for ordinal in ordinals:
            handle.seek(int(offsets[int(ordinal)]))
            line = handle.readline()
            if not line:
                raise ValueError(
                    f"empty formal JSONL read at {rows_path}, ordinal={int(ordinal)}"
                )
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(
                    f"SPAR/SenseNova formal row must be an object: {rows_path}"
                )
            yield record


def load_formal_used_rows(formal_manifest: str | Path) -> FormalUsedRows:
    """Load the exact unique rows reachable by formal source schedules."""

    path = Path(formal_manifest).expanduser().resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    result = FormalUsedRows()
    for capability, raw in manifest.get("capabilities", {}).items():
        source = str(raw.get("source_group") or "")
        if source not in {"spar", "sensenova"}:
            continue
        target = int(raw.get("target_exposures", 0))
        if target == 0:
            result.capabilities[str(capability)] = {
                "declared_exposures": 0,
                "unique_reachable_rows": 0,
            }
            continue
        unique_reachable = 0
        legacy = str(capability).startswith("legacy_v4__")
        for record in _selected_records(path.parent, raw):
            unique_reachable += 1
            result.content_digests[source].add(source_content_digest(record, source))
            # SenseNova's May 800K replay and the later 8M release do not
            # provide a proven shared ID namespace.  Its legacy IDs therefore
            # never participate in ID subtraction; canonical media+QA does.
            identity = (
                _spar_identity(record)
                if source == "spar"
                else (None if legacy else _sensenova_identity(record))
            )
            if identity is not None:
                result.identities[source].add(identity)
        result.capabilities[str(capability)] = {
            "declared_exposures": target,
            "unique_reachable_rows": unique_reachable,
        }
    return result


@dataclass
class _CapabilitySink:
    rows: BinaryIO
    offsets: BinaryIO
    image_counts: BinaryIO
    text_costs: BinaryIO
    row_digest: Any = field(default_factory=hashlib.sha256)
    count: int = 0
    images: Counter[int] = field(default_factory=Counter)

    def write(self, record: dict[str, Any], image_count: int) -> None:
        offset = self.rows.tell()
        payload = (
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        self.rows.write(payload)
        self.offsets.write(_UINT64.pack(offset))
        self.image_counts.write(bytes((image_count,)))
        self.text_costs.write(
            _UINT16.pack(min(_json_record_text_cost(record), 65535))
        )
        self.row_digest.update(payload)
        self.count += 1
        self.images[image_count] += 1

    def close(self) -> None:
        self.rows.close()
        self.offsets.close()
        self.image_counts.close()
        self.text_costs.close()


def _open_sinks(root: Path, capabilities: Iterable[str]) -> dict[str, _CapabilitySink]:
    result = {}
    for capability in sorted(capabilities):
        result[capability] = _CapabilitySink(
            rows=(root / f"{capability}.unique.jsonl").open("wb", buffering=8 << 20),
            offsets=(root / f"{capability}.unique.offsets.u64").open(
                "wb", buffering=8 << 20
            ),
            image_counts=(root / f"{capability}.unique.image_counts.u8").open(
                "wb", buffering=8 << 20
            ),
            text_costs=(root / f"{capability}.unique.text_costs.u16").open(
                "wb", buffering=8 << 20
            ),
        )
    return result


def _annotate_task_type(
    record: dict[str, Any], *, source: str, task_type: str, origin: str
) -> dict[str, Any]:
    result = dict(record)
    result["type"] = task_type
    result["_spavla_source"] = source
    result["_spavla_capability"] = task_type
    result["_spavla_task_type"] = task_type
    result["_spavla_task_type_origin"] = origin
    return result


def _finalize_source_manifest(
    *,
    incomplete: Path,
    output: Path,
    source: str,
    media_root: Path,
    image_archive_index: Path | None,
    sinks: dict[str, _CapabilitySink],
    seed: int,
    formal_manifest: Path,
    source_metadata: dict[str, Any],
) -> dict[str, Any]:
    capabilities: dict[str, Any] = {}
    total = 0
    for capability, sink in sorted(sinks.items()):
        sink.close()
        exposure_path = incomplete / f"{capability}.exposure_ordinals.u32"
        capability_seed = int.from_bytes(
            hashlib.sha256(
                f"{seed}\0remainder\0{source}\0{capability}".encode("utf-8")
            ).digest()[:8],
            "little",
        )
        exposure_sha = write_exposure_ordinals(
            exposure_path,
            population=sink.count,
            count=sink.count,
            seed=capability_seed,
        )
        capabilities[capability] = {
            "unique_rows": sink.count,
            "target_exposures": sink.count,
            "selection_seed": capability_seed,
            "unique_jsonl": f"{capability}.unique.jsonl",
            "unique_jsonl_sha256": sink.row_digest.hexdigest(),
            "unique_offsets": f"{capability}.unique.offsets.u64",
            "unique_image_counts": f"{capability}.unique.image_counts.u8",
            "unique_text_costs": f"{capability}.unique.text_costs.u16",
            "exposure_ordinals": exposure_path.name,
            "exposure_ordinals_sha256": exposure_sha,
            "image_count_distribution": {
                str(key): sink.images[key] for key in sorted(sink.images)
            },
        }
        total += sink.count
    manifest = {
        "schema_version": 1,
        "reader": "indexed_qwen_jsonl",
        "contract": "formal_declared_exposure_complement_v1",
        "source": source,
        "partition": "train",
        "media_root": str(media_root.resolve()),
        "image_archive_index": (
            str(image_archive_index.resolve()) if image_archive_index else None
        ),
        "max_images": 8,
        "unique_rows": total,
        "target_exposures": total,
        "formal_parent_manifest": str(formal_manifest),
        "formal_parent_manifest_sha256": _sha256_file(formal_manifest),
        "complement_definition": (
            "exclude every unique source row reachable from all matching source_group "
            "schedules declared by the formal parent; legacy SenseNova is matched "
            "only by canonical media+QA because its ID namespace is not proven shared"
        ),
        "capabilities": capabilities,
        **source_metadata,
    }
    (incomplete / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(incomplete, output)
    return manifest


def build_spar_remainder(
    *,
    formal_manifest: str | Path,
    official_root: str | Path,
    output_dir: str | Path,
    used: FormalUsedRows | None = None,
    seed: int = 20260901,
    max_images: int = 8,
    progress_every: int = 100_000,
    tasks: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Scan supported official SPAR train tasks and write the unused rows."""

    if int(max_images) != 8:
        raise ValueError("the remainder ABI is pinned to max_images=8")
    formal_path = Path(formal_manifest).expanduser().resolve()
    root = Path(official_root).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    incomplete = output.with_name(output.name + ".incomplete")
    if output.exists() or incomplete.exists():
        raise FileExistsError(f"SPAR remainder output already exists: {output}")
    incomplete.mkdir(parents=True)
    used = used or load_formal_used_rows(formal_path)
    selected_tasks = set(tasks) if tasks is not None else set(SPAR_DRAW_FUNCTIONS)
    unknown_tasks = selected_tasks.difference(SPAR_DRAW_FUNCTIONS)
    if unknown_tasks:
        raise ValueError(f"unsupported SPAR remainder tasks: {sorted(unknown_tasks)}")
    sinks = _open_sinks(incomplete, selected_tasks)
    seen: set[bytes] = set()
    rejections: Counter[str] = Counter()
    answer_formats: Counter[str] = Counter()
    rejection_examples: list[dict[str, Any]] = []
    input_files: list[dict[str, Any]] = []
    source_hasher = hashlib.sha256()
    total_rows = eligible_rows = 0
    files = list(_official_files(root, selected_tasks))
    discovered_tasks = {
        path.name
        for backend in ("scannet", "scannetpp", "structured3d")
        for path in (root / backend / "qa_jsonl" / "train").iterdir()
        if path.is_dir()
    }
    unsupported = sorted(discovered_tasks.difference(selected_tasks))
    unsupported_inventory = {}
    for task in unsupported:
        paths = [
            path
            for backend in ("scannet", "scannetpp", "structured3d")
            for answer_root in [(root / backend / "qa_jsonl" / "train" / task)]
            if answer_root.is_dir()
            for format_root in answer_root.iterdir()
            if format_root.is_dir()
            for path in format_root.glob("*.jsonl")
        ]
        unsupported_inventory[task] = {
            "files": len(paths),
            "bytes": sum(path.stat().st_size for path in paths),
            "reason": "no <=8-image SpaVLA runtime rendering/input contract",
        }
    try:
        for file_index, (backend, task, path) in enumerate(files, 1):
            file_hash = hashlib.sha256()
            file_rows = file_written = 0
            source_hasher.update(f"{backend}/{task}/{path.name}\0".encode("utf-8"))
            with path.open("rb", buffering=8 << 20) as handle:
                for line_number, line in enumerate(handle, 1):
                    source_hasher.update(line)
                    file_hash.update(line)
                    if not line.strip():
                        continue
                    total_rows += 1
                    file_rows += 1
                    try:
                        raw = json.loads(line)
                        record, _ = _canonical_record(raw, backend=backend, task=task)
                        record, _ = normalize_composite_choice_answers(record)
                        accepted, reason, image_count = qwen_record_eligibility(
                            record, max_images=max_images, reject_video=True
                        )
                        if not accepted:
                            rejections[reason] += 1
                            continue
                        issues = {
                            name
                            for name, _ in choice_contract_issues(record)
                        }
                        if issues:
                            for name in issues:
                                rejections[f"choice_contract:{name}"] += 1
                            continue
                        eligible_rows += 1
                        formal_reason = used.contains("spar", record)
                        if formal_reason:
                            rejections[formal_reason] += 1
                            continue
                        digest = source_content_digest(record, "spar")
                        if digest in seen:
                            rejections["within_remainder_duplicate"] += 1
                            continue
                        seen.add(digest)
                        record = _annotate_task_type(
                            record,
                            source="spar",
                            task_type=task,
                            origin="official_type_field",
                        )
                        sinks[task].write(record, image_count)
                        file_written += 1
                        _, answer = record_question_answer(record)
                        if "<think>" in answer and "<answer>" in answer:
                            answer_formats["think_answer"] += 1
                        elif len(answer.split()) == 1:
                            answer_formats["single_token_or_word"] += 1
                        else:
                            answer_formats["direct_text"] += 1
                    except (json.JSONDecodeError, TypeError, ValueError) as exc:
                        rejections[f"invalid_record:{type(exc).__name__}"] += 1
                        if len(rejection_examples) < 50:
                            rejection_examples.append(
                                {
                                    "path": str(path),
                                    "line": line_number,
                                    "error": str(exc),
                                }
                            )
                    if progress_every and total_rows % int(progress_every) == 0:
                        print(
                            f"[spar-remainder] input={total_rows} written={len(seen)} "
                            f"file={file_index}/{len(files)} task={task}",
                            flush=True,
                        )
            input_files.append(
                {
                    "backend": backend,
                    "task_type": task,
                    "answer_format": path.parent.name,
                    "path": str(path),
                    "rows": file_rows,
                    "written_rows": file_written,
                    "sha256": file_hash.hexdigest(),
                }
            )
        return _finalize_source_manifest(
            incomplete=incomplete,
            output=output,
            source="spar",
            media_root=root,
            image_archive_index=None,
            sinks=sinks,
            seed=seed,
            formal_manifest=formal_path,
            source_metadata={
                "task_type_contract": {
                    "field": "_spavla_task_type",
                    "origin_field": "_spavla_task_type_origin",
                    "origin": "official_type_field",
                },
                "official_root": str(root),
                "supported_task_types": sorted(selected_tasks),
                "unsupported_task_inventory": unsupported_inventory,
                "input_files": input_files,
                "source_hash_scope": "all bytes in supported direct train task files",
                "source_sha256": source_hasher.hexdigest(),
                "total_rows": total_rows,
                "eligible_rows": eligible_rows,
                "rejections": dict(sorted(rejections.items())),
                "rejection_examples": rejection_examples,
                "answer_formats": dict(sorted(answer_formats.items())),
            },
        )
    except BaseException:
        for sink in sinks.values():
            for handle in (sink.rows, sink.offsets, sink.image_counts, sink.text_costs):
                try:
                    handle.close()
                except OSError:
                    pass
        raise


def _iter_catalog_rows(
    catalog_root: Path, raw: dict[str, Any]
) -> Iterator[dict[str, Any]]:
    rows_path = _resolve(catalog_root, raw["unique_jsonl"])
    with rows_path.open("rb", buffering=8 << 20) as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid source catalog JSON at {rows_path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"non-object source catalog row at {rows_path}:{line_number}")
            yield record


def build_sensenova_remainder(
    *,
    formal_manifest: str | Path,
    strict_catalog_manifest: str | Path,
    output_dir: str | Path,
    used: FormalUsedRows | None = None,
    seed: int = 20260901,
    max_images: int = 8,
    progress_every: int = 100_000,
) -> dict[str, Any]:
    """Write unused eligible SenseNova rows from the audited strict-v3 pool."""

    if int(max_images) != 8:
        raise ValueError("the remainder ABI is pinned to max_images=8")
    formal_path = Path(formal_manifest).expanduser().resolve()
    catalog_path = Path(strict_catalog_manifest).expanduser().resolve()
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if catalog.get("source") != "sensenova" or catalog.get("reader") != "indexed_qwen_jsonl":
        raise ValueError(f"not a SenseNova indexed catalog: {catalog_path}")
    output = Path(output_dir).expanduser().resolve()
    incomplete = output.with_name(output.name + ".incomplete")
    if output.exists() or incomplete.exists():
        raise FileExistsError(f"SenseNova remainder output already exists: {output}")
    incomplete.mkdir(parents=True)
    used = used or load_formal_used_rows(formal_path)
    capabilities = set(catalog["capabilities"])
    sinks = _open_sinks(incomplete, capabilities)
    seen: set[bytes] = set()
    rejections: Counter[str] = Counter()
    rejection_examples: list[dict[str, Any]] = []
    total_rows = eligible_rows = 0
    try:
        for capability, raw in catalog["capabilities"].items():
            for record in _iter_catalog_rows(catalog_path.parent, raw):
                total_rows += 1
                try:
                    accepted, reason, image_count = qwen_record_eligibility(
                        record, max_images=max_images, reject_video=True
                    )
                    if not accepted:
                        rejections[reason] += 1
                        continue
                    issues = {name for name, _ in choice_contract_issues(record)}
                    if issues:
                        for name in issues:
                            rejections[f"choice_contract:{name}"] += 1
                        continue
                    eligible_rows += 1
                    formal_reason = used.contains("sensenova", record)
                    if formal_reason:
                        rejections[formal_reason] += 1
                        continue
                    digest = source_content_digest(record, "sensenova")
                    if digest in seen:
                        rejections["within_remainder_duplicate"] += 1
                        continue
                    seen.add(digest)
                    record = _annotate_task_type(
                        record,
                        source="sensenova",
                        task_type=str(capability),
                        origin="inferred_strict_v3_classifier",
                    )
                    sinks[str(capability)].write(record, image_count)
                except (TypeError, ValueError) as exc:
                    rejections[f"invalid_record:{type(exc).__name__}"] += 1
                    if len(rejection_examples) < 50:
                        rejection_examples.append(
                            {
                                "capability": str(capability),
                                "id": record.get("id"),
                                "error": str(exc),
                            }
                        )
                if progress_every and total_rows % int(progress_every) == 0:
                    print(
                        f"[sensenova-remainder] input={total_rows} "
                        f"written={len(seen)} capability={capability}",
                        flush=True,
                    )
        media_root = Path(catalog["media_root"]).expanduser().resolve()
        image_index = catalog.get("image_archive_index")
        return _finalize_source_manifest(
            incomplete=incomplete,
            output=output,
            source="sensenova",
            media_root=media_root,
            image_archive_index=(
                _resolve(catalog_path.parent, image_index) if image_index else None
            ),
            sinks=sinks,
            seed=seed,
            formal_manifest=formal_path,
            source_metadata={
                "task_type_contract": {
                    "field": "_spavla_task_type",
                    "origin_field": "_spavla_task_type_origin",
                    "origin": "inferred_strict_v3_classifier",
                    "note": "SenseNova release has no official task-type field",
                },
                "strict_catalog_manifest": str(catalog_path),
                "strict_catalog_manifest_sha256": _sha256_file(catalog_path),
                "strict_catalog_source_sha256": catalog.get("source_sha256"),
                "total_rows": total_rows,
                "eligible_rows": eligible_rows,
                "rejections": dict(sorted(rejections.items())),
                "rejection_examples": rejection_examples,
            },
        )
    except BaseException:
        for sink in sinks.values():
            for handle in (sink.rows, sink.offsets, sink.image_counts, sink.text_costs):
                try:
                    handle.close()
                except OSError:
                    pass
        raise


def write_combined_manifest(
    *,
    output_root: str | Path,
    formal_manifest: str | Path,
    source_manifests: Iterable[str | Path],
) -> dict[str, Any]:
    root = Path(output_root).expanduser().resolve()
    formal_path = Path(formal_manifest).expanduser().resolve()
    capabilities: dict[str, Any] = {}
    source_summaries = {}
    for value in source_manifests:
        manifest_path = Path(value).expanduser().resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source = str(manifest["source"])
        source_summaries[source] = {
            "manifest": str(manifest_path),
            "manifest_sha256": _sha256_file(manifest_path),
            "unique_rows": int(manifest["unique_rows"]),
        }
        for capability, raw in manifest["capabilities"].items():
            combined_name = f"{source}__{capability}"
            copied = dict(raw)
            for field_name in _FILE_FIELDS:
                copied[field_name] = str(
                    _resolve(manifest_path.parent, copied[field_name])
                )
            copied["source_group"] = source
            copied["media_root"] = manifest["media_root"]
            copied["image_archive_index"] = manifest.get("image_archive_index")
            capabilities[combined_name] = copied
    combined = {
        "schema_version": 1,
        "reader": "indexed_qwen_jsonl",
        "contract": "formal_declared_exposure_complement_combined_v1",
        "source": "spar_sensenova_remainders",
        "media_root": "/",
        "image_archive_index": None,
        "max_images": 8,
        "formal_parent_manifest": str(formal_path),
        "formal_parent_manifest_sha256": _sha256_file(formal_path),
        "unique_rows": sum(int(raw["unique_rows"]) for raw in capabilities.values()),
        "target_exposures": sum(
            int(raw["target_exposures"]) for raw in capabilities.values()
        ),
        "sources": source_summaries,
        "capabilities": capabilities,
    }
    path = root / "manifest.json"
    if path.exists():
        raise FileExistsError(f"combined remainder manifest already exists: {path}")
    path.write_text(
        json.dumps(combined, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return combined
