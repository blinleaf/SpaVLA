"""Lazy random access over capability catalogs produced by scripts/data."""

from __future__ import annotations

import bisect
import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def _resolve(root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=8 << 20) as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


_VISUAL_COST_GEOMETRY_V1 = {
    "vggt_target_width_nominal": 518,
    "vggt_aligned_width_pixels": 504,
    "patch_size": 14,
    "grid_width": 36,
    "cost_fields": [
        "per_sample_max_grid_height",
        "per_sample_grid_height_sum",
    ],
}

_VISUAL_COST_GEOMETRY_V2 = {
    "vggt_target_width_nominal": 518,
    "vggt_aligned_width_pixels": 504,
    "patch_size": 14,
    "grid_width": 36,
    "cost_fields": [
        "per_sample_min_grid_height",
        "per_sample_max_grid_height",
        "per_sample_grid_height_sum",
    ],
}


class IndexedJsonlSequence(Sequence):
    """One exact exposure schedule backed by unique JSONL rows.

    The small arrays are mmap'ed independently in every DataLoader process.
    JSONL handles are opened lazily and reset after fork/pickle. No annotation
    object is retained between samples.
    """

    def __init__(
        self,
        manifest_path: str | os.PathLike[str],
        *,
        dataset_id: int,
        dataset_name: str,
        formal_gate_path: str | os.PathLike[str] | None = None,
        vst_bbox_canvas_index: str | os.PathLike[str] | None = None,
        visual_cost_manifest_path: str | os.PathLike[str] | None = None,
        require_visual_costs: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.formal_gate_path = (
            Path(formal_gate_path).expanduser().resolve()
            if formal_gate_path is not None
            else None
        )
        self.formal_gate = None
        self.visual_cost_manifest_path = (
            Path(visual_cost_manifest_path).expanduser().resolve()
            if visual_cost_manifest_path is not None
            else None
        )
        self.visual_cost_manifest = None
        self.vst_bbox_canvas_index = (
            Path(vst_bbox_canvas_index).expanduser().resolve()
            if vst_bbox_canvas_index is not None
            else None
        )
        if (
            self.vst_bbox_canvas_index is not None
            and not self.vst_bbox_canvas_index.is_file()
        ):
            raise FileNotFoundError(self.vst_bbox_canvas_index)
        if self.formal_gate_path is not None:
            if not self.formal_gate_path.is_file():
                raise FileNotFoundError(
                    "formal indexed dataset is missing its promotion gate: "
                    f"{self.formal_gate_path}"
                )
            self.formal_gate = json.loads(self.formal_gate_path.read_text())
            if self.formal_gate.get("contract") != (
                "formal_vqa_promotion_all_requested_gates_passed"
            ):
                raise ValueError(
                    f"invalid formal promotion gate: {self.formal_gate_path}"
                )
            manifest_sha = hashlib.sha256(self.manifest_path.read_bytes()).hexdigest()
            if self.formal_gate.get("candidate_manifest_sha256") != manifest_sha:
                raise ValueError(
                    "formal promotion gate does not fingerprint the indexed "
                    f"manifest: {self.manifest_path}"
                )
        with self.manifest_path.open() as handle:
            self.manifest = json.load(handle)
        if int(self.manifest.get("schema_version", -1)) != 1:
            raise ValueError(f"unsupported indexed JSONL manifest: {self.manifest_path}")
        if self.manifest.get("reader") != "indexed_qwen_jsonl":
            raise ValueError(f"manifest is not indexed_qwen_jsonl: {self.manifest_path}")
        self.root = self.manifest_path.parent
        if self.visual_cost_manifest_path is not None:
            if not self.visual_cost_manifest_path.is_file():
                raise FileNotFoundError(self.visual_cost_manifest_path)
            self.visual_cost_manifest = json.loads(
                self.visual_cost_manifest_path.read_text()
            )
            visual_contract = self.visual_cost_manifest.get("contract")
            if int(self.visual_cost_manifest.get("schema_version", -1)) != 1 or (
                visual_contract
                not in {
                    "spavla_aligned_visual_costs_v1",
                    "spavla_aligned_visual_costs_v2",
                }
            ):
                raise ValueError(
                    f"unsupported visual cost manifest: "
                    f"{self.visual_cost_manifest_path}"
                )
            if self.visual_cost_manifest.get("source_manifest_sha256") != _sha256(
                self.manifest_path
            ):
                raise ValueError(
                    "visual cost manifest does not fingerprint the indexed "
                    f"manifest: {self.visual_cost_manifest_path}"
                )
            expected_geometry = (
                _VISUAL_COST_GEOMETRY_V2
                if visual_contract == "spavla_aligned_visual_costs_v2"
                else _VISUAL_COST_GEOMETRY_V1
            )
            if self.visual_cost_manifest.get("geometry_contract") != expected_geometry:
                raise ValueError(
                    "visual cost manifest uses a different aligned-image "
                    f"geometry: {self.visual_cost_manifest_path}"
                )
            if require_visual_costs and int(
                self.visual_cost_manifest.get("fallback_image_headers", -1)
            ) != 0:
                raise ValueError(
                    "required visual cost manifest is not an exact zero-fallback "
                    f"scan: {self.visual_cost_manifest_path}"
                )
            if require_visual_costs and visual_contract != (
                "spavla_aligned_visual_costs_v2"
            ):
                raise ValueError(
                    "formal exact visual costs require the v2 whole-sample "
                    f"aspect gate: {self.visual_cost_manifest_path}"
                )
            if visual_contract == "spavla_aligned_visual_costs_v2":
                aspect_contract = self.visual_cost_manifest.get(
                    "aspect_ratio_contract", {}
                )
                expected_aspect = {
                    "measurement": "raw_image_height_divided_by_width",
                    "minimum_inclusive": "1/3",
                    "maximum_inclusive": "3/1",
                    "sample_policy": (
                        "reject_whole_sample_if_any_image_is_outside"
                    ),
                }
                if any(
                    aspect_contract.get(key) != value
                    for key, value in expected_aspect.items()
                ) or int(aspect_contract.get("effective_invalid_exposures", -1)) != 0:
                    raise ValueError(
                        "visual cost manifest does not enforce the exact raw "
                        f"whole-sample aspect contract: {self.visual_cost_manifest_path}"
                    )
        if require_visual_costs and self.visual_cost_manifest is None:
            raise ValueError(
                "exact visual costs are required but no visual cost manifest "
                f"was provided for {self.manifest_path}"
            )
        self.dataset_id = int(dataset_id)
        self.dataset_name = str(dataset_name)
        self.media_root = Path(self.manifest["media_root"]).expanduser().resolve()
        image_index = self.manifest.get("image_archive_index")
        self.image_archive_index = _resolve(self.root, image_index)
        if not self.media_root.exists():
            raise FileNotFoundError(self.media_root)
        if self.image_archive_index is not None and not self.image_archive_index.is_file():
            raise FileNotFoundError(self.image_archive_index)

        self._capabilities = []
        self._cumulative_sizes = []
        total = 0
        for capability, raw in self.manifest["capabilities"].items():
            unique_rows = int(raw.get("unique_rows", raw.get("unique_option_variants", 0)))
            target = int(raw["target_exposures"])
            # Exact source subtraction can legitimately leave a capability at
            # zero exposures.  Keep it in the audit manifest, but do not try to
            # mmap its intentionally empty schedule.
            if target == 0:
                continue
            capability_media_root = _resolve(
                self.root, raw.get("media_root") or str(self.media_root)
            )
            capability_image_index = _resolve(
                self.root,
                raw.get("image_archive_index") or (
                    str(self.image_archive_index)
                    if self.image_archive_index is not None
                    else None
                ),
            )
            if capability_media_root is None or not capability_media_root.exists():
                raise FileNotFoundError(capability_media_root)
            if (
                capability_image_index is not None
                and not capability_image_index.is_file()
            ):
                raise FileNotFoundError(capability_image_index)
            files = {
                "jsonl": _resolve(self.root, raw["unique_jsonl"]),
                "offsets": _resolve(self.root, raw["unique_offsets"]),
                "images": _resolve(self.root, raw["unique_image_counts"]),
                "text": _resolve(self.root, raw["unique_text_costs"]),
                "exposure": _resolve(self.root, raw["exposure_ordinals"]),
            }
            if self.visual_cost_manifest is not None:
                visual_raw = self.visual_cost_manifest.get("capabilities", {}).get(
                    capability
                )
                if visual_raw is None:
                    raise ValueError(
                        f"visual cost manifest is missing capability {capability!r}"
                    )
                if int(visual_raw.get("unique_rows", -1)) != unique_rows:
                    raise ValueError(
                        f"visual cost row count mismatch for {capability}: "
                        f"{visual_raw.get('unique_rows')} != {unique_rows}"
                    )
                visual_root = self.visual_cost_manifest_path.parent
                if self.visual_cost_manifest.get("contract") == (
                    "spavla_aligned_visual_costs_v2"
                ):
                    original_exposure = _resolve(
                        visual_root, visual_raw["original_exposure_ordinals"]
                    )
                    if original_exposure != files["exposure"] or _sha256(
                        original_exposure
                    ) != visual_raw.get("original_exposure_ordinals_sha256"):
                        raise ValueError(
                            f"visual aspect schedule parent mismatch for {capability}"
                        )
                    files["exposure"] = _resolve(
                        visual_root, visual_raw["effective_exposure_ordinals"]
                    )
                files.update(
                    {
                        **(
                            {
                                "vggt_min_grid_heights": _resolve(
                                    visual_root,
                                    visual_raw["unique_vggt_min_grid_heights"],
                                ),
                                "aspect_valid": _resolve(
                                    visual_root, visual_raw["unique_aspect_valid"]
                                ),
                            }
                            if self.visual_cost_manifest.get("contract")
                            == "spavla_aligned_visual_costs_v2"
                            else {}
                        ),
                        "vggt_max_grid_heights": _resolve(
                            visual_root,
                            visual_raw["unique_vggt_max_grid_heights"],
                        ),
                        "vggt_grid_height_sums": _resolve(
                            visual_root,
                            visual_raw["unique_vggt_grid_height_sums"],
                        ),
                    }
                )
            expected_sizes = {
                "offsets": unique_rows * 8,
                "images": unique_rows,
                "text": unique_rows * 2,
                "exposure": target * 4,
                "vggt_min_grid_heights": unique_rows * 2,
                "vggt_max_grid_heights": unique_rows * 2,
                "vggt_grid_height_sums": unique_rows * 2,
                "aspect_valid": unique_rows,
            }
            for key, path in files.items():
                if path is None or not path.is_file():
                    raise FileNotFoundError(path)
                if key in expected_sizes and path.stat().st_size != expected_sizes[key]:
                    raise ValueError(
                        f"{path} has {path.stat().st_size} bytes, expected "
                        f"{expected_sizes[key]}"
                    )
            if self.visual_cost_manifest is not None:
                hash_fields = {
                    "vggt_max_grid_heights": "vggt_max_grid_heights_sha256",
                    "vggt_grid_height_sums": "vggt_grid_height_sums_sha256",
                }
                if self.visual_cost_manifest.get("contract") == (
                    "spavla_aligned_visual_costs_v2"
                ):
                    hash_fields.update(
                        {
                            "vggt_min_grid_heights": (
                                "vggt_min_grid_heights_sha256"
                            ),
                            "aspect_valid": "aspect_valid_sha256",
                            "exposure": "effective_exposure_ordinals_sha256",
                        }
                    )
                for key, hash_field in hash_fields.items():
                    expected_hash = visual_raw.get(hash_field)
                    if not expected_hash:
                        raise ValueError(
                            f"visual cost manifest has no hash for {capability}:{key}"
                        )
                    if _sha256(files[key]) != expected_hash:
                        raise ValueError(
                            f"visual cost hash mismatch for {capability}:{key}"
                        )
                if self.visual_cost_manifest.get("contract") == (
                    "spavla_aligned_visual_costs_v2"
                ):
                    effective = np.memmap(files["exposure"], dtype="<u4", mode="r")
                    valid = np.memmap(files["aspect_valid"], dtype="u1", mode="r")
                    if np.any(valid[effective] != 1):
                        raise ValueError(
                            f"effective exposure schedule bypasses aspect gate: {capability}"
                        )
            self._capabilities.append(
                {
                    "name": str(capability),
                    "unique_rows": unique_rows,
                    "target": target,
                    "media_root": capability_media_root,
                    "image_archive_index": capability_image_index,
                    **files,
                }
            )
            total += target
            self._cumulative_sizes.append(total)
        if total != int(self.manifest["target_exposures"]):
            raise ValueError(
                f"capability schedules sum to {total}, manifest claims "
                f"{self.manifest['target_exposures']}"
            )
        self._length = total
        self._pid: int | None = None
        self._runtime: list[dict[str, Any]] = []
        self._image_counts: np.ndarray | None = None
        self._lengths: np.ndarray | None = None
        self._vggt_max_grid_heights: np.ndarray | None = None
        self._vggt_grid_height_sums: np.ndarray | None = None

    def __len__(self) -> int:
        return self._length

    def _close_runtime(self) -> None:
        for item in self._runtime:
            handle = item.get("handle")
            if handle is not None:
                try:
                    handle.close()
                except OSError:
                    pass
        self._runtime = []

    def _ensure_runtime(self) -> None:
        pid = os.getpid()
        if self._pid == pid and self._runtime:
            return
        self._close_runtime()
        runtime = []
        for capability in self._capabilities:
            runtime.append(
                {
                    "handle": capability["jsonl"].open("rb", buffering=0),
                    "offsets": np.memmap(capability["offsets"], dtype="<u8", mode="r"),
                    "exposure": np.memmap(capability["exposure"], dtype="<u4", mode="r"),
                }
            )
        self._runtime = runtime
        self._pid = pid

    def _locate(self, index: int) -> tuple[int, int]:
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        capability_index = bisect.bisect_right(self._cumulative_sizes, index)
        start = 0 if capability_index == 0 else self._cumulative_sizes[capability_index - 1]
        return capability_index, index - start

    def replacement_index(self, index: int, attempt: int) -> int:
        """Return a same-capability alternate with the same image count."""

        if int(attempt) <= 0:
            raise ValueError("replacement attempt must be positive")
        capability_index, local_index = self._locate(index)
        start = 0 if capability_index == 0 else self._cumulative_sizes[capability_index - 1]
        target = int(self._capabilities[capability_index]["target"])
        expected_images = int(self.image_counts[index])
        matches = 0
        for offset in range(1, target + 1):
            candidate = start + ((local_index + offset) % target)
            if int(self.image_counts[candidate]) != expected_images:
                continue
            matches += 1
            if matches == int(attempt):
                return candidate
        # A capability with fewer same-cost rows than the requested fallback
        # budget simply wraps deterministically. Formal catalogs have many.
        return self.replacement_index(index, ((int(attempt) - 1) % matches) + 1)

    def __getitem__(self, index: int):
        capability_index, local_index = self._locate(index)
        self._ensure_runtime()
        runtime = self._runtime[capability_index]
        ordinal = int(runtime["exposure"][local_index])
        offset = int(runtime["offsets"][ordinal])
        handle = runtime["handle"]
        handle.seek(offset)
        line = handle.readline()
        if not line:
            raise ValueError(
                f"empty indexed JSONL read at {self.manifest_path}, "
                f"capability={capability_index}, ordinal={ordinal}, offset={offset}"
            )
        record = json.loads(line)
        capability = self._capabilities[capability_index]
        parts = record if isinstance(record, list) else [record]
        for part in parts:
            part["data_path"] = str(capability["media_root"])
            part["_spavla_dataset_id"] = self.dataset_id
            part["_spavla_dataset_name"] = self.dataset_name
            part["_spavla_indexed_capability"] = capability["name"]
            if capability["image_archive_index"] is not None:
                part["_spavla_image_archive_index"] = str(
                    capability["image_archive_index"]
                )
            if self.vst_bbox_canvas_index is not None:
                part["_spavla_vst_bbox_canvas_index"] = str(
                    self.vst_bbox_canvas_index
                )
        return record

    def _selected_metadata(self, key: str, dtype: str) -> np.ndarray:
        parts = []
        for capability in self._capabilities:
            unique = np.memmap(capability[key], dtype=dtype, mode="r")
            exposure = np.memmap(capability["exposure"], dtype="<u4", mode="r")
            parts.append(np.asarray(unique[exposure]))
        return np.concatenate(parts) if parts else np.empty(0, dtype=dtype)

    @property
    def image_counts(self) -> np.ndarray:
        if self._image_counts is None:
            self._image_counts = self._selected_metadata("images", "u1")
        return self._image_counts

    @property
    def lengths(self) -> np.ndarray:
        if self._lengths is None:
            text = self._selected_metadata("text", "<u2").astype(np.int32)
            self._lengths = self.image_counts.astype(np.int32) * 256 + text
        return self._lengths

    @property
    def has_exact_visual_costs(self) -> bool:
        return self.visual_cost_manifest is not None

    @property
    def vggt_max_grid_heights(self) -> np.ndarray:
        if not self.has_exact_visual_costs:
            raise AttributeError("indexed sequence has no exact visual costs")
        if self._vggt_max_grid_heights is None:
            self._vggt_max_grid_heights = self._selected_metadata(
                "vggt_max_grid_heights", "<u2"
            )
            if np.any(self._vggt_max_grid_heights == 0):
                raise ValueError("selected VQA rows contain zero max grid heights")
        return self._vggt_max_grid_heights

    @property
    def vggt_grid_height_sums(self) -> np.ndarray:
        if not self.has_exact_visual_costs:
            raise AttributeError("indexed sequence has no exact visual costs")
        if self._vggt_grid_height_sums is None:
            self._vggt_grid_height_sums = self._selected_metadata(
                "vggt_grid_height_sums", "<u2"
            )
            if np.any(self._vggt_grid_height_sums == 0):
                raise ValueError("selected VQA rows contain zero summed grid heights")
        return self._vggt_grid_height_sums

    def close(self) -> None:
        self._close_runtime()
        self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_pid"] = None
        state["_runtime"] = []
        return state

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class CompositeRecordSequence(Sequence):
    """Concatenate record Sequences while preserving vectorized cost metadata."""

    def __init__(self, sequences: Sequence[Sequence]) -> None:
        self.sequences = list(sequences)
        self.cumulative_sizes = []
        total = 0
        for sequence in self.sequences:
            total += len(sequence)
            self.cumulative_sizes.append(total)

    def __len__(self):
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        sequence_index = bisect.bisect_right(self.cumulative_sizes, index)
        start = 0 if sequence_index == 0 else self.cumulative_sizes[sequence_index - 1]
        return self.sequences[sequence_index][index - start]

    def replacement_index(self, index: int, attempt: int) -> int:
        """Keep replacement inside the original source (and capability)."""

        if int(attempt) <= 0:
            raise ValueError("replacement attempt must be positive")
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        sequence_index = bisect.bisect_right(self.cumulative_sizes, index)
        start = 0 if sequence_index == 0 else self.cumulative_sizes[sequence_index - 1]
        sequence = self.sequences[sequence_index]
        local_index = index - start
        replacement = getattr(sequence, "replacement_index", None)
        if replacement is not None:
            local_replacement = int(replacement(local_index, int(attempt)))
        else:
            local_replacement = (local_index + int(attempt)) % len(sequence)
        return start + local_replacement

    def _metadata(self, name: str) -> np.ndarray:
        parts = []
        for sequence in self.sequences:
            value = getattr(sequence, name, None)
            if value is None:
                raise AttributeError(f"{type(sequence).__name__} has no {name}")
            parts.append(np.asarray(value))
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.int32)

    @property
    def image_counts(self):
        return self._metadata("image_counts")

    @property
    def lengths(self):
        return self._metadata("lengths")

    @property
    def has_exact_visual_costs(self) -> bool:
        return bool(self.sequences) and all(
            bool(getattr(sequence, "has_exact_visual_costs", False))
            for sequence in self.sequences
        )

    @property
    def vggt_max_grid_heights(self):
        if not self.has_exact_visual_costs:
            raise AttributeError("not every record sequence has exact visual costs")
        return self._metadata("vggt_max_grid_heights")

    @property
    def vggt_grid_height_sums(self):
        if not self.has_exact_visual_costs:
            raise AttributeError("not every record sequence has exact visual costs")
        return self._metadata("vggt_grid_height_sums")


class InMemoryRecordSequence(Sequence):
    def __init__(self, records, image_count_fn, text_cost_fn):
        self.records = records
        self._image_counts = np.asarray(
            [image_count_fn(record) for record in records], dtype=np.int16
        )
        self._lengths = np.asarray(
            [
                int(image_count) * 256 + int(text_cost_fn(record))
                for record, image_count in zip(records, self._image_counts)
            ],
            dtype=np.int32,
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]

    def replacement_index(self, index: int, attempt: int) -> int:
        if int(attempt) <= 0:
            raise ValueError("replacement attempt must be positive")
        if not self.records:
            raise IndexError(index)
        index = int(index) % len(self.records)
        expected_images = int(self._image_counts[index])
        matches = 0
        for offset in range(1, len(self.records) + 1):
            candidate = (index + offset) % len(self.records)
            if int(self._image_counts[candidate]) != expected_images:
                continue
            matches += 1
            if matches == int(attempt):
                return candidate
        return self.replacement_index(index, ((int(attempt) - 1) % matches) + 1)

    @property
    def image_counts(self):
        return self._image_counts

    @property
    def lengths(self):
        return self._lengths

    @property
    def has_exact_visual_costs(self) -> bool:
        return False
