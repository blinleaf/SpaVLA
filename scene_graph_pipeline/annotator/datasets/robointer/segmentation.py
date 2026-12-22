"""Memory-bounded access to RoboInter's human-reviewed SAM2 masks.

The released files are NPZ containers whose single ``masks`` array has shape
``(objects, source_frames, 1, 180, 320)``.  Some files store the binary array
as ``float64``; eagerly loading one of those files can transiently allocate
several GiB.  This module parses the NPY header first and streams one source
frame at a time, retaining only the explicitly requested frames.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from threading import Lock
from typing import Any, Iterator, Mapping, Sequence
import zipfile

import numpy as np
from numpy.lib import format as npy_format


SEGMENTATION_SOURCE = "robointer_human_reviewed_sam2_mask"
EXPECTED_HEIGHT = 180
EXPECTED_WIDTH = 320


class RoboInterSegmentationError(RuntimeError):
    """Raised when a mapped segmentation asset violates its formal schema."""


@dataclass(frozen=True)
class RoboInterSegmentationMask:
    """One directly observed object-track mask at an original source frame."""

    track_index: int
    source_frame_index: int
    mask: np.ndarray


@dataclass(frozen=True)
class RoboInterSegmentationStream:
    """Validated, repeatable stream over selected source-frame masks."""

    path: Path
    relative_path: str
    robointer_key: str
    shape: tuple[int, ...]
    dtype: np.dtype
    source_frame_indices: tuple[int, ...]

    @property
    def track_count(self) -> int:
        return int(self.shape[0])

    @property
    def source_frame_count(self) -> int:
        return int(self.shape[1])

    def provenance(self) -> dict[str, Any]:
        return {
            "status": "available",
            "source": SEGMENTATION_SOURCE,
            "robointer_key": self.robointer_key,
            "relative_path": self.relative_path,
            "track_count": self.track_count,
            "source_frame_count": self.source_frame_count,
            "stored_dtype": str(self.dtype),
            "selected_source_frame_indices": list(self.source_frame_indices),
            "streaming_decode": True,
        }

    def __iter__(self) -> Iterator[RoboInterSegmentationMask]:
        selected = set(self.source_frame_indices)
        if not selected:
            return
        maximum_selected = max(selected)
        frame_elements = EXPECTED_HEIGHT * EXPECTED_WIDTH
        frame_bytes = frame_elements * int(self.dtype.itemsize)
        buffer = bytearray(frame_bytes)
        view = memoryview(buffer)

        with zipfile.ZipFile(self.path) as archive:
            with archive.open("masks.npy") as stream:
                shape, _fortran_order, dtype = _read_npy_header(stream)
                if tuple(shape) != self.shape or np.dtype(dtype) != self.dtype:
                    raise RoboInterSegmentationError(
                        f"segmentation header changed while reading {self.path}"
                    )
                for track_index in range(self.track_count):
                    for source_frame_index in range(self.source_frame_count):
                        _read_exact_into(stream, view)
                        if source_frame_index in selected:
                            stored = np.frombuffer(
                                view, dtype=self.dtype, count=frame_elements,
                            ).reshape(EXPECTED_HEIGHT, EXPECTED_WIDTH)
                            if self.dtype.kind == "b":
                                mask = stored.copy()
                            else:
                                if (
                                    not np.isfinite(stored).all()
                                    or not np.logical_or(
                                        stored == 0, stored == 1,
                                    ).all()
                                ):
                                    raise RoboInterSegmentationError(
                                        "RoboInter mask contains non-binary values: "
                                        f"{self.path} track={track_index} "
                                        f"frame={source_frame_index}"
                                    )
                                mask = np.asarray(stored != 0, dtype=bool)
                            yield RoboInterSegmentationMask(
                                track_index=int(track_index),
                                source_frame_index=int(source_frame_index),
                                mask=mask,
                            )
                        # No later bytes are needed after the final requested
                        # frame of the final track.  Earlier tracks must still
                        # be consumed because NPY stores tracks contiguously.
                        if (
                            track_index == self.track_count - 1
                            and source_frame_index >= maximum_selected
                        ):
                            return


_MAPPING_CACHE: dict[Path, Mapping[str, Any]] = {}
_MAPPING_LOCK = Lock()


def _shared_mapping(path: Path) -> Mapping[str, Any]:
    resolved = path.resolve()
    with _MAPPING_LOCK:
        cached = _MAPPING_CACHE.get(resolved)
        if cached is not None:
            return cached
        with resolved.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
        if not isinstance(value, dict):
            raise RoboInterSegmentationError(
                f"segmentation mapping must be a JSON object: {resolved}"
            )
        _MAPPING_CACHE[resolved] = value
        return value


def _read_npy_header(stream: Any) -> tuple[tuple[int, ...], bool, np.dtype]:
    version = npy_format.read_magic(stream)
    if version == (1, 0):
        shape, fortran_order, dtype = npy_format.read_array_header_1_0(stream)
    elif version in {(2, 0), (3, 0)}:
        shape, fortran_order, dtype = npy_format.read_array_header_2_0(stream)
    else:
        raise RoboInterSegmentationError(
            f"unsupported RoboInter NPY version: {version}"
        )
    return tuple(int(value) for value in shape), bool(fortran_order), np.dtype(dtype)


def _read_exact_into(stream: Any, destination: memoryview) -> None:
    offset = 0
    while offset < len(destination):
        count = stream.readinto(destination[offset:])
        if not count:
            raise RoboInterSegmentationError("truncated RoboInter masks.npy")
        offset += int(count)


class RoboInterSegmentationStore:
    """Resolve exact RoboInter video ids to bounded segmentation streams."""

    def __init__(self, mapping_path: str | Path, root: str | Path):
        self.mapping_path = Path(mapping_path)
        self.root = Path(root)
        if not self.mapping_path.is_file():
            raise FileNotFoundError(
                f"RoboInter segmentation mapping is missing: {self.mapping_path}"
            )
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"RoboInter segmentation root is missing: {self.root}"
            )
        self._mapping = _shared_mapping(self.mapping_path)
        self._resolved_root = self.root.resolve()

    def mapped_relative_path(self, robointer_key: str) -> str | None:
        value = self._mapping.get(str(robointer_key))
        if value is None:
            return None
        relative = str(value).strip().lstrip("/")
        if not relative or Path(relative).name != f"{robointer_key}.npz":
            raise RoboInterSegmentationError(
                "RoboInter segmentation mapping key/path mismatch for "
                f"{robointer_key}: {value!r}"
            )
        candidate = (self.root / relative).resolve()
        try:
            candidate.relative_to(self._resolved_root)
        except ValueError as exc:
            raise RoboInterSegmentationError(
                f"segmentation path escapes configured root: {value!r}"
            ) from exc
        return relative

    def open_selected(
        self,
        robointer_key: str,
        *,
        expected_source_frames: int,
        source_frame_indices: Sequence[int],
    ) -> RoboInterSegmentationStream | None:
        """Validate an asset and return a stream for exact source frames.

        A ``None`` mapping is an official absence and is not an error.  A
        mapped but missing/corrupt file is an error so it can never silently be
        mistaken for a valid empty segmentation.
        """

        relative = self.mapped_relative_path(robointer_key)
        if relative is None:
            return None
        path = self.root / relative
        if not path.is_file():
            raise FileNotFoundError(
                f"mapped RoboInter segmentation is missing: {path}"
            )
        selected = tuple(sorted(set(int(value) for value in source_frame_indices)))
        if any(value < 0 or value >= int(expected_source_frames) for value in selected):
            raise RoboInterSegmentationError(
                f"requested source frame is out of range for {robointer_key}"
            )
        try:
            with zipfile.ZipFile(path) as archive:
                if archive.namelist() != ["masks.npy"]:
                    raise RoboInterSegmentationError(
                        f"unexpected NPZ members for {robointer_key}"
                    )
                with archive.open("masks.npy") as stream:
                    shape, fortran_order, dtype = _read_npy_header(stream)
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            raise RoboInterSegmentationError(
                f"invalid RoboInter segmentation NPZ: {path}"
            ) from exc
        if (
            len(shape) != 5
            or shape[0] < 1
            or shape[1] != int(expected_source_frames)
            or shape[2:] != (1, EXPECTED_HEIGHT, EXPECTED_WIDTH)
            or fortran_order
            or dtype.kind not in {"b", "f", "i", "u"}
        ):
            raise RoboInterSegmentationError(
                "RoboInter segmentation schema/timeline mismatch: "
                f"key={robointer_key} shape={shape} dtype={dtype} "
                f"expected_source_frames={expected_source_frames}"
            )
        return RoboInterSegmentationStream(
            path=path,
            relative_path=relative,
            robointer_key=str(robointer_key),
            shape=shape,
            dtype=dtype,
            source_frame_indices=selected,
        )
