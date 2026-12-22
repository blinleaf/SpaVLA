"""Recover DROID episode identities without decoding RLDS images.

The local LeRobot conversion preserves the TFDS/RLDS episode order, but its
``episodes.jsonl`` does not retain ``episode_metadata/file_path``.  That path is
the join key for the official DROID depth, language, camera-serial, and
calibration sidecars.

Reading the RLDS dataset through TensorFlow just to recover that field decodes
roughly 1.8 TB of JPEG payloads.  This module walks the TFRecord and Example
protobuf wire formats directly.  Length-delimited image features are skipped
with ``seek``; only the two metadata strings and the small reward vector are
read.  The reward-vector length is used to verify the LeRobot episode order.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
from typing import BinaryIO, Iterator, Mapping, Sequence


_TFRECORD_RE = re.compile(
    r"^r2d2_faceblur-train\.tfrecord-(?P<shard>\d+)-of-(?P<total>\d+)$"
)
_RAW_PREFIX = "r2d2-data-full/"


class SparseTFRecordError(RuntimeError):
    """Raised when the local DROID TFRecord layout is structurally invalid."""


@dataclass(frozen=True)
class SparseEpisodeRecord:
    """Identity fields recovered from one serialized RLDS episode."""

    episode_index: int
    shard_index: int
    record_index: int
    record_offset: int
    record_bytes: int
    file_path: str
    recording_folderpath: str
    num_steps: int

    @property
    def episode_path(self) -> str:
        return normalize_episode_path(self.file_path)

    @property
    def outcome(self) -> str:
        parts = self.episode_path.split("/")
        if len(parts) >= 2 and parts[1] in {"success", "failure"}:
            return parts[1]
        return "unknown"


def normalize_episode_path(file_path: str) -> str:
    """Convert an RLDS trajectory path to the official sidecar join path."""

    value = str(file_path).strip()
    if _RAW_PREFIX in value:
        value = value.split(_RAW_PREFIX, 1)[1]
    for suffix in ("/trajectory.h5", "/trajectory"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
            break
    return value.strip("/")


def _read_exact(stream: BinaryIO, size: int, *, context: str) -> bytes:
    value = stream.read(size)
    if len(value) != size:
        raise SparseTFRecordError(
            f"truncated {context}: wanted {size} bytes, got {len(value)}"
        )
    return value


def _read_varint(stream: BinaryIO, end: int, *, context: str) -> int:
    value = 0
    shift = 0
    while stream.tell() < end:
        byte = _read_exact(stream, 1, context=context)[0]
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value
        shift += 7
        if shift > 70:
            raise SparseTFRecordError(f"oversized varint while reading {context}")
    raise SparseTFRecordError(f"unterminated varint while reading {context}")


def _skip_wire_value(
    stream: BinaryIO,
    wire_type: int,
    end: int,
    *,
    context: str,
) -> None:
    if wire_type == 0:
        _read_varint(stream, end, context=context)
    elif wire_type == 1:
        stream.seek(8, 1)
    elif wire_type == 2:
        size = _read_varint(stream, end, context=context)
        stream.seek(size, 1)
    elif wire_type == 5:
        stream.seek(4, 1)
    else:
        raise SparseTFRecordError(
            f"unsupported protobuf wire type {wire_type} in {context}"
        )
    if stream.tell() > end:
        raise SparseTFRecordError(f"protobuf field exceeds {context} boundary")


def _read_bytes_list(stream: BinaryIO, end: int) -> bytes | None:
    """Read the first element of a serialized tensorflow.BytesList."""

    while stream.tell() < end:
        tag = _read_varint(stream, end, context="BytesList tag")
        field_number, wire_type = tag >> 3, tag & 7
        if field_number == 1 and wire_type == 2:
            size = _read_varint(stream, end, context="BytesList value length")
            return _read_exact(stream, size, context="BytesList value")
        _skip_wire_value(
            stream, wire_type, end, context="BytesList unknown field"
        )
    return None


def _read_packed_float_count(stream: BinaryIO, end: int) -> int:
    """Return element count from a serialized tensorflow.FloatList."""

    count = 0
    while stream.tell() < end:
        tag = _read_varint(stream, end, context="FloatList tag")
        field_number, wire_type = tag >> 3, tag & 7
        if field_number == 1 and wire_type == 2:
            size = _read_varint(stream, end, context="FloatList packed length")
            if size % 4:
                raise SparseTFRecordError(
                    f"packed FloatList has non-float byte length {size}"
                )
            count += size // 4
            stream.seek(size, 1)
        elif field_number == 1 and wire_type == 5:
            count += 1
            stream.seek(4, 1)
        else:
            _skip_wire_value(
                stream, wire_type, end, context="FloatList unknown field"
            )
    return count


def _read_feature(
    stream: BinaryIO,
    end: int,
    *,
    want_bytes: bool = False,
    want_float_count: bool = False,
) -> bytes | int | None:
    """Read one selected tensorflow.Feature value."""

    result: bytes | int | None = None
    while stream.tell() < end:
        tag = _read_varint(stream, end, context="Feature tag")
        field_number, wire_type = tag >> 3, tag & 7
        if wire_type != 2:
            _skip_wire_value(
                stream, wire_type, end, context="Feature unknown field"
            )
            continue
        size = _read_varint(stream, end, context="Feature value length")
        value_end = stream.tell() + size
        if value_end > end:
            raise SparseTFRecordError("Feature value exceeds entry boundary")
        if field_number == 1 and want_bytes:
            result = _read_bytes_list(stream, value_end)
        elif field_number == 2 and want_float_count:
            result = _read_packed_float_count(stream, value_end)
        stream.seek(value_end)
    return result


def _read_example_fields(
    stream: BinaryIO,
    payload_end: int,
) -> tuple[str, str, int]:
    """Read selected fields from one serialized tensorflow.Example."""

    tag = _read_varint(stream, payload_end, context="Example tag")
    if tag != 10:  # Example.features, field 1, length-delimited
        raise SparseTFRecordError(f"expected Example.features tag 10, got {tag}")
    size = _read_varint(stream, payload_end, context="Features length")
    features_end = stream.tell() + size
    if features_end > payload_end:
        raise SparseTFRecordError("Features message exceeds TFRecord payload")

    selected: dict[str, bytes | int | None] = {}
    wanted = {
        "episode_metadata/file_path": "bytes",
        "episode_metadata/recording_folderpath": "bytes",
        "steps/reward": "float_count",
    }

    while stream.tell() < features_end and len(selected) < len(wanted):
        entry_tag = _read_varint(stream, features_end, context="Features entry tag")
        if entry_tag != 10:
            raise SparseTFRecordError(
                f"expected Features.feature entry tag 10, got {entry_tag}"
            )
        entry_size = _read_varint(
            stream, features_end, context="Features entry length"
        )
        entry_end = stream.tell() + entry_size
        if entry_end > features_end:
            raise SparseTFRecordError("feature-map entry exceeds Features boundary")

        key: str | None = None
        while stream.tell() < entry_end:
            field_tag = _read_varint(
                stream, entry_end, context="feature-map entry tag"
            )
            field_number, wire_type = field_tag >> 3, field_tag & 7
            if field_number == 1 and wire_type == 2:
                key_size = _read_varint(
                    stream, entry_end, context="feature-map key length"
                )
                key = _read_exact(
                    stream, key_size, context="feature-map key"
                ).decode("utf-8")
            elif field_number == 2 and wire_type == 2:
                value_size = _read_varint(
                    stream, entry_end, context="feature-map value length"
                )
                value_end = stream.tell() + value_size
                kind = wanted.get(key or "")
                if kind is not None:
                    selected[key] = _read_feature(
                        stream,
                        value_end,
                        want_bytes=kind == "bytes",
                        want_float_count=kind == "float_count",
                    )
                stream.seek(value_end)
            else:
                _skip_wire_value(
                    stream,
                    wire_type,
                    entry_end,
                    context="feature-map unknown field",
                )
        stream.seek(entry_end)

    missing = sorted(set(wanted) - set(selected))
    if missing:
        raise SparseTFRecordError(
            "record is missing required serialized features: " + ", ".join(missing)
        )
    try:
        file_path = bytes(selected["episode_metadata/file_path"]).decode("utf-8")
        folder_path = bytes(
            selected["episode_metadata/recording_folderpath"]
        ).decode("utf-8")
        num_steps = int(selected["steps/reward"])
    except (TypeError, UnicodeDecodeError, ValueError) as exc:
        raise SparseTFRecordError("invalid selected DROID feature value") from exc
    if not file_path or num_steps <= 0:
        raise SparseTFRecordError(
            f"invalid DROID identity fields: path={file_path!r}, steps={num_steps}"
        )
    return file_path, folder_path, num_steps


def iter_sparse_tfrecord(
    path: str | Path,
    *,
    shard_index: int,
    episode_index_start: int,
) -> Iterator[SparseEpisodeRecord]:
    """Yield episode identity records from one uncompressed TFRecord shard."""

    path = Path(path)
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        record_index = 0
        while stream.tell() < file_size:
            record_offset = stream.tell()
            header = stream.read(8)
            if not header:
                break
            if len(header) != 8:
                raise SparseTFRecordError(f"truncated TFRecord header in {path}")
            record_bytes = int.from_bytes(header, "little")
            _read_exact(stream, 4, context="TFRecord length CRC")
            payload_start = stream.tell()
            payload_end = payload_start + record_bytes
            record_end = payload_end + 4
            if record_end > file_size:
                raise SparseTFRecordError(
                    f"record {record_index} in {path} exceeds shard size"
                )

            file_path, folder_path, num_steps = _read_example_fields(
                stream, payload_end
            )
            yield SparseEpisodeRecord(
                episode_index=episode_index_start + record_index,
                shard_index=shard_index,
                record_index=record_index,
                record_offset=record_offset,
                record_bytes=record_bytes,
                file_path=file_path,
                recording_folderpath=folder_path,
                num_steps=num_steps,
            )
            stream.seek(record_end)
            record_index += 1

        if stream.tell() != file_size:
            raise SparseTFRecordError(
                f"scanner stopped at {stream.tell()} but {path} has {file_size} bytes"
            )


def _ordered_tfrecords(rlds_dir: Path) -> list[tuple[int, Path]]:
    matches: list[tuple[int, int, Path]] = []
    for path in rlds_dir.iterdir():
        match = _TFRECORD_RE.match(path.name)
        if match:
            matches.append(
                (int(match.group("shard")), int(match.group("total")), path)
            )
    if not matches:
        raise FileNotFoundError(f"no DROID TFRecord shards found under {rlds_dir}")
    matches.sort()
    totals = {total for _, total, _ in matches}
    if len(totals) != 1:
        raise SparseTFRecordError(f"inconsistent TFRecord shard totals: {totals}")
    expected_total = totals.pop()
    indices = [index for index, _, _ in matches]
    if len(matches) != expected_total or indices != list(range(expected_total)):
        raise SparseTFRecordError(
            f"expected contiguous 0..{expected_total - 1} shards, found "
            f"{len(matches)}"
        )
    return [(index, path) for index, _, path in matches]


def load_expected_shard_lengths(rlds_dir: str | Path) -> list[int]:
    """Load per-shard record counts from the TFDS dataset metadata."""

    info_path = Path(rlds_dir) / "dataset_info.json"
    with info_path.open("r", encoding="utf-8") as stream:
        info = json.load(stream)
    for split in info.get("splits", []):
        if split.get("name") == "train":
            return [int(value) for value in split["shardLengths"]]
    raise SparseTFRecordError(f"train shard lengths are absent from {info_path}")


def scan_rlds_episode_index(
    rlds_dir: str | Path,
    *,
    expected_episode_lengths: Sequence[int] | None = None,
    interleave_cycle_length: int = 16,
    interleave_block_length: int = 16,
) -> Iterator[SparseEpisodeRecord]:
    """Scan all shards in the deterministic order used by the conversion.

    If ``expected_episode_lengths`` is supplied, every sparse RLDS record is
    checked against the corresponding LeRobot ``episodes.jsonl`` length.  A
    mismatch aborts immediately instead of silently joining the wrong depth.

    TFDS 4.9 reads a shuffled dataset with deterministic
    ``Dataset.interleave(cycle_length=16, block_length=16)`` when
    ``shuffle_files=False``.  The LeRobot conversion used that default order.
    Reproducing it here is essential: concatenating shard files happens to
    match only the first 16 episodes and then joins unrelated calibrations.
    """

    rlds_dir = Path(rlds_dir)
    shards = _ordered_tfrecords(rlds_dir)
    expected_shard_lengths = load_expected_shard_lengths(rlds_dir)
    if len(shards) != len(expected_shard_lengths):
        raise SparseTFRecordError(
            "dataset_info shard count does not match TFRecord files"
        )

    if interleave_cycle_length < 1 or interleave_block_length < 1:
        raise ValueError("interleave cycle and block lengths must be positive")

    pending = [
        (
            shard_index,
            path,
            expected_shard_count,
        )
        for (shard_index, path), expected_shard_count in zip(
            shards, expected_shard_lengths
        )
    ]
    pending_index = 0

    def next_slot() -> dict[str, object] | None:
        nonlocal pending_index
        if pending_index >= len(pending):
            return None
        shard_index, path, expected_count = pending[pending_index]
        pending_index += 1
        return {
            "shard_index": shard_index,
            "expected_count": expected_count,
            "actual_count": 0,
            "iterator": iter_sparse_tfrecord(
                path,
                shard_index=shard_index,
                # Replaced by the interleaved global index before yielding.
                episode_index_start=0,
            ),
        }

    slots: list[dict[str, object] | None] = [
        next_slot() for _ in range(min(interleave_cycle_length, len(shards)))
    ]
    global_index = 0
    while any(slot is not None for slot in slots) or pending_index < len(pending):
        for slot_index, slot in enumerate(slots):
            if slot is None:
                slot = next_slot()
                slots[slot_index] = slot
                if slot is None:
                    continue

            iterator = slot["iterator"]
            assert isinstance(iterator, Iterator)
            for _ in range(interleave_block_length):
                try:
                    record = next(iterator)
                except StopIteration:
                    actual_count = int(slot["actual_count"])
                    expected_count = int(slot["expected_count"])
                    if actual_count != expected_count:
                        raise SparseTFRecordError(
                            f"shard {slot['shard_index']} contains "
                            f"{actual_count} records; dataset_info declares "
                            f"{expected_count}"
                        )
                    # TensorFlow does not fill the unused part of this block
                    # from the replacement shard.  The new shard starts when
                    # this slot is visited in the next interleave cycle.
                    slots[slot_index] = None
                    break

                record = replace(record, episode_index=global_index)
                slot["actual_count"] = int(slot["actual_count"]) + 1
                if expected_episode_lengths is not None:
                    if global_index >= len(expected_episode_lengths):
                        raise SparseTFRecordError(
                            "RLDS contains more episodes than LeRobot metadata"
                        )
                    expected_length = int(expected_episode_lengths[global_index])
                    if record.num_steps != expected_length:
                        raise SparseTFRecordError(
                            "RLDS/LeRobot order mismatch at episode "
                            f"{global_index}: RLDS={record.num_steps}, "
                            f"LeRobot={expected_length} "
                            f"(shard={record.shard_index}, "
                            f"record={record.record_index})"
                        )
                yield record
                global_index += 1

    if expected_episode_lengths is not None and global_index != len(
        expected_episode_lengths
    ):
        raise SparseTFRecordError(
            f"RLDS has {global_index} episodes but LeRobot metadata has "
            f"{len(expected_episode_lengths)}"
        )


def load_lerobot_episode_metadata(
    lerobot_dir: str | Path,
) -> tuple[list[Mapping[str, object]], list[int]]:
    """Load and validate ordered LeRobot episode metadata."""

    path = Path(lerobot_dir) / "meta" / "episodes.jsonl"
    rows: list[Mapping[str, object]] = []
    lengths: list[int] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            expected_index = len(rows)
            if int(row.get("episode_index", -1)) != expected_index:
                raise SparseTFRecordError(
                    f"non-contiguous LeRobot episode index on line {line_number}"
                )
            length = int(row.get("length", 0))
            if length <= 0:
                raise SparseTFRecordError(
                    f"invalid LeRobot length on line {line_number}: {length}"
                )
            rows.append(row)
            lengths.append(length)
    return rows, lengths


def instruction_from_episode_metadata(row: Mapping[str, object]) -> str:
    """Return the first non-empty LeRobot task string."""

    tasks = row.get("tasks", [])
    if isinstance(tasks, str):
        return tasks.strip()
    if isinstance(tasks, Sequence):
        for task in tasks:
            value = str(task).strip()
            if value:
                return value
    return ""
