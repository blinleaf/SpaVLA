"""Fail-closed episode identity mapping for derived DROID datasets.

The IPEC LeRobot conversion preserves the original RLDS episode index.  Our
7.5 fps v2 conversion also preserves that index, but drops trajectories that
become empty after temporal downsampling.  A later training dataset may either
preserve those sparse identifiers or reindex the surviving episodes densely.

This module never infers that choice from a directory name.  It first proves
the v2 -> IPEC lineage from the complete metadata and the deterministic
downsampling contract.  A v3 -> v2 mapping is then verified from the full
quantized ``observation.state`` trajectory stored in every parquet file.
Unresolved or many-to-one matches are fatal.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


MAPPING_SCHEMA_VERSION = "droid_episode_identity_v1"


class DROIDEpisodeMappingError(RuntimeError):
    """Raised when episode lineage cannot be established unambiguously."""


@dataclass(frozen=True)
class EpisodeMetadata:
    """One row from a LeRobot ``meta/episodes.jsonl`` file."""

    episode_id: int
    length: int
    ordinal: int


@dataclass(frozen=True)
class EpisodeSignature:
    """Content identity read from one episode parquet."""

    episode_id: int
    length: int
    state_shape: tuple[int, int]
    state_sha256: str
    task_indices: tuple[int, ...]

    @property
    def match_key(self) -> tuple[int, tuple[int, int], str, tuple[int, ...]]:
        return (
            self.length,
            self.state_shape,
            self.state_sha256,
            self.task_indices,
        )


def load_episode_metadata(root: str | Path) -> list[EpisodeMetadata]:
    """Load ordered episode metadata while allowing intentional sparse IDs."""

    root = Path(root)
    path = root / "meta" / "episodes.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing LeRobot episode metadata: {path}")

    rows: list[EpisodeMetadata] = []
    seen: set[int] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            episode_id = int(payload.get("episode_index", -1))
            length = int(payload.get("length", 0))
            if episode_id < 0:
                raise DROIDEpisodeMappingError(
                    f"negative episode_index at {path}:{line_number}"
                )
            if episode_id in seen:
                raise DROIDEpisodeMappingError(
                    f"duplicate episode_index {episode_id} at {path}:{line_number}"
                )
            if length <= 0:
                raise DROIDEpisodeMappingError(
                    f"invalid length {length} at {path}:{line_number}"
                )
            seen.add(episode_id)
            rows.append(EpisodeMetadata(episode_id, length, len(rows)))

    if not rows:
        raise DROIDEpisodeMappingError(f"empty episode metadata: {path}")

    info_path = root / "meta" / "info.json"
    if info_path.is_file():
        with info_path.open("r", encoding="utf-8") as stream:
            declared = int(json.load(stream).get("total_episodes", len(rows)))
        if declared != len(rows):
            raise DROIDEpisodeMappingError(
                f"{info_path} declares {declared} episodes but {path} has "
                f"{len(rows)} rows"
            )
    return rows


def expected_downsampled_length(
    source_length: int,
    *,
    factor: int = 2,
    drop_terminal_frame: bool = True,
) -> int:
    """Return the exact length produced by ``downsample_droid.py``."""

    source_length = int(source_length)
    factor = int(factor)
    if source_length <= 0 or factor <= 0:
        raise ValueError("source length and factor must be positive")
    selected = (source_length + factor - 1) // factor
    return max(0, selected - int(bool(drop_terminal_frame)))


def build_v2_to_ipec_mapping(
    ipec_root: str | Path,
    v2_root: str | Path,
    *,
    factor: int = 2,
    dropped_episodes_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Prove and return the v2 -> IPEC identity mapping from all metadata.

    The conversion contract preserves episode IDs.  This function additionally
    checks every source/derived length and verifies that the absent ID set is
    exactly the set that becomes empty after downsampling.
    """

    ipec_rows = load_episode_metadata(ipec_root)
    v2_rows = load_episode_metadata(v2_root)
    ipec_by_id = {row.episode_id: row for row in ipec_rows}
    v2_by_id = {row.episode_id: row for row in v2_rows}

    if [row.episode_id for row in ipec_rows] != list(range(len(ipec_rows))):
        raise DROIDEpisodeMappingError(
            "IPEC metadata must be contiguous and ordered before lineage is joined"
        )

    expected_dropped: set[int] = set()
    length_errors: list[str] = []
    for ipec in ipec_rows:
        expected = expected_downsampled_length(ipec.length, factor=factor)
        derived = v2_by_id.get(ipec.episode_id)
        if expected == 0:
            expected_dropped.add(ipec.episode_id)
            if derived is not None:
                length_errors.append(
                    f"ep{ipec.episode_id}: expected drop, found length {derived.length}"
                )
        elif derived is None:
            length_errors.append(
                f"ep{ipec.episode_id}: expected length {expected}, file is absent"
            )
        elif derived.length != expected:
            length_errors.append(
                f"ep{ipec.episode_id}: v2={derived.length}, expected={expected}"
            )

    unknown_v2_ids = sorted(set(v2_by_id) - set(ipec_by_id))
    if unknown_v2_ids:
        length_errors.append(f"v2 has unknown IPEC IDs {unknown_v2_ids[:10]}")
    if length_errors:
        raise DROIDEpisodeMappingError(
            "v2/IPEC lineage check failed: " + "; ".join(length_errors[:20])
        )

    actual_dropped = set(ipec_by_id) - set(v2_by_id)
    if actual_dropped != expected_dropped:
        raise DROIDEpisodeMappingError(
            "v2 absent ID set differs from deterministic zero-length set: "
            f"actual_only={sorted(actual_dropped - expected_dropped)[:10]}, "
            f"expected_only={sorted(expected_dropped - actual_dropped)[:10]}"
        )

    if dropped_episodes_path is None:
        candidate = Path(v2_root) / "meta" / "dropped_episodes.json"
        dropped_episodes_path = candidate if candidate.is_file() else None
    if dropped_episodes_path is not None:
        with Path(dropped_episodes_path).open("r", encoding="utf-8") as stream:
            declared_rows = json.load(stream)
        declared_dropped = {int(row["episode_index"]) for row in declared_rows}
        if declared_dropped != actual_dropped:
            raise DROIDEpisodeMappingError(
                "dropped_episodes.json disagrees with the metadata lineage: "
                f"declared_only={sorted(declared_dropped - actual_dropped)[:10]}, "
                f"actual_only={sorted(actual_dropped - declared_dropped)[:10]}"
            )

    result: list[dict[str, Any]] = []
    for v2 in v2_rows:
        ipec = ipec_by_id[v2.episode_id]
        result.append({
            "schema_version": MAPPING_SCHEMA_VERSION,
            "v2_episode_id": v2.episode_id,
            "ipec_episode_id": ipec.episode_id,
            "ipec_15fps_length": ipec.length,
            "v2_7_5fps_length": v2.length,
            "mapping_method": "preserved_episode_id+full_length_contract",
            "verified": True,
        })
    return result


def _load_info(root: Path) -> Mapping[str, Any]:
    path = root / "meta" / "info.json"
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _episode_parquet_path(
    root: Path,
    info: Mapping[str, Any],
    episode_id: int,
    *,
    require_file: bool,
) -> Path:
    template = str(info.get("data_path", ""))
    if "episode_index" not in template:
        raise DROIDEpisodeMappingError(
            "content mapping currently requires one parquet per episode; "
            f"unsupported data_path={template!r} under {root}"
        )
    chunks_size = int(info.get("chunks_size", 1000))
    values = {
        "episode_chunk": int(episode_id) // chunks_size,
        "episode_index": int(episode_id),
        "chunk_index": int(episode_id) // chunks_size,
        "file_index": int(episode_id),
    }
    path = root / template.format(**values)
    if require_file and not path.is_file():
        raise FileNotFoundError(f"missing episode parquet: {path}")
    return path


def episode_parquet_path(root: str | Path, episode_id: int) -> Path:
    """Resolve one-file-per-episode LeRobot v2 parquet paths."""

    root = Path(root)
    return _episode_parquet_path(
        root,
        _load_info(root),
        episode_id,
        require_file=True,
    )


def _signature_worker(
    args: tuple[str, int, int, int],
) -> EpisodeSignature:
    path_value, episode_id, expected_length, decimals = args
    path = Path(path_value)
    if not path.is_file():
        raise FileNotFoundError(f"missing episode parquet: {path}")
    available = set(pq.ParquetFile(path).schema_arrow.names)
    required = {"observation.state", "episode_index"}
    missing = sorted(required - available)
    if missing:
        raise DROIDEpisodeMappingError(
            f"{path} lacks identity columns: {', '.join(missing)}"
        )
    columns = ["observation.state", "episode_index"]
    if "task_index" in available:
        columns.append("task_index")
    table = pd.read_parquet(path, columns=columns, engine="pyarrow")
    if len(table) != expected_length:
        raise DROIDEpisodeMappingError(
            f"{path} has {len(table)} rows; metadata declares {expected_length}"
        )
    embedded_ids = {int(value) for value in table["episode_index"].unique()}
    if embedded_ids != {episode_id}:
        raise DROIDEpisodeMappingError(
            f"{path} embeds episode IDs {sorted(embedded_ids)}; expected {episode_id}"
        )

    try:
        states = np.stack(table["observation.state"].to_numpy()).astype(
            np.float64, copy=False
        )
    except (TypeError, ValueError) as exc:
        raise DROIDEpisodeMappingError(f"invalid observation.state in {path}") from exc
    if states.ndim != 2 or states.shape[0] != expected_length:
        raise DROIDEpisodeMappingError(
            f"invalid observation.state shape {states.shape} in {path}"
        )
    if not np.isfinite(states).all():
        raise DROIDEpisodeMappingError(f"non-finite observation.state in {path}")
    scale = float(10 ** int(decimals))
    quantized = np.rint(states * scale).astype("<i8", copy=False)
    digest = hashlib.sha256()
    digest.update(np.asarray(states.shape, dtype="<i8").tobytes())
    digest.update(quantized.tobytes(order="C"))

    task_indices: tuple[int, ...] = ()
    if "task_index" in table:
        task_indices = tuple(
            sorted({int(value) for value in table["task_index"].unique()})
        )
    return EpisodeSignature(
        episode_id=episode_id,
        length=expected_length,
        state_shape=(int(states.shape[0]), int(states.shape[1])),
        state_sha256=digest.hexdigest(),
        task_indices=task_indices,
    )


def compute_episode_signatures(
    root: str | Path,
    episodes: Sequence[EpisodeMetadata],
    *,
    workers: int = 16,
    state_decimals: int = 6,
) -> dict[int, EpisodeSignature]:
    """Hash every state trajectory in a derived DROID dataset."""

    root = Path(root)
    workers = max(1, int(workers))
    if not 0 <= int(state_decimals) <= 9:
        raise ValueError("state_decimals must be in [0, 9]")
    info = _load_info(root)
    work = [
        (
            str(
                _episode_parquet_path(
                    root,
                    info,
                    row.episode_id,
                    require_file=False,
                )
            ),
            row.episode_id,
            row.length,
            int(state_decimals),
        )
        for row in episodes
    ]
    if workers == 1:
        signatures = [_signature_worker(item) for item in work]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            signatures = list(executor.map(_signature_worker, work, chunksize=16))
    result = {row.episode_id: row for row in signatures}
    if len(result) != len(episodes):
        raise DROIDEpisodeMappingError("duplicate episode IDs in signature result")
    return result


def _candidate_pairs(
    v2_rows: Sequence[EpisodeMetadata],
    v3_rows: Sequence[EpisodeMetadata],
) -> tuple[str, list[tuple[EpisodeMetadata, EpisodeMetadata]]] | None:
    v2_by_id = {row.episode_id: row for row in v2_rows}
    direct = [
        (target, v2_by_id[target.episode_id])
        for target in v3_rows
        if target.episode_id in v2_by_id
        and v2_by_id[target.episode_id].length == target.length
    ]
    if len(direct) == len(v3_rows):
        return "preserved_episode_id", direct

    if len(v2_rows) == len(v3_rows) and all(
        source.length == target.length
        for source, target in zip(v2_rows, v3_rows)
    ):
        return "metadata_order_reindex", [
            (target, source) for source, target in zip(v2_rows, v3_rows)
        ]
    return None


def build_v3_to_ipec_mapping(
    ipec_root: str | Path,
    v2_root: str | Path,
    v3_root: str | Path,
    *,
    workers: int = 16,
    state_decimals: int = 6,
) -> list[dict[str, Any]]:
    """Build a one-to-one v3 -> IPEC map verified by full state hashes."""

    baseline = build_v2_to_ipec_mapping(ipec_root, v2_root)
    ipec_by_v2 = {int(row["v2_episode_id"]): row for row in baseline}
    v2_rows = load_episode_metadata(v2_root)
    v3_rows = load_episode_metadata(v3_root)
    proposal = _candidate_pairs(v2_rows, v3_rows)
    if proposal is None:
        proposed_source_rows = v2_rows
    else:
        proposed_source_rows = list({
            source.episode_id: source for _, source in proposal[1]
        }.values())
    v2_signatures = compute_episode_signatures(
        v2_root,
        proposed_source_rows,
        workers=workers,
        state_decimals=state_decimals,
    )
    v3_signatures = compute_episode_signatures(
        v3_root,
        v3_rows,
        workers=workers,
        state_decimals=state_decimals,
    )

    pairs: list[tuple[EpisodeMetadata, EpisodeMetadata]] = []
    method: str
    if proposal is not None:
        method, proposed_pairs = proposal
        if all(
            v3_signatures[target.episode_id].match_key
            == v2_signatures[source.episode_id].match_key
            for target, source in proposed_pairs
        ):
            pairs = proposed_pairs
            method += "+full_state_sha256"

    if not pairs:
        if len(v2_signatures) != len(v2_rows):
            v2_signatures = compute_episode_signatures(
                v2_root,
                v2_rows,
                workers=workers,
                state_decimals=state_decimals,
            )
        source_by_key: dict[
            tuple[int, tuple[int, int], str, tuple[int, ...]],
            list[EpisodeMetadata],
        ] = {}
        for source in v2_rows:
            key = v2_signatures[source.episode_id].match_key
            source_by_key.setdefault(key, []).append(source)

        unresolved: list[str] = []
        for target in v3_rows:
            key = v3_signatures[target.episode_id].match_key
            candidates = source_by_key.get(key, [])
            if len(candidates) != 1:
                unresolved.append(
                    f"v3={target.episode_id}: candidates="
                    f"{[row.episode_id for row in candidates[:10]]}"
                )
                continue
            pairs.append((target, candidates[0]))
        if unresolved:
            raise DROIDEpisodeMappingError(
                "v3 content mapping is unresolved or ambiguous: "
                + "; ".join(unresolved[:20])
            )
        method = "unique_full_state_sha256"

    source_ids = [source.episode_id for _, source in pairs]
    target_ids = [target.episode_id for target, _ in pairs]
    if len(set(source_ids)) != len(source_ids):
        raise DROIDEpisodeMappingError("multiple v3 episodes map to one v2 episode")
    if len(set(target_ids)) != len(v3_rows) or len(pairs) != len(v3_rows):
        raise DROIDEpisodeMappingError("v3 mapping does not cover every episode")

    result: list[dict[str, Any]] = []
    for target, source in pairs:
        baseline_row = ipec_by_v2[source.episode_id]
        signature = v3_signatures[target.episode_id]
        result.append({
            "schema_version": MAPPING_SCHEMA_VERSION,
            "v3_episode_id": target.episode_id,
            "v2_episode_id": source.episode_id,
            "ipec_episode_id": int(baseline_row["ipec_episode_id"]),
            "ipec_15fps_length": int(baseline_row["ipec_15fps_length"]),
            "v2_7_5fps_length": source.length,
            "v3_7_5fps_length": target.length,
            "task_indices": list(signature.task_indices),
            "state_shape": list(signature.state_shape),
            "state_sha256": signature.state_sha256,
            "state_quantization_decimals": int(state_decimals),
            "mapping_method": method,
            "verified": True,
        })
    return result


class DROIDEpisodeIDMap:
    """Immutable bidirectional lookup over a verified mapping JSONL."""

    def __init__(self, rows: Iterable[Mapping[str, Any]]):
        by_v3: dict[int, int] = {}
        by_ipec: dict[int, int] = {}
        for row in rows:
            if row.get("verified") is not True:
                raise DROIDEpisodeMappingError("mapping contains an unverified row")
            v3_id = int(row["v3_episode_id"])
            ipec_id = int(row["ipec_episode_id"])
            if v3_id in by_v3 or ipec_id in by_ipec:
                raise DROIDEpisodeMappingError("mapping is not one-to-one")
            by_v3[v3_id] = ipec_id
            by_ipec[ipec_id] = v3_id
        if not by_v3:
            raise DROIDEpisodeMappingError("mapping is empty")
        self._by_v3 = by_v3
        self._by_ipec = by_ipec

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "DROIDEpisodeIDMap":
        with Path(path).open("r", encoding="utf-8") as stream:
            return cls(json.loads(line) for line in stream if line.strip())

    def to_ipec(self, v3_episode_id: int) -> int:
        try:
            return self._by_v3[int(v3_episode_id)]
        except KeyError as exc:
            raise KeyError(f"unmapped v3 episode {v3_episode_id}") from exc

    def to_v3(self, ipec_episode_id: int) -> int:
        try:
            return self._by_ipec[int(ipec_episode_id)]
        except KeyError as exc:
            raise KeyError(f"IPEC episode {ipec_episode_id} is absent from v3") from exc

    def filter_v3_ids(self, eligible_ipec_ids: Iterable[int]) -> list[int]:
        return sorted(
            self._by_ipec[episode_id]
            for episode_id in {int(value) for value in eligible_ipec_ids}
            if episode_id in self._by_ipec
        )
