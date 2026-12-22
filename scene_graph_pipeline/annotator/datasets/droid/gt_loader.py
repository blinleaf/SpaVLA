"""Fail-closed loader for a downsampled DROID GT-depth annotation cohort.

Eligibility and the source episode/frame mapping come from an identity-verified
candidate manifest.  This supports both the historical sparse 7.5 Hz corpus
(``2*i``) and the contiguous 8,007-episode 5 Hz object-list subset (``3*i``).
A cheap per-episode geometry preflight runs before any video decode or GPU
request.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from annotator.environment import graph_path
from pathlib import Path
from bisect import bisect_left, bisect_right
from typing import Any, Mapping, Optional
import zipfile

import cv2
import imageio.v3 as iio
import numpy as np
import pandas as pd
from PIL import Image

from annotator.datasets.droid.gt_multiview import (
    aggregate_bidirectional_consistency,
    annotation_to_depth_index,
    pose6_to_matrix,
    project_base_point,
    reproject_depth_consistency,
    scaled_intrinsic,
)
from annotator.datasets.robointer.droid_evidence import (
    DROIDRoboInterError,
    DROIDRoboInterIndex,
    RoboInterDROIDEpisodeEvidence,
)


CAMERA_IMAGE_KEYS = {
    "ext1_cam": "exterior_image_1_left",
    "ext2_cam": "exterior_image_2_left",
    "wrist_cam": "wrist_image_left",
}
FIXED_CAMERA_NAMES = ("ext1_cam", "ext2_cam")


class DROIDPreflightRejected(ValueError):
    """Structured, episode-local rejection raised before model inference."""

    def __init__(self, episode_index: int, report: Mapping[str, Any]):
        self.episode_index = int(episode_index)
        self.report = dict(report)
        reasons = ",".join(self.report.get("rejection_reasons") or ("unknown",))
        super().__init__(
            f"DROID episode {self.episode_index} failed preflight: {reasons}"
        )


@dataclass(frozen=True)
class DROIDFixedCamera:
    """One fixed external metric camera for an already approved episode."""

    name: str
    image_key: str
    serial: str
    K: np.ndarray
    cam_to_base: np.ndarray
    depth_mm: np.ndarray
    timestamps_ns: np.ndarray
    extrinsic_quality: float
    source_frame_stride: int = 2
    source_frame_phase: int = 0


@dataclass(frozen=True)
class DROIDWristCamera:
    """Moving wrist RGB/depth bundle with no assumed static extrinsic.

    ``K`` and ``depth_mm`` use the same explicit original-frame mapping as the
    fixed views.  A base-frame transform is deliberately not stored here: it
    must be recovered and independently validated from the episode's hand-eye
    geometry before any wrist depth can become metric scene-graph evidence.
    """

    name: str
    image_key: str
    serial: str
    K: np.ndarray
    depth_mm: np.ndarray
    timestamps_ns: np.ndarray
    source_frame_stride: int = 2
    source_frame_phase: int = 0
    # The raw DROID metadata stores the wrist camera pose in the base frame at
    # the first control step.  Together with the exactly matched first robot
    # state this recovers the constant physical mount transform
    # ``T_eef_wrist``.  It is optional because the historical RLDS/LeRobot
    # conversion dropped raw camera extrinsics.
    eef_from_wrist_prior: Optional[np.ndarray] = None
    hand_eye_prior_provenance: Optional[dict[str, Any]] = None


@dataclass
class DROIDLoadedEpisode:
    """Directly loaded multi-view episode and its verified metric assets."""

    episode_index: int
    instruction: str
    record: dict[str, Any]
    table: pd.DataFrame
    images: dict[str, list[Image.Image]]
    fixed_cameras: dict[str, DROIDFixedCamera]
    preflight: dict[str, Any]
    wrist_camera: Optional[DROIDWristCamera] = None
    robointer_evidence: Optional[RoboInterDROIDEpisodeEvidence] = None


class DROIDCandidateIndex:
    """In-memory index of identity- and dual-depth-verified manifest rows."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(
                "DROID candidate manifest is required for fail-closed loading: "
                f"{self.path}"
            )
        rows: dict[int, dict[str, Any]] = {}
        with self.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                episode_index = int(row["episode_index"])
                if episode_index in rows:
                    raise ValueError(
                        f"duplicate DROID episode {episode_index} in "
                        f"{self.path}:{line_number}"
                    )
                if row.get("eligible") is not True or row.get(
                    "rejection_reasons"
                ):
                    raise ValueError(
                        "candidate manifest contains a non-eligible row at "
                        f"{self.path}:{line_number}"
                    )
                rows[episode_index] = row
        if not rows:
            raise ValueError(f"DROID candidate manifest is empty: {self.path}")
        self._rows = rows
        self.episode_indices = tuple(sorted(rows))

    def get(self, episode_index: int) -> dict[str, Any]:
        try:
            return dict(self._rows[int(episode_index)])
        except KeyError as exc:
            report = {
                "status": "rejected",
                "stage": "offline_candidate_manifest",
                "episode_index": int(episode_index),
                "rejection_reasons": ["episode_not_in_approved_manifest"],
                "quality_warnings": [],
                "model_inference_started": False,
            }
            raise DROIDPreflightRejected(episode_index, report) from exc

    def select_range(
        self,
        start: int,
        end_inclusive: int,
    ) -> tuple[int, ...]:
        """Return approved sparse identities inside an original-index range."""
        start = int(start)
        end_inclusive = int(end_inclusive)
        if start < 0 or end_inclusive < start:
            raise ValueError("require 0 <= start <= end_inclusive")
        left = bisect_left(self.episode_indices, start)
        right = bisect_right(self.episode_indices, end_inclusive)
        return self.episode_indices[left:right]


@lru_cache(maxsize=4)
def load_candidate_index(path: str | Path) -> DROIDCandidateIndex:
    """Share the immutable approved manifest index across episode workers."""
    return DROIDCandidateIndex(Path(path).resolve())


def _finite_percentile(values: list[float], percentile: float) -> Optional[float]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return float(np.percentile(finite, percentile)) if finite else None


def _nearest_index(timestamps: np.ndarray, target: int) -> tuple[int, float]:
    insertion = int(np.searchsorted(timestamps, target))
    candidates = [
        index for index in (insertion - 1, insertion)
        if 0 <= index < len(timestamps)
    ]
    if not candidates:
        raise ValueError("empty camera timestamp stream")
    best = min(candidates, key=lambda index: abs(int(timestamps[index]) - target))
    return best, abs(int(timestamps[best]) - target) / 1e6


def _video_frame_count(path: Path) -> Optional[int]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None
        count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        return count if count >= 0 else None
    finally:
        capture.release()


def _camera_intrinsic(camera: Mapping[str, Any]) -> np.ndarray:
    intrinsic = camera.get("intrinsics") or {}
    return scaled_intrinsic(
        intrinsic.get("camera_matrix", ()),
        source_size=(
            int(intrinsic.get("source_width", 1280)),
            int(intrinsic.get("source_height", 720)),
        ),
        target_size=(
            int(intrinsic.get("target_width", 320)),
            int(intrinsic.get("target_height", 180)),
        ),
    )


def _resolve_depth_path(raw_path: str | Path, dataset_path: Path) -> Path:
    """Resolve manifest depth paths across DSW and DLC mount aliases."""
    path = Path(raw_path)
    if path.is_file():
        return path
    parts = path.parts
    try:
        marker = parts.index("droid_depth")
    except ValueError:
        return path
    relative = Path(*parts[marker + 1:])
    roots = []
    configured = graph_path("DROID_DEPTH_ROOT")
    if configured:
        roots.append(Path(configured))
    # <public>/OXE_LEROBOT/<dataset> -> <public>/droid_depth
    if len(dataset_path.parents) >= 2:
        roots.append(dataset_path.parents[1] / "droid_depth")
    roots.append(Path("data/droid_depth"))
    for root in roots:
        candidate = root / relative
        if candidate.is_file():
            return candidate
    return path


def _episode_paths(
    dataset_dir: Path,
    info: Mapping[str, Any],
    episode_index: int,
) -> tuple[Path, dict[str, Path]]:
    chunk = int(episode_index) // int(info.get("chunks_size", 1000))
    parquet = dataset_dir / str(info["data_path"]).format(
        episode_chunk=chunk,
        episode_index=int(episode_index),
    )
    videos = {
        camera: dataset_dir / str(info["video_path"]).format(
            episode_chunk=chunk,
            episode_index=int(episode_index),
            video_key=f"observation.images.{image_key}",
        )
        for camera, image_key in CAMERA_IMAGE_KEYS.items()
    }
    return parquet, videos


def _decode_video(path: Path, expected_frames: int) -> list[Image.Image]:
    frames: list[Image.Image] = []
    for frame in iio.imiter(str(path), plugin="pyav"):
        array = np.asarray(frame)
        if array.dtype != np.uint8:
            array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
        frames.append(Image.fromarray(array).copy())
        if len(frames) > expected_frames:
            break
    if len(frames) != expected_frames:
        raise ValueError(
            f"decoded video length mismatch for {path}: "
            f"decoded={len(frames)}, expected={expected_frames}"
        )
    return frames


class DROIDGTMultiViewLoader:
    """Load three RGB views plus two fixed-camera GT-depth streams."""

    def __init__(
        self,
        dataset_path: str | Path,
        candidate_manifest: str | Path,
        *,
        wrist_hand_eye_manifest: str | Path | None = None,
        robointer_index: str | Path | None = None,
        robointer_lmdb: str | Path | None = None,
        robointer_segmentation_mapping: str | Path | None = None,
        robointer_segmentation_root: str | Path | None = None,
        require_robointer: bool = False,
        runtime_preflight: bool = True,
        preflight_frame_samples: int = 3,
        preflight_sample_stride: int = 8,
        cross_view_diagnostic: bool = False,
        verbose: bool = False,
    ):
        self.dataset_path = Path(dataset_path)
        self.candidate_manifest = Path(candidate_manifest)
        self.wrist_hand_eye_manifest = (
            Path(wrist_hand_eye_manifest)
            if wrist_hand_eye_manifest is not None
            else self.dataset_path / "meta" / "droid_wrist_hand_eye.jsonl"
        )
        self.robointer_index_path = (
            Path(robointer_index)
            if robointer_index is not None
            else self.dataset_path / "meta" / "droid_robointer_index.jsonl"
        )
        self.robointer_lmdb_path = (
            Path(robointer_lmdb) if robointer_lmdb is not None else None
        )
        self.robointer_segmentation_mapping_path = (
            Path(robointer_segmentation_mapping)
            if robointer_segmentation_mapping is not None else None
        )
        self.robointer_segmentation_root = (
            Path(robointer_segmentation_root)
            if robointer_segmentation_root is not None else None
        )
        self.require_robointer = bool(require_robointer)
        self.runtime_preflight = bool(runtime_preflight)
        self.preflight_frame_samples = max(1, int(preflight_frame_samples))
        self.preflight_sample_stride = max(1, int(preflight_sample_stride))
        self.cross_view_diagnostic = bool(cross_view_diagnostic)
        self.verbose = bool(verbose)
        self.info: dict[str, Any] = {}
        self.index: Optional[DROIDCandidateIndex] = None
        self.num_episodes = 0
        self.num_samples = 0
        self.fps = 0.0
        self.wrist_hand_eye_records: dict[int, dict[str, Any]] = {}
        self.robointer: Optional[DROIDRoboInterIndex] = None

    def load(self) -> "DROIDGTMultiViewLoader":
        info_path = self.dataset_path / "meta" / "info.json"
        with info_path.open("r", encoding="utf-8") as stream:
            self.info = json.load(stream)
        self.fps = float(self.info.get("fps", 0.0))
        source_fps = float(self.info.get("source_fps", 15.0))
        ratio = source_fps / self.fps if self.fps > 0 else 0.0
        if self.fps <= 0 or not math.isclose(ratio, round(ratio)):
            raise ValueError(
                "DROID formal loader requires an integer-rate downsample of "
                f"the {source_fps:g} Hz source, got {self.fps:g} Hz"
            )
        expected_keys = {
            f"observation.images.{value}" for value in CAMERA_IMAGE_KEYS.values()
        }
        missing = expected_keys - set(self.info.get("features", {}))
        if missing:
            raise ValueError(
                "DROID formal loader is missing RGB streams: "
                + ",".join(sorted(missing))
            )
        self.index = load_candidate_index(self.candidate_manifest)
        if self.require_robointer:
            if self.robointer_lmdb_path is None:
                raise FileNotFoundError(
                    "formal DROID pipeline requires a RoboInter LMDB path"
                )
            self.robointer = DROIDRoboInterIndex(
                self.robointer_index_path, self.robointer_lmdb_path,
                segmentation_mapping_path=(
                    self.robointer_segmentation_mapping_path
                ),
                segmentation_root=self.robointer_segmentation_root,
            )
            if set(self.index.episode_indices) - set(
                self.robointer.episode_indices
            ):
                raise ValueError(
                    "approved DROID manifest contains episodes absent from "
                    "the formal RoboInter index"
                )
        self.wrist_hand_eye_records = self._load_wrist_hand_eye_records()
        self.num_episodes = max(self.index.episode_indices) + 1
        self.num_samples = int(self.info.get("total_frames", 0))
        return self

    def _load_wrist_hand_eye_records(self) -> dict[int, dict[str, Any]]:
        """Load an optional identity-bound raw-metadata hand-eye sidecar."""

        if not self.wrist_hand_eye_manifest.is_file():
            return {}
        records: dict[int, dict[str, Any]] = {}
        with self.wrist_hand_eye_manifest.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                episode_index = int(record["episode_index"])
                if episode_index in records:
                    raise ValueError(
                        "duplicate DROID wrist hand-eye record at "
                        f"{self.wrist_hand_eye_manifest}:{line_number}"
                    )
                records[episode_index] = record
        return records

    @property
    def eligible_episode_indices(self) -> tuple[int, ...]:
        if self.index is None:
            raise RuntimeError("DROID loader is not loaded")
        return self.index.episode_indices

    def get_episode_metadata(self, episode_index: int) -> dict[str, Any]:
        if self.index is None:
            raise RuntimeError("DROID loader is not loaded")
        return self.index.get(episode_index)

    def get_episode_instruction(self, episode_index: int) -> tuple[str, str]:
        row = self.get_episode_metadata(episode_index)
        return str(row.get("instruction", "")).strip(), "verified_droid_manifest"

    def _load_fixed_cameras(
        self,
        row: Mapping[str, Any],
    ) -> dict[str, DROIDFixedCamera]:
        contract = row.get("downsample_contract") or {}
        source_frame_stride = int(contract.get("source_frame_stride", 2))
        source_frame_phase = int(contract.get("source_frame_phase", 0))
        if source_frame_stride < 1 or source_frame_phase < 0:
            raise ValueError("invalid DROID source-frame mapping")

        def load_one(name: str) -> DROIDFixedCamera:
            camera = row["cameras"][name]
            depth_path = _resolve_depth_path(
                camera["depth_path"], self.dataset_path
            )
            with np.load(depth_path) as archive:
                depth = np.asarray(archive["depth"])
                timestamps = np.asarray(archive["timestamps_ns"])
            return DROIDFixedCamera(
                name=name,
                image_key=str(camera.get("image_key") or CAMERA_IMAGE_KEYS[name]),
                serial=str(camera["serial"]),
                K=_camera_intrinsic(camera),
                cam_to_base=pose6_to_matrix(
                    camera["cam_to_base_pose_xyz_euler_xyz"]
                ),
                depth_mm=depth,
                timestamps_ns=timestamps,
                extrinsic_quality=float(camera["extrinsic_quality"]),
                source_frame_stride=source_frame_stride,
                source_frame_phase=source_frame_phase,
            )

        # NPZ decompression and CPFS reads release the GIL. Loading the two
        # independent fixed views together removes a pure input bubble without
        # changing either depth array or the downstream fusion policy.
        with ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="droid-depth-load"
        ) as executor:
            futures = {
                name: executor.submit(load_one, name)
                for name in FIXED_CAMERA_NAMES
            }
            return {name: futures[name].result() for name in FIXED_CAMERA_NAMES}

    def _load_optional_wrist_camera(
        self,
        row: Mapping[str, Any],
    ) -> tuple[Optional[DROIDWristCamera], dict[str, Any]]:
        """Load an exactly aligned wrist depth stream without widening eligibility.

        DROID cohort screening remains the requested dual-fixed-view test.  A
        missing or malformed wrist asset therefore disables only the optional
        wrist metric lane and is recorded explicitly; it never changes the
        source episode/frame identity or silently substitutes another stream.
        """

        report: dict[str, Any] = {
            "status": "unavailable",
            "metric_enabled": False,
            "camera": "wrist_cam",
            "rejection_reasons": [],
        }
        try:
            contract = row.get("downsample_contract") or {}
            stride = int(contract["source_frame_stride"])
            phase = int(contract["source_frame_phase"])
            camera = (row.get("cameras") or {})["wrist_cam"]
            depth_path = _resolve_depth_path(camera["depth_path"], self.dataset_path)
            if not depth_path.is_file():
                raise FileNotFoundError(str(depth_path))
            with np.load(depth_path) as archive:
                depth = np.asarray(archive["depth"])
                timestamps = np.asarray(archive["timestamps_ns"])
            expected_source_frames = int(row.get("num_frames") or 0)
            expected_annotation_frames = int(row.get("annotation_num_frames") or 0)
            required_last = annotation_to_depth_index(
                max(expected_annotation_frames - 1, 0),
                stride=stride,
                phase=phase,
            )
            reasons = []
            if depth.ndim != 3 or depth.shape[1:] != (180, 320):
                reasons.append("invalid_depth_shape")
            if timestamps.shape != (len(depth),):
                reasons.append("invalid_depth_timestamps")
            elif len(timestamps) > 1 and not np.all(np.diff(timestamps) > 0):
                reasons.append("nonmonotonic_depth_timestamps")
            if expected_source_frames and len(depth) not in {
                expected_source_frames,
                expected_source_frames - 1,
            }:
                reasons.append("depth_source_length_mismatch")
            if expected_annotation_frames and len(depth) <= required_last:
                reasons.append("depth_too_short_for_source_frame_mapping")
            K = _camera_intrinsic(camera)
            if reasons:
                report["rejection_reasons"] = reasons
                return None, report
            episode_index = int(row["episode_index"])
            prior_record = self.wrist_hand_eye_records.get(episode_index)
            prior: Optional[np.ndarray] = None
            prior_provenance: Optional[dict[str, Any]] = None
            prior_reasons: list[str] = []
            if prior_record is not None:
                if prior_record.get("status") != "passed":
                    prior_reasons.append("raw_metadata_hand_eye_not_passed")
                if prior_record.get("episode_id") != row.get("episode_id"):
                    prior_reasons.append("raw_metadata_episode_id_mismatch")
                if int(prior_record.get("source_episode_index", -1)) != int(
                    row.get("source_episode_index", -2)
                ):
                    prior_reasons.append(
                        "raw_metadata_source_episode_index_mismatch"
                    )
                if str(prior_record.get("wrist_serial")) != str(camera["serial"]):
                    prior_reasons.append("raw_metadata_wrist_serial_mismatch")
                try:
                    candidate = np.asarray(
                        prior_record["eef_from_wrist"], dtype=np.float64
                    )
                    if candidate.shape != (4, 4) or not np.isfinite(candidate).all():
                        raise ValueError("invalid hand-eye matrix")
                    if not np.allclose(candidate[3], [0.0, 0.0, 0.0, 1.0]):
                        raise ValueError("invalid homogeneous row")
                    if not prior_reasons:
                        prior = candidate
                        prior_provenance = dict(prior_record)
                except (KeyError, TypeError, ValueError):
                    prior_reasons.append("raw_metadata_hand_eye_matrix_invalid")
            else:
                prior_reasons.append("raw_metadata_hand_eye_missing")

            wrist = DROIDWristCamera(
                name="wrist_cam",
                image_key=str(camera.get("image_key") or CAMERA_IMAGE_KEYS["wrist_cam"]),
                serial=str(camera["serial"]),
                K=K,
                depth_mm=depth,
                timestamps_ns=timestamps,
                source_frame_stride=stride,
                source_frame_phase=phase,
                eef_from_wrist_prior=prior,
                hand_eye_prior_provenance=prior_provenance,
            )
            report.update({
                "status": "loaded_exact_mapping",
                "metric_enabled": False,
                "serial": wrist.serial,
                "depth_path": str(depth_path),
                "depth_frames": int(len(depth)),
                "source_frame_stride": stride,
                "source_frame_phase": phase,
                "annotation_to_depth_frame": f"{stride}*i+{phase}",
                "hand_eye_prior_status": (
                    "loaded_identity_verified_raw_metadata"
                    if prior is not None else "unavailable"
                ),
                "hand_eye_prior_rejection_reasons": list(dict.fromkeys(
                    prior_reasons
                )),
                "hand_eye_manifest": str(self.wrist_hand_eye_manifest),
                "rejection_reasons": [],
            })
            return wrist, report
        except (
            KeyError,
            TypeError,
            ValueError,
            OSError,
            EOFError,
            zipfile.BadZipFile,
        ) as exc:
            report.update({
                "rejection_reasons": [
                    f"wrist_metric_asset_unavailable:{type(exc).__name__}"
                ],
                "error": str(exc),
            })
            return None, report

    def _preflight(
        self,
        episode_index: int,
        row: Mapping[str, Any],
        table: pd.DataFrame,
        videos: Mapping[str, Path],
        fixed_cameras: Mapping[str, DROIDFixedCamera],
    ) -> dict[str, Any]:
        reasons: list[str] = []
        warnings: list[str] = []
        expected_frames = int(row.get("annotation_num_frames") or 0)
        if expected_frames < 1 or len(table) != expected_frames:
            reasons.append("parquet_manifest_length_mismatch")
        required_columns = {
            "observation.state", "action", "timestamp", "frame_index",
            "episode_index", "source_episode_index", "source_frame_index",
        }
        if not required_columns.issubset(table.columns):
            reasons.append("parquet_required_columns_missing")
        else:
            contract = row.get("downsample_contract") or {}
            try:
                source_episode = int(row["source_episode_index"])
                source_stride = int(contract["source_frame_stride"])
                source_phase = int(contract["source_frame_phase"])
                subset_frames = np.arange(len(table), dtype=np.int64)
                expected_source_frames = (
                    source_phase + source_stride * subset_frames
                )
                if not np.array_equal(
                    table["frame_index"].to_numpy(dtype=np.int64),
                    subset_frames,
                ):
                    reasons.append("parquet_frame_index_noncontiguous")
                if not np.all(
                    table["episode_index"].to_numpy(dtype=np.int64)
                    == int(episode_index)
                ):
                    reasons.append("parquet_subset_episode_identity_mismatch")
                if not np.all(
                    table["source_episode_index"].to_numpy(dtype=np.int64)
                    == source_episode
                ):
                    reasons.append("parquet_source_episode_identity_mismatch")
                if not np.array_equal(
                    table["source_frame_index"].to_numpy(dtype=np.int64),
                    expected_source_frames,
                ):
                    reasons.append("parquet_source_frame_mapping_mismatch")
            except (KeyError, TypeError, ValueError, OverflowError):
                reasons.append("invalid_explicit_source_mapping_contract")
        states = None
        if "observation.state" in table:
            try:
                states = np.stack(table["observation.state"].values).astype(
                    np.float64
                )
                if states.shape != (len(table), 8) or not np.isfinite(states).all():
                    reasons.append("invalid_robot_state")
            except (TypeError, ValueError):
                reasons.append("invalid_robot_state")

        video_counts = {}

        def inspect_video(item):
            name, path = item
            if not path.is_file():
                return name, None
            return name, _video_frame_count(path)

        # Header probes are independent and CPFS latency dominates this stage.
        with ThreadPoolExecutor(
            max_workers=3, thread_name_prefix="droid-video-probe"
        ) as executor:
            inspected = list(executor.map(inspect_video, videos.items()))
        for name, count in inspected:
            video_counts[name] = count
            if count is None:
                reasons.append(f"{name}:missing_video")
            elif count != expected_frames:
                reasons.append(f"{name}:video_parquet_length_mismatch")

        selected = sorted(set(
            int(value) for value in np.linspace(
                0, max(expected_frames - 1, 0),
                min(self.preflight_frame_samples, max(expected_frames, 1)),
            )
        )) if expected_frames else []
        valid_depth_ratios: list[float] = []
        time_deltas_ms: list[float] = []
        cross_view_frames: list[dict[str, Any]] = []
        eef_visible = False
        for name, camera in fixed_cameras.items():
            if camera.depth_mm.ndim != 3 or camera.depth_mm.shape[1:] != (180, 320):
                reasons.append(f"{name}:invalid_depth_shape")
            if camera.timestamps_ns.shape != (len(camera.depth_mm),):
                reasons.append(f"{name}:invalid_depth_timestamps")
            elif len(camera.timestamps_ns) > 1 and not np.all(
                np.diff(camera.timestamps_ns) > 0
            ):
                reasons.append(f"{name}:nonmonotonic_depth_timestamps")
            if len(camera.depth_mm) != int(row.get("num_frames") or 0):
                warnings.append(f"{name}:depth_count_differs_from_source")
            if selected and len(camera.depth_mm) <= annotation_to_depth_index(
                selected[-1],
                stride=camera.source_frame_stride,
                phase=camera.source_frame_phase,
            ):
                reasons.append(f"{name}:depth_too_short_for_annotation")

        if not reasons:
            first = fixed_cameras["ext1_cam"]
            second = fixed_cameras["ext2_cam"]
            for frame_index in selected:
                # Formal mask-to-depth correspondence is always same camera
                # and follows the dataset's explicit source-frame contract.
                # Nearest timestamp is used only for the cross-camera audit.
                direct_index = annotation_to_depth_index(
                    frame_index,
                    stride=first.source_frame_stride,
                    phase=first.source_frame_phase,
                )
                first_depth = first.depth_mm[direct_index]
                second_direct_depth = second.depth_mm[direct_index]
                valid_depth_ratios.extend([
                    float(np.mean(first_depth > 0)),
                    float(np.mean(second_direct_depth > 0)),
                ])
                if not self.cross_view_diagnostic:
                    continue
                second_index, delta_ms = _nearest_index(
                    second.timestamps_ns,
                    int(first.timestamps_ns[direct_index]),
                )
                time_deltas_ms.append(delta_ms)
                second_audit_depth = second.depth_mm[second_index]
                forward = reproject_depth_consistency(
                    first_depth,
                    second_audit_depth,
                    first.K,
                    second.K,
                    first.cam_to_base,
                    second.cam_to_base,
                    sample_stride=self.preflight_sample_stride,
                )
                backward = reproject_depth_consistency(
                    second_audit_depth,
                    first_depth,
                    second.K,
                    first.K,
                    second.cam_to_base,
                    first.cam_to_base,
                    sample_stride=self.preflight_sample_stride,
                )
                cross_view_frames.append({
                    "annotation_frame": int(frame_index),
                    "ext1_direct_depth_frame": int(direct_index),
                    "ext2_direct_depth_frame": int(direct_index),
                    "ext2_audit_depth_frame": int(second_index),
                    "timestamp_delta_ms": float(delta_ms),
                    "bidirectional": aggregate_bidirectional_consistency(
                        forward, backward
                    ),
                })
                if states is not None and frame_index < len(states):
                    for camera in (first, second):
                        pixel, z, finite = project_base_point(
                            states[frame_index, :3], camera.K, camera.cam_to_base
                        )
                        eef_visible = eef_visible or bool(
                            finite and z > 0
                            and 0 <= pixel[0] < 320 and 0 <= pixel[1] < 180
                        )

        valid_p10 = _finite_percentile(valid_depth_ratios, 10)
        time_p95 = _finite_percentile(time_deltas_ms, 95)
        median_errors = [
            float(item["bidirectional"]["median_abs_error_m"])
            for item in cross_view_frames
        ]
        inlier_ratios = [
            float(item["bidirectional"]["inlier_10m"])
            for item in cross_view_frames
        ]
        correspondences = [
            float(item["bidirectional"]["visible_correspondences"])
            for item in cross_view_frames
        ]
        median_error = _finite_percentile(median_errors, 50)
        inlier_10m = _finite_percentile(inlier_ratios, 50)
        median_correspondences = _finite_percentile(correspondences, 50)
        if valid_p10 is None or valid_p10 < 0.50:
            # Sparse sampled depth can be hidden by the arm or an invalid ZED
            # patch even when the operated-object frames are usable. The final
            # metric graph still fails closed if target geometry is incomplete.
            warnings.append("insufficient_sampled_valid_gt_depth")
        if self.cross_view_diagnostic:
            if time_p95 is None or time_p95 > 40.0:
                warnings.append("cross_camera_timestamp_mismatch")
            high_error = median_error is None or median_error > 0.15
            low_inlier = inlier_10m is None or inlier_10m < 0.40
            if high_error:
                warnings.append("cross_view_median_error")
            if low_inlier:
                warnings.append("cross_view_low_inlier_ratio")
            if high_error and low_inlier:
                warnings.append("cross_view_geometry_conflict")
            if median_correspondences is None or median_correspondences < 50:
                warnings.append("cross_view_geometry_unverifiable")
            if states is not None and not eef_visible:
                warnings.append("eef_not_projected_in_external_views")

        reasons = list(dict.fromkeys(reasons))
        warnings = list(dict.fromkeys(warnings))
        return {
            "status": "passed" if not reasons else "rejected",
            "stage": "runtime_gt_geometry_preflight",
            "episode_index": int(episode_index),
            "episode_id": row.get("episode_id"),
            "model_inference_started": False,
            "annotation_num_frames": expected_frames,
            "video_frame_counts": video_counts,
            "selected_annotation_frames": selected,
            "mask_depth_alignment": {
                "policy": "same_camera_explicit_source_frame_mapping",
                "source_frame_stride": int(
                    fixed_cameras["ext1_cam"].source_frame_stride
                ),
                "source_frame_phase": int(
                    fixed_cameras["ext1_cam"].source_frame_phase
                ),
            },
            "cross_camera_audit_alignment": (
                "nearest_depth_timestamp_to_ext1"
                if self.cross_view_diagnostic else "disabled_in_production"
            ),
            "cross_view_diagnostic_enabled": self.cross_view_diagnostic,
            "valid_depth_ratio_p10": valid_p10,
            "cross_camera_timestamp_delta_p95_ms": time_p95,
            "cross_view_median_abs_error_m": median_error,
            "cross_view_inlier_10cm": inlier_10m,
            "cross_view_visible_correspondences_median": median_correspondences,
            "eef_projected_in_external_view": (
                bool(eef_visible) if self.cross_view_diagnostic else None
            ),
            "cross_view_frames": cross_view_frames,
            "rejection_reasons": reasons,
            "quality_warnings": warnings,
        }

    def load_episode(self, episode_index: int) -> DROIDLoadedEpisode:
        if self.index is None:
            raise RuntimeError("DROID loader is not loaded")
        row = self.index.get(episode_index)
        parquet, videos = _episode_paths(
            self.dataset_path, self.info, int(episode_index)
        )
        if not parquet.is_file():
            report = {
                "status": "rejected",
                "stage": "runtime_gt_geometry_preflight",
                "episode_index": int(episode_index),
                "model_inference_started": False,
                "rejection_reasons": ["missing_annotation_parquet"],
                "quality_warnings": [],
            }
            raise DROIDPreflightRejected(episode_index, report)
        table = pd.read_parquet(parquet)
        # Depth archives and the episode-local RoboInter LMDB values are
        # independent CPFS reads.  Load all lanes together so the new formal
        # annotation input does not add a serial I/O bubble.
        with ThreadPoolExecutor(
            max_workers=3, thread_name_prefix="droid-metric-assets"
        ) as executor:
            fixed_future = executor.submit(self._load_fixed_cameras, row)
            wrist_future = executor.submit(self._load_optional_wrist_camera, row)
            robointer_future = (
                executor.submit(
                    self.robointer.get,
                    int(episode_index),
                    expected_manifest=row,
                )
                if self.robointer is not None else None
            )
            fixed_cameras = fixed_future.result()
            wrist_camera, wrist_report = wrist_future.result()
            try:
                robointer_evidence = (
                    robointer_future.result()
                    if robointer_future is not None else None
                )
            except (DROIDRoboInterError, KeyError, OSError, ValueError) as exc:
                report = {
                    "status": "rejected",
                    "stage": "robointer_formal_input_preflight",
                    "episode_index": int(episode_index),
                    "model_inference_started": False,
                    "rejection_reasons": [
                        f"robointer_formal_input_invalid:{type(exc).__name__}"
                    ],
                    "quality_warnings": [],
                    "error": str(exc),
                }
                raise DROIDPreflightRejected(episode_index, report) from exc
        preflight = self._preflight(
            int(episode_index), row, table, videos, fixed_cameras
        )
        preflight["wrist_metric_asset"] = wrist_report
        preflight["robointer_formal_input"] = (
            robointer_evidence.provenance()
            if robointer_evidence is not None else {
                "status": "disabled",
                "formal_input": False,
            }
        )
        if self.runtime_preflight and preflight["status"] != "passed":
            raise DROIDPreflightRejected(episode_index, preflight)

        expected_frames = len(table)
        try:
            with ThreadPoolExecutor(
                max_workers=3, thread_name_prefix="droid-rgb-decode"
            ) as executor:
                futures = {
                    name: executor.submit(_decode_video, path, expected_frames)
                    for name, path in videos.items()
                }
                camera_frames = {
                    name: future.result() for name, future in futures.items()
                }
        except Exception as exc:
            report = {
                **preflight,
                "status": "rejected",
                "stage": "rgb_decode_preflight",
                "model_inference_started": False,
                "rejection_reasons": [
                    *preflight.get("rejection_reasons", ()),
                    f"rgb_decode_failed:{type(exc).__name__}",
                ],
                "decode_error": str(exc),
            }
            raise DROIDPreflightRejected(episode_index, report) from exc

        images = {
            CAMERA_IMAGE_KEYS[name]: frames
            for name, frames in camera_frames.items()
        }
        return DROIDLoadedEpisode(
            episode_index=int(episode_index),
            instruction=str(row.get("instruction", "")).strip(),
            record=row,
            table=table,
            images=images,
            fixed_cameras=fixed_cameras,
            preflight=preflight,
            wrist_camera=wrist_camera,
            robointer_evidence=robointer_evidence,
        )
