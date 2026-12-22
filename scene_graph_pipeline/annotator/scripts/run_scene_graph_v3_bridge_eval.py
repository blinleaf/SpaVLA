#!/usr/bin/env python3
"""Run the unified resumable metric Scene Graph V3 production pipeline."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from annotator.environment import graph_path
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Mapping

import requests

from annotator.configs.pipeline_config import (
    SPAVLA_OUTPUT_ROOT,
    get_default_config,
)
from annotator.pipeline.annotate_episode import EpisodeAnnotator, save_result
from annotator.pipeline.scene_graph.temporal_object_graph import (
    validate_scene_graph_v3,
)
from annotator.services.scheduled_clients import register_model_clients
from annotator.services.single_gpu_scheduler import (
    GIB,
    SchedulerConfig,
    SingleGpuInferenceScheduler,
)
from annotator.scripts.evaluate_scene_graph_v3 import (
    aggregate,
    audit_manifest,
    find_graphs,
    summarize_graph,
)
from annotator.utils.depth_client import DepthClient
from annotator.utils.cotracker_client import CoTrackerClient
from annotator.utils.segmentation_backend import build_segmentation_client
from annotator.utils.logger import setup_logger


_SCHEDULER_ROLES = ("depth", "segmentation", "cotracker")


def _parse_episode_indices(specification: str | None) -> list[int] | None:
    """Parse a stable, de-duplicated sparse episode selection."""

    if specification is None:
        return None
    values = []
    for raw_value in str(specification).split(","):
        value = raw_value.strip()
        if not value:
            continue
        try:
            index = int(value)
        except ValueError as exc:
            raise ValueError(
                f"invalid episode index {value!r}"
            ) from exc
        if index < 0:
            raise ValueError("episode indices must be >= 0")
        if index not in values:
            values.append(index)
    if not values:
        raise ValueError("--episode-indices must contain at least one index")
    return values


def _detect_visible_gpu_count() -> int:
    """Return the NVML-visible card count inside the current container."""
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--list-gpus"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            "cannot enumerate visible GPUs with nvidia-smi"
        ) from exc
    count = sum(bool(line.strip()) for line in completed.stdout.splitlines())
    if count < 1:
        raise RuntimeError("no GPU is visible to the scene-graph runner")
    return count


def _resolve_gpu_lane_map(
    specification: str,
    *,
    visible_gpu_count: int,
) -> Dict[str, int]:
    """Resolve model roles to NVML indices for one- or multi-card jobs."""
    if visible_gpu_count < 1:
        raise ValueError("visible_gpu_count must be >= 1")
    value = str(specification or "auto").strip().lower()
    if value == "auto":
        if visible_gpu_count == 1:
            lane_map = {role: 0 for role in _SCHEDULER_ROLES}
        elif visible_gpu_count == 2:
            lane_map = {
                "depth": 0,
                "segmentation": 1,
                "cotracker": 0,
            }
        else:
            lane_map = {
                "depth": 0,
                "segmentation": 1,
                "cotracker": 2,
            }
    else:
        entries = [item.strip() for item in value.split(",") if item.strip()]
        if entries and all("=" not in item for item in entries):
            if len(entries) != len(_SCHEDULER_ROLES):
                raise ValueError(
                    "positional --gpu-lane-map requires depth,segmentation,"
                    "cotracker indices"
                )
            try:
                lane_map = dict(zip(
                    _SCHEDULER_ROLES,
                    (int(item) for item in entries),
                ))
            except ValueError as exc:
                raise ValueError("GPU lane indices must be integers") from exc
        else:
            lane_map = {}
            for item in entries:
                if "=" not in item:
                    raise ValueError(
                        "named --gpu-lane-map entries must use role=index"
                    )
                role, raw_index = (part.strip() for part in item.split("=", 1))
                if role not in _SCHEDULER_ROLES:
                    raise ValueError(f"unknown GPU scheduler role: {role}")
                if role in lane_map:
                    raise ValueError(f"duplicate GPU scheduler role: {role}")
                try:
                    lane_map[role] = int(raw_index)
                except ValueError as exc:
                    raise ValueError(
                        f"GPU index for {role} must be an integer"
                    ) from exc
            missing = set(_SCHEDULER_ROLES) - set(lane_map)
            if missing:
                raise ValueError(
                    "GPU lane map is missing roles: "
                    + ", ".join(sorted(missing))
                )
    invalid = {
        role: index for role, index in lane_map.items()
        if index < 0 or index >= visible_gpu_count
    }
    if invalid:
        details = ", ".join(
            f"{role}={index}" for role, index in sorted(invalid.items())
        )
        raise ValueError(
            f"GPU lane map exceeds {visible_gpu_count} visible card(s): "
            f"{details}"
        )
    return lane_map


class _GpuPhaseLease:
    """Exactly-once release for a bounded GPU-phase episode slot."""

    def __init__(self, semaphore: threading.BoundedSemaphore):
        self._semaphore = semaphore
        self._lock = threading.Lock()
        self._released = False
        self.acquired_at = time.perf_counter()
        self.released_at = None

    def release(self) -> bool:
        """Release once; return whether this call performed the release."""
        with self._lock:
            if self._released:
                return False
            self._semaphore.release()
            self._released = True
            self.released_at = time.perf_counter()
            return True

    @property
    def hold_seconds(self) -> float:
        end = self.released_at or time.perf_counter()
        return max(0.0, end - self.acquired_at)


def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    )
    temporary.replace(path)


def _v3_outcome(path: Path) -> str | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
    except Exception:
        return None
    graph = payload.get("scene_graph_v3")
    if not isinstance(graph, dict):
        return None
    violations = validate_scene_graph_v3(
        graph,
        expected_frames=payload.get("n_frames"),
        require_metric=True,
        allow_rejection=True,
    )
    if violations:
        return None
    return "successful" if graph.get("success") is True else "rejected"


def _validate_segmentation_lane_affinity(
    service_health: Mapping[str, Any],
    lane_gpu_indices: Mapping[str, int],
) -> None:
    """Reject a scheduler map that can overlap SAM3.1 with another GPU lane."""
    segmentation = service_health.get("segmentation", {})
    primary = (
        segmentation.get("primary", {})
        if isinstance(segmentation, Mapping)
        else {}
    )
    physical_gpu_index = (
        primary.get("physical_gpu_index")
        if isinstance(primary, Mapping)
        else None
    )
    if physical_gpu_index is None:
        return
    expected = int(lane_gpu_indices["segmentation"])
    actual = int(physical_gpu_index)
    if actual != expected:
        raise RuntimeError(
            "segmentation scheduler lane targets physical GPU "
            f"{expected}, but SAM3.1 reports physical GPU {actual}; point "
            "--sam31-socket at the matching replica or fix --gpu-lane-map"
        )


def _has_independent_depth_lane(
    lane_gpu_indices: Mapping[str, int],
) -> bool:
    depth_gpu = int(lane_gpu_indices["depth"])
    return depth_gpu not in {
        int(lane_gpu_indices["segmentation"]),
        int(lane_gpu_indices["cotracker"]),
    }


def _has_v3_result(path: Path) -> bool:
    """Whether the file contains a completed metric graph or rejection."""
    return _v3_outcome(path) is not None


def _write_evaluation(output_dir: Path, audit_size: int) -> Path:
    rows = [
        summarize_graph(path, graph)
        for path, graph in find_graphs(output_dir)
    ]
    report = {
        "schema_version": 1,
        "input_root": str(output_dir),
        "summary": aggregate(rows),
        "episodes": rows,
        "manual_audit": audit_manifest(rows, audit_size),
    }
    path = output_dir / "scene_graph_v3_evaluation.json"
    _atomic_json(path, report)
    return path


def _service_preflight(
    config,
    *,
    require_cotracker: bool,
    require_depth: bool = True,
    fail_fast: bool = True,
) -> Dict[str, Any]:
    """Snapshot required services and optionally fail on an unhealthy one."""
    health: Dict[str, Any] = {}
    failures = []

    if require_depth:
        depth = DepthClient(
            host=config.services.depth_host,
            port=config.services.depth_port,
            timeout=5,
        ).health_check()
        health["da3"] = depth
        if depth.get("status") != "healthy" or not depth.get("model_loaded"):
            failures.append(f"da3:{depth.get('error', depth.get('status'))}")
    else:
        health["da3"] = {
            "skipped": True,
            "reason": "droid_uses_fixed_camera_gt_depth",
        }

    grounding_url = (
        f"http://{config.services.groundingdino_host}:"
        f"{config.services.groundingdino_port}"
    )
    try:
        response = requests.get(f"{grounding_url}/health", timeout=5)
        response.raise_for_status()
        grounding = response.json()
    except Exception as exc:
        grounding = {"status": "error", "error": str(exc)}
    health["grounding_dino"] = grounding
    if (
        grounding.get("status") != "healthy"
        or not grounding.get("model_loaded")
    ):
        failures.append(
            "grounding_dino:"
            f"{grounding.get('error', grounding.get('status'))}"
        )

    gsam_probe = build_segmentation_client(
        config.services,
        backend=config.services.segmentation_backend,
        timeout=5,
    )
    try:
        grounded = gsam_probe.health_check()
    finally:
        gsam_probe.disconnect()
    health["segmentation"] = grounded
    if grounded.get("status") != "healthy":
        failures.append(
            f"segmentation:{grounded.get('error', grounded.get('status'))}"
        )

    if require_cotracker:
        cotracker_url = (
            f"http://{config.services.cotracker_host}:"
            f"{config.services.cotracker_port}"
        )
        try:
            response = requests.get(f"{cotracker_url}/health", timeout=5)
            response.raise_for_status()
            cotracker = response.json()
        except Exception as exc:
            cotracker = {"status": "error", "error": str(exc)}
        health["cotracker"] = cotracker
        if cotracker.get("status") not in {"ok", "healthy"}:
            failures.append(
                f"cotracker:{cotracker.get('error', cotracker.get('status'))}"
            )

    if failures:
        health["failures"] = failures
        if fail_fast:
            raise RuntimeError(
                "required model service preflight failed: "
                + "; ".join(failures)
            )
    return health


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate and evaluate a resumable metric Scene Graph V3 episode "
            "range (defaults to ep0-99)."
        ),
    )
    parser.add_argument(
        "--dataset", choices=("bridge", "fractal", "droid"),
        default="bridge",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=99)
    parser.add_argument(
        "--episode-indices",
        default=None,
        help=(
            "Comma-separated sparse episode IDs. They run inside this one "
            "shared scheduler, avoiding unsafe independent runners on a "
            "single GPU; when supplied, --start/--end are ignored."
        ),
    )
    parser.add_argument("--camera", default=None)
    parser.add_argument(
        "--sam31-socket",
        default=None,
        help=(
            "Override the SAM3.1 Unix socket. Its reported physical GPU must "
            "match the segmentation scheduler lane."
        ),
    )
    parser.add_argument(
        "--cotracker-host",
        default=None,
        help=(
            "Override the CoTracker host. Use with --cotracker-port for an "
            "isolated GPU-affine validation service."
        ),
    )
    parser.add_argument(
        "--cotracker-port",
        type=int,
        default=None,
        help="Override the CoTracker HTTP port (default comes from config).",
    )
    parser.add_argument(
        "--segmentation-backend",
        choices=("grounded_sam2", "sam3", "sam3.1"),
        default="sam3.1",
        help=(
            "Segmentation backend. Formal sam31_every_frame production uses "
            "direct SAM3.1 results without a SAM2 object-mask fallback."
        ),
    )
    parser.add_argument(
        "--object-mask-mode",
        choices=("keyframe_propagation", "sam31_every_frame"),
        default="sam31_every_frame",
        help="Formal mode directly observes every frame with SAM3.1.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--audit-size", type=int, default=20)
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help=(
            "Episodes kept in flight, including CPU-tail lookahead; model "
            "work is serialized per physical-GPU lane."
        ),
    )
    parser.add_argument(
        "--model-batch-size",
        type=int,
        default=4,
        help="Maximum exact DA3/Grounded-SAM micro-batch width (1-4).",
    )
    parser.add_argument(
        "--gpu-memory-limit-gib",
        type=float,
        default=40.0,
        help="Per-card NVML admission limit on each 46 GiB GPU.",
    )
    parser.add_argument(
        "--gpu-memory-reserve-gib",
        type=float,
        default=6.0,
        help=(
            "Unallocatable safety reserve per visible GPU; lower it only "
            "after a successful memory smoke test."
        ),
    )
    parser.add_argument(
        "--gpu-lane-map",
        default="auto",
        help=(
            "Model-role to NVML-index mapping: auto, positional "
            "'depth,segmentation,cotracker', or named role=index entries."
        ),
    )
    parser.add_argument(
        "--no-gpu-scheduler",
        action="store_true",
        help="Use legacy direct clients and force one episode at a time.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Regenerate episodes that already contain a valid V3 graph.",
    )
    parser.add_argument(
        "--no-eef", action="store_true",
        help="Disable EEF evidence (not recommended for manipulated-instance selection).",
    )
    parser.add_argument(
        "--skip-service-preflight",
        action="store_true",
        help="Skip fail-fast service health checks (debugging only).",
    )
    args = parser.parse_args(argv)
    try:
        requested_episode_indices = _parse_episode_indices(
            args.episode_indices
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.start < 0 or args.end < args.start:
        parser.error("require 0 <= --start <= --end")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if not 1 <= args.model_batch_size <= 4:
        parser.error("--model-batch-size must be between 1 and 4")
    if args.gpu_memory_limit_gib <= 0:
        parser.error("--gpu-memory-limit-gib must be > 0")
    if args.gpu_memory_reserve_gib < 0:
        parser.error("--gpu-memory-reserve-gib must be >= 0")
    if args.cotracker_port is not None and not 1 <= args.cotracker_port <= 65535:
        parser.error("--cotracker-port must be between 1 and 65535")
    if (
        args.object_mask_mode == "sam31_every_frame"
        and args.segmentation_backend != "sam3.1"
    ):
        parser.error("sam31_every_frame requires --segmentation-backend sam3.1")
    try:
        visible_gpu_count = _detect_visible_gpu_count()
        lane_gpu_indices = _resolve_gpu_lane_map(
            args.gpu_lane_map,
            visible_gpu_count=visible_gpu_count,
        )
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or (
        SPAVLA_OUTPUT_ROOT
        / "0_useful"
        / f"{timestamp}_{args.dataset}_scene_graph_v3_eval"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(__file__)
    config = get_default_config(args.dataset)
    config.services.segmentation_backend = args.segmentation_backend
    if args.sam31_socket:
        config.services.sam31_socket = str(args.sam31_socket)
    if args.cotracker_host:
        config.services.cotracker_host = str(args.cotracker_host)
    if args.cotracker_port is not None:
        config.services.cotracker_port = int(args.cotracker_port)
    config.detection.object_mask_mode = args.object_mask_mode
    config.services.async_depth_prefetch = bool(
        args.dataset != "droid"
        and
        not args.no_gpu_scheduler
        and _has_independent_depth_lane(lane_gpu_indices)
    )
    requested_indices = (
        requested_episode_indices
        if requested_episode_indices is not None
        else list(range(args.start, args.end + 1))
    )
    requested_episode_count = len(requested_indices)
    if args.dataset == "droid":
        from annotator.datasets.droid.gt_loader import load_candidate_index
        candidate_index = load_candidate_index(
            config.dataset.droid_candidate_manifest
        )
        candidate_membership = set(candidate_index.select_range(
            min(requested_indices), max(requested_indices)
        ))
        episode_indices = [
            index for index in requested_indices
            if index in candidate_membership
        ]
        selection_policy = {
            "policy": "strict_droid_gt_candidate_manifest",
            "candidate_manifest": str(candidate_index.path.resolve()),
            "requested_episode_count": requested_episode_count,
            "scheduled_episode_count": len(episode_indices),
            "filtered_episode_count": (
                requested_episode_count - len(episode_indices)
            ),
            "filter_before_model_inference": True,
        }
    else:
        episode_indices = list(requested_indices)
        selection_policy = {
            "policy": "dense_dataset_range",
            "requested_episode_count": requested_episode_count,
            "scheduled_episode_count": len(episode_indices),
            "filtered_episode_count": 0,
            "filter_before_model_inference": False,
        }
    service_health = (
        {"skipped": True}
        if args.skip_service_preflight
        else _service_preflight(
            config,
            require_cotracker=not args.no_eef,
            require_depth=args.dataset != "droid",
        )
    )
    if not args.no_gpu_scheduler and not args.skip_service_preflight:
        try:
            _validate_segmentation_lane_affinity(
                service_health, lane_gpu_indices,
            )
        except RuntimeError as exc:
            parser.error(str(exc))
    schedulers: Dict[str, SingleGpuInferenceScheduler] = {}
    physical_schedulers: Dict[int, SingleGpuInferenceScheduler] = {}
    cotracker_client = None
    if args.no_gpu_scheduler:
        workers = 1
        depth_client = DepthClient(
            host=config.services.depth_host,
            port=config.services.depth_port,
        )
        gsam2_client = build_segmentation_client(
            config.services,
            backend=args.segmentation_backend,
            logger=logger,
        )
    else:
        workers = args.workers
        depth_backend = DepthClient(
            host=config.services.depth_host,
            port=config.services.depth_port,
        )
        gsam2_backend = build_segmentation_client(
            config.services,
            backend=args.segmentation_backend,
            logger=logger,
        )
        cotracker_backend = CoTrackerClient(
            url=(
                f"http://{config.services.cotracker_host}:"
                f"{config.services.cotracker_port}"
            ),
        )
        # Roles on the same card deliberately share one scheduler. Separate
        # per-service queues would still overlap CUDA activation peaks and
        # defeat aggregate admission control on single-card DLC workers.
        physical_schedulers = {
            gpu_index: SingleGpuInferenceScheduler(SchedulerConfig(
                gpu_index=gpu_index,
                lane_name=f"gpu{gpu_index}_shared",
                memory_limit_bytes=int(args.gpu_memory_limit_gib * GIB),
                memory_reserve_bytes=int(
                    args.gpu_memory_reserve_gib * GIB
                ),
            ))
            for gpu_index in sorted(set(lane_gpu_indices.values()))
        }
        schedulers = {
            role: physical_schedulers[gpu_index]
            for role, gpu_index in lane_gpu_indices.items()
        }
        (
            depth_client,
            gsam2_client,
            cotracker_client,
        ) = register_model_clients(
            schedulers,
            depth_client=depth_backend,
            grounded_sam2_client=gsam2_backend,
            cotracker_client=cotracker_backend,
            grounding_url=(
                f"http://{config.services.groundingdino_host}:"
                f"{config.services.groundingdino_port}"
            ),
            model_batch_size=args.model_batch_size,
        )
        for lane in physical_schedulers.values():
            lane.start()

    worker_state = threading.local()
    fatal_model_failure = threading.Event()
    gpu_phase_slots = min(workers, args.model_batch_size)
    gpu_phase_semaphore = (
        threading.BoundedSemaphore(gpu_phase_slots)
        if schedulers else None
    )

    def get_annotator():
        annotator = getattr(worker_state, "annotator", None)
        if annotator is None:
            annotator = EpisodeAnnotator(
                config=config,
                depth_client=depth_client,
                gsam2_client=gsam2_client,
                cotracker_client=cotracker_client,
                object_identifier=None,
                enable_eef=not args.no_eef,
                logger=logger,
            )
            worker_state.annotator = annotator
        return annotator

    started_at = time.time()
    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "dataset": args.dataset,
        "dataset_path": str(config.dataset.data_dir),
        "object_list_path": (
            str(config.dataset.droid_object_list)
            if args.dataset == "droid"
            else graph_path("OBJECT_LIST_PATH")
        ),
        "episode_range": [min(requested_indices), max(requested_indices)],
        "requested_episode_indices": (
            list(requested_episode_indices)
            if requested_episode_indices is not None else None
        ),
        "requested_episode_count": requested_episode_count,
        "scheduled_episode_count": len(episode_indices),
        "episode_selection": selection_policy,
        "output_dir": str(output_dir),
        "started_at": datetime.now().astimezone().isoformat(),
        "updated_at": None,
        "completed": [],
        "successful": [],
        "rejected": [],
        "skipped": [],
        "failed": {},
        "workers": workers,
        "model_batch_size": args.model_batch_size,
        "segmentation_backend": args.segmentation_backend,
        "sam31_socket": config.services.sam31_socket,
        "cotracker_url": (
            f"http://{config.services.cotracker_host}:"
            f"{config.services.cotracker_port}"
        ),
        "object_mask_mode": args.object_mask_mode,
        "metric_only": True,
        "image_space_fallback_allowed": False,
        "async_depth_prefetch": bool(
            config.services.async_depth_prefetch
        ),
        "gpu_phase_slots": gpu_phase_slots if schedulers else 1,
        "cpu_tail_lookahead_workers": (
            max(0, workers - gpu_phase_slots) if schedulers else 0
        ),
        "gpu_scheduler_enabled": bool(schedulers),
        "visible_gpu_count": visible_gpu_count,
        "single_gpu_scheduler": len(physical_schedulers) == 1,
        "scheduler_topology": (
            {
                name: {
                    "gpu_index": lane.config.gpu_index,
                    "lane_name": lane.config.lane_name,
                }
                for name, lane in schedulers.items()
            }
            if schedulers else {}
        ),
        "physical_scheduler_lanes": {
            str(gpu_index): lane.config.lane_name
            for gpu_index, lane in physical_schedulers.items()
        },
        "gpu_memory_limit_gib": args.gpu_memory_limit_gib,
        "gpu_memory_reserve_gib": args.gpu_memory_reserve_gib,
        "service_health": service_health,
        "episode_timings_seconds": {},
    }
    manifest_path = output_dir / "run_manifest.json"

    pending_episodes = []
    for episode_idx in episode_indices:
        result_path = (
            output_dir / f"episode_{episode_idx:06d}_annotation.json"
        )
        if not args.overwrite and _has_v3_result(result_path):
            logger.info("Episode %d already has V3 output; skipping", episode_idx)
            manifest["skipped"].append(episode_idx)
            manifest[_v3_outcome(result_path)].append(episode_idx)
        else:
            pending_episodes.append(episode_idx)

    def run_episode(episode_idx):
        if fatal_model_failure.is_set():
            raise RuntimeError(
                "model_service_failure_latched; shard must be retried"
            )
        episode_started = time.perf_counter()
        gpu_wait_started = time.perf_counter()
        failure_token_method = getattr(
            gsam2_client, "execution_failure_token", None,
        )
        segmentation_failure_token = (
            failure_token_method()
            if callable(failure_token_method) else None
        )
        lease = None
        if gpu_phase_semaphore is not None:
            gpu_phase_semaphore.acquire()
            lease = _GpuPhaseLease(gpu_phase_semaphore)
        gpu_phase_wait = time.perf_counter() - gpu_wait_started
        try:
            result = get_annotator().annotate(
                episode_idx=episode_idx,
                text_prompts=None,
                camera_name=args.camera,
                gpu_phase_complete_callback=(
                    lease.release if lease is not None else None
                ),
            )
            # Several recovery branches can legitimately abstain on a model
            # *result*, but they must not convert a transport/runtime failure
            # into "object missing".  The scheduled client records all such
            # failures, including exceptions swallowed inside optional
            # recovery branches.  Make the whole overlapping episode
            # retryable before any JSON/NPZ is published.
            failure_report_method = getattr(
                gsam2_client, "execution_failures_since", None,
            )
            if (
                segmentation_failure_token is not None
                and callable(failure_report_method)
            ):
                failure_report = failure_report_method(
                    segmentation_failure_token,
                )
                if int(failure_report.get("count", 0)) > 0:
                    fatal_model_failure.set()
                    raise RuntimeError(
                        "segmentation_model_execution_failed_during_episode: "
                        f"{failure_report.get('last_error')}"
                    )
            save_result(result, output_dir, episode_idx)
            result_path = (
                output_dir / f"episode_{episode_idx:06d}_annotation.json"
            )
            if not _has_v3_result(result_path):
                raise RuntimeError("persisted annotation has no valid scene_graph_v3")
            return {
                "total": time.perf_counter() - episode_started,
                "gpu_phase_wait": gpu_phase_wait,
                "gpu_phase_hold": lease.hold_seconds if lease is not None else 0.0,
                "annotation_outcome": _v3_outcome(result_path),
            }
        finally:
            # Covers load/model failures before the normal hand-off point and
            # callback failures without ever over-releasing the semaphore.
            if lease is not None:
                lease.release()

    try:
        with ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="scene-graph-episode",
        ) as executor:
            futures = {
                executor.submit(run_episode, episode_idx): episode_idx
                for episode_idx in pending_episodes
            }
            for future in as_completed(futures):
                episode_idx = futures[future]
                try:
                    episode_timing = future.result()
                    elapsed = episode_timing["total"]
                    manifest["completed"].append(episode_idx)
                    manifest["completed"].sort()
                    annotation_outcome = episode_timing["annotation_outcome"]
                    manifest[annotation_outcome].append(episode_idx)
                    manifest[annotation_outcome] = sorted(set(
                        manifest[annotation_outcome]
                    ))
                    opposite = (
                        "rejected"
                        if annotation_outcome == "successful" else "successful"
                    )
                    manifest[opposite] = [
                        value for value in manifest[opposite]
                        if value != episode_idx
                    ]
                    manifest["failed"].pop(str(episode_idx), None)
                    manifest["episode_timings_seconds"][str(episode_idx)] = round(
                        elapsed,
                        3,
                    )
                    manifest.setdefault(
                        "gpu_phase_wait_seconds", {}
                    )[str(episode_idx)] = round(
                        episode_timing["gpu_phase_wait"],
                        3,
                    )
                    manifest.setdefault(
                        "gpu_phase_hold_seconds", {}
                    )[str(episode_idx)] = round(
                        episode_timing["gpu_phase_hold"],
                        3,
                    )
                    logger.info(
                        "Episode %d %s in %.3fs",
                        episode_idx,
                        annotation_outcome,
                        elapsed,
                    )
                except Exception as exc:
                    logger.exception("Episode %d failed", episode_idx)
                    if (
                        "segmentation_model_execution_failed" in str(exc)
                        or "model_service_failure_latched" in str(exc)
                    ):
                        fatal_model_failure.set()
                        manifest["run_aborted_model_service_failure"] = True
                    manifest["failed"][str(episode_idx)] = (
                        f"{type(exc).__name__}: {exc}"
                    )
                manifest["updated_at"] = datetime.now().astimezone().isoformat()
                manifest["elapsed_seconds"] = round(time.time() - started_at, 3)
                _atomic_json(manifest_path, manifest)
    finally:
        manifest["workload_elapsed_seconds"] = round(
            time.time() - started_at,
            3,
        )
        if physical_schedulers:
            scheduler_stats = {
                f"gpu{gpu_index}": lane.stats()
                for gpu_index, lane in physical_schedulers.items()
            }
            manifest["gpu_scheduler_stats"] = scheduler_stats
            _atomic_json(
                output_dir / "gpu_scheduler_telemetry.json",
                {
                    "stats": scheduler_stats,
                    "events": {
                        f"gpu{gpu_index}": lane.telemetry()
                        for gpu_index, lane in physical_schedulers.items()
                    },
                },
            )
            for lane in physical_schedulers.values():
                lane.stop()
            for lane in physical_schedulers.values():
                lane.trim_caches()
            post_trim = {
                f"gpu{gpu_index}": lane.memory_monitor.snapshot()
                for gpu_index, lane in physical_schedulers.items()
            }
            manifest["gpu_post_trim_used_gib"] = {
                name: (
                    snapshot.used_bytes / GIB
                    if snapshot is not None else None
                )
                for name, snapshot in post_trim.items()
            }
            for client in (depth_client, gsam2_client, cotracker_client):
                close = getattr(client, "close", None)
                if callable(close):
                    close()
        try:
            manifest["service_health_postflight"] = (
                {"skipped": True}
                if args.skip_service_preflight else
                _service_preflight(
                    config,
                    require_cotracker=not args.no_eef,
                    require_depth=args.dataset != "droid",
                    fail_fast=False,
                )
            )
        except Exception as exc:
            # Cleanup and manifest persistence must still complete even if a
            # post-run probe itself encounters an unexpected client error.
            manifest["service_health_postflight"] = {
                "failures": [f"health_probe:{type(exc).__name__}: {exc}"],
            }
        manifest["service_stable"] = not bool(
            manifest["service_health_postflight"].get("failures")
        )
        _atomic_json(manifest_path, manifest)

    evaluation_path = _write_evaluation(output_dir, args.audit_size)
    manifest["updated_at"] = datetime.now().astimezone().isoformat()
    manifest["elapsed_seconds"] = round(time.time() - started_at, 3)
    manifest["evaluation_path"] = str(evaluation_path)
    # Use this run's terminal accounting instead of blindly recounting files.
    # On an overwrite/retry, a stale JSON from an earlier attempt must not
    # disguise a current service failure as a completed shard.
    successful_outputs = set(manifest["successful"])
    rejected_outputs = set(manifest["rejected"])
    terminal_outputs = successful_outputs | rejected_outputs
    manifest["completed_outputs"] = len(terminal_outputs)
    manifest["successful_outputs"] = len(successful_outputs)
    manifest["rejected_outputs"] = len(rejected_outputs)
    _atomic_json(manifest_path, manifest)
    logger.info(
        "%s V3 evaluation finished: %d successful, %d formally rejected, "
        "%d execution failures; report=%s",
        args.dataset,
        manifest["successful_outputs"],
        manifest["rejected_outputs"],
        len(manifest["failed"]),
        evaluation_path,
    )
    return 1 if manifest["failed"] or not manifest["service_stable"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
