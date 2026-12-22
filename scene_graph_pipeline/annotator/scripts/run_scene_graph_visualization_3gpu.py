#!/usr/bin/env python3
"""Run resumable Scene Graph visualizations on explicit independent GPU lanes.

CPU episode workers dynamically pull work and feed independent Grounded-SAM2
and SAM3.1 replicas; DA3, detection and CoTracker RPC lanes can overlap instead
of blocking behind one episode-wide GPU phase.  Client workers hide every CUDA
device so all GPU work is auditable at the service boundary.  ``--gpu-ids``
defines the service lanes and power-monitor scope explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import time
import traceback
from datetime import datetime
from typing import Any, Dict, Iterable, Sequence
import zipfile
import sys

import requests


# Keep the advertised executable-script entry point working in addition to
# ``python -m``.  Spawned workers inherit this explicit repository root.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


DEFAULT_GPU_IDS = (0, 1, 2)
WORKER_LIBRARY_THREADS = 6
DEFAULT_SOCKETS = (
    "/tmp/gsam2_hf_gpu0.sock",
    "/tmp/gsam2_hf_gpu1.sock",
    "/tmp/gsam2_hf_gpu2.sock",
)
DEFAULT_OBJECT_LIST = (
    "data/bridge_anno_all_object_list_only/"
    "object_list_53192ep_20260402_133649/object_list.json"
)
PRODUCTION_INELIGIBLE_FAILURE_CODES = frozenset({
    "missing_task_instruction",
    "missing_interaction_target",
    "no_action",
})


def _resolve_episodes(start: int, end: int, selection: str | None = None):
    """Resolve either an inclusive range or an explicit resumable subset."""
    if selection is None:
        if start < 0 or end < start:
            raise ValueError("require 0 <= --start <= --end")
        return list(range(start, end + 1))
    try:
        episodes = sorted(set(
            int(value.strip())
            for value in selection.split(",")
            if value.strip()
        ))
    except ValueError as exc:
        raise ValueError("--episodes must be comma-separated integers") from exc
    if not episodes or episodes[0] < 0:
        raise ValueError("--episodes must contain non-negative indices")
    return episodes


def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _episode_outcome(output_dir: Path, episode: int) -> str | None:
    episode_dir = output_dir / f"ep{episode:03d}"
    graph_path = episode_dir / "scene_graph_v3.json"
    videos = (
        episode_dir / "hybrid_scene_graph_mask.mp4",
        episode_dir / "scene_graph.mp4",
    )
    if not graph_path.exists() or not all(path.exists() for path in videos):
        return None
    try:
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        from annotator.pipeline.scene_graph.temporal_object_graph import (
            validate_scene_graph_v3,
        )
        violations = validate_scene_graph_v3(
            graph, expected_frames=graph.get("n_frames"),
            require_metric=True,
            allow_rejection=True,
        )
        if violations:
            return None
        return "successful" if graph.get("success") is True else "rejected"
    except Exception:
        return None


def _production_eligibility(
    graph: Dict[str, Any],
) -> tuple[bool, str | None]:
    """Separate input-contract exclusions from annotation failures.

    Rejection JSONs remain resumable, schema-valid records. Missing language,
    missing formal Bridge targets, and explicit no-action instructions are not
    production candidates, however, so they must not dilute the annotation
    success denominator.
    """
    if graph.get("success") is True:
        return True, None
    annotation_status = graph.get("annotation_status") or {}
    failure_code = str(annotation_status.get("failure_code") or "").strip()
    if failure_code in PRODUCTION_INELIGIBLE_FAILURE_CODES:
        return False, failure_code
    reasons = annotation_status.get("reasons") or ()
    if isinstance(reasons, str):
        reasons = (reasons,)
    reason_text = " ".join(str(value).lower() for value in reasons)
    for code in PRODUCTION_INELIGIBLE_FAILURE_CODES:
        if code in reason_text:
            return False, code
    return True, None


def _episode_production_eligibility(
    output_dir: Path,
    episode: int,
) -> tuple[bool, str | None]:
    graph_path = output_dir / f"ep{episode:03d}" / "scene_graph_v3.json"
    try:
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
    except Exception:
        return True, None
    return _production_eligibility(graph)


def _valid_episode(output_dir: Path, episode: int) -> bool:
    """Whether an episode has a complete metric result or rejection record."""
    return _episode_outcome(output_dir, episode) is not None


def _socket_process_provenance(socket_path: str) -> Dict[str, Any]:
    """Resolve the local Unix listener and its physical CUDA allocation."""
    provenance: Dict[str, Any] = {"socket": socket_path}
    try:
        result = subprocess.run(
            ["ss", "--unix", "--listening", "--processes", "--numeric"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        matching = [
            line for line in result.stdout.splitlines()
            if socket_path in line
        ]
        if not matching:
            return {**provenance, "resolution_error": "listener_not_found"}
        match = re.search(r"pid=(\d+)", matching[0])
        if match is None:
            return {**provenance, "resolution_error": "listener_pid_not_found"}
        pid = int(match.group(1))
        provenance["pid"] = pid
        environment = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        cuda_value = next((
            value.split(b"=", 1)[1].decode("utf-8", errors="replace")
            for value in environment
            if value.startswith(b"CUDA_VISIBLE_DEVICES=")
        ), None)
        provenance["cuda_visible_devices"] = cuda_value
        if cuda_value is None:
            provenance["resolution_error"] = "cuda_visible_devices_missing"
            return provenance
        first_device = cuda_value.split(",", 1)[0].strip()
        provenance["physical_gpu_index"] = int(first_device)
        return provenance
    except Exception as exc:
        return {
            **provenance,
            "resolution_error": f"{type(exc).__name__}:{exc}",
        }


def _probe_services(
    sockets: Sequence[str],
    *,
    gpu_ids: Sequence[int],
    fail_fast: bool,
    segmentation_backend: str,
    sam31_sockets: Sequence[str],
) -> Dict[str, Any]:
    from annotator.utils.grounded_sam2_client import GroundedSAM2Client

    health: Dict[str, Any] = {}
    failures = []
    for name, url, accepted in (
        ("da3", "http://127.0.0.1:5050/health", {"healthy"}),
        ("cotracker", "http://127.0.0.1:5051/health", {"ok", "healthy"}),
        ("grounding_dino", "http://127.0.0.1:5053/health", {"healthy"}),
    ):
        try:
            response = requests.get(url, timeout=8)
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            payload = {"status": "error", "error": str(exc)}
        health[name] = payload
        if payload.get("status") not in accepted:
            failures.append(f"{name}:{payload.get('error', payload.get('status'))}")
    da3 = health.get("da3", {})
    if (
        da3.get("status") == "healthy"
        and da3.get("batch_semantics") != "independent_single_view_exact"
    ):
        failures.append("da3:exact independent transport batching unavailable")

    for index, socket_path in enumerate(sockets):
        client = GroundedSAM2Client(socket_path=socket_path, timeout=8)
        try:
            payload = client.health_check()
        finally:
            client.disconnect()
        process_provenance = _socket_process_provenance(socket_path)
        resolved_gpu = payload.get(
            "physical_gpu_index",
            process_provenance.get("physical_gpu_index"),
        )
        health[f"grounded_sam2_{index}"] = {
            "socket": socket_path,
            "expected_physical_gpu_index": int(gpu_ids[index]),
            "resolved_physical_gpu_index": resolved_gpu,
            "process_provenance": process_provenance,
            **payload,
        }
        if payload.get("status") != "healthy":
            failures.append(
                f"grounded_sam2:{socket_path}:"
                f"{payload.get('error', payload.get('status'))}"
            )
        if resolved_gpu is None:
            failures.append(
                f"grounded_sam2:{socket_path}:physical GPU unresolved"
            )
        elif int(resolved_gpu) != int(gpu_ids[index]):
            failures.append(
                f"grounded_sam2:{socket_path}:physical GPU {resolved_gpu} "
                f"!= expected {gpu_ids[index]}"
            )
    if segmentation_backend == "sam3.1":
        from annotator.utils.sam3_client import SAM3Client

        for index, socket_path in enumerate(sam31_sockets):
            client = SAM3Client(socket_path=socket_path, timeout=8)
            try:
                payload = client.health_check()
            finally:
                client.disconnect()
            process_provenance = _socket_process_provenance(socket_path)
            resolved_gpu = payload.get(
                "physical_gpu_index",
                process_provenance.get("physical_gpu_index"),
            )
            expected_gpu = (
                int(gpu_ids[index])
                if len(sam31_sockets) == len(gpu_ids) else None
            )
            health[f"sam3.1_{index}"] = {
                "socket": socket_path,
                "expected_physical_gpu_index": expected_gpu,
                "resolved_physical_gpu_index": resolved_gpu,
                "process_provenance": process_provenance,
                **payload,
            }
            if payload.get("status") != "healthy":
                failures.append(
                    f"sam3.1:{socket_path}:"
                    f"{payload.get('error', payload.get('status'))}"
                )
            if resolved_gpu is None:
                failures.append(
                    f"sam3.1:{socket_path}:physical GPU unresolved"
                )
            elif expected_gpu is not None and int(resolved_gpu) != expected_gpu:
                failures.append(
                    f"sam3.1:{socket_path}:physical GPU {resolved_gpu} "
                    f"!= expected {expected_gpu}"
                )
    if failures:
        health["failures"] = failures
        if fail_fast:
            raise RuntimeError(
                "required service preflight failed: " + "; ".join(failures)
            )
    return health


class _PowerMonitor:
    """Persist power/utilization samples for the explicitly selected GPUs."""

    def __init__(
        self, path: Path, interval_s: float, gpu_ids: Sequence[int],
    ):
        self.path = path
        self.interval_s = max(0.2, float(interval_s))
        self.gpu_ids = tuple(int(gpu_id) for gpu_id in gpu_ids)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="gpu-power-monitor", daemon=True,
        )
        self.samples = []

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=max(5.0, self.interval_s * 4))
        return self.summary()

    def _run(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "timestamp,monotonic_s,gpu,power_w,power_limit_w,"
            "utilization_pct,memory_used_mib,memory_total_mib\n"
        )
        with self.path.open("w", encoding="utf-8") as stream:
            stream.write(header)
            stream.flush()
            while not self._stop.is_set():
                sampled_at = datetime.now().astimezone().isoformat()
                monotonic_s = time.monotonic()
                command = [
                    "nvidia-smi",
                    f"--id={','.join(str(value) for value in self.gpu_ids)}",
                    "--query-gpu=index,power.draw,power.limit,utilization.gpu,"
                    "memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ]
                try:
                    result = subprocess.run(
                        command, capture_output=True, text=True,
                        timeout=5, check=True,
                    )
                    for line in result.stdout.splitlines():
                        values = [value.strip() for value in line.split(",")]
                        if len(values) != 6:
                            continue
                        row = {
                            "timestamp": sampled_at,
                            "monotonic_s": monotonic_s,
                            "gpu": int(values[0]),
                            "power_w": float(values[1]),
                            "power_limit_w": float(values[2]),
                            "utilization_pct": float(values[3]),
                            "memory_used_mib": float(values[4]),
                            "memory_total_mib": float(values[5]),
                        }
                        if row["gpu"] not in self.gpu_ids:
                            continue
                        self.samples.append(row)
                        stream.write(
                            f"{sampled_at},{monotonic_s:.6f},{row['gpu']},"
                            f"{row['power_w']:.3f},{row['power_limit_w']:.3f},"
                            f"{row['utilization_pct']:.3f},"
                            f"{row['memory_used_mib']:.3f},"
                            f"{row['memory_total_mib']:.3f}\n"
                        )
                    stream.flush()
                except Exception as exc:
                    stream.write(
                        f"# sample_error,{sampled_at},{type(exc).__name__},"
                        f"{str(exc).replace(',', ';')}\n"
                    )
                    stream.flush()
                self._stop.wait(self.interval_s)

    @staticmethod
    def _mean(values: Iterable[float]) -> float:
        values = list(values)
        return sum(values) / len(values) if values else 0.0

    def summary(self) -> Dict[str, Any]:
        per_gpu = {}
        for gpu_id in self.gpu_ids:
            rows = [row for row in self.samples if row["gpu"] == gpu_id]
            active = [row for row in rows if row["utilization_pct"] > 0.0]
            per_gpu[str(gpu_id)] = {
                "samples": len(rows),
                "mean_power_w": round(self._mean(
                    row["power_w"] for row in rows
                ), 3),
                "active_mean_power_w": round(self._mean(
                    row["power_w"] for row in active
                ), 3),
                "max_power_w": round(max(
                    (row["power_w"] for row in rows), default=0.0,
                ), 3),
                "mean_utilization_pct": round(self._mean(
                    row["utilization_pct"] for row in rows
                ), 3),
                "active_mean_utilization_pct": round(self._mean(
                    row["utilization_pct"] for row in active
                ), 3),
                "peak_memory_used_mib": round(max(
                    (row["memory_used_mib"] for row in rows), default=0.0,
                ), 3),
            }
        sample_times = sorted(set(
            row["monotonic_s"] for row in self.samples
        ))
        total_power = [
            sum(
                row["power_w"] for row in self.samples
                if row["monotonic_s"] == sample_time
            )
            for sample_time in sample_times
        ]
        mean_total_power = self._mean(total_power)
        duration = (
            sample_times[-1] - sample_times[0]
            if len(sample_times) >= 2 else 0.0
        )
        return {
            "gpu_ids": list(self.gpu_ids),
            "gpu3_used": 3 in self.gpu_ids,
            "interval_seconds": self.interval_s,
            "duration_seconds": round(duration, 3),
            "per_gpu": per_gpu,
            "aggregate_mean_power_w": round(mean_total_power, 3),
            "aggregate_peak_power_w": round(max(total_power, default=0.0), 3),
            "estimated_energy_wh": round(
                mean_total_power * duration / 3600.0, 4,
            ),
        }


def _worker_main(
    worker_id: int,
    socket_path: str,
    task_queue,
    result_queue,
    worker_config: Dict[str, Any],
) -> None:
    # The episode process performs only CPU work and RPC.  Hiding CUDA here is
    # an additional guarantee that it cannot accidentally initialize a GPU.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    # NumPy/OpenCV/TensorFlow otherwise each discover all 48 host cores in
    # every spawned process.  Six workers then create hundreds of runnable
    # threads and make the CPU-only geometry/render tail several times slower.
    # Give each worker a disjoint CPU partition and a smaller inner thread
    # pool, leaving capacity for RPC services and the parent monitor.
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = str(worker_config["library_threads"])
    os.environ["TF_NUM_INTRAOP_THREADS"] = str(
        min(4, int(worker_config["library_threads"]))
    )
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    total_workers = max(1, int(worker_config["workers"]))
    try:
        available_cpus = sorted(os.sched_getaffinity(0))
        base, remainder = divmod(len(available_cpus), total_workers)
        start = worker_id * base + min(worker_id, remainder)
        stop = start + base + (1 if worker_id < remainder else 0)
        assigned_cpus = available_cpus[start:stop]
        if assigned_cpus:
            os.sched_setaffinity(0, set(assigned_cpus))
    except (AttributeError, OSError):
        assigned_cpus = []

    import cv2
    cv2.setNumThreads(min(2, int(worker_config["library_threads"])))
    from argparse import Namespace
    from annotator.pipeline.scene_graph.temporal_object_graph import (
        validate_scene_graph_v3,
    )
    from annotator.visualization.scene_graph import run_episode

    args = Namespace(
        output_dir=worker_config["output_dir"],
        camera=worker_config["camera"],
        max_frames=worker_config["max_frames"],
        grounded_sam2_socket=socket_path,
        segmentation_backend=worker_config["segmentation_backend"],
        sam31_socket=worker_config["sam31_sockets"][
            worker_id % len(worker_config["sam31_sockets"])
        ],
        object_mask_mode=worker_config["object_mask_mode"],
        intrinsics_profile=worker_config["intrinsics_profile"],
        objects=worker_config.get("objects"),
        object_list=worker_config["object_list"],
        fps=worker_config["fps"],
        alpha=worker_config["alpha"],
        upscale=worker_config["upscale"],
    )
    while True:
        task = task_queue.get()
        if task is None:
            return
        episode, attempt = task
        result_queue.put({
            "event": "started",
            "worker": worker_id,
            "socket": socket_path,
            "sam31_socket": args.sam31_socket,
            "episode": episode,
            "attempt": attempt,
            "cpu_affinity": assigned_cpus,
            "library_thread_budget": int(worker_config["library_threads"]),
        })
        started = time.perf_counter()
        try:
            run_episode(episode, args)
            graph_path = (
                Path(args.output_dir) / f"ep{episode:03d}" /
                "scene_graph_v3.json"
            )
            graph = json.loads(graph_path.read_text(encoding="utf-8"))
            violations = validate_scene_graph_v3(
                graph, expected_frames=graph.get("n_frames"),
                require_metric=True,
                allow_rejection=True,
            )
            if violations:
                raise RuntimeError(
                    "invalid scene graph: " + ",".join(violations)
                )
            mask_video = graph_path.parent / "hybrid_scene_graph_mask.mp4"
            if not mask_video.exists() or mask_video.stat().st_size == 0:
                raise RuntimeError("mask scene graph video was not generated")
            production_eligible, production_exclusion_code = (
                _production_eligibility(graph)
            )
            annotation_status = graph.get("annotation_status") or {}
            result_queue.put({
                "event": "finished",
                "status": "complete",
                "annotation_success": graph.get("success") is True,
                "annotation_outcome": (
                    "successful"
                    if graph.get("success") is True else "rejected"
                ),
                "annotation_failure_code": annotation_status.get(
                    "failure_code"
                ),
                "production_eligible": production_eligible,
                "production_exclusion_code": production_exclusion_code,
                "worker": worker_id,
                "socket": socket_path,
                "sam31_socket": args.sam31_socket,
                "episode": episode,
                "attempt": attempt,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "graph_mode": graph.get("graph_mode"),
                "nodes": len(graph.get("instances") or graph.get("nodes") or ()),
                "static_edges": len(graph.get("static_edges") or ()),
                "dynamic_edges": len(graph.get("dynamic_edges") or ()),
                "occlusion_edges": len(graph.get("occlusion_edges") or ()),
            })
        except Exception as exc:
            result_queue.put({
                "event": "finished",
                "status": "failed",
                "worker": worker_id,
                "socket": socket_path,
                "episode": episode,
                "attempt": attempt,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })


def _zip_directory(directory: Path) -> Dict[str, Any]:
    zip_path = directory.parent / f"{directory.name}.zip"
    started = time.perf_counter()
    with zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_DEFLATED,
        compresslevel=6, allowZip64=True,
    ) as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=str(
                    Path(directory.name) / path.relative_to(directory)
                ))
    digest = hashlib.sha256()
    with zip_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(zip_path.resolve()),
        "size_bytes": zip_path.stat().st_size,
        "sha256": digest.hexdigest(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Dynamic multi-GPU Scene Graph visualization runner",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=49)
    parser.add_argument(
        "--episodes",
        default=None,
        help="Explicit comma-separated episode subset; overrides start/end.",
    )
    parser.add_argument(
        "--run-label",
        default=None,
        help="Suffix for manifest/power files, useful for targeted reruns.",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--worker-library-threads",
        type=int,
        default=0,
        help="Per-worker BLAS/OpenMP threads; 0 chooses from CPU affinity.",
    )
    parser.add_argument(
        "--sockets", default=",".join(DEFAULT_SOCKETS),
        help="Comma-separated Grounded-SAM2 sockets, one per --gpu-ids lane",
    )
    parser.add_argument(
        "--gpu-ids", default=",".join(str(value) for value in DEFAULT_GPU_IDS),
        help="Comma-separated physical GPU IDs matching --sockets order",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--camera", default="image_0")
    parser.add_argument("--max-frames", type=int, default=1000)
    parser.add_argument("--object-list", default=DEFAULT_OBJECT_LIST)
    parser.add_argument("--objects", default=None)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.30)
    parser.add_argument("--upscale", type=int, default=3)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--monitor-interval", type=float, default=0.5)
    parser.add_argument(
        "--segmentation-backend",
        choices=("grounded_sam2", "sam3.1"),
        default="sam3.1",
    )
    parser.add_argument("--sam31-socket", default="/tmp/sam3.1.sock")
    parser.add_argument(
        "--sam31-sockets",
        default=None,
        help=(
            "Optional comma-separated SAM3.1 sockets. Use one replica per "
            "--gpu-ids lane; otherwise "
            "--sam31-socket is shared."
        ),
    )
    parser.add_argument(
        "--object-mask-mode",
        choices=("keyframe_propagation", "sam31_every_frame"),
        default="keyframe_propagation",
    )
    parser.add_argument(
        "--intrinsics-profile",
        choices=("legacy_d435", "c920_proxy"),
        default="legacy_d435",
        help="Explicit Bridge camera-K profile; production defaults to legacy.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-service-preflight", action="store_true")
    parser.add_argument("--no-zip", action="store_true")
    args = parser.parse_args(argv)
    sockets = tuple(
        value.strip() for value in args.sockets.split(",") if value.strip()
    )
    try:
        gpu_ids = tuple(
            int(value.strip()) for value in args.gpu_ids.split(",")
            if value.strip()
        )
    except ValueError:
        parser.error("--gpu-ids must be comma-separated integers")
    sam31_sockets = tuple(
        value.strip()
        for value in (
            args.sam31_sockets.split(",")
            if args.sam31_sockets else (args.sam31_socket,)
        )
        if value.strip()
    )
    try:
        episodes = _resolve_episodes(args.start, args.end, args.episodes)
    except ValueError as exc:
        parser.error(str(exc))
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.worker_library_threads < 0:
        parser.error("--worker-library-threads must be >= 0")
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        parser.error("--gpu-ids must contain unique non-negative GPU IDs")
    if min(gpu_ids) < 0:
        parser.error("--gpu-ids must contain unique non-negative GPU IDs")
    if len(sockets) != len(gpu_ids):
        parser.error("--sockets must contain exactly one socket per --gpu-ids lane")
    if len(sam31_sockets) not in {1, len(gpu_ids)}:
        parser.error(
            "--sam31-sockets must contain either one shared socket or one "
            "socket per --gpu-ids lane"
        )
    if (
        args.object_mask_mode == "sam31_every_frame"
        and args.segmentation_backend != "sam3.1"
    ):
        parser.error("sam31_every_frame requires --segmentation-backend sam3.1")
    if (
        args.object_mask_mode == "sam31_every_frame"
        and len(gpu_ids) > 1
        and len(sam31_sockets) != len(gpu_ids)
    ):
        parser.error(
            "multi-GPU sam31_every_frame requires one SAM3.1 socket per "
            "physical GPU lane"
        )
    if args.retries < 0:
        parser.error("--retries must be >= 0")
    run_label = str(args.run_label or "").strip()
    if run_label and not all(
        character.isalnum() or character in {"-", "_"}
        for character in run_label
    ):
        parser.error("--run-label accepts only letters, digits, '-' and '_'")
    artifact_suffix = f"_{run_label}" if run_label else ""
    available_cpu_count = len(os.sched_getaffinity(0))
    library_threads = int(args.worker_library_threads) or max(
        2,
        min(
            WORKER_LIBRARY_THREADS,
            max(1, available_cpu_count - 8) // args.workers,
        ),
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / f"run_manifest{artifact_suffix}.json"
    started_wall = time.time()
    skipped = [
        episode for episode in episodes
        if not args.overwrite and _valid_episode(output_dir, episode)
    ]
    skipped_outcomes = {
        episode: _episode_outcome(output_dir, episode)
        for episode in skipped
    }
    skipped_eligibility = {
        episode: _episode_production_eligibility(output_dir, episode)
        for episode in skipped
    }
    pending = [episode for episode in episodes if episode not in skipped]
    service_health = (
        {"skipped": True}
        if args.skip_service_preflight
        else _probe_services(
            sockets,
            gpu_ids=gpu_ids,
            fail_fast=True,
            segmentation_backend=args.segmentation_backend,
            sam31_sockets=sam31_sockets,
        )
    )
    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "pipeline": "scene_graph_visualization_3gpu",
        "status": "running",
        "episode_range": [min(episodes), max(episodes)],
        "explicit_episode_selection": bool(args.episodes),
        "run_label": run_label or None,
        "episodes": episodes,
        "output_directory": str(output_dir),
        "started_at": datetime.now().astimezone().isoformat(),
        "updated_at": None,
        "workers": args.workers,
        "dynamic_shared_queue": True,
        "worker_socket_policy": "round-robin workers over service replicas",
        "worker_cpu_policy": "disjoint host CPU partitions",
        "worker_library_threads": library_threads,
        "gpu_ids": list(gpu_ids),
        "gpu3_used": 3 in gpu_ids,
        "sockets": list(sockets),
        "segmentation_backend": args.segmentation_backend,
        "object_mask_mode": args.object_mask_mode,
        "intrinsics_profile": args.intrinsics_profile,
        "metric_only": True,
        "image_space_fallback_allowed": False,
        "sam31_socket": sam31_sockets[0],
        "sam31_sockets": list(sam31_sockets),
        "service_health": service_health,
        "completed": [],
        "successful": sorted(
            episode for episode, outcome in skipped_outcomes.items()
            if outcome == "successful"
        ),
        "rejected": sorted(
            episode for episode, outcome in skipped_outcomes.items()
            if outcome == "rejected"
        ),
        "ineligible": sorted(
            episode for episode, (eligible, _code)
            in skipped_eligibility.items() if not eligible
        ),
        "eligible_rejected": sorted(
            episode for episode, outcome in skipped_outcomes.items()
            if outcome == "rejected" and skipped_eligibility[episode][0]
        ),
        "skipped": skipped,
        "failed": {},
        "episode_results": {},
    }
    _atomic_json(manifest_path, manifest)

    gpu_label = "gpu" + "-".join(str(value) for value in gpu_ids)
    monitor = _PowerMonitor(
        output_dir / f"gpu_power_{gpu_label}{artifact_suffix}.csv",
        args.monitor_interval,
        gpu_ids,
    )
    monitor.start()
    context = mp.get_context("spawn")
    task_queue = context.Queue()
    result_queue = context.Queue()
    worker_config = {
        "output_dir": str(output_dir),
        "camera": args.camera,
        "max_frames": args.max_frames,
        "object_list": args.object_list,
        "objects": args.objects,
        "fps": args.fps,
        "alpha": args.alpha,
        "upscale": args.upscale,
        "workers": args.workers,
        "library_threads": library_threads,
        "segmentation_backend": args.segmentation_backend,
        "sam31_sockets": list(sam31_sockets),
        "object_mask_mode": args.object_mask_mode,
        "intrinsics_profile": args.intrinsics_profile,
    }
    for episode in pending:
        task_queue.put((episode, 0))
    processes = []
    for worker_id in range(args.workers):
        socket_path = sockets[worker_id % len(sockets)]
        process = context.Process(
            target=_worker_main,
            args=(
                worker_id, socket_path, task_queue, result_queue,
                worker_config,
            ),
            name=f"scene-graph-worker-{worker_id}",
        )
        process.start()
        processes.append(process)

    outstanding = len(pending)
    active: Dict[int, Dict[str, Any]] = {}
    try:
        while outstanding:
            try:
                event = result_queue.get(timeout=5)
            except queue.Empty:
                dead = [
                    process for process in processes
                    if not process.is_alive() and process.exitcode not in (None, 0)
                ]
                for process in dead:
                    worker_id = int(process.name.rsplit("-", 1)[-1])
                    task = active.pop(worker_id, None)
                    if task is None:
                        continue
                    episode = int(task["episode"])
                    attempt = int(task["attempt"]) + 1
                    if attempt <= args.retries:
                        task_queue.put((episode, attempt))
                    else:
                        manifest["failed"][str(episode)] = (
                            f"worker exited with code {process.exitcode}"
                        )
                        outstanding -= 1
                if all(not process.is_alive() for process in processes) and outstanding:
                    raise RuntimeError("all visualization workers exited")
                continue
            worker_id = int(event["worker"])
            episode = int(event["episode"])
            if event["event"] == "started":
                active[worker_id] = event
                continue
            active.pop(worker_id, None)
            if event["status"] == "complete":
                manifest["completed"].append(episode)
                manifest["completed"] = sorted(set(manifest["completed"]))
                outcome_key = (
                    "successful"
                    if event.get("annotation_success") else "rejected"
                )
                opposite_key = (
                    "rejected" if outcome_key == "successful" else "successful"
                )
                manifest[outcome_key].append(episode)
                manifest[outcome_key] = sorted(set(manifest[outcome_key]))
                manifest[opposite_key] = [
                    value for value in manifest[opposite_key]
                    if value != episode
                ]
                production_eligible = bool(event.get(
                    "production_eligible", True,
                ))
                if production_eligible:
                    manifest["ineligible"] = [
                        value for value in manifest["ineligible"]
                        if value != episode
                    ]
                    if outcome_key == "rejected":
                        manifest["eligible_rejected"].append(episode)
                        manifest["eligible_rejected"] = sorted(set(
                            manifest["eligible_rejected"]
                        ))
                    else:
                        manifest["eligible_rejected"] = [
                            value for value in manifest["eligible_rejected"]
                            if value != episode
                        ]
                else:
                    manifest["ineligible"].append(episode)
                    manifest["ineligible"] = sorted(set(
                        manifest["ineligible"]
                    ))
                    manifest["eligible_rejected"] = [
                        value for value in manifest["eligible_rejected"]
                        if value != episode
                    ]
                manifest["failed"].pop(str(episode), None)
                manifest["episode_results"][str(episode)] = event
                outstanding -= 1
                print(
                    f"[{len(manifest['completed']) + len(skipped)}/{len(episodes)}] "
                    f"ep{episode:03d} {event['annotation_outcome']} "
                    f"in {event['elapsed_seconds']:.1f}s "
                    f"on worker {worker_id} ({event['socket']})",
                    flush=True,
                )
            elif int(event["attempt"]) < args.retries:
                task_queue.put((episode, int(event["attempt"]) + 1))
                manifest["episode_results"][str(episode)] = event
            else:
                manifest["failed"][str(episode)] = event["error"]
                manifest["episode_results"][str(episode)] = event
                outstanding -= 1
            manifest["updated_at"] = datetime.now().astimezone().isoformat()
            manifest["elapsed_seconds"] = round(time.time() - started_wall, 3)
            _atomic_json(manifest_path, manifest)
    finally:
        for _ in processes:
            task_queue.put(None)
        for process in processes:
            process.join(timeout=15)
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        manifest["gpu_power"] = monitor.stop()

    manifest["service_health_postflight"] = (
        {"skipped": True}
        if args.skip_service_preflight
        else _probe_services(
            sockets,
            gpu_ids=gpu_ids,
            fail_fast=False,
            segmentation_backend=args.segmentation_backend,
            sam31_sockets=sam31_sockets,
        )
    )
    manifest["service_stable"] = not bool(
        manifest["service_health_postflight"].get("failures")
    )
    manifest["elapsed_seconds"] = round(time.time() - started_wall, 3)
    manifest["throughput_episodes_per_second"] = round(
        len(pending) / max(manifest["elapsed_seconds"], 1e-9), 6,
    )
    manifest["annotation_success_count"] = len(manifest["successful"])
    manifest["annotation_rejection_count"] = len(manifest["rejected"])
    manifest["production_ineligible_count"] = len(manifest["ineligible"])
    manifest["production_eligible_count"] = (
        len(manifest["successful"]) + len(manifest["eligible_rejected"])
    )
    manifest["eligible_annotation_rejection_count"] = len(
        manifest["eligible_rejected"]
    )
    manifest["eligible_annotation_success_rate"] = round(
        len(manifest["successful"])
        / max(manifest["production_eligible_count"], 1),
        6,
    )
    manifest["status"] = (
        "complete"
        if not manifest["failed"] and manifest["service_stable"]
        else "partial"
    )
    manifest["updated_at"] = datetime.now().astimezone().isoformat()
    _atomic_json(manifest_path, manifest)
    if not args.no_zip:
        manifest["zip"] = _zip_directory(output_dir)
        _atomic_json(manifest_path, manifest)
    print(f"Output: {output_dir}", flush=True)
    if manifest.get("zip"):
        print(f"ZIP: {manifest['zip']['path']}", flush=True)
    return 1 if manifest["failed"] or not manifest["service_stable"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
