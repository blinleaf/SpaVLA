"""Memory-aware single-GPU inference scheduling.

The project runs several model services in separate Python environments.  A
normal connection pool cannot see that those services share one CUDA device,
so allowing one connection per service can still overlap four activation
peaks.  This module provides the process-local arbiter used by production
clients: model weights stay resident, while GPU work is admitted and batched
through one queue.

The scheduler deliberately accepts synchronous handlers.  Existing service
clients are synchronous, and running them in the scheduler worker keeps the
integration small while callers may submit work from any number of CPU
threads.  Handlers receive a list of payloads and must return one result per
payload.
"""

from __future__ import annotations

import ctypes
import heapq
import logging
import math
import subprocess
import threading
import time
from concurrent.futures import Future
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

GIB = 1024 ** 3
Handler = Callable[[List[Any]], List[Any]]
TrimCallback = Callable[[], None]


@dataclass(frozen=True)
class SchedulerConfig:
    """Runtime policy for one physical-GPU inference lane."""

    gpu_index: int = 0
    lane_name: str = "single_gpu"
    memory_limit_bytes: int = 40 * GIB
    memory_reserve_bytes: int = 6 * GIB
    batch_wait_ms: float = 8.0
    handoff_wait_ms: float = 15.0
    max_wait_ms: float = 50.0
    max_queue_size: int = 256
    queue_put_timeout_s: float = 30.0
    oom_retries: int = 1
    memory_poll_ms: float = 10.0
    memory_wait_timeout_s: float = 30.0


@dataclass(frozen=True)
class MemorySnapshot:
    total_bytes: int
    used_bytes: int
    free_bytes: int
    timestamp: float


class _CtypesNvmlMemoryReader:
    """Minimal NVML binding used when the Python package is unavailable.

    The annotation environment intentionally stays small and historically did
    not install ``pynvml``.  Falling back to a fresh ``nvidia-smi`` process for
    every pre/post-dispatch sample added tens of milliseconds between all GPU
    batches.  The driver NVML ABI is already present whenever CUDA is usable,
    so binding the three stable functions needed here keeps the fast path
    dependency-free.
    """

    class _Memory(ctypes.Structure):
        _fields_ = [
            ("total", ctypes.c_ulonglong),
            ("free", ctypes.c_ulonglong),
            ("used", ctypes.c_ulonglong),
        ]

    def __init__(self, gpu_index: int):
        self._library = ctypes.CDLL("libnvidia-ml.so.1")
        self._init = (
            getattr(self._library, "nvmlInit_v2", None)
            or getattr(self._library, "nvmlInit")
        )
        self._init.argtypes = []
        self._init.restype = ctypes.c_int
        self._get_handle = (
            getattr(self._library, "nvmlDeviceGetHandleByIndex_v2", None)
            or getattr(self._library, "nvmlDeviceGetHandleByIndex")
        )
        self._get_handle.argtypes = [
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._get_handle.restype = ctypes.c_int
        self._get_memory = self._library.nvmlDeviceGetMemoryInfo
        self._get_memory.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(self._Memory),
        ]
        self._get_memory.restype = ctypes.c_int

        self._check(self._init(), "nvmlInit_v2")
        handle = ctypes.c_void_p()
        self._check(
            self._get_handle(int(gpu_index), ctypes.byref(handle)),
            "nvmlDeviceGetHandleByIndex_v2",
        )
        self._handle = handle

    @staticmethod
    def _check(status: int, operation: str) -> None:
        if int(status) != 0:
            raise RuntimeError(f"{operation} failed with NVML status {status}")

    def snapshot(self) -> MemorySnapshot:
        info = self._Memory()
        self._check(
            self._get_memory(self._handle, ctypes.byref(info)),
            "nvmlDeviceGetMemoryInfo",
        )
        return MemorySnapshot(
            total_bytes=int(info.total),
            used_bytes=int(info.used),
            free_bytes=int(info.free),
            timestamp=time.monotonic(),
        )


class NvmlMemoryMonitor:
    """Read aggregate memory for all processes using one physical GPU."""

    def __init__(self, gpu_index: int = 0):
        self.gpu_index = int(gpu_index)
        self._handle = None
        self._pynvml = None
        self._ctypes_reader = None
        self.backend = "unavailable"
        try:
            import pynvml

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            self.backend = "pynvml"
        except Exception as package_exc:  # pragma: no cover - host dependent
            try:
                self._ctypes_reader = _CtypesNvmlMemoryReader(self.gpu_index)
                self.backend = "ctypes_nvml"
                logger.info(
                    "pynvml unavailable (%s); using direct NVML driver ABI",
                    package_exc,
                )
            except Exception as driver_exc:
                self.backend = "nvidia_smi"
                logger.warning(
                    "Python and driver NVML bindings unavailable (%s; %s); "
                    "using slow nvidia-smi fallback",
                    package_exc,
                    driver_exc,
                )

    @property
    def available(self) -> bool:
        return self._handle is not None or self._ctypes_reader is not None

    def snapshot(self) -> Optional[MemorySnapshot]:
        if self._handle is not None:
            info = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            return MemorySnapshot(
                total_bytes=int(info.total),
                used_bytes=int(info.used),
                free_bytes=int(info.free),
                timestamp=time.monotonic(),
            )
        if self._ctypes_reader is not None:
            try:
                return self._ctypes_reader.snapshot()
            except Exception as exc:  # pragma: no cover - driver failure
                logger.warning("direct NVML memory query failed: %s", exc)
                self._ctypes_reader = None
                self.backend = "nvidia_smi"
        # The annotator environment may not install pynvml even though the
        # NVIDIA driver tools are present.  Keep admission control active via
        # the stable nvidia-smi CSV interface.
        try:
            completed = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_index}",
                    "--query-gpu=memory.total,memory.used,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=2,
            )
            values = [
                int(value.strip())
                for value in completed.stdout.strip().split(",")
            ]
            if len(values) != 3:
                return None
            mib = 1024 ** 2
            return MemorySnapshot(
                total_bytes=values[0] * mib,
                used_bytes=values[1] * mib,
                free_bytes=values[2] * mib,
                timestamp=time.monotonic(),
            )
        except Exception as exc:  # pragma: no cover - host tool availability
            logger.warning("nvidia-smi monitoring unavailable: %s", exc)
            return None


@dataclass(frozen=True)
class TaskKey:
    service: str
    operation: str
    batch_key: str = "default"


@dataclass
class TaskTelemetry:
    service: str
    operation: str
    batch_key: str
    queue_wait_s: float
    batch_size: int
    batch_collect_s: float
    admission_s: float
    execution_s: float
    memory_after_sample_s: float
    dispatch_gap_s: float
    memory_before_bytes: Optional[int]
    memory_after_bytes: Optional[int]
    retries: int
    submitted_at: float
    started_at: float
    finished_at: float


@dataclass(order=True)
class _QueuedTask:
    sort_key: Tuple[int, int] = field(init=False, repr=False)
    priority: int = field(compare=False)
    sequence: int = field(compare=False)
    key: TaskKey = field(compare=False)
    payload: Any = field(compare=False)
    estimated_peak_delta_bytes: int = field(compare=False)
    max_batch_size: int = field(compare=False)
    submitted_at: float = field(compare=False)
    future: Future = field(compare=False)

    def __post_init__(self) -> None:
        self.sort_key = (int(self.priority), int(self.sequence))


def _is_cuda_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return "out of memory" in text and ("cuda" in text or "gpu" in text)


class SingleGpuInferenceScheduler:
    """Priority queue, dynamic micro-batching, and aggregate memory admission."""

    def __init__(
        self,
        config: Optional[SchedulerConfig] = None,
        *,
        memory_monitor: Optional[Any] = None,
    ):
        self.config = config or SchedulerConfig()
        self.memory_monitor = memory_monitor or NvmlMemoryMonitor(
            self.config.gpu_index,
        )
        self._handlers: Dict[TaskKey, Handler] = {}
        self._trimmers: Dict[str, TrimCallback] = {}
        self._queue: List[_QueuedTask] = []
        self._condition = threading.Condition()
        self._sequence = 0
        self._worker: Optional[threading.Thread] = None
        self._stopping = False
        self._last_dispatch_finished = time.monotonic()
        self._telemetry: List[TaskTelemetry] = []
        self._telemetry_lock = threading.Lock()

    def register_handler(
        self,
        service: str,
        operation: str,
        handler: Handler,
        *,
        batch_key: str = "default",
    ) -> None:
        key = TaskKey(service, operation, batch_key)
        if key in self._handlers:
            raise ValueError(f"handler already registered for {key}")
        self._handlers[key] = handler

    def register_trimmer(self, service: str, callback: TrimCallback) -> None:
        self._trimmers[str(service)] = callback

    def start(self) -> None:
        with self._condition:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stopping = False
            self._worker = threading.Thread(
                target=self._run,
                name=(
                    "single-gpu-inference-scheduler"
                    if self.config.lane_name == "single_gpu"
                    else f"{self.config.lane_name}-inference-scheduler"
                ),
                daemon=True,
            )
            self._worker.start()

    def stop(self, *, wait: bool = True) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
            worker = self._worker
        if wait and worker is not None:
            worker.join()

    def submit_future(
        self,
        service: str,
        operation: str,
        payload: Any,
        *,
        batch_key: str = "default",
        priority: int = 10,
        estimated_peak_delta_bytes: int = 0,
        max_batch_size: int = 1,
    ) -> Future:
        key = TaskKey(str(service), str(operation), str(batch_key))
        if key not in self._handlers:
            raise KeyError(f"no handler registered for {key}")
        self.start()
        future: Future = Future()
        with self._condition:
            deadline = time.monotonic() + self.config.queue_put_timeout_s
            while len(self._queue) >= self.config.max_queue_size:
                if self._stopping:
                    raise RuntimeError("single GPU inference scheduler stopping")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        "single GPU inference queue stayed full for "
                        f"{self.config.queue_put_timeout_s:.1f}s "
                        f"(limit={self.config.max_queue_size})"
                    )
                self._condition.wait(timeout=remaining)
            self._sequence += 1
            task = _QueuedTask(
                priority=int(priority),
                sequence=self._sequence,
                key=key,
                payload=payload,
                estimated_peak_delta_bytes=max(
                    0, int(estimated_peak_delta_bytes),
                ),
                max_batch_size=max(1, int(max_batch_size)),
                submitted_at=time.monotonic(),
                future=future,
            )
            heapq.heappush(self._queue, task)
            self._condition.notify()
        return future

    def submit(self, *args, timeout: Optional[float] = None, **kwargs) -> Any:
        return self.submit_future(*args, **kwargs).result(timeout=timeout)

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._queue and not self._stopping:
                    self._condition.wait()
                if self._stopping and not self._queue:
                    return
                first = heapq.heappop(self._queue)
                self._condition.notify_all()

            collect_started = time.monotonic()
            batch = self._collect_batch(first)
            self._execute_batch(
                batch,
                batch_collect_s=time.monotonic() - collect_started,
            )

    def _collect_batch(self, first: _QueuedTask) -> List[_QueuedTask]:
        limit = first.max_batch_size
        if limit <= 1:
            return [first]
        now = time.monotonic()
        age_deadline = (
            first.submitted_at + self.config.max_wait_ms / 1000.0
        )
        if age_deadline > now:
            deadline = min(
                age_deadline,
                now + self.config.batch_wait_ms / 1000.0,
            )
        else:
            # A task can age while another cohort is executing.  The handler
            # resolves that cohort's futures immediately before this worker
            # loops, so give the awakened producer threads a short explicit
            # handoff window to enqueue their next requests.  This replaces
            # the accidental scheduling delay formerly caused by spawning
            # nvidia-smi after every batch.
            deadline = now + self.config.handoff_wait_ms / 1000.0
        batch = [first]
        while len(batch) < limit:
            with self._condition:
                compatible = self._take_compatible(first.key, limit - len(batch))
                batch.extend(compatible)
                if len(batch) >= limit:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(timeout=remaining)
        return batch

    def _take_compatible(
        self, key: TaskKey, count: int,
    ) -> List[_QueuedTask]:
        if count <= 0:
            return []
        selected: List[_QueuedTask] = []
        retained: List[_QueuedTask] = []
        while self._queue:
            item = heapq.heappop(self._queue)
            if (
                item.key == key
                and len(selected) < count
                and not item.future.cancelled()
            ):
                selected.append(item)
            else:
                retained.append(item)
        for item in retained:
            heapq.heappush(self._queue, item)
        return selected

    def _effective_memory_limit(self, snapshot: MemorySnapshot) -> int:
        card_limit = snapshot.total_bytes - self.config.memory_reserve_bytes
        return max(0, min(self.config.memory_limit_bytes, card_limit))

    def _trim_idle_services(self) -> None:
        for service, callback in self._trimmers.items():
            try:
                callback()
            except Exception as exc:
                logger.warning("cache trim failed for %s: %s", service, exc)

    def trim_caches(self) -> None:
        """Release service activation caches while keeping weights resident."""
        self._trim_idle_services()

    def _admit(self, estimated_delta: int) -> Optional[MemorySnapshot]:
        snapshot = self.memory_monitor.snapshot()
        if snapshot is None:
            return None
        limit = self._effective_memory_limit(snapshot)
        if snapshot.used_bytes + estimated_delta <= limit:
            return snapshot

        self._trim_idle_services()
        deadline = time.monotonic() + self.config.memory_wait_timeout_s
        while time.monotonic() < deadline:
            time.sleep(self.config.memory_poll_ms / 1000.0)
            snapshot = self.memory_monitor.snapshot()
            if snapshot is None:
                return None
            limit = self._effective_memory_limit(snapshot)
            if snapshot.used_bytes + estimated_delta <= limit:
                return snapshot
        raise MemoryError(
            "GPU memory admission timeout: "
            f"used={snapshot.used_bytes / GIB:.2f}GiB "
            f"delta={estimated_delta / GIB:.2f}GiB "
            f"limit={limit / GIB:.2f}GiB"
        )

    def _execute_batch(
        self,
        batch: List[_QueuedTask],
        *,
        batch_collect_s: float = 0.0,
    ) -> None:
        batch = [task for task in batch if not task.future.cancelled()]
        if not batch:
            return
        estimated_delta = max(
            task.estimated_peak_delta_bytes for task in batch
        )
        admission_started = time.monotonic()
        try:
            before = self._admit(estimated_delta)
        except Exception as exc:
            for task in batch:
                task.future.set_exception(exc)
            return
        started = time.monotonic()
        admission_s = started - admission_started
        dispatch_gap = max(0.0, started - self._last_dispatch_finished)
        retries = 0
        try:
            results, retries = self._call_with_oom_recovery(batch)
            if len(results) != len(batch):
                raise RuntimeError(
                    f"handler returned {len(results)} results for "
                    f"{len(batch)} tasks"
                )
            for task, result in zip(batch, results):
                if not task.future.cancelled():
                    task.future.set_result(result)
        except Exception as exc:
            for task in batch:
                if not task.future.cancelled():
                    task.future.set_exception(exc)
        finally:
            finished = time.monotonic()
            self._last_dispatch_finished = finished
            memory_after_started = time.monotonic()
            try:
                after = self.memory_monitor.snapshot()
            except Exception as exc:
                # Telemetry is best effort.  A monitor failure after successful
                # inference must not terminate the only scheduler worker.
                logger.warning("post-dispatch memory sample failed: %s", exc)
                after = None
            memory_after_sample_s = time.monotonic() - memory_after_started
            telemetry = TaskTelemetry(
                service=batch[0].key.service,
                operation=batch[0].key.operation,
                batch_key=batch[0].key.batch_key,
                queue_wait_s=max(
                    0.0, started - min(task.submitted_at for task in batch),
                ),
                batch_size=len(batch),
                batch_collect_s=max(0.0, float(batch_collect_s)),
                admission_s=max(0.0, admission_s),
                execution_s=finished - started,
                memory_after_sample_s=max(0.0, memory_after_sample_s),
                dispatch_gap_s=dispatch_gap,
                memory_before_bytes=(
                    before.used_bytes if before is not None else None
                ),
                memory_after_bytes=(
                    after.used_bytes if after is not None else None
                ),
                retries=retries,
                submitted_at=min(task.submitted_at for task in batch),
                started_at=started,
                finished_at=finished,
            )
            with self._telemetry_lock:
                self._telemetry.append(telemetry)

    def _call_with_oom_recovery(
        self, batch: List[_QueuedTask],
    ) -> Tuple[List[Any], int]:
        handler = self._handlers[batch[0].key]
        retries = 0
        while True:
            try:
                return handler([task.payload for task in batch]), retries
            except Exception as exc:
                if not _is_cuda_oom(exc) or retries >= self.config.oom_retries:
                    raise
                retries += 1
                logger.warning(
                    "CUDA OOM in %s/%s batch=%d; trimming and retrying",
                    batch[0].key.service,
                    batch[0].key.operation,
                    len(batch),
                )
                self._trim_idle_services()
                if len(batch) > 1:
                    midpoint = int(math.ceil(len(batch) / 2.0))
                    left, left_retries = self._call_with_oom_recovery(
                        batch[:midpoint],
                    )
                    right, right_retries = self._call_with_oom_recovery(
                        batch[midpoint:],
                    )
                    return left + right, retries + left_retries + right_retries

    def telemetry(self) -> List[Dict[str, Any]]:
        with self._telemetry_lock:
            return [asdict(item) for item in self._telemetry]

    def stats(self) -> Dict[str, Any]:
        rows = self.telemetry()
        if not rows:
            return {
                "lane_name": self.config.lane_name,
                "gpu_index": self.config.gpu_index,
                "batches": 0,
                "tasks": 0,
                "queue_depth": len(self._queue),
                "memory_monitor_backend": getattr(
                    self.memory_monitor,
                    "backend",
                    type(self.memory_monitor).__name__,
                ),
            }

        def percentile(values: Iterable[float], quantile: float) -> float:
            ordered = sorted(float(value) for value in values)
            index = min(
                len(ordered) - 1,
                max(0, int(math.ceil(quantile * len(ordered))) - 1),
            )
            return ordered[index]

        observed_memory = [
            value
            for row in rows
            for value in (
                row["memory_before_bytes"],
                row["memory_after_bytes"],
            )
            if value is not None
        ]
        return {
            "lane_name": self.config.lane_name,
            "gpu_index": self.config.gpu_index,
            "batches": len(rows),
            "tasks": sum(row["batch_size"] for row in rows),
            "queue_depth": len(self._queue),
            "memory_monitor_backend": getattr(
                self.memory_monitor,
                "backend",
                type(self.memory_monitor).__name__,
            ),
            "batch_collect_total_s": sum(
                row["batch_collect_s"] for row in rows
            ),
            "admission_total_s": sum(row["admission_s"] for row in rows),
            "memory_after_sample_total_s": sum(
                row["memory_after_sample_s"] for row in rows
            ),
            "queue_wait_p95_s": percentile(
                (row["queue_wait_s"] for row in rows), 0.95,
            ),
            "dispatch_gap_p95_s": percentile(
                (row["dispatch_gap_s"] for row in rows), 0.95,
            ),
            "execution_total_s": sum(row["execution_s"] for row in rows),
            "oom_retries": sum(row["retries"] for row in rows),
            "gpu_peak_observed_gib": (
                max(observed_memory) / GIB if observed_memory else None
            ),
        }

    def __enter__(self) -> "SingleGpuInferenceScheduler":
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()
