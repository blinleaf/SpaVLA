"""Standard timestamped output runs for visualization commands."""

from __future__ import annotations

import json
import platform
import re
import socket
import subprocess
import traceback
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Callable, Optional, Sequence
from zoneinfo import ZoneInfo


DEFAULT_OUTPUT_ROOT = Path("outputs")
OUTPUT_TIMEZONE = ZoneInfo("Asia/Shanghai")
LATEST_POINTER_NAME = "0_latest_visualization"


def add_output_arguments(parser: ArgumentParser) -> None:
    """Add the common output arguments used by every visualization command."""
    parser.add_argument(
        "--output-root",
        type=str,
        default=str(DEFAULT_OUTPUT_ROOT),
        help=(
            "Root for timestamped runs (default: outputs). "
            "Ignored when --output-dir is given."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Exact run directory override; disables automatic timestamp nesting",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Task-name suffix override; the timestamp prefix is always retained",
    )


def _safe_name(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("._")
    if not result:
        raise ValueError(f"invalid empty run name derived from {value!r}")
    return result


def _json_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return str(value)


def _git_metadata() -> dict:
    repo_root = Path(__file__).resolve().parents[2]

    def _git(*arguments):
        result = subprocess.run(
            ["git", *arguments], cwd=repo_root, capture_output=True,
            text=True, timeout=5, check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("branch", "--show-current"),
        "dirty": bool(status) if status is not None else None,
    }


def _update_latest_pointer(directory: Path) -> Optional[Path]:
    """Atomically point the root's top-sorted shortcut at ``directory``."""
    pointer = directory.parent / LATEST_POINTER_NAME
    if pointer.exists() and not pointer.is_symlink():
        return None
    temporary = directory.parent / f".{LATEST_POINTER_NAME}.tmp"
    if temporary.exists() or temporary.is_symlink():
        temporary.unlink()
    temporary.symlink_to(directory.name, target_is_directory=True)
    temporary.replace(pointer)
    return pointer


@dataclass
class VisualizationOutputRun:
    """One timestamped run directory and its machine-readable manifest."""

    pipeline: str
    directory: Path
    run_id: str
    task_name: str
    created_at: datetime
    arguments: dict
    episodes: Sequence[int]
    standard_layout: bool
    latest_pointer: Optional[Path]
    runtime_metadata: dict
    _started_monotonic: float = field(default_factory=monotonic)
    _episode_results: list = field(default_factory=list)

    @classmethod
    def create(
        cls,
        pipeline: str,
        args: Namespace,
        episodes: Sequence[int],
        now: Optional[datetime] = None,
    ) -> "VisualizationOutputRun":
        created_at = now or datetime.now(OUTPUT_TIMEZONE)
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=OUTPUT_TIMEZONE)
        else:
            created_at = created_at.astimezone(OUTPUT_TIMEZONE)

        explicit_dir = getattr(args, "output_dir", None)
        requested_name = getattr(args, "run_name", None)
        task_name = _safe_name(requested_name or pipeline)
        if explicit_dir:
            directory = Path(explicit_dir).expanduser()
            run_id = directory.name
            standard_layout = False
        else:
            root = Path(getattr(args, "output_root", DEFAULT_OUTPUT_ROOT)).expanduser()
            timestamp = created_at.strftime("%Y%m%d_%H%M%S")
            run_id = f"{timestamp}_{task_name}"
            directory = root / run_id
            suffix = 2
            while directory.exists():
                directory = root / f"{run_id}_{suffix:02d}"
                suffix += 1
            run_id = directory.name
            standard_layout = True

        directory.mkdir(parents=True, exist_ok=True)
        latest_pointer = _update_latest_pointer(directory) if standard_layout else None
        run = cls(
            pipeline=pipeline,
            directory=directory,
            run_id=run_id,
            task_name=task_name,
            created_at=created_at,
            arguments={key: _json_value(value) for key, value in vars(args).items()},
            episodes=[int(episode) for episode in episodes],
            standard_layout=standard_layout,
            latest_pointer=latest_pointer,
            runtime_metadata={
                "hostname": socket.gethostname(),
                "python": platform.python_version(),
                "git": _git_metadata(),
            },
        )
        run._write_manifest(status="running")
        return run

    @property
    def manifest_path(self) -> Path:
        return self.directory / "manifest.json"

    def record_episode(
        self,
        episode: int,
        status: str,
        error: Optional[str] = None,
    ) -> None:
        result = {"episode": int(episode), "status": status}
        if error:
            result["error"] = error
        self._episode_results.append(result)
        self._write_manifest(status="running")

    def finalize(self, status: str) -> None:
        self._write_manifest(status=status)

    def _artifacts(self) -> list:
        artifacts = []
        for path in sorted(self.directory.rglob("*")):
            if not path.is_file() or path == self.manifest_path:
                continue
            artifacts.append({
                "path": str(path.relative_to(self.directory)),
                "size_bytes": int(path.stat().st_size),
                "type": path.suffix.lower().lstrip(".") or "file",
            })
        return artifacts

    def _write_manifest(self, status: str) -> None:
        updated_at = datetime.now(OUTPUT_TIMEZONE)
        manifest = {
            "schema_version": 1,
            "pipeline": self.pipeline,
            "task_name": self.task_name,
            "run_id": self.run_id,
            "status": status,
            "created_at": self.created_at.isoformat(timespec="seconds"),
            "updated_at": updated_at.isoformat(timespec="seconds"),
            "timezone": "Asia/Shanghai",
            "duration_seconds": round(monotonic() - self._started_monotonic, 3),
            "output_directory": str(self.directory),
            "standard_layout": self.standard_layout,
            "latest_pointer": (
                str(self.latest_pointer) if self.latest_pointer is not None else None
            ),
            "episodes": list(self.episodes),
            "episode_results": list(self._episode_results),
            "arguments": self.arguments,
            "runtime": self.runtime_metadata,
            "artifacts": self._artifacts(),
        }
        temporary_path = self.manifest_path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(self.manifest_path)


def execute_episode_batch(
    pipeline: str,
    args: Namespace,
    episodes: Sequence[int],
    run_episode: Callable[[int, Namespace], None],
) -> VisualizationOutputRun:
    """Execute an episode batch with consistent output and failure recording."""
    output_run = VisualizationOutputRun.create(pipeline, args, episodes)
    args.output_dir = str(output_run.directory)
    print(f"Output run: {output_run.directory}")

    failures = 0
    for episode in episodes:
        try:
            run_episode(episode, args)
            output_run.record_episode(episode, "complete")
        except Exception as exc:
            failures += 1
            output_run.record_episode(episode, "failed", str(exc))
            print(f"\n*** Episode {episode} FAILED: {exc}")
            traceback.print_exc()
            print()

    if failures == 0:
        status = "complete"
    elif failures == len(episodes):
        status = "failed"
    else:
        status = "partial"
    output_run.finalize(status)
    print(f"Manifest: {output_run.manifest_path}")
    return output_run
