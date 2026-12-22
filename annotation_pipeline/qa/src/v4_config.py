"""Per-run dataset configuration. No environment or module-global mutation."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


CAMERAS = {"bridge": "image_0", "fractal": "image", "droid": "left_view"}


class InputConfigError(ValueError):
    pass


@dataclass(frozen=True)
class DatasetPaths:
    dataset: str
    lerobot_root: Path
    scene_graph_root: Path
    camera: str
    scene_graph_layout: str = "auto"
    source_episode_map: Path | None = None
    camera_view_sides: Path | None = None

    def to_dict(self) -> dict[str, str]:
        result = {
            "lerobot_root": str(self.lerobot_root),
            "scene_graph_root": str(self.scene_graph_root),
            "camera": self.camera,
            "scene_graph_layout": self.scene_graph_layout,
        }
        if self.source_episode_map is not None:
            result["source_episode_map"] = str(self.source_episode_map)
        if self.camera_view_sides is not None:
            result["camera_view_sides"] = str(self.camera_view_sides)
        return result


@dataclass(frozen=True)
class InputConfig:
    path: Path
    sha256: str
    datasets: Mapping[str, DatasetPaths]

    def for_dataset(self, dataset: str) -> DatasetPaths:
        if dataset not in self.datasets:
            raise InputConfigError(f"dataset {dataset!r} is not configured in {self.path}")
        return self.datasets[dataset]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "datasets": {name: value.to_dict() for name, value in self.datasets.items()},
        }

    def for_record(self, dataset: str) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "dataset": self.for_dataset(dataset).to_dict(),
        }


def _path(value: Any, parent: Path, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise InputConfigError(f"{field} must be a non-empty local path")
    if "://" in value:
        raise InputConfigError(f"{field} must be a mounted local path, not a URI")
    expanded = os.path.expandvars(os.path.expanduser(value))
    if re.search(r"\$(?:\w+|\{[^}]+\})", expanded):
        raise InputConfigError(f"{field} contains an unset environment variable")
    path = Path(expanded)
    return (path if path.is_absolute() else parent / path).resolve()


def load_input_config(filename: str | Path) -> InputConfig:
    """Safe YAML with explicit dataset roots; relative paths bind to the YAML file."""
    try:
        import yaml
    except ImportError as exc:
        raise InputConfigError("YAML input requires PyYAML; pip install -r requirements.txt") from exc

    class UniqueLoader(yaml.SafeLoader):
        pass

    def mapping(loader: Any, node: Any) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node)
            if not isinstance(key, str):
                raise InputConfigError("YAML mapping keys must be strings")
            if key in result:
                raise InputConfigError(f"duplicate YAML key: {key}")
            result[key] = loader.construct_object(value_node)
        return result

    UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    path = Path(filename).expanduser().resolve()
    try:
        contents = path.read_bytes()
        payload = yaml.load(contents.decode("utf-8"), Loader=UniqueLoader)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise InputConfigError(f"cannot read dataset YAML {path}: {exc}") from exc
    if not isinstance(payload, dict) or set(payload) != {"version", "datasets"}:
        raise InputConfigError("dataset YAML requires exactly 'version' and 'datasets'")
    if type(payload["version"]) is not int or payload["version"] != 1:
        raise InputConfigError("unsupported dataset YAML version; expected 1")
    datasets = payload["datasets"]
    if not isinstance(datasets, dict) or not datasets:
        raise InputConfigError("datasets must be a non-empty mapping of bridge, fractal and/or droid")
    configured: dict[str, DatasetPaths] = {}
    for name, item in datasets.items():
        if name not in CAMERAS:
            raise InputConfigError(f"unsupported dataset: {name!r}")
        if not isinstance(item, dict):
            raise InputConfigError(f"datasets.{name} must be a mapping")
        required = {"lerobot_root", "scene_graph_root"}
        if name == "droid":
            required.update(("source_episode_map", "camera_view_sides"))
        allowed = required | {"camera", "scene_graph_layout"}
        if required - item.keys() or item.keys() - allowed:
            raise InputConfigError(
                f"datasets.{name}: missing={sorted(required - item.keys())}, "
                f"unknown={sorted(item.keys() - allowed)}"
            )
        camera = item.get("camera", CAMERAS[name])
        if not isinstance(camera, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", camera):
            raise InputConfigError(f"datasets.{name}.camera must be a camera suffix, e.g. image_0")
        if name == "droid" and camera != CAMERAS["droid"]:
            raise InputConfigError("droid camera must be left_view; actual stream is selected from camera_view_sides")
        layout = item.get("scene_graph_layout", "auto")
        if layout not in ("auto", "flat", "sharded"):
            raise InputConfigError(f"datasets.{name}.scene_graph_layout must be auto, flat or sharded")
        configured[name] = DatasetPaths(
            dataset=name,
            lerobot_root=_path(item["lerobot_root"], path.parent, f"datasets.{name}.lerobot_root"),
            scene_graph_root=_path(item["scene_graph_root"], path.parent, f"datasets.{name}.scene_graph_root"),
            camera=camera,
            scene_graph_layout=layout,
            source_episode_map=(
                _path(item["source_episode_map"], path.parent, f"datasets.{name}.source_episode_map")
                if name == "droid" else None
            ),
            camera_view_sides=(
                _path(item["camera_view_sides"], path.parent, f"datasets.{name}.camera_view_sides")
                if name == "droid" else None
            ),
        )
    return InputConfig(path, hashlib.sha256(contents).hexdigest(), MappingProxyType(configured))
