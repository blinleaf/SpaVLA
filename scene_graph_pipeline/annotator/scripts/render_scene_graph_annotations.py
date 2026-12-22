#!/usr/bin/env python3
"""Render hybrid-mask videos from completed production annotations.

This is deliberately an offline replay tool: it reads the canonical
``scene_graph_v3`` JSON and its NPZ mask cache, decodes the original episode,
and invokes the same renderer used by the interactive visualization pipeline.
It never calls segmentation, depth, or tracking models and cannot change an
annotation's success decision.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np

from annotator.datasets.lerobot.loader import LeRobotLoader
from annotator.utils.visualization import DEFAULT_PALETTE_RGB
from annotator.visualization.scene_graph import _render_mask_scene_graph


DEFAULT_DATASET_ROOTS = {
    "bridge": Path(
        "data/bridge_orig_1.0.0_lerobot"
    ),
    "fractal": Path(
        "data/"
        "fractal20220817_data_0.1.0_lerobot"
    ),
    "droid": Path(
        "data/droid_object_list_8007ep_5hz_20260903"
    ),
}

DROID_CAMERA_KEYS = {
    "ext1_cam": "exterior_image_1_left",
    "ext2_cam": "exterior_image_2_left",
}


def _episode_from_path(path: Path) -> int:
    match = re.search(r"episode_(\d+)_annotation\.json$", path.name)
    if match is None:
        raise ValueError(f"not an annotation filename: {path.name}")
    return int(match.group(1))


def _parse_episode_selection(value: str | None) -> set[int] | None:
    if not value:
        return None
    episodes: set[int] = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            start, end = int(start_text), int(end_text)
            if start < 0 or end < start:
                raise ValueError(f"invalid episode range: {item}")
            episodes.update(range(start, end + 1))
        else:
            episode = int(item)
            if episode < 0:
                raise ValueError("episode indices must be non-negative")
            episodes.add(episode)
    if not episodes:
        raise ValueError("--episodes did not select any episode")
    return episodes


def _annotation_paths(
    annotation_dir: Path,
    selection: set[int] | None,
) -> Iterable[Path]:
    for path in sorted(annotation_dir.glob("episode_*_annotation.json")):
        if selection is None or _episode_from_path(path) in selection:
            yield path


def _mask_timelines(
    cache_path: Path,
) -> tuple[dict[str, list[np.ndarray | None]],
           dict[str, list[np.ndarray | None]]]:
    with np.load(cache_path, allow_pickle=False) as cache:
        labels = [str(value) for value in cache["labels"].tolist()]
        masks = np.asarray(cache["masks"], dtype=bool)
        valid = np.asarray(cache["valid"], dtype=bool)
        if masks.ndim != 4 or valid.shape != masks.shape[:2]:
            raise ValueError(
                f"invalid mask cache shapes: masks={masks.shape}, "
                f"valid={valid.shape}"
            )
        if len(labels) != masks.shape[0]:
            raise ValueError("mask cache label count does not match mask stack")
        visible = {
            label: [
                masks[label_idx, frame_idx]
                if valid[label_idx, frame_idx] else None
                for frame_idx in range(masks.shape[1])
            ]
            for label_idx, label in enumerate(labels)
        }

        amodal: dict[str, list[np.ndarray | None]] = {}
        if "amodal_masks" in cache and "amodal_valid" in cache:
            amodal_masks = np.asarray(cache["amodal_masks"], dtype=bool)
            amodal_valid = np.asarray(cache["amodal_valid"], dtype=bool)
            if (
                amodal_masks.shape == masks.shape
                and amodal_valid.shape == valid.shape
            ):
                amodal = {
                    label: [
                        amodal_masks[label_idx, frame_idx]
                        if amodal_valid[label_idx, frame_idx] else None
                        for frame_idx in range(amodal_masks.shape[1])
                    ]
                    for label_idx, label in enumerate(labels)
                }
    return visible, amodal


def _mask_primary_camera(cache_path: Path) -> str | None:
    """Return the camera used by the canonical mask stack, when recorded."""
    with np.load(cache_path, allow_pickle=False) as cache:
        if "primary_camera" not in cache:
            return None
        value = np.asarray(cache["primary_camera"])
        if value.size != 1:
            raise ValueError("mask cache primary_camera must be scalar")
        return str(value.item())


def _frame_zero_renderable(
    instance: dict[str, Any],
    masks: dict[str, list[np.ndarray | None]],
) -> bool:
    """Whether an instance has a defensible location in the rendered view."""
    label = str(instance.get("instance_id"))
    timeline = masks.get(label) or ()
    if timeline and timeline[0] is not None:
        mask = np.asarray(timeline[0], dtype=bool)
        if mask.any():
            return True
    for state in instance.get("temporal_states") or ():
        if int(state.get("frame_idx", -1)) != 0:
            continue
        box = state.get("amodal_bbox_uv")
        if box is None or len(box) != 4:
            return False
        values = np.asarray(box, dtype=np.float64)
        return bool(
            np.isfinite(values).all()
            and values[2] >= values[0]
            and values[3] >= values[1]
        )
    return False


def _graph_for_rendered_view(
    graph: dict[str, Any],
    masks: dict[str, list[np.ndarray | None]],
    *,
    dataset: str,
) -> tuple[dict[str, Any], list[str]]:
    """Project a multi-camera graph onto the camera backing its mask stack.

    DROID may retain a secondary-fixed-view-only context node in the formal
    metric graph when cross-view identity cannot safely be merged. Such a node
    deliberately has no pixel mask in the canonical primary-camera stack. It
    remains in the annotation JSON, but cannot be overlaid on the other
    camera's RGB image. The offline visualization therefore records and omits
    only those view-only nodes; manipulated objects may never be hidden.
    """
    if dataset != "droid":
        return graph, []
    instances = list(graph.get("instances") or ())
    retained = {
        str(instance.get("instance_id"))
        for instance in instances
        if _frame_zero_renderable(instance, masks)
    }
    excluded = [
        str(instance.get("instance_id"))
        for instance in instances
        if str(instance.get("instance_id")) not in retained
    ]
    if not excluded:
        return graph, []
    manipulated = {
        str(instance.get("instance_id"))
        for instance in instances
        if instance.get("role") == "manipulated_object"
    }
    hidden_manipulated = sorted(manipulated - retained)
    if hidden_manipulated:
        raise ValueError(
            "manipulated nodes missing primary-view frame-zero location: "
            + ",".join(hidden_manipulated)
        )

    rendered = copy.deepcopy(graph)
    rendered["instances"] = [
        instance for instance in rendered.get("instances") or ()
        if str(instance.get("instance_id")) in retained
    ]
    for edge_key in ("static_edges", "dynamic_edges"):
        rendered[edge_key] = [
            edge for edge in rendered.get(edge_key) or ()
            if str(edge.get("source")) in retained
            and str(edge.get("target")) in retained
        ]
    rendered["identity_conflicts"] = [
        {
            **conflict,
            "labels": [
                str(label) for label in conflict.get("labels") or ()
                if str(label) in retained
            ],
        }
        for conflict in rendered.get("identity_conflicts") or ()
        if len([
            label for label in conflict.get("labels") or ()
            if str(label) in retained
        ]) >= 2
    ]
    rendered["manipulated_objects"] = [
        str(label) for label in rendered.get("manipulated_objects") or ()
        if str(label) in retained
    ]
    return rendered, excluded


def _load_images(
    loader: LeRobotLoader,
    episode: int,
    expected_frames: int,
) -> list[np.ndarray]:
    images = [
        np.asarray(step["image"])
        for step in loader.iter_episode(episode)
    ]
    if len(images) != expected_frames:
        raise ValueError(
            f"episode {episode}: decoded {len(images)} frames, "
            f"annotation expects {expected_frames}"
        )
    return images


def _mask_cache_path(annotation_path: Path, payload: dict[str, Any]) -> Path:
    metadata = payload.get("mask_cache") or {}
    filename = metadata.get("file")
    if filename:
        return annotation_path.parent / str(filename)
    episode = _episode_from_path(annotation_path)
    return annotation_path.parent / (
        f"episode_{episode:06d}_hybrid_scene_graph_masks.npz"
    )


def render_annotations(args: argparse.Namespace) -> dict[str, Any]:
    annotation_dir = args.annotation_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    selection = _parse_episode_selection(args.episodes)
    paths = list(_annotation_paths(annotation_dir, selection))
    if not paths:
        raise FileNotFoundError("no matching episode annotation JSON files")

    first_payload = json.loads(paths[0].read_text(encoding="utf-8"))
    dataset = str(args.dataset or first_payload.get("dataset") or "").lower()
    dataset_root = args.dataset_root or DEFAULT_DATASET_ROOTS.get(dataset)
    if dataset_root is None:
        raise ValueError(
            "unknown dataset; provide --dataset-root and --dataset explicitly"
        )
    loaders: dict[str, LeRobotLoader] = {}

    def loader_for(camera_key: str) -> LeRobotLoader:
        loader = loaders.get(camera_key)
        if loader is None:
            loader = LeRobotLoader(
                str(dataset_root),
                image_key=f"observation.images.{camera_key}",
                verbose=False,
                prefer_direct=True,
            )
            loader.load()
            loaders[camera_key] = loader
        return loader

    report: dict[str, Any] = {
        "schema_version": 1,
        "annotation_dir": str(annotation_dir),
        "dataset": dataset,
        "dataset_root": str(dataset_root),
        "successful_only": not args.include_rejected,
        "rendered": [],
        "skipped": [],
        "failed": [],
    }
    for annotation_path in paths:
        episode = _episode_from_path(annotation_path)
        destination = output_dir / f"ep{episode:06d}"
        video_path = destination / "hybrid_scene_graph_mask.mp4"
        try:
            payload = json.loads(annotation_path.read_text(encoding="utf-8"))
            graph = payload.get("scene_graph_v3")
            if not isinstance(graph, dict):
                raise ValueError("scene_graph_v3 is missing")
            if not args.include_rejected and graph.get("success") is not True:
                report["skipped"].append({
                    "episode": episode,
                    "reason": "annotation_rejected",
                })
                continue
            if video_path.exists() and not args.overwrite:
                report["skipped"].append({
                    "episode": episode,
                    "reason": "video_exists",
                    "path": str(video_path),
                })
                continue

            cache_path = _mask_cache_path(annotation_path, payload)
            masks, amodal_masks = _mask_timelines(cache_path)
            graph, excluded_view_only_nodes = _graph_for_rendered_view(
                graph, masks, dataset=dataset,
            )
            graph_labels = [
                str(item["instance_id"])
                for item in graph.get("instances", ())
            ]
            missing = [label for label in graph_labels if label not in masks]
            if missing:
                raise ValueError(
                    "retained graph instances missing from mask cache: "
                    + ",".join(missing)
                )
            n_frames = int(payload.get("n_frames") or graph.get("n_frames"))
            camera_key = args.camera
            primary_camera = None
            if camera_key == "auto":
                if dataset == "droid":
                    primary_camera = _mask_primary_camera(cache_path)
                    try:
                        camera_key = DROID_CAMERA_KEYS[str(primary_camera)]
                    except KeyError as exc:
                        raise ValueError(
                            "DROID mask cache has unknown primary camera: "
                            f"{primary_camera!r}"
                        ) from exc
                else:
                    camera_key = "image"
            loader = loader_for(camera_key)
            images = _load_images(loader, episode, n_frames)
            destination.mkdir(parents=True, exist_ok=True)
            colors = {
                label: DEFAULT_PALETTE_RGB[index % len(DEFAULT_PALETTE_RGB)]
                for index, label in enumerate(graph_labels)
            }
            seed_idx = int(
                (graph.get("provenance") or {}).get("seed_frame_idx") or 0
            )
            _render_mask_scene_graph(
                images_np=images,
                graph=graph,
                per_frame_masks={label: masks[label] for label in graph_labels},
                color_of=colors,
                out_dir=destination,
                upscale=args.upscale,
                fps=args.fps or int(loader.fps),
                seed_idx=max(0, min(seed_idx, n_frames - 1)),
                per_frame_amodal_masks={
                    label: amodal_masks.get(label, [None] * n_frames)
                    for label in graph_labels
                },
            )
            report["rendered"].append({
                "episode": episode,
                "path": str(video_path),
                "frames": n_frames,
                "camera": camera_key,
                "primary_camera": primary_camera,
                "excluded_view_only_nodes": excluded_view_only_nodes,
            })
        except Exception as exc:
            report["failed"].append({
                "episode": episode,
                "error": f"{type(exc).__name__}: {exc}",
            })

    report_path = output_dir / "render_manifest.json"
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=sorted(DEFAULT_DATASET_ROOTS))
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument(
        "--camera",
        default="auto",
        help=(
            "LeRobot camera suffix. The default infers DROID's canonical "
            "primary fixed view from the NPZ and otherwise uses image."
        ),
    )
    parser.add_argument(
        "--episodes",
        help="comma-separated episode indices/ranges, for example 4,6,9-12",
    )
    parser.add_argument("--fps", type=int)
    parser.add_argument("--upscale", type=int, default=2)
    parser.add_argument("--include-rejected", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.upscale < 1 or (args.fps is not None and args.fps < 1):
        parser.error("--upscale and --fps must be positive")
    report = render_annotations(args)
    print(json.dumps({
        "rendered": len(report["rendered"]),
        "skipped": len(report["skipped"]),
        "failed": len(report["failed"]),
        "manifest": str(args.output_dir.resolve() / "render_manifest.json"),
    }, ensure_ascii=False))
    return 0 if not report["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
