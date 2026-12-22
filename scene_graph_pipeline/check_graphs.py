"""Check fresh Bridge / Fractal graphs, masks and aligned trajectory metadata."""
import argparse
import json
from pathlib import Path

import numpy as np

from annotator.pipeline.scene_graph.temporal_object_graph import validate_scene_graph_v3


def inspect(path, meta):
    payload = json.loads(path.read_text())
    idx = payload["episode_idx"]
    frames = meta[idx]["length"]
    graph = payload["scene_graph_v3"]
    if path.name != f"episode_{idx:06d}_annotation.json" or frames != payload["n_frames"]:
        raise ValueError(f"Episode or frame mismatch at {path}")
    if graph["success"] != payload["success"]:
        raise ValueError(f"Inconsistent success flags at {path}")
    errors = validate_scene_graph_v3(graph, expected_frames=frames, require_metric=True, allow_rejection=True)
    if errors:
        raise ValueError(f"{path.name} {errors}")
    row = dict(episode=idx, frames=frames, success=graph["success"])
    if not row["success"]:
        return dict(row, rejection=(graph.get("annotation_status") or {}).get("failure_code"))

    cache = payload["mask_cache"]
    npz = path.with_name(f"episode_{idx:06d}_hybrid_scene_graph_masks.npz")
    if cache["file"] != npz.name:
        raise ValueError(f"Mask file mismatch at {path}")
    with np.load(npz, allow_pickle=False) as archive:
        labels = archive["labels"].tolist()
        masks = archive["masks"]
        if labels != cache["labels"] or len(set(labels)) != len(labels) or not labels:
            raise ValueError(f"Inconsistent labels at {npz}")
        if masks.ndim != 4 or masks.shape[:2] != (len(labels), frames):
            raise ValueError(f"Mask shape {masks.shape} does not match {len(labels)} tracks and {frames} frames")
        present = masks.any(axis=(2, 3))
        if "valid" in archive:
            valid = archive["valid"]
            if valid.shape != present.shape:
                raise ValueError(f"Invalid validity mask at {npz}")
            present &= valid.astype(bool)
        if not present.any():
            raise ValueError(f"All masks are empty at {npz}")
    static, dynamic = graph.get("static_edges", []), graph.get("dynamic_edges", [])
    measurements = [*static, *(s for edge in dynamic for s in edge.get("samples", []))]
    distances = [m["center_distance_m"] for m in measurements if m.get("valid")]
    if not np.isfinite(distances).all() or any(d < 0 for d in distances):
        raise ValueError(f"Invalid center distance at {path}")
    calibration = payload.get("metric_calibration") or {}
    return dict(row, instances=len(graph["instances"]), tracks=len(labels), mask_shape=list(masks.shape),
                scale_status=calibration.get("status"), metric_verified=calibration.get("metric_verified"),
                frames_with_masks=int(present.any(axis=0).sum()), static_edges=len(static),
                dynamic_edges=len(dynamic), valid_3d_measurements=len(distances),
                trusted_3d_measurements=sum(bool(m.get("trusted")) for m in measurements if m.get("valid")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--episodes", required=True, help="Comma-separated original episode IDs")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--require-all", action="store_true",
                        help="Require an accepted graph with metric relations and masks on every frame of each episode")
    args = parser.parse_args()
    indices = [int(s) for s in args.episodes.split(",")]
    if len(set(indices)) != len(indices):
        parser.error("Duplicate episode IDs")
    with (args.root / "meta/episodes.jsonl").open() as f:
        meta = {row["episode_index"]: row for row in map(json.loads, f)}
    rows = [inspect(args.graphs / f"episode_{i:06d}_annotation.json", meta) for i in indices]
    result = dict(requested=len(rows), successful=sum(r["success"] for r in rows),
                  measurements=sum(r.get("valid_3d_measurements", 0) for r in rows), episodes=rows)
    text = json.dumps(result, indent=2)
    print(text)
    if args.report:
        args.report.write_text(text + "\n")
    if not result["successful"] or not result["measurements"]:
        raise SystemExit("No successful graph with metric relations in this sample")
    if args.require_all:
        incomplete = [row["episode"] for row in rows
                      if not row["success"] or not row["valid_3d_measurements"]
                      or row["frames_with_masks"] != row["frames"]]
        if incomplete:
            raise SystemExit(f"Rejected or incomplete episodes {incomplete}")


if __name__ == "__main__":
    main()
