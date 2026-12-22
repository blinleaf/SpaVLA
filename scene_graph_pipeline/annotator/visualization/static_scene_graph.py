#!/usr/bin/env python3
"""Build and visualize a static multi-frame metric scene graph.

The script uses the shared aligned-scene pipeline and emits a compact graph:

  - base-frame aggregated object nodes
  - directed pairwise spatial relations
  - metric distances and confidence/evidence counts
  - a simple top-down XY visualization
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ANNOTATOR_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ANNOTATOR_ROOT.parent))

from annotator.datasets.lerobot.loader import LeRobotLoader
from annotator.utils.depth_client import DepthClient
from annotator.utils.grounded_sam2_client import GroundedSAM2Client
from annotator.utils.cotracker_client import CoTrackerClient
from annotator.utils.state_extractor import extract_bridge_eef_data, get_gripper_states
from annotator.configs.pipeline_config import get_default_config
from annotator.utils.logger import setup_logger
from annotator.pipeline.scene_graph.static_scene_graph import (
    AxisConvention,
    StaticObjectNode,
    build_static_scene_graph,
    classify_static_object,
    select_static_frame_indices,
)
from annotator.pipeline.scene_graph.hybrid_scene_graph import build_hybrid_scene_graph
from annotator.pipeline.scene_graph.episode_scene import (
    estimate_aligned_scene,
    per_frame_center_base,
)
from annotator.visualization.episode_objects import (
    build_grounding_prompt,
    propagate_seed_objects,
    resolve_episode_objects,
    segment_seed_objects,
)
from annotator.visualization.output_run import (
    add_output_arguments,
    execute_episode_batch,
)
from annotator.utils.visualization import (
    DEFAULT_PALETTE_RGB,
    draw_text,
    mask_centroid,
    overlay_mask,
    save_rgb_image,
)

DATA_DIR = "data/bridge_orig_1.0.0_lerobot"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=int, default=5)
    parser.add_argument("--episode-end", type=int, default=None)
    parser.add_argument("--camera", type=str, default="image_0")
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--objects", type=str, default=None)
    parser.add_argument("--object-list", type=str,
                        default="data/bridge_anno_all_object_list_only/"
                                "object_list_53192ep_20260402_133649/object_list.json")
    add_output_arguments(parser)
    parser.add_argument("--max-motion-m", type=float, default=0.04)
    parser.add_argument("--include-background-edges", action="store_true")
    parser.add_argument("--front-axis", type=int, default=0)
    parser.add_argument("--front-sign", type=float, default=1.0)
    parser.add_argument("--left-axis", type=int, default=1)
    parser.add_argument("--left-sign", type=float, default=1.0)
    parser.add_argument("--mask-upscale", type=int, default=3,
                        help="Upscale factor for image-space mask visualization")
    args = parser.parse_args(argv)

    episodes = ([args.episode] if args.episode_end is None
                else list(range(args.episode, args.episode_end + 1)))
    return execute_episode_batch(
        "static_scene_graph", args, episodes, run_episode,
    )


def run_episode(episode, args):
    logger = setup_logger(
        __file__, log_file=Path(args.output_dir) / "run.log", force_new=True,
    )
    logger.info(f"\n{'=' * 60}\nEpisode {episode} (static scene graph)\n{'=' * 60}")

    loader = LeRobotLoader(DATA_DIR, image_key=f"observation.images.{args.camera}", verbose=False)
    loader.load()
    images, states = [], []
    for step in loader.iter_episode(episode):
        images.append(step["image"])
        states.append(step["state"])
        if len(images) >= args.max_frames:
            break
    if not images:
        logger.warning("No frames loaded; skipping")
        return

    states = np.asarray(states)
    images_np = [np.asarray(img) for img in images]
    n_frames = len(images_np)
    H, W = images_np[0].shape[:2]
    seed_idx = n_frames // 2
    seed_image = images[seed_idx]
    eef_positions, eef_quaternions = extract_bridge_eef_data(states)
    gripper_states = get_gripper_states(states, "bridge")

    gsam2_client = GroundedSAM2Client(socket_path="/tmp/gsam2_hf.sock")
    cotracker_client = CoTrackerClient(url="http://localhost:5051")
    depth_client = DepthClient(host="localhost", port=5050)
    config = get_default_config("bridge")

    selection = resolve_episode_objects(
        episode, seed_image, args.objects, args.object_list,
    )
    identified_objects = list(selection.labels)
    support_surface_name = selection.support_surface_name
    grounding_prompt = build_grounding_prompt(identified_objects)
    logger.info(
        "Objects [%s]: %s | support=%r",
        selection.source, identified_objects, support_surface_name,
    )

    seed_objects = segment_seed_objects(
        gsam2_client, seed_image, grounding_prompt,
        object_labels=identified_objects,
    )
    if not seed_objects:
        logger.warning("No seed objects segmented; skipping")
        return
    ordered_labels = list(seed_objects.keys())
    per_frame_masks, per_frame_mask_scores, tracking_source = propagate_seed_objects(
        logger, gsam2_client, images, seed_idx, seed_objects,
        grounding_prompt,
    )

    object_metrics, alignment, K, per_frame_depth = estimate_aligned_scene(
        logger, config, gsam2_client, cotracker_client, depth_client,
        args.camera, images, images_np, seed_image, seed_idx, seed_objects,
        eef_positions, eef_quaternions, gripper_states, H, W,
        support_surface_name,
    )
    if alignment is None:
        logger.warning("Alignment unavailable; skipping episode")
        return

    per_frame_positions = {lab: [] for lab in ordered_labels}
    for fi in range(n_frames):
        d = per_frame_depth[fi]
        for lab in ordered_labels:
            m = per_frame_masks[lab][fi]
            p = per_frame_center_base(m, d, K, alignment) if m is not None else None
            per_frame_positions[lab].append(None if p is None else [float(v) for v in p])

    static_frames = select_static_frame_indices(
        per_frame_positions, max_motion_m=args.max_motion_m
    )
    hybrid_graph = build_hybrid_scene_graph(
        labels=ordered_labels,
        requested_manipulated_object=selection.interaction_object,
        per_frame_masks=per_frame_masks,
        per_frame_mask_scores=per_frame_mask_scores,
        per_frame_depth=per_frame_depth,
        intrinsics=K,
        alignment=alignment,
        seed_object_metrics=object_metrics,
        eef_positions=eef_positions,
        eef_quaternions=eef_quaternions,
        support_surface_name=support_surface_name,
        task_instruction=selection.task_instruction,
        tracking_source=tracking_source,
    )
    # The legacy static view is now a projection of the canonical hybrid
    # builder: the manipulated object is intentionally omitted, while all
    # retained geometry uses the same robust multi-frame aggregation.
    nodes = [
        StaticObjectNode(
            name=node.label,
            center_base=np.asarray(node.center_base),
            obb_extents=(
                None if node.extents_m is None else np.asarray(node.extents_m)
            ),
            n_observations=node.n_observations,
            confidence=node.confidence,
            center_std_m=(
                float(np.mean(node.center_std_m))
                if node.center_std_m is not None else 0.0
            ),
            support_type=classify_static_object(node.label),
        )
        for node in hybrid_graph.nodes
        if node.role != "manipulated_object" and node.relation_ready
    ]
    axis = AxisConvention(
        front_axis=args.front_axis,
        front_sign=args.front_sign,
        left_axis=args.left_axis,
        left_sign=args.left_sign,
    )
    graph = build_static_scene_graph(
        nodes,
        axis=axis,
        include_background_edges=args.include_background_edges,
    )

    out_dir = Path(args.output_dir) / f"ep{episode:03d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "episode": int(episode),
        "camera": args.camera,
        "n_frames": int(n_frames),
        "static_frame_indices": [int(i) for i in static_frames],
        "objects": ordered_labels,
        "support_surface": support_surface_name,
        "alignment_3d": {
            "R_cb": alignment.R_cb.tolist(),
            "t_cb": alignment.t_cb.tolist(),
            "scale": float(alignment.scale),
            "quality_status": alignment.quality_status,
            "approximate": bool(alignment.approximate),
            "fallback_source": alignment.fallback_source,
            "quality_report": alignment.quality_report,
        },
        "quality": {
            "calibration_status": alignment.quality_status,
            "trusted": not alignment.approximate,
            "approximate": bool(alignment.approximate),
            "source": alignment.fallback_source or "calibrated_alignment",
            "reasons": (
                alignment.quality_report.get("reasons", [])
                if alignment.quality_report is not None else []
            ),
        },
        "hybrid_scene_graph": {
            "artifact": "hybrid_scene_graph.json",
            "manipulated_object": hybrid_graph.manipulated_object,
            "manipulated_object_source": hybrid_graph.manipulated_object_source,
        },
        "per_frame_positions_base": {
            lab: [
                None if p is None else [round(float(v), 4) for v in p]
                for p in vals
            ]
            for lab, vals in per_frame_positions.items()
        },
        "static_scene_graph": graph,
    }
    json_path = out_dir / "static_scene_graph.json"
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    with open(out_dir / "hybrid_scene_graph.json", "w") as f:
        json.dump(
            hybrid_graph.to_dict(), f, indent=2, ensure_ascii=False,
            allow_nan=False,
        )
    if alignment.quality_report is not None:
        with open(out_dir / "calibration_quality.json", "w") as f:
            json.dump(alignment.quality_report, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved static scene graph JSON: {json_path}")

    png_path = out_dir / "static_scene_graph_topdown.png"
    _render_topdown(nodes, graph["edges"], png_path)
    logger.info(f"Saved top-down static scene graph: {png_path}")

    mask_png_path = out_dir / "static_scene_graph_mask_overlay.png"
    _render_mask_overlay(
        images_np, per_frame_masks, nodes, graph["edges"], static_frames,
        mask_png_path, upscale=args.mask_upscale,
    )
    logger.info(f"Saved image-space mask scene graph: {mask_png_path}")




def _render_topdown(nodes, edges, path):
    canvas = np.full((900, 900, 3), 245, dtype=np.uint8)
    if not nodes:
        save_rgb_image(path, canvas)
        return

    pts = np.array([n.center_base[:2] for n in nodes], dtype=np.float64)
    half_extents = np.array([
        (np.asarray(node.obb_extents[:2], dtype=np.float64) / 2.0
         if node.obb_extents is not None else np.array([0.03, 0.03]))
        for node in nodes
    ])
    lo = np.min(pts - half_extents, axis=0)
    hi = np.max(pts + half_extents, axis=0)
    span = np.maximum(hi - lo, 0.50)
    scale = 700.0 / float(max(span[0], span[1]))
    center = (lo + hi) / 2.0

    def to_px(p):
        xy = (np.asarray(p[:2]) - center) * scale
        return int(450 + xy[0]), int(450 - xy[1])

    for i, node in enumerate(nodes):
        color = DEFAULT_PALETTE_RGB[i % len(DEFAULT_PALETTE_RGB)]
        x, y = to_px(node.center_base)
        radius = 8
        if node.obb_extents is not None:
            radius = int(np.clip(
                0.5 * np.linalg.norm(node.obb_extents[:2]) * scale,
                8, 80,
            ))
        cv2.circle(canvas, (x, y), radius, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), 3, color, -1, cv2.LINE_AA)
        draw_text(canvas, node.name, (x + 8, y - 8), color, 0.42, 1)

    edge_by_pair = {(e["source"], e["target"]): e for e in edges}
    for source in nodes:
        for target in nodes:
            if source.name >= target.name:
                continue
            e = edge_by_pair.get((source.name, target.name))
            if not e:
                continue
            sx, sy = to_px(source.center_base)
            tx, ty = to_px(target.center_base)
            cv2.line(canvas, (sx, sy), (tx, ty), (180, 180, 180), 1, cv2.LINE_AA)
            mx, my = (sx + tx) // 2, (sy + ty) // 2
            dist = e["distances"]["horizontal_distance_m"]
            labels = ",".join(e["relations"][:2])
            draw_text(canvas, f"{dist:.2f}m {labels}", (mx + 4, my + 4), (60, 60, 60), 0.35, 1)

    draw_text(canvas, "Static scene graph top-down (base XY)", (16, 28), (20, 20, 20), 0.55, 1)
    draw_text(canvas, "+X front, +Y left", (16, 52), (20, 20, 20), 0.45, 1)
    save_rgb_image(path, canvas)


def _render_mask_overlay(images_np, per_frame_masks, nodes, edges, static_frames, path, upscale=3):
    """Render colored image masks and pairwise metric distances on the RGB frame."""
    if not images_np:
        return
    vis_frame = _choose_mask_vis_frame(per_frame_masks, static_frames, len(images_np))
    frame = images_np[vis_frame].copy()
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    H, W = frame.shape[:2]
    out = cv2.resize(frame, (W * upscale, H * upscale), interpolation=cv2.INTER_NEAREST)

    node_by_name = {node.name: node for node in nodes}
    drawable_names = [
        node.name for node in nodes
        if node.support_type != "background_structure"
        and node.name in per_frame_masks
        and vis_frame < len(per_frame_masks[node.name])
        and per_frame_masks[node.name][vis_frame] is not None
    ]
    color_by_name = {
        name: DEFAULT_PALETTE_RGB[i % len(DEFAULT_PALETTE_RGB)]
        for i, name in enumerate(drawable_names)
    }
    centroids = {}

    for name in drawable_names:
        mask = per_frame_masks[name][vis_frame].astype(bool)
        if mask.sum() == 0:
            continue
        color = color_by_name[name]
        mask_up = cv2.resize(mask.astype(np.uint8), (W * upscale, H * upscale),
                             interpolation=cv2.INTER_NEAREST).astype(bool)
        out = overlay_mask(out, mask_up, color, alpha=0.38, contour_thickness=2)
        centroid = mask_centroid(mask_up)
        if centroid is None:
            continue
        cx, cy = int(round(centroid[0])), int(round(centroid[1]))
        centroids[name] = (cx, cy)
        cv2.circle(out, (cx, cy), 4, color, -1, cv2.LINE_AA)
        node = node_by_name[name]
        label = f"{name} c={node.confidence:.2f}"
        _draw_label(out, label, (cx + 6, cy - 8), color, scale=0.42)

    pair_edges = {}
    for edge in edges:
        s, t = edge["source"], edge["target"]
        if s not in centroids or t not in centroids or s == t:
            continue
        key = tuple(sorted((s, t)))
        pair_edges.setdefault(key, edge)

    for idx, ((s, t), edge) in enumerate(pair_edges.items()):
        p1, p2 = centroids[s], centroids[t]
        line_color = (230, 230, 230) if idx % 2 == 0 else (80, 220, 255)
        cv2.line(out, p1, p2, line_color, 1, cv2.LINE_AA)
        mx = int((p1[0] + p2[0]) / 2)
        my = int((p1[1] + p2[1]) / 2)
        d = edge["distances"]
        relations = ",".join(edge.get("relations", [])[:2])
        label = f"{d['center_distance_m']:.2f}m"
        if relations:
            label += f" {relations}"
        _draw_label(out, label, (mx + 3, my + 3), line_color, scale=0.34)

    _draw_label(out, f"ep frame {vis_frame}: mask overlay + 3D center distances",
                (10, 24), (255, 255, 255), scale=0.55)
    _draw_label(out, "Distances are metric center distances in robot base frame",
                (10, 48), (255, 255, 255), scale=0.42)
    save_rgb_image(path, out)


def _choose_mask_vis_frame(per_frame_masks, static_frames, n_frames):
    candidates = list(static_frames) if static_frames else list(range(n_frames))
    if not candidates:
        return 0
    best_frame = candidates[0]
    best_score = (-1, float("-inf"))
    midpoint = (n_frames - 1) / 2.0
    for fi in candidates:
        count = 0
        for vals in per_frame_masks.values():
            if fi < len(vals) and vals[fi] is not None:
                count += 1
        score = (count, -abs(fi - midpoint))
        if score > best_score:
            best_frame = fi
            best_score = score
    return int(best_frame)


def _draw_label(img, text, org, color, scale=0.4):
    draw_text(
        img, text, org, color, scale=scale, thickness=1,
        clamp_to_image=True,
    )


if __name__ == "__main__":
    main()
