#!/usr/bin/env python3
"""Build and visualize an object-only hybrid spatiotemporal scene graph.

For each episode this:
  1. Loads object_list objects + named support surface (same source as eval).
  2. Grounds every object once and propagates canonical instances through time.
  3. Calibrates cam->base with held-out PnP checks, then aligns native metric
     depth using independent pose-depth and gripper-CAD evidence.
  4. Robustly aggregates static-object geometry while retaining a per-frame
     OBB/shape trajectory for the manipulated object.
  5. Emits object-object XYZ relations in robot base coordinates (+X front,
     +Y left, +Z up), including time-varying manipulated-to-static edges.
  6. Writes a canonical JSON, top-down/snapshot PNGs, and an inspection MP4.

This is the verification companion to the production annotate_episode pipeline,
which now consumes the same Alignment3DResult.

Usage:
    python -m annotator.visualization scene-graph --episode 5
    python -m annotator.visualization scene-graph --episode 0 --episode-end 9
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ANNOTATOR_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ANNOTATOR_ROOT))
sys.path.insert(0, str(ANNOTATOR_ROOT.parent))

from annotator.datasets.lerobot.loader import LeRobotLoader
from annotator.utils.depth_client import DepthClient
from annotator.utils.cotracker_client import CoTrackerClient
from annotator.utils.segmentation_backend import (
    build_segmentation_client,
    segmentation_backend_provenance,
)
from annotator.utils.state_extractor import extract_bridge_eef_data, get_gripper_states
from annotator.pipeline.metric_3d.geometry import (
    project_base_to_pixel, build_obb_corners,
    rasterize_projected_base_obb_mask, mask_iou,
)
from annotator.pipeline.scene_graph.scene_graph_builder import SceneGraphBuilder3D
from annotator.pipeline.scene_graph.episode_scene import (
    estimate_aligned_scene,
    per_frame_center_base,
    track_episode_eef,
)
from annotator.pipeline.scene_graph.hybrid_scene_graph import (
    HybridSceneGraph,
    build_hybrid_scene_graph,
)
from annotator.pipeline.scene_graph.temporal_object_graph import (
    build_image_space_scene_graph,
    metric_scene_graph_rejection,
    structural_fallback_scene_graph,
    validate_scene_graph_v3,
)
from annotator.configs.pipeline_config import get_default_config
from annotator.utils.logger import setup_logger
from annotator.visualization.episode_objects import (
    build_temporal_analysis_with_target_recovery,
    choose_instance_seed_frame,
    discover_and_track_instances,
    discover_and_track_instances_every_frame,
    flag_robot_overlapping_instances,
    instance_tracking_maps,
    resolve_reference_frames,
    resolve_episode_objects,
    track_robot_occluder_masks,
)
from annotator.visualization.output_run import (
    add_output_arguments,
    execute_episode_batch,
)
from annotator.utils.visualization import (
    DEFAULT_PALETTE_RGB,
    RGBVideoWriter,
    append_side_panel,
    draw_badge,
    draw_text,
    draw_wireframe,
    make_info_panel,
    mask_centroid,
    overlay_mask,
    save_rgb_image,
)

DATA_DIR = "data/bridge_orig_1.0.0_lerobot"

# OBB wireframe edges over build_obb_corners ordering (binary x,y,z signs:
# 0:--- 1:--+ 2:-+- 3:-++ 4:+-- 5:+-+ 6:++- 7:+++).
OBB_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 3),   # -x face
    (4, 5), (4, 6), (5, 7), (6, 7),   # +x face
    (0, 4), (1, 5), (2, 6), (3, 7),   # connecting edges
]


def _json_ready(value):
    """Convert nested numpy values and non-finite floats to strict JSON."""
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _graph_render_view(graph):
    """Adapt the dictionary 2-D fallback to the regular mask renderer."""
    if not isinstance(graph, dict):
        return graph
    nodes = []
    for ordinal, item in enumerate(
        graph.get("instances") or graph.get("nodes") or (), start=1,
    ):
        nodes.append(SimpleNamespace(
            label=str(item.get("instance_id", item.get("label", ordinal))),
            semantic_label=item.get("label"),
            display_name=item.get("display_name") or item.get("label"),
            display_index=item.get("display_index") or ordinal,
            role=item.get("role", "static_object"),
            geometry_status=item.get("geometry_status", "image_2d_only"),
            confidence=float(item.get("confidence", 0.0)),
            temporal_states=list(item.get("temporal_states") or ()),
            motion_state=item.get("motion_state", "unknown"),
            trajectory_span_m=item.get("trajectory_span_m"),
            shape_mode=item.get("shape_mode", "unknown"),
            interaction_evidence=item.get("interaction_evidence", "unverified"),
        ))
    return SimpleNamespace(
        nodes=nodes,
        identity_conflicts=list(graph.get("identity_conflicts") or ()),
        static_edges=list(graph.get("static_edges") or ()),
        dynamic_edges=list(graph.get("dynamic_edges") or ()),
        manipulated_objects=list(graph.get("manipulated_objects") or ()),
        deformation_events=list(graph.get("deformation_events") or ()),
        quality=dict(graph.get("quality") or {}),
        graph_mode=graph.get("graph_mode", "image_2d"),
    )


def _topdown_transform(points, width=1000, height=900):
    points = [np.asarray(point, dtype=np.float64)[:2] for point in points]
    if points:
        array = np.stack(points)
        lo = np.min(array, axis=0)
        hi = np.max(array, axis=0)
    else:
        lo = np.array([-0.25, -0.25])
        hi = np.array([0.25, 0.25])
    center = (lo + hi) / 2.0
    span = np.maximum(hi - lo, 0.40)
    scale = min((width - 180) / span[0], (height - 180) / span[1])

    def to_px(point):
        xy = (np.asarray(point, dtype=np.float64)[:2] - center) * scale
        return int(width / 2 + xy[0]), int(height / 2 - xy[1] + 25)

    return to_px, float(scale)


def _draw_edge_distance_label(
    image,
    source,
    target,
    distance_m,
    color,
    *,
    edge_index=0,
    relations=None,
    confidence=None,
):
    """Draw only metric distance (or explicit unavailability) and confidence."""
    distance = None
    if distance_m is not None:
        try:
            value = float(distance_m)
            if np.isfinite(value):
                distance = value
        except (TypeError, ValueError):
            distance = None
    edge_confidence = None
    if confidence is not None:
        try:
            value = float(confidence)
            if np.isfinite(value):
                edge_confidence = float(np.clip(value, 0.0, 1.0))
        except (TypeError, ValueError):
            edge_confidence = None
    relation_names = [
        str(value) for value in (relations or ())
        if str(value) and not str(value).startswith("aligned_")
    ]
    source_xy = np.asarray(source, dtype=np.float64)
    target_xy = np.asarray(target, dtype=np.float64)
    direction = target_xy - source_xy
    length = float(np.linalg.norm(direction))

    # Slightly stagger dense edge labels while keeping each label beside the
    # line it describes.
    fractions = (0.50, 0.44, 0.56)
    fraction = fractions[int(edge_index) % len(fractions)]
    side = 1.0 if (int(edge_index) // len(fractions)) % 2 == 0 else -1.0
    if length >= 1.0:
        normal = np.array([-direction[1], direction[0]]) / length
        center = source_xy + fraction * direction + side * 9.0 * normal
    else:
        # Coincident instance centers still represent an MST edge (typically
        # an identity conflict), so place its distance beside the shared node.
        center = source_xy + np.array([
            12.0 + 5.0 * (int(edge_index) % 3),
            side * (12.0 + 5.0 * ((int(edge_index) // 3) % 3)),
        ])

    if distance is None:
        raise ValueError(
            "successful metric visualization received a missing edge distance"
        )
    text_parts = []
    if relation_names:
        text_parts.append("/".join(relation_names[:3]))
    text_parts.append(f"{distance:.2f}m")
    if edge_confidence is not None:
        text_parts.append(f"c={edge_confidence:.2f}")
    text = " ".join(text_parts)
    scale = 0.36
    thickness = 1
    (text_width, text_height), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness,
    )
    origin = (
        int(round(center[0] - text_width / 2)),
        int(round(center[1] + text_height / 2)),
    )
    draw_text(
        image, text, origin, color, scale, thickness,
        outline_rgb=(0, 0, 0), outline_width=2,
        clamp_to_image=True,
    )
    return True


def _draw_hybrid_static_nodes(canvas, graph, to_px, scale):
    static_nodes = [node for node in graph.nodes if node.role != "manipulated_object"]
    for index, node in enumerate(static_nodes):
        if node.center_base is None:
            continue
        color = (
            DEFAULT_PALETTE_RGB[index % len(DEFAULT_PALETTE_RGB)]
            if node.geometry_status == "valid" else (145, 145, 145)
        )
        center = to_px(node.center_base)
        radius = 10
        if node.extents_m is not None:
            radius = int(np.clip(
                0.5 * np.linalg.norm(np.asarray(node.extents_m)[:2]) * scale,
                10, 70,
            ))
        cv2.circle(canvas, center, radius, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, center, 3, color, -1, cv2.LINE_AA)
        draw_text(
            canvas, node.display_name or node.semantic_label or node.label,
            (center[0] + 8, center[1] - 12 + 15 * (index % 3)),
            color, 0.42, 1, clamp_to_image=True,
        )


def _render_hybrid_topdown(graph: HybridSceneGraph, path: Path):
    canvas = np.full((900, 1200, 3), 245, dtype=np.uint8)
    dynamic_node = next(
        (node for node in graph.nodes if node.role == "manipulated_object"),
        None,
    )
    dynamic_frames = [
        item for item in (dynamic_node.frame_geometry or [])
        if item.valid and item.center_base is not None
    ] if dynamic_node is not None else []
    points = [
        node.center_base for node in graph.nodes
        if node.role != "manipulated_object" and node.center_base is not None
    ] + [item.center_base for item in dynamic_frames]
    to_px, scale = _topdown_transform(points, width=800, height=900)

    node_by_label = {node.label: node for node in graph.nodes}
    for edge_index, edge in enumerate(graph.static_edges):
        source = node_by_label.get(edge["source"])
        target = node_by_label.get(edge["target"])
        if source is None or target is None or not edge.get("valid"):
            continue
        source_px = to_px(source.center_base)
        target_px = to_px(target.center_base)
        cv2.line(
            canvas, source_px, target_px,
            (205, 205, 205), 1, cv2.LINE_AA,
        )
        _draw_edge_distance_label(
            canvas, source_px, target_px, edge.get("center_distance_m"),
            (85, 85, 85), edge_index=edge_index,
            relations=edge.get("relations"),
        )
    _draw_hybrid_static_nodes(canvas, graph, to_px, scale)

    path_points = np.asarray([to_px(item.center_base) for item in dynamic_frames], np.int32)
    dynamic_color = (244, 116, 33)
    if len(path_points) >= 2:
        cv2.polylines(canvas, [path_points], False, dynamic_color, 3, cv2.LINE_AA)
    if len(path_points):
        cv2.circle(canvas, tuple(path_points[0]), 8, (35, 175, 75), -1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(path_points[-1]), 8, (220, 55, 55), -1, cv2.LINE_AA)
        draw_text(
            canvas,
            dynamic_node.display_name or dynamic_node.semantic_label or dynamic_node.label,
            tuple(path_points[-1] + np.array([10, -10])),
            dynamic_color, 0.46, 1, clamp_to_image=True,
        )

    quality = "trusted" if graph.quality.get("trusted") else "approximate"
    draw_text(canvas, "Hybrid object scene graph: top-down base XY", (18, 30), (20, 20, 20), 0.58, 1)
    draw_text(canvas, "+X front (right), +Y left (up), +Z up", (18, 56), (35, 35, 35), 0.44, 1)
    draw_text(
        canvas,
        f"dynamic={graph.manipulated_object or 'unknown'}  graph={quality}  green=start red=end",
        (18, 80), (35, 35, 35), 0.42, 1,
    )
    draw_text(
        canvas, "edge label = 3D center distance", (18, 104),
        (35, 35, 35), 0.40, 1,
    )
    canvas[:, 820:] = (232, 232, 232)
    cv2.line(canvas, (820, 0), (820, 899), (190, 190, 190), 1)
    draw_text(canvas, "Objects", (842, 34), (20, 20, 20), 0.55, 1)
    for index, node in enumerate(graph.nodes):
        color = (
            (244, 116, 33) if node.role == "manipulated_object"
            else DEFAULT_PALETTE_RGB[index % len(DEFAULT_PALETTE_RGB)]
            if node.geometry_status == "valid" else (110, 110, 110)
        )
        y = 72 + index * 52
        draw_text(
            canvas,
            node.display_name or node.semantic_label or node.label,
            (842, y), color, 0.42, 1, clamp_to_image=True,
        )
        draw_text(
            canvas, f"{node.role} / {node.geometry_status} / c={node.confidence:.2f}",
            (842, y + 21), (55, 55, 55), 0.34, 1, clamp_to_image=True,
        )
    conflict_y = 96 + len(graph.nodes) * 52
    if graph.identity_conflicts:
        draw_text(canvas, "Identity conflicts", (842, conflict_y), (120, 45, 45), 0.45, 1)
        for index, conflict in enumerate(graph.identity_conflicts):
            draw_text(
                canvas, " = ".join(conflict["labels"]),
                (842, conflict_y + 24 + index * 20),
                (100, 70, 70), 0.32, 1, clamp_to_image=True,
            )
    save_rgb_image(path, canvas)


def _render_hybrid_snapshot(graph: HybridSceneGraph, snapshot_name: str, path: Path):
    canvas = np.full((900, 1200, 3), 245, dtype=np.uint8)
    snapshot = graph.snapshots.get(snapshot_name) or {}
    geometry = snapshot.get("geometry") or {}
    dynamic_center = geometry.get("center_base")
    static_nodes = [
        node for node in graph.nodes
        if node.role != "manipulated_object" and node.center_base is not None
    ]
    points = [node.center_base for node in static_nodes]
    if dynamic_center is not None:
        points.append(dynamic_center)
    to_px, scale = _topdown_transform(points, width=800, height=900)
    _draw_hybrid_static_nodes(canvas, graph, to_px, scale)

    node_by_label = {node.label: node for node in graph.nodes}
    if dynamic_center is not None:
        source_px = to_px(dynamic_center)
        cv2.circle(canvas, source_px, 10, (244, 116, 33), -1, cv2.LINE_AA)
        draw_text(
            canvas, graph.manipulated_object or "dynamic", (source_px[0] + 10, source_px[1] - 10),
            (244, 116, 33), 0.46, 1, clamp_to_image=True,
        )
        for edge_index, edge in enumerate(snapshot.get("edges", [])):
            target = node_by_label.get(edge.get("target"))
            if target is None or target.center_base is None or not edge.get("valid"):
                continue
            target_px = to_px(target.center_base)
            cv2.line(canvas, source_px, target_px, (165, 165, 165), 1, cv2.LINE_AA)
            _draw_edge_distance_label(
                canvas, source_px, target_px, edge.get("center_distance_m"),
                (65, 65, 65), edge_index=edge_index,
                relations=edge.get("relations"),
            )

    draw_text(
        canvas, f"{snapshot_name.title()} object scene graph (frame {snapshot.get('frame_idx')})",
        (18, 30), (20, 20, 20), 0.58, 1,
    )
    draw_text(canvas, "delta_xyz = manipulated.center - target.center", (18, 56), (35, 35, 35), 0.44, 1)
    draw_text(canvas, "+X front (right), +Y left (up), +Z up", (18, 80), (35, 35, 35), 0.42, 1)
    draw_text(canvas, "edge label = 3D center distance", (18, 104), (35, 35, 35), 0.40, 1)
    canvas[:, 820:] = (232, 232, 232)
    cv2.line(canvas, (820, 0), (820, 899), (190, 190, 190), 1)
    draw_text(canvas, "Manipulated -> static", (842, 34), (20, 20, 20), 0.52, 1)
    for edge_index, edge in enumerate(snapshot.get("edges", [])):
        y = 72 + edge_index * 76
        draw_text(
            canvas, str(edge.get("target")), (842, y),
            (45, 45, 45), 0.42, 1, clamp_to_image=True,
        )
        delta = edge.get("delta_xyz_m")
        relations = edge.get("axis_relations") or {}
        if edge.get("valid") and delta is not None:
            draw_text(
                canvas,
                f"dxyz [{delta[0]:+.2f}, {delta[1]:+.2f}, {delta[2]:+.2f}] m",
                (842, y + 21), (55, 55, 55), 0.34, 1,
                clamp_to_image=True,
            )
            draw_text(
                canvas,
                " / ".join(
                    list(relations.get(axis, "") for axis in ("x", "y", "z"))
                    + list(edge.get("relations") or ())
                ),
                (842, y + 42), (55, 55, 55), 0.32, 1,
                clamp_to_image=True,
            )
        else:
            draw_text(
                canvas, "relation unavailable (identity/geometry conflict)",
                (842, y + 23), (120, 70, 70), 0.31, 1,
                clamp_to_image=True,
            )
    save_rgb_image(path, canvas)


def _save_mask_cache(
    path: Path,
    labels,
    per_frame_masks,
    per_frame_mask_scores,
    image_shape,
    n_frames,
    per_frame_depth=None,
    graph=None,
    raw_masks=None,
    amodal_masks=None,
    robot_occluder_masks=None,
):
    """Cache masks and optional depths for model-free tuning/render follow-ups."""
    graph = _graph_render_view(graph) if graph is not None else None
    height, width = image_shape
    mask_stack = np.zeros(
        (len(labels), n_frames, height, width), dtype=bool,
    )
    valid_stack = np.zeros((len(labels), n_frames), dtype=bool)
    score_stack = np.zeros((len(labels), n_frames), dtype=np.float32)
    for label_idx, label in enumerate(labels):
        for frame_idx in range(n_frames):
            mask = per_frame_masks[label][frame_idx]
            if mask is not None:
                array = np.asarray(mask).astype(bool)
                if array.shape == (height, width) and array.any():
                    mask_stack[label_idx, frame_idx] = array
                    valid_stack[label_idx, frame_idx] = True
            if frame_idx < len(per_frame_mask_scores.get(label, [])):
                score_stack[label_idx, frame_idx] = float(
                    per_frame_mask_scores[label][frame_idx]
                )
    payload = {
        "labels": np.asarray(labels, dtype=str),
        "masks": mask_stack,
        "valid": valid_stack,
        "scores": score_stack,
    }
    for prefix, timelines in (
        ("raw", raw_masks),
        ("amodal", amodal_masks),
    ):
        layer_stack = np.zeros_like(mask_stack)
        layer_valid = np.zeros_like(valid_stack)
        if timelines is not None:
            for label_idx, label in enumerate(labels):
                timeline = timelines.get(label, ())
                for frame_idx in range(min(n_frames, len(timeline))):
                    mask = timeline[frame_idx]
                    if mask is None:
                        continue
                    array = np.asarray(mask, dtype=bool)
                    if array.shape == (height, width) and array.any():
                        layer_stack[label_idx, frame_idx] = array
                        layer_valid[label_idx, frame_idx] = True
        payload[f"{prefix}_masks"] = layer_stack
        payload[f"{prefix}_valid"] = layer_valid
    robot_stack = np.zeros((n_frames, height, width), dtype=bool)
    robot_valid = np.zeros(n_frames, dtype=bool)
    if robot_occluder_masks is not None:
        for frame_idx, mask in enumerate(robot_occluder_masks[:n_frames]):
            if mask is None:
                continue
            array = np.asarray(mask, dtype=bool)
            if array.shape == (height, width) and array.any():
                robot_stack[frame_idx] = array
                robot_valid[frame_idx] = True
    payload["robot_occluder_masks"] = robot_stack
    payload["robot_occluder_valid"] = robot_valid
    if graph is not None:
        state_names = (
            "unknown", "visible", "partially_occluded",
            "fully_occluded", "out_of_view", "tracking_lost",
        )
        state_to_code = {name: index for index, name in enumerate(state_names)}
        state_codes = np.zeros((len(labels), n_frames), dtype=np.uint8)
        flow_confidence = np.zeros((len(labels), n_frames), dtype=np.float32)
        mask_source_names = (
            "none", "sam_observed", "sam31_observed", "flow_reidentified",
            "flow_fused", "flow_predicted_visible",
            "flow_predicted_occluded", "flow_rejected",
        )
        mask_source_to_code = {
            name: index for index, name in enumerate(mask_source_names)
        }
        mask_source_codes = np.zeros((len(labels), n_frames), dtype=np.uint8)
        flow_fit_residual_px = np.full(
            (len(labels), n_frames), np.nan, dtype=np.float32,
        )
        flow_consistency = np.full(
            (len(labels), n_frames), -1, dtype=np.int8,
        )
        flow_collision_overlap = np.full(
            (len(labels), n_frames), np.nan, dtype=np.float32,
        )
        occlusion_fraction = np.full(
            (len(labels), n_frames), np.nan, dtype=np.float32,
        )
        visible_source_names = (
            "none", "sam_observed", "sam31_observed", "flow_reidentified",
            "flow_fused", "flow_predicted_visible",
            "sam31_observed_consistent", "static_consensus_visible",
            "robot_clipped_visible", "original_timeline",
        )
        visible_source_to_code = {
            name: index for index, name in enumerate(visible_source_names)
        }
        visible_source_codes = np.zeros(
            (len(labels), n_frames), dtype=np.uint8,
        )
        amodal_bbox_uv = np.full(
            (len(labels), n_frames, 4), np.nan, dtype=np.float32,
        )
        display_indices = np.zeros(len(labels), dtype=np.int32)
        node_by_label = {node.label: node for node in graph.nodes}
        for label_idx, label in enumerate(labels):
            node = node_by_label.get(label)
            if node is None:
                continue
            display_indices[label_idx] = int(
                node.display_index or label_idx + 1
            )
            for state in node.temporal_states:
                frame_idx = int(state.get("frame_idx", -1))
                if not 0 <= frame_idx < n_frames:
                    continue
                state_codes[label_idx, frame_idx] = state_to_code.get(
                    state.get("visibility_state", "unknown"), 0,
                )
                flow_confidence[label_idx, frame_idx] = float(
                    state.get("confidence", 0.0)
                )
                mask_source_codes[label_idx, frame_idx] = (
                    mask_source_to_code.get(
                        str(state.get("mask_source") or "none"), 0,
                    )
                )
                visible_source_codes[label_idx, frame_idx] = (
                    visible_source_to_code.get(str(
                        state.get("visible_mask_source")
                        or state.get("mask_source") or "none"
                    ), 0)
                )
                fraction = state.get("occlusion_fraction")
                if fraction is not None and np.isfinite(float(fraction)):
                    occlusion_fraction[label_idx, frame_idx] = float(fraction)
                residual = state.get("flow_fit_residual_px")
                if residual is not None and np.isfinite(float(residual)):
                    flow_fit_residual_px[label_idx, frame_idx] = float(residual)
                consistent = state.get("flow_consistent")
                if consistent is not None:
                    flow_consistency[label_idx, frame_idx] = int(bool(consistent))
                collision_overlap = state.get("flow_collision_overlap")
                if (
                    collision_overlap is not None
                    and np.isfinite(float(collision_overlap))
                ):
                    flow_collision_overlap[label_idx, frame_idx] = float(
                        collision_overlap
                    )
                box = state.get("amodal_bbox_uv")
                if box is not None and len(box) == 4:
                    amodal_bbox_uv[label_idx, frame_idx] = np.asarray(
                        box, dtype=np.float32,
                    )
        payload.update({
            "temporal_state_names": np.asarray(state_names, dtype=str),
            "temporal_state_codes": state_codes,
            "flow_confidence": flow_confidence,
            "mask_source_names": np.asarray(mask_source_names, dtype=str),
            "mask_source_codes": mask_source_codes,
            "flow_fit_residual_px": flow_fit_residual_px,
            "flow_consistency": flow_consistency,
            "flow_collision_overlap": flow_collision_overlap,
            "occlusion_fraction": occlusion_fraction,
            "visible_mask_source_names": np.asarray(
                visible_source_names, dtype=str,
            ),
            "visible_mask_source_codes": visible_source_codes,
            "amodal_bbox_uv": amodal_bbox_uv,
            "display_indices": display_indices,
        })
    if per_frame_depth is not None:
        depth_stack = np.full(
            (n_frames, height, width), np.nan, dtype=np.float32,
        )
        depth_valid = np.zeros(n_frames, dtype=bool)
        for frame_idx, depth in enumerate(per_frame_depth[:n_frames]):
            if depth is None:
                continue
            array = np.asarray(depth, dtype=np.float32)
            if array.shape != (height, width):
                continue
            depth_stack[frame_idx] = array
            depth_valid[frame_idx] = np.isfinite(array).any()
        payload["depth_m"] = depth_stack
        payload["depth_valid"] = depth_valid
    np.savez_compressed(
        path,
        **payload,
    )


def _first_frame_centroids(graph, per_frame_masks):
    """Locate every node represented in frame zero, including amodal boxes."""
    centroids = {}
    for node in graph.nodes:
        label = node.label
        masks = per_frame_masks.get(label)
        if masks is not None and len(masks) > 0 and masks[0] is not None:
            mask = np.asarray(masks[0]).astype(bool)
            if mask.any():
                centroid = mask_centroid(mask)
                if centroid is not None:
                    centroids[label] = np.asarray(centroid, dtype=np.float64)
                    continue

        states = getattr(node, "temporal_states", None) or ()
        state = states[0] if states else None
        box = state.get("amodal_bbox_uv") if state else None
        if box is None or len(box) != 4:
            continue
        box = np.asarray(box, dtype=np.float64)
        if not np.isfinite(box).all() or box[2] < box[0] or box[3] < box[1]:
            continue
        centroids[label] = np.asarray(
            [(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0],
            dtype=np.float64,
        )
    return centroids


def _first_frame_mst_topology(graph, per_frame_masks):
    """Compute one fixed MST using only formal metric relation pairs."""
    graph = _graph_render_view(graph)
    centroids = _first_frame_centroids(graph, per_frame_masks)
    labels = [node.label for node in graph.nodes]
    missing_centroids = [label for label in labels if label not in centroids]
    if missing_centroids:
        raise ValueError(
            "retained nodes missing frame-zero mask/amodal centers: "
            + ",".join(missing_centroids)
        )
    label_order = {label: index for index, label in enumerate(labels)}

    relation_descriptors = {}

    def add_relation(kind, edge):
        source = edge.get("source")
        target = edge.get("target")
        if source not in centroids or target not in centroids or source == target:
            return
        key = frozenset((source, target))
        relation_descriptors.setdefault(key, []).append({
            "edge_kind": kind,
            "edge_source": source,
            "edge_target": target,
        })

    for edge in graph.static_edges:
        add_relation("static", edge)
    for edge in graph.dynamic_edges:
        add_relation("dynamic", edge)

    candidates = []
    for source, target in combinations(labels, 2):
        key = frozenset((source, target))
        descriptors = relation_descriptors.get(key, ())
        if descriptors:
            candidate = min(
                descriptors,
                key=lambda item: (
                    item["edge_kind"],
                    item["edge_source"],
                    item["edge_target"],
                ),
            ).copy()
        else:
            continue
        distance = float(np.linalg.norm(
            centroids[source] - centroids[target]
        ))
        candidate.update({
            "source": source,
            "target": target,
            "first_frame_distance": distance,
            "distance_source": "first_frame_image_centroid_px",
            "sort_weight": distance,
            "source_order": label_order[source],
            "target_order": label_order[target],
        })
        candidates.append(candidate)

    parent = {label: label for label in labels}
    rank = {label: 0 for label in labels}

    def find(label):
        while parent[label] != label:
            parent[label] = parent[parent[label]]
            label = parent[label]
        return label

    def union(source, target):
        source_root = find(source)
        target_root = find(target)
        if source_root == target_root:
            return False
        if rank[source_root] < rank[target_root]:
            source_root, target_root = target_root, source_root
        parent[target_root] = source_root
        if rank[source_root] == rank[target_root]:
            rank[source_root] += 1
        return True

    selected = []
    for candidate in sorted(
        candidates,
        key=lambda item: (
            item["sort_weight"],
            item["source_order"],
            item["target_order"],
        ),
    ):
        if not union(candidate["source"], candidate["target"]):
            continue
        selected.append({
            key: value for key, value in candidate.items()
            if key not in ("sort_weight", "source_order", "target_order")
        })
        if len(selected) == max(len(labels) - 1, 0):
            break

    if len(selected) != max(len(labels) - 1, 0):
        raise ValueError("formal metric relations do not span retained nodes")

    return {
        "schema_version": 1,
        "algorithm": "kruskal_first_frame_formal_metric_edge_mst",
        "source_frame": 0,
        "coordinate_space": "image_2d",
        "purpose": "visualization_topology_only",
        "formal_relation_measurement": True,
        "weight": "euclidean_mask_or_amodal_centroid_distance_px",
        "topology_fixed_across_video": True,
        "nodes": labels,
        "excluded_nodes": [],
        "edges": selected,
    }


def _render_mask_scene_graph(
    *,
    images_np,
    graph: HybridSceneGraph,
    per_frame_masks,
    color_of,
    out_dir: Path,
    upscale: int,
    fps: int,
    seed_idx: int,
    per_frame_amodal_masks=None,
):
    """Render actual propagated masks with image-space graph connections."""
    graph = _graph_render_view(graph)
    node_by_label = {node.label: node for node in graph.nodes}
    labels = [node.label for node in graph.nodes]
    conflicted = {
        label
        for conflict in graph.identity_conflicts
        for label in conflict["labels"]
    }
    static_edge_lookup = {
        (edge["source"], edge["target"]): edge
        for edge in graph.static_edges
    }
    dynamic_samples = {
        (edge["source"], edge["target"]): {
            int(sample["frame_idx"]): sample for sample in edge["samples"]
        }
        for edge in graph.dynamic_edges
    }
    mst = _first_frame_mst_topology(graph, per_frame_masks)
    with open(out_dir / "visualization_mst.json", "w") as stream:
        json.dump(mst, stream, indent=2, ensure_ascii=False, allow_nan=False)
    snapshots = {
        0: out_dir / "hybrid_scene_graph_mask_initial.png",
        int(seed_idx): out_dir / "hybrid_scene_graph_mask_seed.png",
        len(images_np) - 1: out_dir / "hybrid_scene_graph_mask_final.png",
    }
    video_path = out_dir / "hybrid_scene_graph_mask.mp4"

    with RGBVideoWriter(video_path, fps=fps) as writer:
        for frame_idx, image in enumerate(images_np):
            height, width = image.shape[:2]
            frame = cv2.resize(
                image,
                (width * upscale, height * upscale),
                interpolation=cv2.INTER_NEAREST,
            )
            centroids = {}
            badges = []
            rows = []
            for object_idx, label in enumerate(labels):
                node = node_by_label[label]
                temporal_state = (
                    node.temporal_states[frame_idx]
                    if frame_idx < len(node.temporal_states) else None
                )
                color = (
                    (145, 145, 145)
                    if label in conflicted
                    or node.geometry_status not in ("valid", "image_2d_only")
                    else color_of[label]
                )
                mask = per_frame_masks[label][frame_idx]
                published_visible = (
                    temporal_state is None
                    or bool(temporal_state.get(
                        "published_visible_mask",
                        temporal_state.get("observed", False),
                    ))
                )
                if published_visible and mask is not None and np.asarray(mask).any():
                    mask_up = cv2.resize(
                        np.asarray(mask).astype(np.uint8),
                        (width * upscale, height * upscale),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                    frame = overlay_mask(
                        frame, mask_up, color, alpha=0.36,
                        contour_thickness=2,
                    )
                    centroid = mask_centroid(mask_up)
                    if centroid is not None:
                        centroids[label] = (
                            int(round(centroid[0])),
                            int(round(centroid[1])),
                        )
                        badges.append((
                            centroids[label],
                            str(node.display_index or object_idx + 1), color,
                        ))
                amodal_mask = None
                if per_frame_amodal_masks is not None:
                    timeline = per_frame_amodal_masks.get(label, ())
                    if frame_idx < len(timeline):
                        amodal_mask = timeline[frame_idx]
                draw_amodal = bool(
                    temporal_state is not None
                    and temporal_state.get("visibility_state")
                    in {"partially_occluded", "fully_occluded"}
                    and amodal_mask is not None
                    and np.asarray(amodal_mask).any()
                )
                if draw_amodal:
                    amodal_up = cv2.resize(
                        np.asarray(amodal_mask, dtype=np.uint8),
                        (width * upscale, height * upscale),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    contours, _ = cv2.findContours(
                        amodal_up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE,
                    )
                    dash = max(4, 4 * upscale)
                    for contour in contours:
                        points = contour.reshape(-1, 2)
                        for point_idx in range(len(points) - 1):
                            if (point_idx // dash) % 2 == 0:
                                cv2.line(
                                    frame,
                                    tuple(points[point_idx]),
                                    tuple(points[point_idx + 1]),
                                    color, 2, cv2.LINE_AA,
                                )
                    amodal_centroid = mask_centroid(amodal_up.astype(bool))
                    if amodal_centroid is not None:
                        centroids[label] = (
                            int(round(amodal_centroid[0])),
                            int(round(amodal_centroid[1])),
                        )
                        if not any(badge[1] == str(
                            node.display_index or object_idx + 1
                        ) for badge in badges):
                            badges.append((
                                centroids[label],
                                str(node.display_index or object_idx + 1), color,
                            ))
                elif not published_visible and temporal_state is not None:
                    box = temporal_state.get("amodal_bbox_uv")
                    if box is not None and len(box) == 4:
                        x0, y0, x1, y1 = [
                            int(round(float(value) * upscale)) for value in box
                        ]
                        dash = max(4, 4 * upscale)
                        for x in range(x0, x1, dash * 2):
                            cv2.line(
                                frame, (x, y0), (min(x + dash, x1), y0),
                                color, 1, cv2.LINE_AA,
                            )
                            cv2.line(
                                frame, (x, y1), (min(x + dash, x1), y1),
                                color, 1, cv2.LINE_AA,
                            )
                        for y in range(y0, y1, dash * 2):
                            cv2.line(
                                frame, (x0, y), (x0, min(y + dash, y1)),
                                color, 1, cv2.LINE_AA,
                            )
                            cv2.line(
                                frame, (x1, y), (x1, min(y + dash, y1)),
                                color, 1, cv2.LINE_AA,
                            )
                        centroids[label] = (
                            int(round((x0 + x1) / 2)),
                            int(round((y0 + y1) / 2)),
                        )
                        badges.append((
                            centroids[label],
                            str(node.display_index or object_idx + 1), color,
                        ))

                details = [
                    f"{node.role} / {node.geometry_status} / c={node.confidence:.2f}",
                ]
                if temporal_state is not None:
                    details.append(
                        f"visibility={temporal_state.get('visibility_state')} "
                        f"motion={temporal_state.get('motion_state')} "
                        f"interaction={temporal_state.get('interaction_state')}"
                    )
                    occluded_by = temporal_state.get("occluded_by") or []
                    if occluded_by:
                        details.append(
                            "occluded_by " + ", ".join(
                                f"#{node_by_label[value].display_index}"
                                if value in node_by_label else value
                                for value in occluded_by
                            )
                        )
                if node.role == "manipulated_object":
                    span = (
                        f"{node.trajectory_span_m:.2f}m"
                        if node.trajectory_span_m is not None else "invalid"
                    )
                    details.append(
                        f"shape={node.shape_mode} evidence={node.interaction_evidence} span={span}"
                    )
                else:
                    relation = next((
                        samples.get(frame_idx)
                        for (source_label, target_label), samples
                        in dynamic_samples.items()
                        if target_label == label
                    ), None)
                    delta = (
                        relation.get("delta_xyz_m")
                        if relation else None
                    )
                    if delta is None and relation:
                        delta = relation.get("delta_uv_normalized")
                    if relation and delta is not None:
                        values = list(delta)
                        if len(values) >= 3:
                            delta_text = (
                                f"dxyz [{values[0]:+.2f},{values[1]:+.2f},"
                                f"{values[2]:+.2f}]m"
                            )
                        else:
                            delta_text = (
                                f"dxy [{values[0]:+.2f},{values[1]:+.2f}] norm"
                            )
                        details.append(
                            "dynamic " + delta_text
                        )
                    if relation and relation.get("relations"):
                        details.append(
                            "relations=" + ",".join(relation["relations"])
                        )
                    elif label in conflicted:
                        details.append("relation unavailable: identity conflict")
                rows.append((
                    color,
                    f"[{node.display_index or object_idx + 1}] "
                    f"{node.display_name or node.semantic_label or label}",
                    tuple([f"id {label}"] + details),
                ))

            active_deformation_events = [
                event for event in getattr(graph, "deformation_events", ())
                if int(event.get("start_frame", -1)) <= frame_idx
                <= int(event.get("end_frame", -1))
            ]
            for event in active_deformation_events:
                source_region = event.get("source_region") or {}
                target_region = event.get("target_region") or {}
                source_box = source_region.get("bbox_uv")
                target_box = target_region.get("bbox_uv")
                if source_box is None or target_box is None:
                    continue
                source_box = [int(round(float(value) * upscale)) for value in source_box]
                target_box = [int(round(float(value) * upscale)) for value in target_box]
                cv2.rectangle(
                    frame, (source_box[0], source_box[1]),
                    (source_box[2], source_box[3]), (255, 96, 72), 2,
                )
                cv2.rectangle(
                    frame, (target_box[0], target_box[1]),
                    (target_box[2], target_box[3]), (72, 220, 120), 2,
                )
                source_center = (
                    int(round((source_box[0] + source_box[2]) / 2)),
                    int(round((source_box[1] + source_box[3]) / 2)),
                )
                target_center = (
                    int(round((target_box[0] + target_box[2]) / 2)),
                    int(round((target_box[1] + target_box[3]) / 2)),
                )
                cv2.arrowedLine(
                    frame, source_center, target_center,
                    (255, 210, 64), 2, cv2.LINE_AA, tipLength=0.12,
                )
                fold_axis = (event.get("fold_axis") or {}).get("endpoints_uv")
                if fold_axis is not None and len(fold_axis) == 2:
                    endpoints = [
                        tuple(int(round(float(value) * upscale)) for value in point)
                        for point in fold_axis
                    ]
                    cv2.line(
                        frame, endpoints[0], endpoints[1],
                        (196, 96, 255), 2, cv2.LINE_AA,
                    )
                draw_text(
                    frame, "deformation source -> target",
                    (source_box[0], max(14, source_box[1] - 5)),
                    (255, 210, 64), 0.38, 1,
                )

            # Draw only the frame-zero MST. Its node pairs never change; a
            # current dynamic sample affects the edge color/label, not whether
            # that pair belongs to the visualization topology.
            for edge_index, topology_edge in enumerate(mst["edges"]):
                source = centroids.get(topology_edge["source"])
                target = centroids.get(topology_edge["target"])
                if source is None or target is None:
                    continue

                edge_kind = topology_edge["edge_kind"]
                relation = None
                if edge_kind == "dynamic":
                    relation = dynamic_samples.get((
                        topology_edge["edge_source"],
                        topology_edge["edge_target"],
                    ), {}).get(frame_idx)
                    relation_valid = bool(
                        relation and relation.get("valid")
                    )
                    edge_color = (
                        (35, 175, 75)
                        if relation_valid and relation.get("trusted")
                        else (245, 158, 11)
                        if relation_valid else (165, 165, 165)
                    )
                    thickness = 2
                elif edge_kind == "static":
                    relation = static_edge_lookup.get((
                        topology_edge["edge_source"],
                        topology_edge["edge_target"],
                    ))
                    edge_color = (195, 195, 195)
                    thickness = 1
                else:
                    raise ValueError(
                        f"unsupported visualization edge kind: {edge_kind}"
                    )

                cv2.line(
                    frame, source, target, edge_color,
                    thickness, cv2.LINE_AA,
                )
                distance = None
                confidence = 0.0
                relations = None
                if relation is not None:
                    try:
                        candidate = float(relation.get("center_distance_m"))
                    except (TypeError, ValueError):
                        candidate = float("nan")
                    if np.isfinite(candidate):
                        distance = candidate
                        relations = relation.get("relations")
                    try:
                        confidence = float(relation.get("confidence", 0.0))
                    except (TypeError, ValueError):
                        confidence = 0.0
                _draw_edge_distance_label(
                    frame, source, target, distance, edge_color,
                    edge_index=edge_index,
                    relations=relations,
                    confidence=confidence,
                )
            for center, badge, color in badges:
                draw_badge(frame, center, badge, color)

            seed_tag = "  SEED" if frame_idx == seed_idx else ""
            draw_text(
                frame, f"frame {frame_idx}{seed_tag}", (10, 22),
                (255, 255, 255), 0.52, 1,
            )
            panel = make_info_panel(
                frame.shape[0],
                "Mask scene graph",
                header_lines=(
                    "dynamic: " + (
                        ", ".join(graph.manipulated_objects)
                        if graph.manipulated_objects else "unknown"
                    ),
                    f"graph: {'trusted' if graph.quality['trusted'] else 'approximate'}",
                    f"edges: frame-0 formal metric MST fixed ({len(mst['edges'])}/{len(mst['nodes'])} nodes)",
                    "green edge=trusted  amber=edge approximate",
                    "edge label=metric distance + confidence (m only)",
                    f"deformation events active: {len(active_deformation_events)}",
                ),
                rows=rows,
            )
            canvas = append_side_panel(frame, panel)
            writer.write(canvas)
            if frame_idx in snapshots:
                save_rgb_image(snapshots[frame_idx], canvas)
    return video_path


def _write_fallback_visualization(
    *,
    episode,
    camera,
    images_np,
    instances,
    temporal_analysis,
    per_frame_masks,
    per_frame_mask_scores,
    selection,
    tracking_source,
    out_dir,
    upscale,
    fps,
    seed_idx,
    reasons,
    logger,
    segmentation_provenance=None,
):
    """Persist a debug-only 2-D graph; formal runners never call this path."""
    n_frames = len(images_np)
    height, width = images_np[0].shape[:2]
    if instances:
        graph = build_image_space_scene_graph(
            instances=instances,
            temporal_analysis=temporal_analysis,
            image_shape=(height, width),
            n_frames=n_frames,
            support_surface_name=selection.support_surface_name,
            task_instruction=selection.task_instruction,
            tracking_source=tracking_source,
            fallback_reasons=reasons,
        )
    else:
        graph = structural_fallback_scene_graph(
            n_frames=n_frames,
            reasons=list(reasons) + ["no_object_instances"],
            task_instruction=selection.task_instruction,
            tracking_source=tracking_source,
        )
    violations = validate_scene_graph_v3(graph, expected_frames=n_frames)
    if violations:
        raise ValueError(
            "fallback scene graph invalid: " + ",".join(violations)
        )
    payload = _json_ready({
        **graph,
        "episode": int(episode),
        "camera": camera,
        "objects": [
            {
                "instance_id": instance.instance_id,
                "label": instance.label,
                "display_name": instance.display_name,
            }
            for instance in instances
        ],
        "object_source": selection.source,
        "segmentation_backend": segmentation_provenance or {},
        "calibration": {
            "quality_status": "unavailable",
            "approximate": True,
            "fallback_source": "image_2d",
        },
    })
    for filename in ("hybrid_scene_graph.json", "scene_graph_v3.json"):
        with open(out_dir / filename, "w") as stream:
            json.dump(
                payload, stream, indent=2, ensure_ascii=False,
                allow_nan=False,
            )

    if instances:
        labels = [str(instance.instance_id) for instance in instances]
        color_of = {
            label: DEFAULT_PALETTE_RGB[index % len(DEFAULT_PALETTE_RGB)]
            for index, label in enumerate(labels)
        }
        render_graph = _graph_render_view(graph)
        cache_path = out_dir / "hybrid_scene_graph_masks.npz"
        _save_mask_cache(
            cache_path,
            labels,
            per_frame_masks,
            per_frame_mask_scores,
            (height, width),
            n_frames,
            graph=render_graph,
        )
        video_path = _render_mask_scene_graph(
            images_np=images_np,
            graph=render_graph,
            per_frame_masks=per_frame_masks,
            color_of=color_of,
            out_dir=out_dir,
            upscale=upscale,
            fps=fps,
            seed_idx=seed_idx,
        )
    else:
        video_path = out_dir / "hybrid_scene_graph_mask.mp4"
        snapshots = {
            0: out_dir / "hybrid_scene_graph_mask_initial.png",
            n_frames - 1: out_dir / "hybrid_scene_graph_mask_final.png",
        }
        with RGBVideoWriter(video_path, fps=fps) as writer:
            for frame_idx, image in enumerate(images_np):
                frame = cv2.resize(
                    image,
                    (width * upscale, height * upscale),
                    interpolation=cv2.INTER_NEAREST,
                )
                panel = make_info_panel(
                    frame.shape[0],
                    "Structural scene graph fallback",
                    header_lines=(
                        f"frame {frame_idx}",
                        "scene_root retained; object detection unavailable",
                        "reasons: " + ", ".join(reasons),
                    ),
                    rows=(),
                )
                canvas = append_side_panel(frame, panel)
                writer.write(canvas)
                if frame_idx in snapshots:
                    save_rgb_image(snapshots[frame_idx], canvas)

    for compatibility_name in ("hybrid_scene_graph.mp4", "scene_graph.mp4"):
        compatibility_path = out_dir / compatibility_name
        if (
            not compatibility_path.exists()
            and not compatibility_path.is_symlink()
        ):
            compatibility_path.symlink_to(video_path.name)
    logger.warning(
        "Saved non-empty %s fallback graph and visualization: %s",
        graph.get("graph_mode"), video_path,
    )
    return payload


def _write_metric_rejection(
    *,
    episode,
    camera,
    n_frames,
    instances,
    selection,
    tracking_source,
    out_dir,
    reasons,
    logger,
    failure_stage,
    alignment=None,
    segmentation_provenance=None,
    images_np=None,
    upscale=1,
    fps=5,
    seed_idx=0,
    hybrid_graph=None,
    temporal_analysis=None,
    target_recovery_diagnostics=None,
):
    """Persist an auditable failed annotation without any 2-D relations."""
    calibration_status = str(
        getattr(alignment, "quality_status", "unavailable")
    )
    quality_report = dict(
        getattr(alignment, "quality_report", None) or {}
    )
    resolved_motion_policy = dict(
        getattr(hybrid_graph, "motion_policy", None)
        or getattr(temporal_analysis, "motion_policy", None)
        or {}
    )
    resolved_recovery = dict(
        target_recovery_diagnostics
        or resolved_motion_policy.get("manipulated_object_recovery")
        or {}
    )
    payload = metric_scene_graph_rejection(
        n_frames=n_frames,
        reasons=reasons,
        instances=instances or (),
        task_instruction=selection.task_instruction,
        tracking_source=tracking_source or "unavailable",
        failure_stage=failure_stage,
        calibration_status=calibration_status,
        calibration_confidence={
            "ok": 1.0, "weak": 0.5, "invalid": 0.2,
        }.get(calibration_status, 0.0),
        calibration_reasons=quality_report.get("reasons") or (),
        motion_policy=resolved_motion_policy,
        recovery_diagnostics=resolved_recovery,
    )
    payload.update({
        "episode": int(episode),
        "camera": camera,
        "objects": [
            {
                "instance_id": instance.instance_id,
                "label": instance.label,
                "display_name": instance.display_name,
            }
            for instance in (instances or ())
        ],
        "object_source": selection.source,
        "segmentation_backend": segmentation_provenance or {},
    })
    if alignment is not None:
        payload["calibration"].update({
            "quality_report": quality_report,
            "transform": {
                "R_cb": np.asarray(alignment.R_cb).tolist(),
                "t_cb": np.asarray(alignment.t_cb).tolist(),
                "scale": float(alignment.scale),
            },
        })
    if hybrid_graph is not None:
        instance_diagnostics = []
        for node in getattr(hybrid_graph, "nodes", ()):
            frames = list(getattr(node, "frame_geometry", None) or ())
            source_counts = {}
            invalid_frames = []
            invalid_frame_diagnostics = []
            predicted_uncertainties = []
            for item in frames:
                source = str(getattr(item, "source", "unknown"))
                source_counts[source] = source_counts.get(source, 0) + 1
                if not bool(getattr(item, "valid", False)):
                    invalid_frame = int(getattr(item, "frame_idx", -1))
                    invalid_frames.append(invalid_frame)
                    invalid_frame_diagnostics.append({
                        "frame_idx": invalid_frame,
                        "source": source,
                        "uncertainty_m": (
                            float(getattr(item, "uncertainty_m"))
                            if getattr(item, "uncertainty_m", None) is not None
                            and np.isfinite(getattr(item, "uncertainty_m"))
                            else None
                        ),
                        "quality_flags": list(getattr(
                            item, "quality_flags", (),
                        )),
                    })
                if any(token in source for token in (
                    "prediction", "interpolation", "endpoint_hold",
                    "flow_predicted",
                )):
                    uncertainty = getattr(item, "uncertainty_m", None)
                    if uncertainty is not None and np.isfinite(uncertainty):
                        predicted_uncertainties.append(float(uncertainty))
            instance_diagnostics.append({
                "instance_id": str(getattr(node, "label", "unknown")),
                "required_for_instruction": bool(getattr(
                    node, "required_for_instruction", False,
                )),
                "instruction_role": str(getattr(
                    node, "instruction_role", "unknown",
                )),
                "geometry_status_before_rejection": str(getattr(
                    node, "geometry_status", "unknown",
                )),
                "identity_confidence": float(getattr(
                    node, "identity_confidence", 0.0,
                )),
                "valid_metric_frames": len(frames) - len(invalid_frames),
                "total_frames": len(frames),
                "invalid_frame_indices": invalid_frames,
                "invalid_frame_diagnostics": invalid_frame_diagnostics,
                "frame_source_counts": source_counts,
                "maximum_prediction_uncertainty_p95_m": (
                    max(predicted_uncertainties)
                    if predicted_uncertainties else None
                ),
            })
        payload["rejection_diagnostics"] = {
            "manipulated_object_before_rejection": getattr(
                hybrid_graph, "manipulated_object", None,
            ),
            "manipulated_objects_before_rejection": list(getattr(
                hybrid_graph, "manipulated_objects", (),
            )),
            "fatal_reasons": list(getattr(
                hybrid_graph, "fatal_reasons", (),
            )),
            "manipulated_object_recovery": resolved_recovery,
            "instances": instance_diagnostics,
        }
    payload = _json_ready(payload)
    violations = validate_scene_graph_v3(
        payload,
        expected_frames=n_frames,
        require_metric=True,
        allow_rejection=True,
    )
    if violations:
        raise ValueError(
            "invalid metric rejection record: " + ",".join(violations)
        )
    output_path = Path(out_dir)
    for stale_name in (
        "hybrid_scene_graph_topdown.png",
        "hybrid_scene_graph_initial.png",
        "hybrid_scene_graph_final.png",
        "hybrid_scene_graph_masks.npz",
        "calibration_reprojection.png",
    ):
        (output_path / stale_name).unlink(missing_ok=True)
    for filename in (
        "hybrid_scene_graph.json",
        "scene_graph_v3.json",
        "annotation_rejection.json",
        "scene_graph.json",
    ):
        with open(output_path / filename, "w") as stream:
            json.dump(
                payload, stream, indent=2, ensure_ascii=False,
                allow_nan=False,
            )
    with open(output_path / "calibration_quality.json", "w") as stream:
        json.dump(
            payload["calibration"], stream, indent=2,
            ensure_ascii=False, allow_nan=False,
        )

    # A previous resumable attempt may have left a 2-D fallback video in the
    # episode directory.  Replace it with an explicit rejection visualization
    # so a failed metric annotation can never look like a successful graph.
    if images_np:
        frames = [np.asarray(image) for image in images_np]
        height, width = frames[0].shape[:2]
        video_path = output_path / "hybrid_scene_graph_mask.mp4"
        snapshot_paths = {
            0: output_path / "hybrid_scene_graph_mask_initial.png",
            max(len(frames) - 1, 0): (
                output_path / "hybrid_scene_graph_mask_final.png"
            ),
            int(np.clip(seed_idx, 0, max(len(frames) - 1, 0))): (
                output_path / "hybrid_scene_graph_mask_seed.png"
            ),
        }
        reason_lines = [
            f"reason: {reason}" for reason in payload["annotation_status"]["reasons"][:6]
        ]
        with RGBVideoWriter(video_path, fps=fps) as writer:
            for frame_idx, image in enumerate(frames):
                frame = cv2.resize(
                    image,
                    (width * max(int(upscale), 1), height * max(int(upscale), 1)),
                    interpolation=cv2.INTER_NEAREST,
                )
                draw_text(
                    frame, "ANNOTATION REJECTED", (10, 24),
                    (255, 92, 92), 0.62, 2,
                )
                panel = make_info_panel(
                    frame.shape[0],
                    "Metric scene graph",
                    header_lines=(
                        f"frame {frame_idx}",
                        "success: false",
                        f"failure_stage: {failure_stage}",
                        f"calibration: {calibration_status}",
                        "formal relations: none",
                        *reason_lines,
                    ),
                    rows=(),
                )
                canvas = append_side_panel(frame, panel)
                writer.write(canvas)
                if frame_idx in snapshot_paths:
                    save_rgb_image(snapshot_paths[frame_idx], canvas)

        for compatibility_name in ("hybrid_scene_graph.mp4", "scene_graph.mp4"):
            compatibility_path = output_path / compatibility_name
            if compatibility_path.exists() or compatibility_path.is_symlink():
                compatibility_path.unlink()
            compatibility_path.symlink_to(video_path.name)
        # This file describes the fixed 2-D drawing topology.  It is useful on
        # successful visualizations, but retaining one from an earlier failed
        # attempt would be misleading for a relation-free rejection record.
        (output_path / "visualization_mst.json").unlink(missing_ok=True)
    logger.error(
        "Rejected metric annotation for ep%03d at %s: %s",
        int(episode), failure_stage, ",".join(reasons),
    )
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=int, default=5)
    parser.add_argument("--episode-end", type=int, default=None,
                        help="Run episodes from --episode to --episode-end (inclusive)")
    parser.add_argument("--camera", type=str, default="image_0")
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument(
        "--grounded-sam2-socket",
        type=str,
        default="/tmp/gsam2_hf.sock",
        help=(
            "Grounded-SAM2 Unix socket. Multiple visualization workers can "
            "target separate service replicas on different GPUs."
        ),
    )
    parser.add_argument(
        "--segmentation-backend",
        choices=("grounded_sam2", "sam3", "sam3.1"),
        default="sam3.1",
    )
    parser.add_argument("--sam31-socket", default="/tmp/sam3.1.sock")
    parser.add_argument(
        "--object-mask-mode",
        choices=("keyframe_propagation", "sam31_every_frame"),
        default="keyframe_propagation",
        help=(
            "Object-mask generation strategy. sam31_every_frame performs "
            "independent SAM3.1 segmentation on every video frame and then "
            "associates masks into persistent identities."
        ),
    )
    parser.add_argument("--objects", type=str, default=None,
                        help="Comma-separated object names; overrides --object-list and the LLM")
    parser.add_argument("--object-list", type=str,
                        default="data/bridge_anno_all_object_list_only/"
                                "object_list_53192ep_20260402_133649/object_list.json")
    add_output_arguments(parser)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.30)
    parser.add_argument("--upscale", type=int, default=3)
    args = parser.parse_args(argv)

    episodes = ([args.episode] if args.episode_end is None
                else list(range(args.episode, args.episode_end + 1)))
    return execute_episode_batch("scene_graph", args, episodes, run_episode)


def _build_scene_graph(object_metrics, alignment, labels):
    """Build a base-frame relational scene graph from camera-frame metrics."""
    builder = SceneGraphBuilder3D()
    sub = {lab: object_metrics[lab] for lab in labels if lab in object_metrics}
    # Metrics from estimate_single_frame(alignment_3d=...) are already in base
    # frame, so do NOT transform again here.
    return builder.build_from_metrics(sub, detection_result=None, alignment_3d=None)


def run_episode(episode, args):
    episode_output_dir = Path(args.output_dir) / f"ep{episode:03d}"
    episode_output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        __file__, log_file=episode_output_dir / "run.log", force_new=True,
    )
    logger.info(f"\n{'='*60}\nEpisode {episode} (scene-graph reproj video)\n{'='*60}")
    camera = args.camera

    loader = LeRobotLoader(DATA_DIR, image_key=f"observation.images.{camera}", verbose=False)
    loader.load()
    images, states = [], []
    for step in loader.iter_episode(episode):
        images.append(step['image'])
        states.append(step['state'])
        if len(images) >= args.max_frames:
            break
    states = np.array(states)
    images_np = [np.array(img) for img in images]
    n_frames = len(images_np)
    H, W = images_np[0].shape[:2]
    eef_positions, eef_quaternions = extract_bridge_eef_data(states)
    gripper_states = get_gripper_states(states, 'bridge')

    cotracker_client = CoTrackerClient(url="http://localhost:5051")
    depth_client = DepthClient(host="localhost", port=5050)
    config = get_default_config("bridge")
    config.calibration.metric_intrinsics_profile = getattr(
        args, "intrinsics_profile", "legacy_d435",
    )
    config.services.grounded_sam2_socket = getattr(
        args, "grounded_sam2_socket", "/tmp/gsam2_hf.sock",
    )
    config.services.sam31_socket = getattr(
        args, "sam31_socket", "/tmp/sam3.1.sock",
    )
    config.services.segmentation_backend = getattr(
        args, "segmentation_backend", "sam3.1",
    )
    segmentation_client = build_segmentation_client(
        config.services,
        backend=config.services.segmentation_backend,
        logger=logger,
    )

    selection = resolve_episode_objects(
        episode, images[n_frames // 2], args.objects, args.object_list,
    )
    identified_objects = list(selection.labels)
    support_surface_name = selection.support_surface_name
    if (
        support_surface_name
        and support_surface_name.lower()
        not in {label.lower() for label in identified_objects}
    ):
        identified_objects.append(support_surface_name)
    reference_frame_indices = resolve_reference_frames(
        n_frames, selection.reference_frame_indices,
    )
    logger.info(
        "Objects [%s]: %s | support=%r",
        selection.source, identified_objects, support_surface_name,
    )

    object_mask_mode = getattr(
        args, "object_mask_mode", "keyframe_propagation",
    )
    if object_mask_mode == "sam31_every_frame":
        if config.services.segmentation_backend != "sam3.1":
            raise ValueError(
                "sam31_every_frame object masks require --segmentation-backend "
                "sam3.1"
            )
        instances, tracking_source = discover_and_track_instances_every_frame(
            logger,
            segmentation_client,
            images,
            identified_objects,
            reference_frame_indices,
            requested_label=selection.interaction_object,
            task_instruction=selection.task_instruction,
        )
    else:
        instances, tracking_source = discover_and_track_instances(
            logger,
            segmentation_client,
            images,
            identified_objects,
            reference_frame_indices,
        )
    if not instances and not (
        object_mask_mode == "sam31_every_frame"
        and selection.interaction_object
    ):
        return _write_metric_rejection(
            episode=episode,
            camera=camera,
            n_frames=n_frames,
            instances=[],
            selection=selection,
            tracking_source=tracking_source,
            out_dir=episode_output_dir,
            reasons=["object_segmentation_unavailable"],
            logger=logger,
            failure_stage="object_segmentation",
            images_np=images_np,
            upscale=args.upscale,
            fps=args.fps,
            segmentation_provenance=segmentation_backend_provenance(
                segmentation_client,
            ),
        )
    for display_index, instance in enumerate(instances, start=1):
        instance.display_index = display_index
    eef_track_result = None
    robot_occluder_track = None
    metric_failure_reasons = []
    temporal_analysis = None
    target_recovery_diagnostics = {}
    try:
        eef_track_result = track_episode_eef(
            logger,
            config,
            segmentation_client,
            cotracker_client,
            camera,
            images_np,
            eef_positions,
        )
    except Exception as exc:
        # Calibration retains its existing retry path. Temporal analysis can
        # still run without robot masks, but will report that evidence absent.
        logger.exception(
            "EEF pretracking for temporal occlusion failed; calibration will "
            "retry: %s",
            exc,
        )
    try:
        robot_occluder_track = track_robot_occluder_masks(
            logger,
            segmentation_client,
            images,
            dataset_name="bridge",
            eef_masks=(
                eef_track_result.masks
                if eef_track_result is not None else None
            ),
            initial_reference_count=int(getattr(
                config.detection, "robot_occluder_initial_references", 6,
            )),
            maximum_reference_count=int(getattr(
                config.detection, "robot_occluder_max_references", 10,
            )),
            minimum_coverage=float(getattr(
                config.detection, "robot_occluder_min_coverage", 0.80,
            )),
        )
    except Exception as exc:
        logger.exception(
            "Whole-arm occluder tracking failed; using EEF-only evidence: %s",
            exc,
        )
    try:
        detection = config.detection
        temporal_analysis, target_recovery_diagnostics = (
            build_temporal_analysis_with_target_recovery(
            images=images,
            instances=instances,
            segmentation_client=segmentation_client,
            cotracker_client=cotracker_client,
            dataset_name="bridge",
            task_instruction=selection.task_instruction,
            requested_manipulated_object=selection.interaction_object,
            expected_object_labels=identified_objects,
            eef_points_2d=(
                eef_track_result.points_2d
                if eef_track_result is not None else None
            ),
            eef_masks=(
                eef_track_result.masks
                if eef_track_result is not None else None
            ),
            robot_occluder_masks=(
                robot_occluder_track.masks
                if robot_occluder_track is not None else None
            ),
            robot_occluder_source=(
                robot_occluder_track.source
                if robot_occluder_track is not None else None
            ),
            gripper_states=gripper_states,
            logger=logger,
            recovery_options={
                "enabled": bool(getattr(
                    detection, "target_recovery_enabled", True,
                )) and object_mask_mode == "sam31_every_frame",
                "aggregate_enabled": bool(getattr(
                    detection, "target_recovery_aggregate_enabled", True,
                )),
                "max_frames": int(getattr(
                    detection, "target_recovery_max_frames", 8,
                )),
                "max_seconds": float(getattr(
                    detection, "target_recovery_max_seconds", 10.0,
                )),
                "box_threshold": float(getattr(
                    detection, "target_recovery_box_threshold", 0.20,
                )),
                "text_threshold": float(getattr(
                    detection, "target_recovery_text_threshold", 0.15,
                )),
                "minimum_direct_ratio": float(getattr(
                    detection, "target_recovery_min_direct_ratio", 0.08,
                )),
                "minimum_track_score": float(getattr(
                    detection, "target_recovery_min_track_score", 0.55,
                )),
                "minimum_margin": float(getattr(
                    detection, "target_recovery_min_margin", 0.15,
                )),
                "batch_items": int(getattr(
                    detection, "sam31_batch_items", 128,
                )),
            },
            )
        )
        if target_recovery_diagnostics.get("accepted"):
            tracking_source += "+target_roi_recovery"
        if (
            target_recovery_diagnostics.get(
                "instruction_reference_recovery", {},
            ).get("accepted_labels")
        ):
            tracking_source += "+instruction_reference_recovery"
    except Exception as exc:
        temporal_analysis = None
        logger.exception(
            "Temporal object analysis failed; preserving SAM2 masks: %s", exc,
        )
    if not instances:
        return _write_metric_rejection(
            episode=episode,
            camera=camera,
            n_frames=n_frames,
            instances=[],
            selection=selection,
            tracking_source=tracking_source,
            out_dir=episode_output_dir,
            reasons=["requested_target_recovery_failed"],
            logger=logger,
            failure_stage="object_segmentation",
            images_np=images_np,
            upscale=args.upscale,
            fps=args.fps,
            segmentation_provenance=segmentation_backend_provenance(
                segmentation_client,
            ),
            temporal_analysis=temporal_analysis,
            target_recovery_diagnostics=target_recovery_diagnostics,
        )
    seed_idx = choose_instance_seed_frame(
        instances, reference_frame_indices, n_frames,
    )
    seed_image = images[seed_idx]
    (
        seed_objects,
        per_frame_masks,
        per_frame_mask_scores,
        instance_labels,
        display_names,
    ) = instance_tracking_maps(instances, seed_idx)
    ordered_labels = [instance.instance_id for instance in instances]
    color_of = {
        lab: DEFAULT_PALETTE_RGB[i % len(DEFAULT_PALETTE_RGB)]
        for i, lab in enumerate(ordered_labels)
    }
    if not seed_objects:
        return _write_metric_rejection(
            episode=episode,
            camera=camera,
            n_frames=n_frames,
            instances=instances,
            selection=selection,
            tracking_source=tracking_source,
            out_dir=episode_output_dir,
            reasons=["metric_seed_unavailable"],
            logger=logger,
            failure_stage="metric_seed",
            images_np=images_np,
            upscale=args.upscale,
            fps=args.fps,
            seed_idx=seed_idx,
            segmentation_provenance=segmentation_backend_provenance(
                segmentation_client,
            ),
            temporal_analysis=temporal_analysis,
            target_recovery_diagnostics=target_recovery_diagnostics,
        )

    # ---- calibration + base-frame OBB metrics + per-frame depths (good path) ----
    try:
        (
            object_metrics,
            alignment,
            K,
            per_frame_depth,
            scene_auxiliary,
        ) = estimate_aligned_scene(
            logger, config, segmentation_client, cotracker_client, depth_client,
            camera, images, images_np, seed_image, seed_idx, seed_objects,
            eef_positions, eef_quaternions, gripper_states, H, W,
            support_surface_name,
            return_auxiliary=True,
            eef_track_result=eef_track_result,
        )
    except Exception as exc:
        logger.exception(
            "Metric scene estimation failed; rejecting annotation: %s", exc,
        )
        return _write_metric_rejection(
            episode=episode,
            camera=camera,
            n_frames=n_frames,
            instances=instances,
            selection=selection,
            tracking_source=tracking_source,
            out_dir=episode_output_dir,
            reasons=[f"metric_scene_failed:{type(exc).__name__}"],
            logger=logger,
            failure_stage="metric_scene",
            images_np=images_np,
            upscale=args.upscale,
            fps=args.fps,
            seed_idx=seed_idx,
            segmentation_provenance=segmentation_backend_provenance(
                segmentation_client,
            ),
            temporal_analysis=temporal_analysis,
            target_recovery_diagnostics=target_recovery_diagnostics,
        )
    if alignment is None:
        return _write_metric_rejection(
            episode=episode,
            camera=camera,
            n_frames=n_frames,
            instances=instances,
            selection=selection,
            tracking_source=tracking_source,
            out_dir=episode_output_dir,
            reasons=["calibration_unavailable"],
            logger=logger,
            failure_stage="calibration",
            images_np=images_np,
            upscale=args.upscale,
            fps=args.fps,
            seed_idx=seed_idx,
            segmentation_provenance=segmentation_backend_provenance(
                segmentation_client,
            ),
            temporal_analysis=temporal_analysis,
            target_recovery_diagnostics=target_recovery_diagnostics,
        )
    robot_overlap_diagnostics = flag_robot_overlapping_instances(
        instances,
        (
            robot_occluder_track.masks
            if robot_occluder_track is not None
            else scene_auxiliary.get("eef_masks")
        ),
    )
    rejected_robot_instances = [
        item["instance_id"]
        for item in robot_overlap_diagnostics if item["rejected"]
    ]
    if rejected_robot_instances:
        logger.warning(
            "Rejected persistent robot-overlap detections: %s",
            rejected_robot_instances,
        )

    hybrid_graph = None
    try:
        hybrid_graph = build_hybrid_scene_graph(
            labels=ordered_labels,
            requested_manipulated_object=selection.interaction_object,
            instance_labels=instance_labels,
            display_names=display_names,
            instance_identity={
                instance.instance_id: {
                    "confidence": instance.identity_confidence,
                    "semantic_confidence": instance.semantic_confidence,
                    "flags": instance.identity_flags,
                    "reference_frame_indices": instance.reference_frame_indices,
                    "first_visible_frame": instance.first_visible_frame,
                    "last_visible_frame": instance.last_visible_frame,
                    "display_index": instance.display_index,
                    "instance_kind": getattr(
                        instance, "instance_kind", "object",
                    ),
                    "aggregate_component_counts": list(getattr(
                        instance, "aggregate_component_counts", (),
                    )),
                    "recovery_diagnostics": dict(getattr(
                        instance, "recovery_diagnostics", {},
                    )),
                }
                for instance in instances
            },
            per_frame_masks=per_frame_masks,
            per_frame_mask_scores=per_frame_mask_scores,
            per_frame_depth=per_frame_depth,
            intrinsics=K,
            alignment=alignment,
            seed_object_metrics=object_metrics,
            eef_positions=eef_positions,
            eef_quaternions=eef_quaternions,
            gripper_states=gripper_states,
            support_surface_name=support_surface_name,
            task_instruction=selection.task_instruction,
            expected_object_labels=identified_objects,
            tracking_source=tracking_source,
            reference_frame_indices=reference_frame_indices,
            temporal_analysis=temporal_analysis,
            dataset_name="bridge",
        )
        graph_violations = validate_scene_graph_v3(
            hybrid_graph.to_dict(),
            expected_frames=n_frames,
            require_metric=True,
        )
        if graph_violations:
            metric_failure_reasons = list(dict.fromkeys(
                list(getattr(hybrid_graph, "fatal_reasons", ()))
                + list(graph_violations)
            ))
            raise ValueError(
                "invalid metric scene graph: " + ",".join(graph_violations)
            )
        # Rendering has a stricter frame-zero contract than serialization:
        # every retained node must participate in one fixed formal-relation
        # MST.  Check it here so a failure becomes an explicit metric
        # rejection rather than a half-written episode directory.
        try:
            _first_frame_mst_topology(hybrid_graph, per_frame_masks)
        except ValueError as topology_error:
            metric_failure_reasons = [
                "visualization_topology_incomplete:" + str(topology_error)
            ]
            raise
    except Exception as exc:
        logger.exception(
            "Metric graph construction failed; rejecting annotation: %s", exc,
        )
        return _write_metric_rejection(
            episode=episode,
            camera=camera,
            n_frames=n_frames,
            instances=instances,
            selection=selection,
            tracking_source=tracking_source,
            out_dir=episode_output_dir,
            reasons=(
                metric_failure_reasons
                or [f"metric_graph_failed:{type(exc).__name__}"]
            ),
            logger=logger,
            failure_stage="metric_scene_graph",
            alignment=alignment,
            images_np=images_np,
            upscale=args.upscale,
            fps=args.fps,
            seed_idx=seed_idx,
            segmentation_provenance=segmentation_backend_provenance(
                segmentation_client,
            ),
            hybrid_graph=hybrid_graph,
            temporal_analysis=temporal_analysis,
            target_recovery_diagnostics=target_recovery_diagnostics,
        )
    logger.info(
        "Hybrid graph: manipulated=%r (%s), static_edges=%d, dynamic_edges=%d, "
        "quality=%s",
        hybrid_graph.manipulated_object,
        hybrid_graph.manipulated_object_source,
        len(hybrid_graph.static_edges),
        len(hybrid_graph.dynamic_edges),
        "trusted" if hybrid_graph.quality["trusted"] else "approximate",
    )
    hybrid_graph.metadata["robot_overlap_diagnostics"] = (
        robot_overlap_diagnostics
    )
    hybrid_graph.metadata["robot_occluder"] = (
        {
            "source": robot_occluder_track.source,
            "reference_frame_indices": list(
                robot_occluder_track.reference_frame_indices
            ),
            "coverage": round(robot_occluder_track.coverage, 4),
            "eef_containment": round(
                robot_occluder_track.eef_containment, 4,
            ),
            "degraded": bool(robot_occluder_track.degraded),
            "diagnostics": dict(robot_occluder_track.diagnostics),
        }
        if robot_occluder_track is not None else None
    )
    retained_ids = {node.label for node in hybrid_graph.nodes}
    ordered_labels = [
        instance_id for instance_id in ordered_labels
        if instance_id in retained_ids
    ]

    # ---- scene graph (base frame) ----
    scene_graph = _build_scene_graph(object_metrics, alignment, ordered_labels)
    logger.info(f"Scene graph: {len(scene_graph.nodes)} nodes, {len(scene_graph.relations)} relations")

    # ---- per-frame 3D positions of all objects (for JSON) ----
    per_frame_positions = {lab: [] for lab in ordered_labels}
    for fi in range(n_frames):
        d = per_frame_depth[fi]
        for lab in ordered_labels:
            m = per_frame_masks[lab][fi]
            p = per_frame_center_base(m, d, K, alignment) if m is not None else None
            per_frame_positions[lab].append(None if p is None else [round(float(v), 4) for v in p])

    # ---- render video ----
    up = args.upscale
    out_dir = episode_output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / "hybrid_scene_graph.mp4"
    hybrid_nodes = {node.label: node for node in hybrid_graph.nodes}
    dynamic_frames = {
        instance_id: {
            item.frame_idx: item
            for item in (hybrid_nodes[instance_id].frame_geometry or [])
        }
        for instance_id in hybrid_graph.manipulated_objects
        if instance_id in hybrid_nodes
    }
    dynamic_samples = {
        (edge["source"], edge["target"]): {
            sample["frame_idx"]: sample for sample in edge["samples"]
        }
        for edge in hybrid_graph.dynamic_edges
    }

    iou_accum, err_accum = [], []
    seed_ious, seed_errs = [], []
    with RGBVideoWriter(video_path, fps=args.fps) as writer:
        for fi in range(n_frames):
            frame = cv2.resize(
                images_np[fi], (W * up, H * up),
                interpolation=cv2.INTER_NEAREST,
            )
            frame_ious, frame_errs = [], []
            object_rows = []
            for object_idx, lab in enumerate(ordered_labels):
                node = hybrid_nodes.get(lab)
                metrics = object_metrics.get(lab)
                color = (
                    color_of[lab]
                    if node is not None and node.geometry_status == "valid"
                    else (145, 145, 145)
                )
                current_geometry = dynamic_frames.get(lab, {}).get(fi)
                obb_center = (
                    current_geometry.center_base
                    if current_geometry is not None and current_geometry.valid
                    else node.center_base if node is not None else None
                )
                obb_extents = (
                    current_geometry.extents_m
                    if current_geometry is not None and current_geometry.valid
                    and current_geometry.extents_m is not None
                    else node.extents_m if node is not None else None
                )
                obb_rotation = (
                    current_geometry.rotation_base
                    if current_geometry is not None and current_geometry.valid
                    and current_geometry.rotation_base is not None
                    else node.rotation_base if node is not None else None
                )
                if (
                    node is None
                    or obb_center is None
                    or obb_rotation is None
                    or obb_extents is None
                ):
                    status = node.geometry_status if node is not None else "unavailable"
                    object_rows.append((
                        color,
                        f"[{object_idx + 1}] {display_names.get(lab, lab)}",
                        (f"id {lab}  geometry {status}",),
                    ))
                    continue

                corners = build_obb_corners(
                    obb_center, obb_extents, obb_rotation,
                )
                projected_corners = project_base_to_pixel(
                    corners, alignment.R_cb, alignment.t_cb,
                    float(alignment.scale), K,
                )
                polygon_mask = rasterize_projected_base_obb_mask(
                    obb_center, obb_extents, obb_rotation,
                    alignment.R_cb, alignment.t_cb, float(alignment.scale), K,
                    (H, W),
                )
                if polygon_mask.any():
                    polygon_up = cv2.resize(
                        polygon_mask.astype(np.uint8), (W * up, H * up),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                    frame = overlay_mask(
                        frame, polygon_up, color, alpha=args.alpha,
                        contour_thickness=0,
                    )
                draw_wireframe(
                    frame, projected_corners * up, OBB_EDGES, color, thickness=2,
                )

                center_uv = project_base_to_pixel(
                    np.asarray(obb_center).reshape(1, 3),
                    alignment.R_cb, alignment.t_cb,
                    float(alignment.scale), K,
                )[0]
                if np.all(np.isfinite(center_uv)):
                    draw_badge(
                        frame, center_uv * up,
                        str(node.display_index or object_idx + 1), color,
                    )

                frame_mask = per_frame_masks[lab][fi]
                iou = float("nan")
                error = float("nan")
                if frame_mask is not None and frame_mask.sum() >= 50:
                    iou = mask_iou(polygon_mask, frame_mask)
                    ys, xs = np.where(frame_mask)
                    ground_truth_center = np.array([xs.mean(), ys.mean()])
                    if np.all(np.isfinite(center_uv)):
                        error = float(np.linalg.norm(center_uv - ground_truth_center))
                    frame_ious.append(iou)
                    if np.isfinite(error):
                        frame_errs.append(error)
                    if fi == seed_idx:
                        seed_ious.append(iou)
                        if np.isfinite(error):
                            seed_errs.append(error)

                dimensions = " x ".join(f"{value * 100:.0f}" for value in obb_extents) + " cm"
                quality = (
                    f"IoU {iou:.2f}  err {error:.1f}px"
                    if np.isfinite(iou)
                    else "mask unavailable"
                )
                extra_lines = [dimensions, quality]
                if lab in hybrid_graph.manipulated_objects:
                    extra_lines.append(
                        f"dynamic motion={node.motion_state} "
                        f"shape={node.shape_mode} conf={node.confidence:.2f}"
                    )
                else:
                    relation_entry = next((
                        (source, samples.get(fi))
                        for (source, target), samples in dynamic_samples.items()
                        if target == lab and samples.get(fi) is not None
                    ), None)
                    relation_source, relation = (
                        relation_entry if relation_entry is not None
                        else (None, None)
                    )
                    if relation and relation.get("delta_xyz_m") is not None:
                        dx, dy, dz = relation["delta_xyz_m"]
                        extra_lines.append(
                            f"{display_names.get(relation_source, relation_source)} dxyz "
                            f"[{dx:+.2f},{dy:+.2f},{dz:+.2f}]m"
                        )
                        if relation.get("relations"):
                            extra_lines.append(
                                "relations=" + ",".join(relation["relations"])
                            )
                object_rows.append((
                    color,
                    f"[{node.display_index or object_idx + 1}] "
                    f"{display_names.get(lab, lab)}",
                    tuple([f"id {lab}"] + extra_lines),
                ))

            iou_accum.extend(frame_ious)
            err_accum.extend(frame_errs)
            frame_iou = np.mean(frame_ious) if frame_ious else float("nan")
            frame_error = np.mean(frame_errs) if frame_errs else float("nan")
            running_iou = np.mean(iou_accum) if iou_accum else float("nan")
            running_error = np.mean(err_accum) if err_accum else float("nan")
            seed_tag = "  SEED" if fi == seed_idx else ""
            draw_text(
                frame, f"frame {fi}{seed_tag}", (10, 22),
                (255, 255, 255), 0.52, 1,
            )
            panel = make_info_panel(
                frame.shape[0],
                f"Scene graph / episode {episode}",
                header_lines=(
                    "dynamic: " + (
                        ", ".join(
                            display_names.get(value, value)
                            for value in hybrid_graph.manipulated_objects
                        ) if hybrid_graph.manipulated_objects else "unknown"
                    ),
                    f"frame: IoU {frame_iou:.2f}  err {frame_error:.1f}px",
                    f"graph: {'trusted' if hybrid_graph.quality['trusted'] else 'approximate'}",
                ),
                rows=object_rows,
            )
            canvas = append_side_panel(frame, panel)
            writer.write(canvas)
            if fi == seed_idx:
                save_rgb_image(out_dir / "preview.png", canvas)

    mean_iou = float(np.mean(iou_accum)) if iou_accum else float('nan')
    mean_err = float(np.mean(err_accum)) if err_accum else float('nan')
    seed_iou = float(np.mean(seed_ious)) if seed_ious else float('nan')
    seed_err = float(np.mean(seed_errs)) if seed_errs else float('nan')
    logger.info(f"Saved scene-graph video: {video_path}")
    # Seed-frame is apples-to-apples with the eval (metrics estimated there);
    # the all-frame mean additionally reflects per-frame mask drift / motion.
    logger.info(f"  SEED-frame reproj OBB mask IoU={seed_iou:.3f}, center err={seed_err:.2f}px")
    logger.info(f"  all-frame  reproj OBB mask IoU mean={mean_iou:.3f}, center err mean={mean_err:.2f}px")

    # ---- actual mask scene graph (image-space companion visualization) ----
    mask_cache_path = out_dir / "hybrid_scene_graph_masks.npz"
    _save_mask_cache(
        mask_cache_path,
        ordered_labels,
        per_frame_masks,
        per_frame_mask_scores,
        (H, W),
        n_frames,
        per_frame_depth=per_frame_depth,
        graph=hybrid_graph,
        raw_masks={
            instance.instance_id: instance.raw_masks
            for instance in instances
        },
        amodal_masks={
            instance.instance_id: instance.amodal_masks
            for instance in instances
        },
        robot_occluder_masks=(
            robot_occluder_track.masks
            if robot_occluder_track is not None else None
        ),
    )
    mask_video_path = _render_mask_scene_graph(
        images_np=images_np,
        graph=hybrid_graph,
        per_frame_masks=per_frame_masks,
        color_of=color_of,
        out_dir=out_dir,
        upscale=up,
        fps=args.fps,
        seed_idx=seed_idx,
        per_frame_amodal_masks={
            instance.instance_id: instance.amodal_masks
            for instance in instances
        },
    )
    logger.info("Saved actual-mask scene graph video: %s", mask_video_path)
    logger.info("Saved render-only mask cache: %s", mask_cache_path)

    # ---- canonical hybrid scene graph and visual summaries ----
    hybrid_payload = hybrid_graph.to_dict()
    hybrid_payload.update({
        "episode": int(episode),
        "camera": camera,
        "objects": [
            {
                "instance_id": instance.instance_id,
                "label": instance.label,
                "display_name": instance.display_name,
            }
            for instance in instances
            if instance.instance_id in retained_ids
        ],
        "object_source": selection.source,
        "segmentation_backend": segmentation_backend_provenance(
            segmentation_client,
        ),
        "calibration": {
            # Keep the top-level calibration contract in sync with the
            # detailed quality report.  Cross-validated ``weak`` fits are
            # publishable (but never trusted), so treating ``success`` as an
            # alias for ``trusted`` made the strict writer reject otherwise
            # valid production graphs after they had already been built.
            "success": alignment.quality_status in {"ok", "weak"},
            "publishable": bool(
                (alignment.quality_report or {}).get(
                    "publishable",
                    alignment.quality_status in {"ok", "weak"},
                )
            ),
            "trusted": alignment.quality_status == "ok",
            "status": alignment.quality_status,
            "confidence": {
                "ok": 1.0, "weak": 0.5, "invalid": 0.2,
            }.get(alignment.quality_status, 0.0),
            "reasons": list(
                (alignment.quality_report or {}).get("reasons") or ()
            ),
            "quality_status": alignment.quality_status,
            "approximate": bool(alignment.approximate),
            "fallback_source": alignment.fallback_source,
            "transform": {
                "R_cb": alignment.R_cb.tolist(),
                "t_cb": alignment.t_cb.tolist(),
                "scale": float(alignment.scale),
            },
            "quality_report": alignment.quality_report,
            "quality_artifact": "calibration_quality.json",
        },
        "reprojection_quality": {
            "seed_frame_obb_mask_iou": seed_iou,
            "seed_frame_center_reproj_err_px": seed_err,
            "all_frame_obb_mask_iou_mean": mean_iou,
            "all_frame_center_reproj_err_px_mean": mean_err,
        },
    })
    hybrid_payload = _json_ready(hybrid_payload)
    # A successful overwrite supersedes any rejection record from an earlier
    # resumable attempt in the same episode directory.
    (out_dir / "annotation_rejection.json").unlink(missing_ok=True)
    hybrid_json_path = out_dir / "hybrid_scene_graph.json"
    with open(hybrid_json_path, "w") as f:
        json.dump(
            hybrid_payload, f, indent=2, ensure_ascii=False, allow_nan=False,
        )
    scene_graph_v3_path = out_dir / "scene_graph_v3.json"
    with open(scene_graph_v3_path, "w") as f:
        json.dump(
            hybrid_payload, f, indent=2, ensure_ascii=False, allow_nan=False,
        )

    topdown_path = out_dir / "hybrid_scene_graph_topdown.png"
    initial_path = out_dir / "hybrid_scene_graph_initial.png"
    final_path = out_dir / "hybrid_scene_graph_final.png"
    _render_hybrid_topdown(hybrid_graph, topdown_path)
    _render_hybrid_snapshot(hybrid_graph, "initial", initial_path)
    _render_hybrid_snapshot(hybrid_graph, "final", final_path)

    # Keep the historical video name available without duplicating the file.
    compatibility_video = out_dir / "scene_graph.mp4"
    if not compatibility_video.exists() and not compatibility_video.is_symlink():
        compatibility_video.symlink_to(video_path.name)

    logger.info(f"Saved canonical hybrid scene graph: {hybrid_json_path}")
    logger.info(f"Saved production-schema scene graph V3: {scene_graph_v3_path}")
    logger.info(
        "Saved graph summaries: %s, %s, %s",
        topdown_path, initial_path, final_path,
    )

    # ---- deprecated scene_graph.json compatibility envelope ----
    sg_dict = scene_graph.to_dict()
    out = {
        "deprecated": True,
        "replacement": "scene_graph_v3.json",
        "episode": int(episode),
        "camera": camera,
        "n_frames": int(n_frames),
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
        "reproj_quality": {
            "seed_frame_obb_mask_iou": seed_iou,
            "seed_frame_center_reproj_err_px": seed_err,
            "all_frame_obb_mask_iou_mean": mean_iou,
            "all_frame_center_reproj_err_px_mean": mean_err,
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
        "scene_graph": sg_dict,
        "hybrid_scene_graph": {
            "artifact": "scene_graph_v3.json",
            "schema_version": hybrid_payload["schema_version"],
            "graph_type": hybrid_payload["graph_type"],
        },
        "per_frame_positions_base": per_frame_positions,
    }
    json_path = out_dir / "scene_graph.json"
    with open(json_path, "w") as f:
        json.dump(
            _json_ready(out), f, indent=2, ensure_ascii=False, allow_nan=False,
        )
    if alignment.quality_report is not None:
        with open(out_dir / "calibration_quality.json", "w") as f:
            json.dump(
                _json_ready(alignment.quality_report), f, indent=2,
                ensure_ascii=False, allow_nan=False,
            )
    logger.info(f"Saved deprecated compatibility JSON: {json_path}")


def _estimate_scene(logger, config, gsam2_client, cotracker_client,
                    depth_client, camera, images, images_np, seed_image,
                    seed_idx, seed_objects, eef_positions, eef_quaternions,
                    gripper_states, H, W, support_surface_name, n_frames):
    """Backward-compatible wrapper around the production scene estimator."""
    del n_frames
    return estimate_aligned_scene(
        logger, config, gsam2_client, cotracker_client, depth_client,
        camera, images, images_np, seed_image, seed_idx, seed_objects,
        eef_positions, eef_quaternions, gripper_states, H, W,
        support_surface_name,
    )



if __name__ == "__main__":
    main()
