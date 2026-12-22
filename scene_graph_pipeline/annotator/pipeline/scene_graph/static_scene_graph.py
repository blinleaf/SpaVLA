"""Static metric scene graph construction from base-frame observations."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np


SUPPORT_KEYWORDS = (
    "table",
    "tabletop",
    "counter",
    "countertop",
    "surface",
    "sink",
    "stove",
    "burner",
    "tray",
    "board",
    "shelf",
)

BACKGROUND_KEYWORDS = (
    "wall",
    "camera",
    "mount",
    "cabinet",
    "background",
)


@dataclass(frozen=True)
class AxisConvention:
    """Semantic axes in robot base coordinates."""

    front_axis: int = 0
    front_sign: float = 1.0
    left_axis: int = 1
    left_sign: float = 1.0
    up_axis: int = 2
    up_sign: float = 1.0

    def project_front(self, vec: np.ndarray) -> float:
        return float(vec[self.front_axis] * self.front_sign)

    def project_left(self, vec: np.ndarray) -> float:
        return float(vec[self.left_axis] * self.left_sign)

    def project_up(self, vec: np.ndarray) -> float:
        return float(vec[self.up_axis] * self.up_sign)

    def horizontal_delta(self, vec: np.ndarray) -> np.ndarray:
        return np.array([self.project_front(vec), self.project_left(vec)], dtype=np.float64)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "front_axis": self.front_axis,
            "front_sign": self.front_sign,
            "left_axis": self.left_axis,
            "left_sign": self.left_sign,
            "up_axis": self.up_axis,
            "up_sign": self.up_sign,
            "labels": {
                "positive_front": "front",
                "positive_left": "left",
                "positive_up": "up",
            },
        }


@dataclass
class StaticObjectNode:
    name: str
    center_base: np.ndarray
    obb_extents: Optional[np.ndarray]
    n_observations: int
    confidence: float
    center_std_m: float
    support_type: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "center_base": _round_list(self.center_base),
            "obb_extents": None if self.obb_extents is None else _round_list(self.obb_extents),
            "n_observations": int(self.n_observations),
            "confidence": round(float(self.confidence), 4),
            "center_std_m": round(float(self.center_std_m), 4),
            "support_type": self.support_type,
        }


def classify_static_object(name: str) -> str:
    text = name.lower()
    if any(k in text for k in BACKGROUND_KEYWORDS):
        return "background_structure"
    if any(k in text for k in SUPPORT_KEYWORDS):
        return "support_surface"
    return "object"


def select_static_frame_indices(
    per_frame_positions: Mapping[str, Sequence[Optional[Sequence[float]]]],
    *,
    max_motion_m: float = 0.04,
    min_common_objects: int = 2,
    min_frames: int = 3,
) -> List[int]:
    """Select the longest contiguous low-motion frame window."""

    n_frames = max((len(v) for v in per_frame_positions.values()), default=0)
    if n_frames == 0:
        return []

    valid_frame = [False] * n_frames
    stable = [False] * n_frames
    for fi in range(n_frames):
        visible = [
            name for name, vals in per_frame_positions.items()
            if fi < len(vals) and vals[fi] is not None
        ]
        valid_frame[fi] = len(visible) > 0
        if fi == 0:
            stable[fi] = valid_frame[fi]
            continue
        displacements = []
        for vals in per_frame_positions.values():
            if fi >= len(vals) or vals[fi] is None or vals[fi - 1] is None:
                continue
            displacements.append(float(np.linalg.norm(_as_vec(vals[fi]) - _as_vec(vals[fi - 1]))))
        if len(displacements) >= min_common_objects:
            stable[fi] = float(np.median(displacements)) <= max_motion_m
        else:
            stable[fi] = valid_frame[fi]

    best_start, best_len = 0, 0
    cur_start, cur_len = 0, 0
    for fi, ok in enumerate(stable):
        if ok:
            if cur_len == 0:
                cur_start = fi
            cur_len += 1
            if cur_len > best_len:
                best_start, best_len = cur_start, cur_len
        else:
            cur_len = 0

    if best_len >= min_frames:
        return list(range(best_start, best_start + best_len))
    return [fi for fi, ok in enumerate(valid_frame) if ok]


def aggregate_static_nodes(
    per_frame_positions: Mapping[str, Sequence[Optional[Sequence[float]]]],
    *,
    frame_indices: Optional[Iterable[int]] = None,
    obb_extents_by_name: Optional[Mapping[str, Optional[Sequence[float]]]] = None,
    min_high_conf_observations: int = 3,
    stable_std_m: float = 0.04,
) -> List[StaticObjectNode]:
    indices = list(frame_indices) if frame_indices is not None else None
    nodes: List[StaticObjectNode] = []
    for name, vals in per_frame_positions.items():
        use_indices = indices if indices is not None else range(len(vals))
        pts = [_as_vec(vals[fi]) for fi in use_indices if fi < len(vals) and vals[fi] is not None]
        if not pts:
            continue
        arr = np.stack(pts, axis=0)
        center = np.median(arr, axis=0)
        std = float(np.mean(np.std(arr, axis=0))) if len(pts) > 1 else 0.0
        obs_score = min(1.0, len(pts) / float(max(1, min_high_conf_observations)))
        stability_score = max(0.0, 1.0 - std / max(stable_std_m, 1e-6))
        extents = None
        if obb_extents_by_name and obb_extents_by_name.get(name) is not None:
            extents = np.maximum(_as_vec(obb_extents_by_name[name]), 0.0)
        nodes.append(
            StaticObjectNode(
                name=name,
                center_base=center,
                obb_extents=extents,
                n_observations=len(pts),
                confidence=float(obs_score * stability_score),
                center_std_m=std,
                support_type=classify_static_object(name),
            )
        )
    return nodes


def build_static_scene_graph(
    nodes: Sequence[StaticObjectNode],
    *,
    axis: AxisConvention = AxisConvention(),
    relation_margin_m: float = 0.03,
    vertical_margin_m: float = 0.02,
    near_surface_gap_m: float = 0.05,
    include_background_edges: bool = False,
) -> Dict[str, Any]:
    edges = []
    for source, target in permutations(nodes, 2):
        if not include_background_edges and (
            source.support_type == "background_structure"
            or target.support_type == "background_structure"
        ):
            continue
        edges.append(
            describe_pairwise_relation(
                source,
                target,
                axis=axis,
                relation_margin_m=relation_margin_m,
                vertical_margin_m=vertical_margin_m,
                near_surface_gap_m=near_surface_gap_m,
            )
        )
    return {
        "coordinate_frame": "robot_base",
        "axis_convention": axis.to_dict(),
        "nodes": [n.to_dict() for n in nodes],
        "edges": edges,
    }


def describe_pairwise_relation(
    source: StaticObjectNode,
    target: StaticObjectNode,
    *,
    axis: AxisConvention = AxisConvention(),
    relation_margin_m: float = 0.03,
    vertical_margin_m: float = 0.02,
    near_surface_gap_m: float = 0.05,
) -> Dict[str, Any]:
    rel = source.center_base - target.center_base
    left_delta = axis.project_left(rel)
    front_delta = axis.project_front(rel)
    up_delta = axis.project_up(rel)
    horizontal_distance = float(np.linalg.norm(axis.horizontal_delta(rel)))
    center_distance = float(np.linalg.norm(rel))
    surface_gap = estimate_surface_gap(source, target, horizontal_distance)
    margin = max(relation_margin_m, 0.25 * median_horizontal_size(source, target))

    relations: List[str] = []
    confidences: Dict[str, float] = {}
    _append_axis_relation(relations, confidences, left_delta, margin, "left_of", "right_of")
    _append_axis_relation(relations, confidences, front_delta, margin, "in_front_of", "behind")
    _append_axis_relation(relations, confidences, up_delta, vertical_margin_m, "above", "below")

    if surface_gap <= near_surface_gap_m:
        relations.append("near")
        confidences["near"] = _confidence(near_surface_gap_m - surface_gap, near_surface_gap_m)
    elif horizontal_distance >= max(0.30, 4.0 * median_horizontal_size(source, target)):
        relations.append("far")
        confidences["far"] = _confidence(horizontal_distance - 0.30, 0.30)

    support_relation = _support_relation(source, target, vertical_margin_m)
    if support_relation:
        relations.append(support_relation)
        confidences[support_relation] = 1.0

    edge_conf = float(min(source.confidence, target.confidence))
    return {
        "source": source.name,
        "target": target.name,
        "relations": relations,
        "relation_confidence": {k: round(float(v * edge_conf), 4) for k, v in confidences.items()},
        "edge_confidence": round(edge_conf, 4),
        "distances": {
            "center_distance_m": round(center_distance, 4),
            "horizontal_distance_m": round(horizontal_distance, 4),
            "vertical_delta_m": round(up_delta, 4),
            "surface_gap_m": round(surface_gap, 4),
            "left_delta_m": round(left_delta, 4),
            "front_delta_m": round(front_delta, 4),
        },
    }


def estimate_surface_gap(
    source: StaticObjectNode,
    target: StaticObjectNode,
    horizontal_distance: Optional[float] = None,
) -> float:
    if horizontal_distance is None:
        horizontal_distance = float(np.linalg.norm(source.center_base[:2] - target.center_base[:2]))
    return float(max(0.0, horizontal_distance - _horizontal_radius(source) - _horizontal_radius(target)))


def median_horizontal_size(source: StaticObjectNode, target: StaticObjectNode) -> float:
    vals = []
    for node in (source, target):
        if node.obb_extents is not None and node.obb_extents.size >= 2:
            vals.extend([float(node.obb_extents[0]), float(node.obb_extents[1])])
    return float(np.median(vals)) if vals else 0.05


def _support_relation(
    source: StaticObjectNode,
    target: StaticObjectNode,
    vertical_margin_m: float,
) -> Optional[str]:
    if target.support_type != "support_surface" or source.support_type == "support_surface":
        return None
    if source.obb_extents is None or source.obb_extents.size < 3:
        return None
    source_bottom = float(source.center_base[2] - 0.5 * source.obb_extents[2])
    target_top = float(target.center_base[2])
    if target.obb_extents is not None and target.obb_extents.size >= 3:
        target_top = float(target.center_base[2] + 0.5 * target.obb_extents[2])
    if abs(source_bottom - target_top) <= max(0.04, 2.0 * vertical_margin_m):
        return "on"
    return None


def _append_axis_relation(
    relations: List[str],
    confidences: Dict[str, float],
    delta: float,
    margin: float,
    positive_name: str,
    negative_name: str,
) -> None:
    if delta > margin:
        relations.append(positive_name)
        confidences[positive_name] = _confidence(delta, margin)
    elif delta < -margin:
        relations.append(negative_name)
        confidences[negative_name] = _confidence(-delta, margin)


def _confidence(value: float, scale: float) -> float:
    return float(np.clip(value / max(scale, 1e-6), 0.0, 1.0))


def _horizontal_radius(node: StaticObjectNode) -> float:
    if node.obb_extents is None or node.obb_extents.size < 2:
        return 0.03
    return 0.5 * float(np.linalg.norm(node.obb_extents[:2]))


def _as_vec(value: Sequence[float]) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size < 3:
        raise ValueError(f"Expected 3D vector, got shape {arr.shape}")
    return arr[:3]


def _round_list(values: np.ndarray) -> List[float]:
    return [round(float(v), 4) for v in np.asarray(values).reshape(-1).tolist()]
