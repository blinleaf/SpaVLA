#!/usr/bin/env python3
"""Aggregate Scene Graph V3 quality and create a stratified audit manifest."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional

# Keep this script runnable directly without importing the model pipeline.
# ``test_evaluator_uncertainty_limit_matches_production_validator`` prevents
# this audit limit from drifting from the production validator.
MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M = 0.032
METRIC_COMPLETE_POLICY_VERSION = "metric_complete_v4_target_verified"


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _contains_na(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"n/a", "metric n/a"}
    if isinstance(value, dict):
        return any(_contains_na(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_na(item) for item in value)
    return False


def _episode_id(path: Path, payload: Dict[str, Any]) -> Optional[int]:
    if isinstance(payload.get("episode"), int):
        return int(payload["episode"])
    # Prefer the concrete result filename. Range directories such as
    # ``bridge_ep004_007`` otherwise make every contained annotation look like
    # episode 4 because their earlier ``ep004`` token wins the regex search.
    filename_match = re.search(r"episode_(\d+)", path.name)
    if filename_match:
        return int(filename_match.group(1))
    parent_match = re.fullmatch(r"ep(\d+)", path.parent.name)
    if parent_match:
        return int(parent_match.group(1))
    match = re.search(r"(?:ep|episode_)(\d+)", str(path))
    return int(match.group(1)) if match else None


def _load_graph(path: Path) -> Optional[Dict[str, Any]]:
    try:
        payload = json.loads(path.read_text())
    except Exception:
        return None
    if payload.get("schema_version") == 3:
        return payload
    graph = payload.get("scene_graph_v3")
    return graph if isinstance(graph, dict) else None


def find_graphs(root: Path) -> Iterable[tuple[Path, Dict[str, Any]]]:
    preferred = list(root.rglob("scene_graph_v3.json"))
    preferred_directories = {path.parent for path in preferred}
    annotations = [
        path for path in root.rglob("*_annotation.json")
        if path.parent not in preferred_directories
    ]
    paths = preferred + annotations
    for path in sorted(paths):
        graph = _load_graph(path)
        if graph is not None:
            yield path, graph


def summarize_graph(path: Path, graph: Dict[str, Any]) -> Dict[str, Any]:
    instances = graph.get("instances") or graph.get("nodes") or []
    static_edges = graph.get("static_edges") or []
    dynamic_edges = graph.get("dynamic_edges") or []
    samples = [
        sample
        for edge in dynamic_edges
        for sample in (edge.get("samples") or [])
    ]
    all_edges = static_edges + samples
    valid_edges = [edge for edge in all_edges if edge.get("valid")]
    trusted_edges = [edge for edge in valid_edges if edge.get("trusted")]
    axis_decisions = 3 * len(valid_edges)
    abstained_axes = sum(len(edge.get("abstained_axes") or []) for edge in valid_edges)
    center_jitter = []
    observation_ratios = []
    low_identity = 0
    low_semantic = 0
    single_reference = 0
    for instance in instances:
        std = instance.get("center_std_m")
        if isinstance(std, list) and len(std) >= 3 and all(_finite(v) for v in std[:3]):
            center_jitter.append(sum(float(v) ** 2 for v in std[:3]) ** 0.5)
        ratio = instance.get("observation_ratio")
        if _finite(ratio):
            observation_ratios.append(float(ratio))
        identity_confidence = instance.get("identity_confidence", 1.0)
        if _finite(identity_confidence) and float(identity_confidence) < 0.5:
            low_identity += 1
        semantic_confidence = instance.get("semantic_confidence", 1.0)
        if _finite(semantic_confidence) and float(semantic_confidence) < 0.25:
            low_semantic += 1
        if "single_reference_identity" in (
            instance.get("identity_flags") or []
        ):
            single_reference += 1
    metadata = graph.get("metadata") or {}
    multiplicity_unverified = (
        metadata.get("semantic_multiplicity_unverified") or []
    )
    identity_conflicts = list(graph.get("identity_conflicts") or [])
    conflict_resolutions = [
        conflict.get("resolution") or {}
        for conflict in identity_conflicts
    ]
    resolved_statuses = {
        "semantic_score_assignment",
        "semantic_alias_to_requested_target",
        "frame_quarantined",
    }
    unresolved_conflicts = sum(
        resolution.get("status") not in resolved_statuses
        for resolution in conflict_resolutions
    )
    fatal_conflicts = sum(
        bool(conflict.get("fatal", True)) for conflict in identity_conflicts
    )
    segment_changes = sum(
        max(0, len(edge.get("segments") or []) - 1)
        for edge in dynamic_edges
    )
    quality = graph.get("quality") or {}
    calibration = graph.get("calibration") or {}
    annotation_success = graph.get("success") is True
    manipulated_ids = {
        str(value) for value in (graph.get("manipulated_objects") or [])
    }
    incomplete_manipulated_frames = 0
    predicted_manipulated_frames = 0
    prediction_uncertainty_violations = 0
    prediction_uncertainties = []
    for instance in instances:
        if str(instance.get("instance_id")) not in manipulated_ids:
            continue
        for frame in (instance.get("frame_geometry") or []):
            if (
                not isinstance(frame, dict)
                or frame.get("valid") is not True
                or not isinstance(frame.get("center_base"), list)
                or len(frame.get("center_base")) != 3
                or not all(_finite(value) for value in frame.get("center_base"))
            ):
                incomplete_manipulated_frames += 1
                continue
            source = str(frame.get("source") or "")
            predicted = any(token in source for token in (
                "prediction", "interpolation", "endpoint_hold",
                "flow_predicted",
            ))
            if not predicted:
                continue
            predicted_manipulated_frames += 1
            uncertainty = frame.get("uncertainty_p95_m")
            if (
                not _finite(uncertainty)
                or float(uncertainty)
                > MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M
            ):
                prediction_uncertainty_violations += 1
            else:
                prediction_uncertainties.append(float(uncertainty))
    invalid_retained_relations = sum(
        edge.get("valid") is not True
        or not _finite(edge.get("center_distance_m"))
        or not isinstance(edge.get("delta_xyz_m"), list)
        or len(edge.get("delta_xyz_m")) != 3
        or not all(_finite(value) for value in edge.get("delta_xyz_m"))
        for edge in all_edges
    )
    policy = graph.get("annotation_policy") or {}
    target_validation = graph.get("manipulated_object_validation") or {}
    contains_na = _contains_na(graph)
    calibration_publishable = calibration.get("publishable") is True
    quality_report = calibration.get("quality_report") or {}
    depth_stabilization = (
        quality_report.get("depth_temporal_stabilization") or {}
    )
    metric_complete = bool(
        annotation_success
        and calibration_publishable
        and policy.get("version") == METRIC_COMPLETE_POLICY_VERSION
        and target_validation.get("status") == "verified"
        and incomplete_manipulated_frames == 0
        and prediction_uncertainty_violations == 0
        and invalid_retained_relations == 0
        and not contains_na
    )
    risk = (
        3 * fatal_conflicts
        + 2 * low_identity
        + low_semantic
        + single_reference
        + 2 * len(multiplicity_unverified)
        + (0 if quality.get("trusted") else 2)
        + sum(
            1 for instance in instances
            if instance.get("geometry_status") != "valid"
        )
        + min(segment_changes, 5)
        + (0 if annotation_success else 100)
        + (0 if metric_complete or not annotation_success else 100)
    )
    return {
        "path": str(path),
        "episode": _episode_id(path, graph),
        "success": annotation_success,
        "metric_complete": metric_complete,
        "metric_policy_version": policy.get("version"),
        "manipulated_object_validation_status": target_validation.get(
            "status"
        ),
        "manipulated_object_validation_reason": target_validation.get(
            "reason"
        ),
        "contains_na": contains_na,
        "discarded_instances": len(policy.get("discarded_instances") or []),
        "incomplete_manipulated_frames": incomplete_manipulated_frames,
        "predicted_manipulated_frames": predicted_manipulated_frames,
        "prediction_uncertainty_violations": (
            prediction_uncertainty_violations
        ),
        "maximum_prediction_uncertainty_p95_m": (
            max(prediction_uncertainties)
            if prediction_uncertainties else None
        ),
        "invalid_retained_relations": invalid_retained_relations,
        "deformation_events": len(graph.get("deformation_events") or []),
        "graph_mode": graph.get("graph_mode"),
        "calibration_success": calibration.get("success") is True,
        "calibration_publishable": calibration_publishable,
        "calibration_status": calibration.get("status", "unknown"),
        "metric_scale_status": quality_report.get("metric_scale_status"),
        "metric_verified": bool(quality_report.get("metric_verified", False)),
        "metric_model_type": quality_report.get("metric_model_type"),
        "metric_depth_bias_m": quality_report.get("metric_depth_bias_m"),
        "intrinsics_source": quality_report.get("intrinsics_source"),
        "metric_scale_cross_validated_weak": bool(
            quality_report.get("metric_scale_cross_validated_weak", False)
        ),
        "metric_validation_3d_p95_m": quality_report.get(
            "metric_validation_3d_p95_m"
        ),
        "metric_validation_3d_raw_p95_m": quality_report.get(
            "metric_validation_3d_raw_p95_m"
        ),
        "metric_validation_inlier_frames": quality_report.get(
            "metric_validation_inlier_frames", 0
        ),
        "metric_validation_outlier_frames": quality_report.get(
            "metric_validation_outlier_frames", 0
        ),
        "depth_temporal_stabilization_status": depth_stabilization.get(
            "status"
        ),
        "instances": len(instances),
        "identity_conflicts": len(identity_conflicts),
        "fatal_identity_conflicts": fatal_conflicts,
        "unresolved_identity_conflicts": unresolved_conflicts,
        "low_identity_instances": low_identity,
        "low_semantic_instances": low_semantic,
        "single_reference_instances": single_reference,
        "unverified_same_label_groups": len(multiplicity_unverified),
        "mean_observation_ratio": (
            mean(observation_ratios) if observation_ratios else None
        ),
        "mean_static_center_jitter_m": (
            mean(center_jitter) if center_jitter else None
        ),
        "valid_edges": len(valid_edges),
        "trusted_edges": len(trusted_edges),
        "trusted_edge_ratio": (
            len(trusted_edges) / len(valid_edges) if valid_edges else 0.0
        ),
        "axis_abstain_ratio": (
            abstained_axes / axis_decisions if axis_decisions else 0.0
        ),
        "dynamic_relation_segment_changes": segment_changes,
        "graph_trusted": bool(quality.get("trusted")),
        "risk_score": risk,
        "initial_frame": (
            (graph.get("snapshots") or {}).get("initial") or {}
        ).get("frame_idx"),
        "final_frame": (
            (graph.get("snapshots") or {}).get("final") or {}
        ).get("frame_idx"),
        "n_frames": graph.get("n_frames"),
    }


def _mean_metric(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
    values = [float(row[key]) for row in rows if _finite(row.get(key))]
    return mean(values) if values else None


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "episodes_found": len(rows),
        "episodes_successful": sum(row["success"] for row in rows),
        "episodes_rejected": sum(not row["success"] for row in rows),
        "episodes_metric_complete": sum(row["metric_complete"] for row in rows),
        "episodes_target_verified": sum(
            row.get("manipulated_object_validation_status") == "verified"
            for row in rows
        ),
        "target_validation_status_counts": {
            status: sum(
                str(
                    row.get("manipulated_object_validation_status")
                    or "missing"
                ) == status
                for row in rows
            )
            for status in sorted({
                str(row.get("manipulated_object_validation_status") or "missing")
                for row in rows
            })
        },
        "successful_with_contract_violation": sum(
            row["success"] and not row["metric_complete"] for row in rows
        ),
        "successful_with_na": sum(
            row["success"] and row["contains_na"] for row in rows
        ),
        "discarded_instances": sum(row["discarded_instances"] for row in rows),
        "incomplete_manipulated_frames": sum(
            row["incomplete_manipulated_frames"] for row in rows
        ),
        "predicted_manipulated_frames": sum(
            row["predicted_manipulated_frames"] for row in rows
        ),
        "prediction_uncertainty_violations": sum(
            row["prediction_uncertainty_violations"] for row in rows
        ),
        "invalid_retained_relations": sum(
            row["invalid_retained_relations"] for row in rows
        ),
        "deformation_events": sum(row["deformation_events"] for row in rows),
        "calibrations_successful": sum(
            row["calibration_success"] for row in rows
        ),
        "calibrations_publishable": sum(
            row["calibration_publishable"] for row in rows
        ),
        "metric_scale_cross_validated_weak": sum(
            row["metric_scale_cross_validated_weak"] for row in rows
        ),
        "metric_verified": sum(row["metric_verified"] for row in rows),
        "metric_model_type_counts": {
            model: sum(row["metric_model_type"] == model for row in rows)
            for model in sorted({
                str(row["metric_model_type"])
                for row in rows if row["metric_model_type"] is not None
            })
        },
        "metric_scale_status_counts": {
            status: sum(row["metric_scale_status"] == status for row in rows)
            for status in sorted({
                str(row["metric_scale_status"])
                for row in rows if row["metric_scale_status"] is not None
            })
        },
        "depth_temporal_stabilization_status_counts": {
            status: sum(
                row["depth_temporal_stabilization_status"] == status
                for row in rows
            )
            for status in sorted({
                str(row["depth_temporal_stabilization_status"])
                for row in rows
                if row["depth_temporal_stabilization_status"] is not None
            })
        },
        "episodes_trusted": sum(row["graph_trusted"] for row in rows),
        "total_instances": sum(row["instances"] for row in rows),
        "identity_conflicts": sum(row["identity_conflicts"] for row in rows),
        "unresolved_identity_conflicts": sum(
            row["unresolved_identity_conflicts"] for row in rows
        ),
        "low_identity_instances": sum(row["low_identity_instances"] for row in rows),
        "low_semantic_instances": sum(row["low_semantic_instances"] for row in rows),
        "single_reference_instances": sum(
            row["single_reference_instances"] for row in rows
        ),
        "unverified_same_label_groups": sum(
            row["unverified_same_label_groups"] for row in rows
        ),
        "mean_observation_ratio": _mean_metric(rows, "mean_observation_ratio"),
        "mean_static_center_jitter_m": _mean_metric(
            rows, "mean_static_center_jitter_m",
        ),
        "mean_trusted_edge_ratio": _mean_metric(rows, "trusted_edge_ratio"),
        "mean_axis_abstain_ratio": _mean_metric(rows, "axis_abstain_ratio"),
        "dynamic_relation_segment_changes": sum(
            row["dynamic_relation_segment_changes"] for row in rows
        ),
    }


def audit_manifest(rows: List[Dict[str, Any]], audit_size: int) -> List[Dict[str, Any]]:
    if not rows or audit_size <= 0:
        return []
    count = min(audit_size, len(rows))
    risky_count = min((count + 1) // 2, len(rows))
    selected = sorted(
        rows, key=lambda row: (-row["risk_score"], row["episode"] or -1),
    )[:risky_count]
    remaining = [
        row for row in sorted(rows, key=lambda row: row["episode"] or -1)
        if row not in selected
    ]
    needed = count - len(selected)
    if needed and remaining:
        if needed == 1:
            indices = [len(remaining) // 2]
        else:
            indices = [
                round(index * (len(remaining) - 1) / (needed - 1))
                for index in range(needed)
            ]
        selected.extend(remaining[index] for index in indices)
    output = []
    for row in sorted(selected, key=lambda item: item["episode"] or -1):
        n_frames = int(row["n_frames"] or 0)
        frames = [
            row["initial_frame"],
            n_frames // 2 if n_frames else None,
            row["final_frame"],
        ]
        output.append({
            "episode": row["episode"],
            "graph_path": row["path"],
            "frames": list(dict.fromkeys(
                int(frame) for frame in frames if frame is not None
            )),
            "risk_score": row["risk_score"],
            "manual_checks": [
                "instance_count_and_numbering",
                "identity_stability",
                "manipulated_instance",
                "trusted_spatial_relations",
                "obb_alignment",
            ],
        })
    return output


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--audit-size", type=int, default=20)
    args = parser.parse_args(argv)

    rows = [
        summarize_graph(path, graph)
        for path, graph in find_graphs(args.input_root)
    ]
    report = {
        "schema_version": 1,
        "input_root": str(args.input_root),
        "summary": aggregate(rows),
        "episodes": rows,
        "manual_audit": audit_manifest(rows, args.audit_size),
    }
    output = args.output or args.input_root / "scene_graph_v3_evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
