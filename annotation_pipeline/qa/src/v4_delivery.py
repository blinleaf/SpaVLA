"""Small versioned English delivery schema, separate from lossless audit records.

This is a serializer, not a QA validator. It never changes an answer, removes a
delivered pair, or transfers upstream geometry to a visually corrected object.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "spatial_qa_delivery_v1"


def delivery_path(run_root: Path, dataset: str, episode_idx: int) -> Path:
    return run_root / "annotations" / dataset / f"episode_{episode_idx:06d}_spatial_qa.json"


def _relative(path: str | None, root: str | None) -> str | None:
    if not path:
        return None
    if root:
        try:
            return Path(path).relative_to(root).as_posix()
        except ValueError:
            pass
    return str(path)


def _source(record: dict[str, Any]) -> dict[str, Any]:
    source = record.get("source") or {}
    roots = (record.get("input_config") or {}).get("dataset") or {}
    lerobot_root = roots.get("lerobot_root")
    graph_root = roots.get("scene_graph_root")
    annotation = _relative(source.get("annotation"), graph_root)
    layout = None
    if graph_root and annotation:
        layout = "flat" if Path(annotation).parts[0] == "annotations" else "sharded"
    result = {
        "lerobot": {
            "root": lerobot_root,
            "video": _relative(source.get("rgb_video"), lerobot_root),
            "camera": source.get("camera"),
        },
        "scene_graph": {
            "root": graph_root,
            "layout": layout,
            "annotation": annotation,
            "masks": _relative(source.get("masks"), graph_root),
        },
    }
    if source.get("multiview"):
        multiview = source["multiview"]
        result["multiview"] = {
            **multiview,
            "videos": {
                camera: {**row, "rgb_video": _relative(row["rgb_video"], lerobot_root)}
                for camera, row in multiview["videos"].items()
            },
        }
    return result


def _options(values: list[Any]) -> list[dict[str, Any]]:
    result = []
    for value in values:
        # Preserve even a malformed legacy option; do not guess or shuffle keys.
        text = str(value)
        match = re.fullmatch(r"([A-D])[.)]\s*(.*)", text, re.DOTALL)
        result.append({
            "label": match[1] if match else None,
            "text": match[2] if match else text,
        })
    return result


def _pair(pair: dict[str, Any]) -> dict[str, Any]:
    options = _options(pair.get("options_en") or [])
    if pair.get("question_format") == "multiple_choice" or options:
        question_format = "single_choice"
    elif pair.get("task_family") == "spatial_operation_instruction":
        question_format = "instruction"
    else:
        question_format = "direct_answer"
    metric = pair.get("metric")
    return {
        "id": pair["slot_id"],
        "task_family": pair.get("task_family"),
        "category": pair.get("category"),
        "subtype": pair.get("subtype"),
        "format": question_format,
        "frame_indices": list((pair.get("frame_refs") or {}).get("frames") or []),
        "question": pair.get("question_en"),
        "answer": pair.get("answer_en"),
        "options": options,
        "accepted": True,
        "metric": None if not metric else {
            "kind": metric.get("kind"),
            "value": metric.get("value_cm"),
            "unit": "cm",
            "interval": metric.get("interval_cm"),
            "verified": metric.get("metric_verified"),
            "quality": metric.get("quality"),
            "source": "upstream_scene_graph",
        },
    }


def build_delivery(
    record: dict[str, Any], *, request: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize all states with the same keys; retain only final QAs as positives."""
    request = request or {}
    dataset, idx = str(record["dataset"]), int(record["episode_idx"])
    stem = f"episode_{idx:06d}"
    pairs = [_pair(row) for row in record.get("qa_pairs") or []]
    frames = {row["purpose"]: row["frame_idx"] for row in record.get("keyframes") or []}
    status = record.get("status")
    error = None
    if status == "pipeline_error":
        details = record.get("error") or {}
        error = {
            "stage": "pipeline", "reasons": [],
            "type": details.get("type"), "message": details.get("message"),
        }
    elif status == "ineligible":
        error = {
            "stage": "input_eligibility", "type": "ineligible", "message": None,
            "reasons": list((record.get("eligibility") or {}).get("reasons") or []),
        }
    elif status == "partial" and not pairs:
        error = {
            "stage": "annotation", "type": "no_qa_delivered", "message": None,
            "reasons": [],
        }
    model = record.get("model_call") or {}
    provenance = record.get("annotation_provenance") or request
    input_config = record.get("input_config") or {}
    frame_info = {
        "indexing": "zero_based",
        "before": frames.get("pre_action"),
        "midpoint_auxiliary": frames.get("midpoint_auxiliary"),
        "after": frames.get("final"),
    }
    multiview = (record.get("source") or {}).get("multiview")
    if multiview:
        mapping = multiview["frame_mapping"]
        frame_info.update({
            "annotation_fps": mapping["annotation_fps"],
            "source_fps": mapping["source_fps"],
            "reference_camera": multiview["primary_camera"],
            "reference_camera_scope": multiview.get("primary_camera_scope", "legacy_direction_reference"),
            "direction_reference_frame": multiview.get("direction_reference_frame", "legacy_camera_view"),
            "source_video_indices": {
                key: mapping["source_frame_indices"][frame_info[key]] if frame_info[key] is not None else None
                for key in ("before", "midpoint_auxiliary", "after")
            },
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "episode_idx": idx,
        "episode_key": f"{dataset}:{idx}",
        "language": "en",
        "status": status,
        "success": bool(record.get("success")),
        "delivery_status": record.get("delivery_status"),
        "original_instruction": record.get("original_instruction"),
        "source": _source(record),
        "frames": frame_info,
        "qa_pairs": pairs,
        "summary": {
            "qa_count": len(pairs),
            "operation_count": sum(p["task_family"] == "spatial_operation_instruction" for p in pairs),
            "scene_count": sum(p["task_family"] == "spatial_relation_qa" for p in pairs),
            "reserve_count": len(record.get("reserve_pairs") or []),
            "refused_count": len(record.get("refused_pairs") or []),
            "planning_unavailable_count": len(record.get("planning_refusals") or []),
        },
        "error": error,
        "provenance": {
            "provider": model.get("provider"),
            "model": model.get("requested_model") or provenance.get("model"),
            "reasoning_effort": model.get("reasoning_effort") or provenance.get("reasoning_effort"),
            "prompt_file": provenance.get("prompt_file"),
            "prompt_sha256": provenance.get("prompt_sha256"),
            "input_config_sha256": input_config.get("sha256"),
            "validation_mode": record.get("validation_mode"),
            "acceptance_is_correctness_score": False,
        },
        "audit": {
            "path_base": "run_root",
            "record": f"instructions/{dataset}/{stem}_spatial_qa_v4.json",
            "request": f"pipeline/calls/{dataset}/{stem}_spatial_qa_v4.request.json" if provenance else None,
            "reply": f"pipeline/calls/{dataset}/{stem}_spatial_qa_v4.json" if model else None,
            "error": f"pipeline/calls/{dataset}/{stem}_spatial_qa_v4.error.json" if status == "pipeline_error" else None,
        },
    }


def write_delivery(run_root: Path, record: dict[str, Any]) -> dict[str, Any]:
    # Re-exporting an old/resumed record must retain its historical prompt hash.
    # Never stamp today's prompt onto an annotation made by an earlier version.
    request = None
    if not record.get("annotation_provenance") and record.get("status") not in {"ineligible", "pipeline_error"}:
        request_path = (run_root / "pipeline" / "calls" / record["dataset"]
                        / f"episode_{int(record['episode_idx']):06d}_spatial_qa_v4.request.json")
        if request_path.is_file():
            request = json.loads(request_path.read_text(encoding="utf-8"))
    payload = build_delivery(record, request=request)
    path = delivery_path(run_root, record["dataset"], int(record["episode_idx"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return payload
