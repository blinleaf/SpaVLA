"""Droid's published GT-depth evidence, not monocular segmentation confidence.

No new depth inference, guessed identity joins, trajectory predictions or 2D fallback.
Low SAM confidence is preserved as evidence for GPT, never promoted to confidence 1.
"""
from math import isfinite

from .episode import Episode

DIRECT_SOURCES = {"droid_gt_depth_fused_fixed_views", "droid_gt_depth_single_fixed_view"}
STATIC_SOURCES = DIRECT_SOURCES | {
    "static_episode_consensus", "multi_frame_metric_consensus",
    "droid_static_context_metric_consensus",
}


def normalized_episode(episode):
    calibration = episode.graph.get("calibration") or {}
    return Episode(episode.idx, {**episode.raw, "metric_calibration": {
        "status": calibration.get("status"),
        "metric_verified": all(calibration.get(k) is True for k in
                               ("success", "trusted", "publishable")),
        "applied_scale": (calibration.get("alignment_3d") or {}).get("scale"),
    }})


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def geometry_at(episode, instance, frame):
    """Never substitute an episode-wide moving-object center for a missing frame."""
    if not all((episode.graph.get("calibration") or {}).get(k) is True
               for k in ("success", "trusted", "publishable")):
        return None
    rows = instance.get("frame_geometry") or []
    moving = instance.get("role") == "manipulated_object" or instance.get("shape_mode") != "static"
    if rows or moving:
        row = next((r for r in rows if r.get("frame_idx") == frame), None)
        if not row or row.get("valid") is not True or row.get("source") not in DIRECT_SOURCES:
            return None
        center, uncertainty = row.get("center_base"), row.get("uncertainty_p95_m")
        source, confidence = row.get("source"), row.get("confidence")
    else:
        if instance.get("geometry_status") != "valid" or instance.get("geometry_source") not in STATIC_SOURCES:
            return None
        center, uncertainty = instance.get("center_base"), instance.get("geometry_uncertainty_p95_m")
        source, confidence = instance.get("geometry_source"), instance.get("confidence")
    if (not isinstance(center, list) or len(center) != 3 or not all(map(_number, center))
        or not _number(uncertainty) or uncertainty < 0
        or not _number(confidence) or not 0 < confidence <= 1):
        return None
    return center, uncertainty, confidence, source


def point_at(episode, masks, iid, frame):
    if iid not in episode.retained_ids or not 0 <= frame < episode.n_frames:
        return None
    instance = episode.instances.get(iid) or {}
    if instance.get("relation_eligible") is not True:
        return None
    geometry = geometry_at(episode, instance, frame)
    if geometry is None:
        return None
    state = next((s for s in instance.get("temporal_states") or [] if s.get("frame_idx") == frame), {})
    camera, mask_id = masks.primary_camera, iid
    binding = "canonical_primary_id"
    if "secondary_fixed_view_only" in (instance.get("identity_flags") or []):
        # Explicit publisher namespace, plus static/reference-frame evidence. Never
        # strip arbitrary suffixes or steal the primary instance's mask/geometry.
        parts = iid.rsplit("__", 1)
        if (len(parts) != 2 or parts[1] not in {"ext1_cam", "ext2_cam"}
            or parts[1] == masks.primary_camera or parts[0] in episode.instances
            or instance.get("shape_mode") != "static"
            or frame not in (instance.get("reference_frame_indices") or [])):
            return None
        mask_id, camera = parts
        binding = "published_secondary_fixed_view_namespace"
    else:
        # Canonical IDs are published across cameras. A mask missing/occluded in
        # the annotation-primary view does not erase an exact-ID fixed-view observation.
        cameras = [camera, "ext2_cam" if camera == "ext1_cam" else "ext1_cam"]
        available = [c for c in cameras if masks.view(c).mask(iid, frame) is not None
                     and (c != masks.primary_camera or state.get("published_visible_mask") is True)]
        if not available:
            return None
        camera = available[0]
        if camera != masks.primary_camera:
            binding = "canonical_id_other_fixed_view"
    if masks.view(camera).mask(mask_id, frame) is None:
        return None
    center, uncertainty, confidence, source = geometry
    return {
        "instance_id": iid, "label": instance.get("label") or iid,
        "role": instance.get("role"), "instruction_role": instance.get("instruction_role"),
        "required_for_instruction": bool(instance.get("required_for_instruction")),
        "center_base_m": center, "uncertainty_p95_m": uncertainty,
        "geometry_confidence": confidence, "geometry_source": source,
        "visibility": {
            "published_visible_mask": True, "visible_fraction": state.get("visible_fraction"),
            "confidence": state.get("confidence"),
            "robot_occlusion_overlap": state.get("robot_occlusion_overlap"),
            "visibility_state": state.get("visibility_state", "secondary_view_published_mask"),
            "camera": camera, "mask_instance_id": mask_id, "identity_binding": binding,
            "admission": "published_calibrated_gt_depth_with_rgb_identity_review",
        },
        "motion_state": state.get("motion_state"), "interaction_state": state.get("interaction_state"),
    }
