"""Droid-only reference-frame policy and bounded visual reserves.

Camera ordering is an input/layout property, not a semantic coordinate frame.
No QA is rejected here, and no metric values or computed answers are changed.
"""

from copy import deepcopy
from typing import Any


DIRECTION_FRAME = "robot_operating_frame"
FRAME_DESCRIPTION = (
    "One fixed robot operating frame across all three views: forward/front runs "
    "from the Franka base out into its working area; behind runs back toward the "
    "robot along that axis. Left/right are the robot's left/right when facing that "
    "working area. Recover orientation jointly from synchronized RGB, the robot base "
    "and workspace; neither camera-side labels nor raw image axes determine it. "
    "Use calibrated robot-base data as supporting evidence after RGB identity review, "
    "not as an unquestionable SAM-derived directional answer."
)


def _robot_frame_prose(value: Any) -> Any:
    """Localize inherited slot wording, leaving other datasets and numbers intact."""
    if isinstance(value, str):
        for old, new in (
            ("ORIGINAL camera view", "original robot operating frame"),
            ("original camera view", "original robot operating frame"),
            ("camera-view", "robot-operating-frame"),
            ("camera view", "robot operating frame"),
        ):
            value = value.replace(old, new)
        return value
    if isinstance(value, dict):
        return {k: _robot_frame_prose(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_robot_frame_prose(v) for v in value]
    return value


def adapt_droid_pools(pools: dict, final_scene_template: dict | None = None) -> dict:
    """Add explicit simple-relation reserves, not relabelled counting failures."""
    pools = _robot_frame_prose(pools)
    for family, category, extra_count in (
        ("spatial_operation_instruction", "spatial_relative_reference", 2),
        ("spatial_relation_qa", "spatial_relative_relation", 4),
    ):
        rows = pools[(family, category)]
        template = next((r for r in rows if
                         r["semantic_contract"].get("requested_subcategory") == "1.a_relation_simple"), None)
        if template is None:
            continue
        for index in range(extra_count):
            operation = family == "spatial_operation_instruction"
            row = deepcopy(final_scene_template if not operation and index >= 2
                           and final_scene_template is not None else template)
            row["subtype"] = (
                f"visual_{'operation' if operation else 'scene'}_simple_relation_reserve_{index + 1}_request"
            )
            contract = row["semantic_contract"]
            for key in ("simple_priority", "preferred_reference_side", "preferred_reference_side_required_when_supported",
                        "fallback_reference_side", "instruction_goal", "question_goal"):
                contract.pop(key, None)
            contract["reserve_only"] = True
            contract["instruction_goal" if operation else "question_goal"] = (
                "Try this additional simple relation after the original relative, metric and complex tasks. "
                "If this family already has six independently supported accepted pairs, refuse this reserve. "
                "Otherwise use a distinct supported fact, never paraphrase or reverse an already used fact. "
                + (
                    "Give one prospective command with strict F0 operated-object disambiguation or a uniquely "
                    "specified real final landing goal for a destination-capable action. Choose another stationary "
                    "landmark or distinct verified workspace region. Preserve action/source/support/containment. "
                    "A broad tabletop alone is not a unique landing goal. No invented placement for fold/open/close, "
                    "no invented action-compatible objects, and no alternative action to increase the count."
                    if operation else
                    "Ask one frame-bound scene relation about a different physical pair or independently distinct "
                    "support/containment/height/planar fact. Any clearly identifiable whole object in synchronized "
                    "RGB may participate, including unsegmented objects, work surface or the whole robot/base. "
                    "A later-frame reserve must describe its supplied frame, never borrow another frame's pose. "
                    "Do not repeat an unchanged first-frame fact at another frame just to fill a slot. "
                    "Prefer useful specific relations over generic support questions when both are clear."
                )
            )
            rows.append(row)
    for rows in pools.values():
        for row in rows:
            contract = row.setdefault("semantic_contract", {})
            contract["direction_reference_frame"] = DIRECTION_FRAME
            contract["synchronized_rgb_views_may_jointly_establish_relations"] = True
            if "camera_rotation" in row.get("subtype", ""):
                contract["camera_turn_baseline"] = (
                    "A virtual observer at the robot operating side facing into the workspace, "
                    "not either physical exterior camera or the moving wrist. State this starting "
                    "view explicitly before the supplied left/right 90-degree turn."
                )
    return pools


def complete_droid_pools(pools, episode, masks, first, final):
    """Supply missing endpoint metrics and RGB-only complex tasks, without quotas padding.

    Endpoint distance requests bind the original measured object, never let GPT
    transfer its numbers to an unsegmented object. Pure visual tasks need no 3D ID.
    """
    from .v4_rules import (
        _candidate_base, _visual_operation_common, _scene_distance_candidates,
        _distance, metric_fact, ordinary,
    )
    from .v4_droid_metrics import point_at

    op = "spatial_operation_instruction"
    scene = "spatial_relation_qa"
    end_points = [p for iid in sorted(episode.retained_ids)
                  if (p := point_at(episode, masks, iid, final)) is not None]
    selected = episode.selected_ids
    endpoint = next((p for p in end_points if selected == [p["instance_id"]]), None)
    if endpoint:
        for landmark in end_points:
            if (landmark["instance_id"] == endpoint["instance_id"] or not ordinary(landmark)
                or landmark.get("role") == "manipulated_object"
                or episode.instances[landmark["instance_id"]].get("shape_mode") != "static"):
                continue
            distance = _distance(endpoint, landmark)
            metric = metric_fact(distance, endpoint, landmark, metric_verified=True)
            # A location-defining measurement must resolve a region, not merely be
            # finite: e.g. a nominal reading with an error bar almost as large as
            # itself is not a distinct landing constraint. This is candidate-side
            # numeric resolvability, not a post-hoc QA or SAM-confidence validator.
            # Keep the same uncertain pair available for scene QA/RGB review.
            if distance <= 2 * (endpoint["uncertainty_p95_m"] + landmark["uncertainty_p95_m"]):
                continue
            pools[(op, "spatial_distance_reference")].append(_candidate_base(
                op, "spatial_distance_reference", "destination_direction_plus_metric",
                {"kind": "single", "frames": [final]}, [endpoint], [landmark], metric=metric,
                evidence={"frame_idx": final, "source": endpoint, "target": landmark},
                semantic_contract={
                    **_visual_operation_common(episode, endpoint),
                    "constraint_role": "goal_specification",
                    "reference_side": "destination_location",
                    "answer_distance_cm": metric["value_cm"],
                    "answer_direction_code": None,
                    "destination_observation_frame": final,
                    "requires_rgb_confirmed_actual_placement": True,
                    "instruction_goal": (
                        "Name the measured operated object directly; specify its real FINAL landing location "
                        "by the supplied center-to-center distance and RGB-confirmed direction to this landmark. "
                        "This requires an actual placement in RGB, not a shape change alone. Preserve the "
                        "actual action, support and containment. Reject if the unique goal cannot be resolved "
                        "within the stated uncertainty or endpoint identity differs from the measured object."
                    ),
                },
            ))
    # Only first/final measured pairs, never midpoint geometry or self motion.
    pools[(scene, "spatial_distance")].extend(
        _scene_distance_candidates(episode, None, end_points, final)
    )

    # A transform is a visual task: do not require a depth-qualified initial target
    # or force every operation into a destination-only camera-turn template.
    op_template = pools[(op, "spatial_relative_reference")][0]
    scene_template = pools[(scene, "spatial_relative_relation")][0]
    for family, template in ((op, op_template), (scene, scene_template)):
        rows = []
        for kind in ("camera_rotation", "viewpoint_change"):
            operation = family == op
            turn = "left" if episode.idx % 2 == 0 else "right"
            row = _candidate_base(
                family, "complex_spatial_reasoning", f"visual_{'operation' if operation else 'scene'}_{kind}_request",
                {"kind": "range" if operation else "single", "frames": [first, final] if operation else [first]},
                [], [],
                evidence={"start_frame": first, "final_frame": final, "clean_rgb_is_authoritative": True},
                semantic_contract={
                    **({k:v for k,v in template["semantic_contract"].items() if k in {
                        "original_instruction", "action_class", "original_action_semantics",
                    }}),
                    "constraint_role": "visual_generation", "generation_mode": "model_visual_relative",
                    "spatial_judgment_source": "clean_rgb_gpt", "internal_clean_rgb_reasoning_required": True,
                    "requested_subcategory": kind,
                    "allowed_reference_sides": ["target", "destination", "destination_location"] if operation else [],
                    "reference_frame_by_side": {"target": first, "destination": final, "destination_location": final},
                    "frame_prefix_required": not operation,
                    **({"camera_turn": turn, "camera_rotation_degrees": 90 if turn == "left" else -90} if kind == "camera_rotation" else {}),
                    "instruction_goal" if operation else "question_goal": (
                        ("Give a prospective command using ONE transformed reference: identify the actual operated "
                         "object at F0 with strict C0>=2/C1=1, OR specify its unique actual final landing goal. "
                         "Inspect both allowed sides before refusal. Fold/open/close have no invented placement. "
                         if operation else
                         "Ask a frame-bound scene question using whole identifiable RGB objects; action compatibility "
                         "and C0/C1 do not apply. Choose a uniquely answerable physical relation, not necessarily "
                         "involving the operated object. ")
                        + (f"State a virtual observer at the robot operating side facing the workspace, then the supplied {turn} "
                           "90-degree camera turn. Establish the original robot-frame relation from synchronized RGB "
                           "before applying the exact mapping, including any directional landmark identifiers."
                           if kind == "camera_rotation" else
                           "Use the stand-at-X-and-face-Y template with identifiable positions and a nonzero viewing "
                           "direction. Infer the relative side in that new observer frame, not the original robot frame. "
                           "Do not substitute a plain simple relation or another camera-turn task.")),
                },
            )
            rows.append(row)
        pools[(family, "complex_spatial_reasoning")] = rows
    return pools
