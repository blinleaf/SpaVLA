"""Semantic planning for spatial-QA V4.

Metric quantities and calibrated transforms are fixed reproducibly here.  Non-metric
visual relations are deliberately left to the multimodal model because the retained
object list and SAM geometry are incomplete priors.  All rule-layer thresholds remain
visible so the production run can be reproduced without per-episode inspection.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

from .episode import Episode, MaskCache, mask_centroid
from .v4_sources import EpisodeRef


VISIBILITY_MIN = 0.70
OBJECT_CONFIDENCE_MIN = 0.70
ROBOT_OCCLUSION_MAX = 0.25
DEFAULT_DEADBAND_M = 0.03
SIMPLE_NEIGHBOUR_MAX_M = 0.10
MIN_MOTION_M = 0.05
SNAPSHOT_CONFIDENCE_MIN = 0.70


@dataclass(frozen=True)
class MetricThresholds:
    """Candidate admission only; these scores are not QA correctness probabilities."""

    visible_fraction_min: float = VISIBILITY_MIN
    object_confidence_min: float = OBJECT_CONFIDENCE_MIN
    robot_occlusion_overlap_max: float = ROBOT_OCCLUSION_MAX
    snapshot_confidence_min: float = SNAPSHOT_CONFIDENCE_MIN


DEFAULT_METRIC_THRESHOLDS = MetricThresholds()
BRIDGE_METRIC_THRESHOLDS = MetricThresholds(
    visible_fraction_min=0.40,
    object_confidence_min=0.50,
    robot_occlusion_overlap_max=0.50,
    snapshot_confidence_min=0.50,
)


def _metric_thresholds(episode: Episode) -> MetricThresholds:
    # Never lower Fractal's gates through a process-global switch: mixed-dataset
    # workers must remain independent. Missing/unknown metadata stays conservative.
    if str(episode.raw.get("dataset") or "").lower() == "bridge":
        return BRIDGE_METRIC_THRESHOLDS
    return DEFAULT_METRIC_THRESHOLDS


DESTINATION_METRIC_MIN_M = 0.05
DESTINATION_METRIC_MAX_M = 0.50
SUPPORT_ROLES = frozenset(
    {"support_surface", "background", "background_structure", "manipulator"}
)
NON_TABLETOP_STRUCTURE_WORDS = frozenset(
    {
        "drawer", "cabinet", "door", "counter", "countertop", "sink", "faucet",
        "stove", "stovetop", "oven",
    }
)
FURNITURE_PART_WORDS = frozenset({"drawer", "door", "lid"})

ACTION_WORDS = frozenset(
    "pick place put move push pull fold open close reach touch grasp grab take lift "
    "drop set insert transfer slide press pour rotate turn flip stack remove wipe "
    "sweep knock hand carry shift".split()
)

# These verbs describe an episode whose demonstrated end point can safely refine the
# destination.  Pick/reach/lift/open/close are deliberately absent: adding a landing
# place to those tasks would change the action rather than spatially ground it.
DESTINATION_ACTION_WORDS = frozenset(
    "place put move push pull slide set drop insert transfer stack pour wipe sweep".split()
)

OPERATION_TOTAL_QUOTA = {
    "soft_range": [5, 6],
    "target_average": 6,
    "max": 6,
}

# We ask the model to audit a small reserve pool, then retain at most the delivery
# quota after validation.  Asking for exactly twelve candidates made every visual
# refusal permanently reduce the episode below the requested 6 + 6 output.  The
# reserve is deliberately bounded: it provides alternatives, not extra delivery QA.
SLOT_PREFIX = {
    ("spatial_operation_instruction", "spatial_relative_reference"): "2.1.rel",
    ("spatial_operation_instruction", "spatial_distance_reference"): "2.1.dist",
    ("spatial_operation_instruction", "complex_spatial_reasoning"): "2.1.complex",
    ("spatial_relation_qa", "spatial_relative_relation"): "2.2.rel",
    ("spatial_relation_qa", "spatial_distance"): "2.2.dist",
    ("spatial_relation_qa", "complex_spatial_reasoning"): "2.2.complex",
    ("spatial_relation_qa", "operation_state"): "2.2.state",
}

# Legacy subtypes retained for reading old artifacts.  The production planner does not
# schedule them in either 2.1 or 2.2.
SELF_MOTION_SUBTYPES = frozenset(
    {"self_motion", "deformable_centroid_motion", "localized_deformation"}
)

DIR_EN = {
    "front": "in front of",
    "behind": "behind",
    "left": "to the left of",
    "right": "to the right of",
    "above": "above",
    "below": "below",
    "front-left": "to the front-left of",
    "front-right": "to the front-right of",
    "behind-left": "to the rear-left of",
    "behind-right": "to the rear-right of",
}
DIR_ZH = {
    "front": "前方",
    "behind": "后方",
    "left": "左侧",
    "right": "右侧",
    "above": "上方",
    "below": "下方",
    "front-left": "左前方",
    "front-right": "右前方",
    "behind-left": "左后方",
    "behind-right": "右后方",
}

# Treat two planar components as a diagonal when the smaller is at least two
# thirds of the larger.  This keeps clearly one-sided cases cardinal while
# preserving genuinely front-left/front-right/rear-left/rear-right geometry.
DIAGONAL_COMPONENT_RATIO = 2.0 / 3.0

def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _vec3(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    result = [_finite(item) for item in value]
    return [float(item) for item in result] if all(item is not None for item in result) else None


def _action_token_forms(token: str) -> set[str]:
    """Small deterministic stem set for common English action inflections."""
    forms = {token}
    if token.endswith("ing") and len(token) > 4:
        stem = token[:-3]
        forms.update({stem, stem + "e"})
        if len(stem) > 2 and stem[-1] == stem[-2]:
            forms.add(stem[:-1])
    if token.endswith("ed") and len(token) > 3:
        stem = token[:-2]
        forms.update({stem, stem + "e"})
        if len(stem) > 2 and stem[-1] == stem[-2]:
            forms.add(stem[:-1])
    if token.endswith("es") and len(token) > 3:
        forms.update({token[:-2], token[:-1]})
    elif token.endswith("s") and len(token) > 2:
        forms.add(token[:-1])
    return forms


def _instruction_has_action(text: str, vocabulary: frozenset[str]) -> bool:
    return any(
        _action_token_forms(token) & vocabulary
        for token in re.findall(r"[a-z]+", (text or "").lower())
    )


def instruction_rejection_reason(text: str) -> str | None:
    """Return a cheap language-audit warning; never use it to skip a model call.

    This diagnostic is intentionally advisory.  A fixed local vocabulary cannot
    reliably decide whether a natural-language robot instruction is valid, so the
    multimodal model remains the authority.  Recognising common English inflections
    keeps ordinary phrases such as ``end effector reaching ...`` out of the warning
    stream.
    """
    cleaned = (text or "").strip().lower()
    if not cleaned:
        return "invalid_instruction:empty"
    tokens = re.findall(r"[a-z]+", cleaned)
    if len(tokens) < 2:
        return "invalid_instruction:too_few_words"

    if not _instruction_has_action(cleaned, ACTION_WORDS):
        return "invalid_instruction:no_supported_action_verb"
    letters = "".join(tokens)
    if letters and sum(ch in "aeiouy" for ch in letters) / len(letters) < 0.10:
        return "invalid_instruction:gibberish_vowel_ratio"
    return None


def episode_eligibility(ref: EpisodeRef, episode: Episode) -> dict[str, Any]:
    reasons: list[str] = []
    audit_warnings: list[str] = []
    instruction_reason = instruction_rejection_reason(episode.instruction)
    if instruction_reason:
        # The model sees the original instruction and is better placed to accept or
        # refuse it.  Keep the cheap local signal for corpus audit, never as a
        # pre-model kill switch.
        audit_warnings.append(instruction_reason)
    if episode.raw.get("success") is not True or episode.graph.get("success") is not True:
        reasons.append("scene_graph_not_successful")
    validation = episode.validation
    selected = episode.selected_ids
    if validation.get("status") != "verified" or not selected:
        reasons.append("operated_object_not_verified")
    missing_selected = [iid for iid in selected if iid not in episode.instances]
    if missing_selected:
        reasons.append("selected_instance_missing_from_graph")
    numeric = 0
    for iid in episode.retained_ids:
        inst = episode.instances.get(iid) or {}
        if _vec3(inst.get("center_base")) is not None:
            numeric += 1
    if numeric < 1:
        audit_warnings.append("no_numeric_3d_instances")
    return {
        "eligible": not reasons,
        "reasons": reasons,
        "audit_warnings": audit_warnings,
        "language_gate_mode": "audit_only",
        "instruction_valid": instruction_reason is None,
        "scene_graph_success": episode.raw.get("success") is True,
        "operated_object_verified": validation.get("status") == "verified" and bool(selected),
        "numeric_retained_instances": numeric,
        "dataset": ref.dataset,
    }


def _state_at(instance: dict[str, Any], frame_idx: int) -> dict[str, Any] | None:
    for state in instance.get("temporal_states") or []:
        if state.get("frame_idx") == frame_idx:
            return state
    return None


def _geometry_at(instance: dict[str, Any], frame_idx: int) -> tuple[list[float] | None, float | None, float | None, str]:
    for row in instance.get("frame_geometry") or []:
        if row.get("frame_idx") != frame_idx or row.get("valid") is not True:
            continue
        centre = _vec3(row.get("center_base"))
        if centre is not None:
            return (
                centre,
                _finite(row.get("uncertainty_p95_m") or instance.get("geometry_uncertainty_p95_m")),
                _finite(row.get("confidence")),
                str(row.get("source") or "frame_geometry"),
            )
    return (
        _vec3(instance.get("center_base")),
        _finite(instance.get("geometry_uncertainty_p95_m")),
        _finite(instance.get("confidence")),
        str(instance.get("geometry_source") or "center_base"),
    )


def point_at(
    episode: Episode,
    masks: MaskCache,
    instance_id: str,
    frame_idx: int,
    *,
    require_visible: bool = True,
) -> dict[str, Any] | None:
    """A relation-eligible 3D point that passes the production visibility gate."""
    if episode.raw.get("dataset") == "droid":
        from .v4_droid_metrics import point_at as droid_point_at

        return droid_point_at(episode, masks, instance_id, frame_idx)
    thresholds = _metric_thresholds(episode)
    if instance_id not in episode.retained_ids:
        return None
    instance = episode.instances.get(instance_id) or {}
    if instance.get("relation_eligible") is not True:
        return None
    state = _state_at(instance, frame_idx)
    if state is None:
        return None
    visibility = _finite(state.get("visible_fraction"))
    confidence = _finite(state.get("confidence"))
    robot_overlap = _finite(state.get("robot_occlusion_overlap"))
    if require_visible:
        if state.get("published_visible_mask") is not True:
            return None
        if masks.mask(instance_id, frame_idx) is None:
            return None
        if visibility is None or visibility < thresholds.visible_fraction_min:
            return None
        if confidence is None or confidence < thresholds.object_confidence_min:
            return None
        if robot_overlap is None or robot_overlap > thresholds.robot_occlusion_overlap_max:
            return None
    centre, uncertainty, geometry_confidence, source = _geometry_at(instance, frame_idx)
    if centre is None or uncertainty is None or uncertainty < 0:
        return None
    return {
        "instance_id": instance_id,
        "label": str(instance.get("label") or instance_id),
        "role": instance.get("role"),
        "instruction_role": instance.get("instruction_role"),
        "required_for_instruction": bool(instance.get("required_for_instruction")),
        "center_base_m": [round(v, 4) for v in centre],
        "uncertainty_p95_m": round(uncertainty, 4),
        "geometry_confidence": geometry_confidence,
        "geometry_source": source,
        "visibility": {
            "published_visible_mask": bool(state.get("published_visible_mask")),
            "visible_fraction": visibility,
            "confidence": confidence,
            "robot_occlusion_overlap": robot_overlap,
            "visibility_state": state.get("visibility_state"),
        },
        "motion_state": state.get("motion_state"),
        "interaction_state": state.get("interaction_state"),
    }


def _target_gate_failures(
    episode: Episode,
    masks: MaskCache,
    instance_id: str,
    frame_idx: int,
) -> list[str]:
    """Explain why an operated target is not safe for deterministic metric QA."""
    thresholds = _metric_thresholds(episode)
    failures: list[str] = []
    if instance_id not in episode.retained_ids:
        failures.append("not_retained")
    instance = episode.instances.get(instance_id) or {}
    if instance.get("relation_eligible") is not True:
        failures.append("relation_eligible_false")
    state = _state_at(instance, frame_idx)
    if state is None:
        failures.append("temporal_state_missing")
    else:
        visibility = _finite(state.get("visible_fraction"))
        confidence = _finite(state.get("confidence"))
        robot_overlap = _finite(state.get("robot_occlusion_overlap"))
        if state.get("published_visible_mask") is not True:
            failures.append("published_visible_mask_false")
        if masks.mask(instance_id, frame_idx) is None:
            failures.append("mask_missing")
        if visibility is None or visibility < thresholds.visible_fraction_min:
            failures.append("visible_fraction_below_metric_threshold")
        if confidence is None or confidence < thresholds.object_confidence_min:
            failures.append("object_confidence_below_metric_threshold")
        if robot_overlap is None or robot_overlap > thresholds.robot_occlusion_overlap_max:
            failures.append("robot_occlusion_above_metric_threshold")
    centre, uncertainty, _, _ = _geometry_at(instance, frame_idx)
    if centre is None:
        failures.append("center_base_missing")
    if uncertainty is None or uncertainty < 0:
        failures.append("geometry_uncertainty_missing")
    return failures


def _visual_audit_target_anchor(
    episode: Episode,
    instance_id: str,
    frame_idx: int,
) -> dict[str, Any]:
    """Advisory target geometry for RGB audit when metric use is not trustworthy.

    Preserve the same centre/uncertainty/confidence information shown for ordinary
    targets so the model loses no context.  The explicit advisory flags prevent this
    weak point from becoming a deterministic metric contract; only independently
    strict points are passed to metric candidate builders.
    """
    instance = episode.instances.get(instance_id) or {}
    state = _state_at(instance, frame_idx) or {}
    centre, uncertainty, geometry_confidence, geometry_source = _geometry_at(
        instance, frame_idx
    )
    return {
        "instance_id": instance_id,
        "label": str(instance.get("label") or _visual_label(episode, instance_id)),
        "role": instance.get("role"),
        "instruction_role": instance.get("instruction_role"),
        "required_for_instruction": bool(instance.get("required_for_instruction")),
        "center_base_m": (
            [round(value, 4) for value in centre] if centre is not None else None
        ),
        "uncertainty_p95_m": (
            round(uncertainty, 4) if uncertainty is not None else None
        ),
        "geometry_confidence": geometry_confidence,
        "geometry_source": geometry_source,
        "visibility": {
            "published_visible_mask": bool(state.get("published_visible_mask")),
            "visible_fraction": _finite(state.get("visible_fraction")),
            "confidence": _finite(state.get("confidence")),
            "robot_occlusion_overlap": _finite(state.get("robot_occlusion_overlap")),
            "visibility_state": state.get("visibility_state"),
        },
        "motion_state": state.get("motion_state"),
        "interaction_state": state.get("interaction_state"),
        "visual_audit_only": True,
        "geometry_advisory_only": True,
        "metric_geometry_allowed": False,
    }


def ordinary(point: dict[str, Any]) -> bool:
    return point.get("role") not in SUPPORT_ROLES


def _containment_pairs_at(episode: Episode, frame_idx: int) -> set[tuple[str, str]]:
    """Return ``(contained, container)`` categorical relations at one frame."""
    pairs: set[tuple[str, str]] = set()
    for edge in episode.graph.get("static_edges") or []:
        if edge.get("valid") is not True:
            continue
        relations = set(edge.get("relations") or [])
        inverse = set(edge.get("inverse_relations") or [])
        if relations & {"in", "inside"} or inverse & {"contains", "containing"}:
            pairs.add((str(edge.get("source")), str(edge.get("target"))))
        if inverse & {"in", "inside"} or relations & {"contains", "containing"}:
            pairs.add((str(edge.get("target")), str(edge.get("source"))))
    for edge in episode.graph.get("dynamic_edges") or []:
        sample = next(
            (row for row in edge.get("samples") or [] if row.get("frame_idx") == frame_idx and row.get("valid") is True),
            None,
        )
        if not sample:
            continue
        relations = set(sample.get("relations") or [])
        inverse = set(sample.get("inverse_relations") or [])
        if relations & {"in", "inside"} or inverse & {"contains", "containing"}:
            pairs.add((str(edge.get("source")), str(edge.get("target"))))
        if inverse & {"in", "inside"} or relations & {"contains", "containing"}:
            pairs.add((str(edge.get("target")), str(edge.get("source"))))
    return {(source, target) for source, target in pairs if source and target}


def _is_containment_pair(
    pairs: set[tuple[str, str]], first: dict[str, Any], second: dict[str, Any]
) -> bool:
    ids = (first["instance_id"], second["instance_id"])
    return ids in pairs or ids[::-1] in pairs


def _tabletop_candidate(point: dict[str, Any], contained_ids: set[str]) -> bool:
    if not ordinary(point) or point["instance_id"] in contained_ids:
        return False
    words = set(re.findall(r"[a-z]+", point["label"].lower()))
    return not bool(words & NON_TABLETOP_STRUCTURE_WORDS)


def _operation_candidate_exclusion_reason(
    episode: Episode,
    target: dict[str, Any],
    candidate: dict[str, Any],
) -> str | None:
    """Return why an object cannot be an alternative operated-object candidate.

    A scene object can legitimately be a landmark while being impossible as the
    object acted on.  Most importantly, a receptacle named by the original command
    must not be offered as the alternative to the object that will be put into it.
    Upstream currently marks most non-operated instances merely as ``context``.  Do
    not turn those noisy hints into a hard semantic classifier: this planner only
    removes explicit roles, fixed structures, and different-kind nouns that occur in
    an unmistakable prepositional/reference phrase.  Same-kind and otherwise
    ambiguous cases remain eligible for the RGB/prompt audit.
    """
    if candidate.get("instance_id") == target.get("instance_id"):
        return None
    if _is_articulated_open_close(episode):
        # Open/close has its own same-kind movable-part candidate policy.
        return None
    if not ordinary(candidate):
        return "non_operated_scene_role"

    words = set(re.findall(r"[a-z]+", str(candidate.get("label") or "").lower()))
    if words & NON_TABLETOP_STRUCTURE_WORDS:
        return "non_manipulable_scene_structure"

    instruction_role = str(candidate.get("instruction_role") or "").lower()
    if instruction_role in {
        "destination", "receptacle", "container", "landmark", "source_container",
        "destination_container", "placement_target", "reference",
    }:
        return f"explicit_instruction_role:{instruction_role}"
    candidate_kind = _counting_kind(str(candidate.get("label") or ""))
    target_kind = _counting_kind(str(target.get("label") or ""))
    if (
        candidate_kind != target_kind
        and _instruction_binds_non_target(
            episode.instruction, str(candidate.get("label") or "")
        )
    ):
        return "explicit_reference_or_container_phrase"
    return None


def _instruction_binds_non_target(instruction: str, label: str) -> bool:
    """Recognise only high-confidence source/destination/reference phrases.

    This intentionally does *not* treat every noun mentioned by the instruction as a
    non-target.  For example, the spoon remains eligible in ``put the cup and spoon
    in the sink``.  The sink in that command, or the plate in ``put cup on plate``, is
    excluded because its noun follows an explicit spatial/source/destination marker.
    The final semantic decision still belongs to GPT after viewing the RGB sequence.
    """
    tokens = re.findall(r"[a-z0-9]+", instruction.lower())
    label_tokens = re.findall(r"[a-z0-9]+", label.lower())
    if not tokens or not label_tokens:
        return False

    def root(token: str) -> str:
        if token.endswith("ies") and len(token) > 4:
            return token[:-3] + "y"
        if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
            return token[:-1]
        return token

    noun = root(label_tokens[-1])
    markers = {
        "above", "behind", "below", "beside", "between", "from", "in",
        "inside", "into", "left", "near", "of", "off", "on", "onto", "out",
        "over", "right", "under", "upon",
    }
    action_indices = [
        index for index, token in enumerate(tokens) if root(token) in ACTION_WORDS
    ]
    for index, token in enumerate(tokens):
        if root(token) != noun:
            continue
        last_action = max(
            (action_index for action_index in action_indices if action_index < index),
            default=-1,
        )
        phrase_start = max(last_action + 1, index - 6)
        if any(root(value) in markers for value in tokens[phrase_start:index]):
            return True
    return False


def _operation_candidate_role_exclusions(
    episode: Episode,
    target: dict[str, Any],
    candidates: Iterable[dict[str, Any]],
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for candidate in candidates:
        reason = _operation_candidate_exclusion_reason(episode, target, candidate)
        if reason:
            rows.append({
                "instance_id": str(candidate.get("instance_id") or ""),
                "label": str(candidate.get("label") or ""),
                "reason": reason,
            })
    return sorted(rows, key=lambda row: row["instance_id"])


def _operation_target_candidates(
    episode: Episode,
    target: dict[str, Any],
    points: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Plausible choices for the operated-object side of a 2.1 reference."""
    rows = list(points)
    excluded = {
        row["instance_id"]
        for row in _operation_candidate_role_exclusions(episode, target, rows)
    }
    return [
        point for point in rows
        if ordinary(point) and point.get("instance_id") not in excluded
    ]


def _counting_kind(label: str) -> str | None:
    """Return a reproducible head-noun set for spatial counting.

    Counting every retained row as "the visible tabletop objects" made an incomplete
    segmentation look like a complete visual inventory.  A head noun is deliberately
    narrower: red and blue plates may be counted as plates, while a plate, a pepper,
    and a pot never become one arbitrary set.  The clean RGB still has to confirm that
    every visible member of the named kind was included.
    """
    words = re.findall(r"[a-z]+", label.lower())
    if not words:
        return None
    head = words[-1]
    if head in {"object", "thing", "item", "surface", "background"}:
        return None
    if head.endswith("ies") and len(head) > 4:
        return head[:-3] + "y"
    if head.endswith("s") and not head.endswith("ss") and len(head) > 3:
        return head[:-1]
    return head


def _pluralize_counting_kind(kind: str) -> str:
    if kind in {"potato", "tomato"}:
        return kind + "es"
    if kind.endswith("y") and len(kind) > 1 and kind[-2] not in "aeiou":
        return kind[:-1] + "ies"
    if kind.endswith(("s", "x", "z", "ch", "sh")):
        return kind + "es"
    return kind + "s"


def _points_at(episode: Episode, masks: MaskCache, frame_idx: int) -> list[dict[str, Any]]:
    points = [
        point_at(episode, masks, iid, frame_idx)
        for iid in sorted(episode.retained_ids)
    ]
    return [point for point in points if point is not None]


def _final_observation_frame(episode: Episode) -> int:
    """Return the last frame in the episode's 0-based RGB/SAM sequence."""
    return max(1, episode.n_frames) - 1


def select_keyframes(episode: Episode) -> list[dict[str, Any]]:
    """Return F0, floor(L/2), and F(L-1) for the model storyboard.

    The two endpoint frames remain authoritative for spatial facts.  The midpoint is
    deliberately labelled auxiliary: it helps the model track the operated object
    through robot occlusion and understand the action, but it must not replace either
    endpoint when grounding a relation, destination, or metric value.

    Very short clips can make these indices coincide.  Keep all three labelled rows even
    then so the visual layout and temporal roles stay explicit and stable.
    """
    n_frames = max(1, episode.n_frames)
    initial = 0
    midpoint = min(n_frames // 2, n_frames - 1)
    final = n_frames - 1

    return [
        {"frame_idx": initial, "purpose": "pre_action"},
        {"frame_idx": midpoint, "purpose": "midpoint_auxiliary"},
        {"frame_idx": final, "purpose": "final"},
    ]


def _uncertainty(point: dict[str, Any]) -> float:
    return float(point["uncertainty_p95_m"])


def metric_fact(
    distance_m: float,
    source: dict[str, Any],
    target: dict[str, Any],
    *,
    metric_verified: bool,
    kind: str = "center_to_center_distance",
) -> dict[str, Any]:
    half = max(0.15 * distance_m, _uncertainty(source) + _uncertainty(target))
    value_cm = round(distance_m * 100.0)
    return {
        "kind": kind,
        "value_m": round(distance_m, 4),
        "value_cm": int(value_cm),
        "interval_m": [round(max(0.0, distance_m - half), 4), round(distance_m + half, 4)],
        "interval_cm": [round(max(0.0, distance_m - half) * 100.0, 1), round((distance_m + half) * 100.0, 1)],
        "uncertainty_rule": "max(0.15*d, source_u95 + target_u95)",
        "metric_verified": bool(metric_verified),
        "quality": "verified" if metric_verified else "approximate",
        "wording": "about",
    }


def intervals_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    a0, a1 = a["interval_m"]
    b0, b1 = b["interval_m"]
    return not (a1 < b0 or b1 < a0)


def _components(source: dict[str, Any], target: dict[str, Any]) -> list[str]:
    delta = [a - b for a, b in zip(source["center_base_m"], target["center_base_m"])]
    deadband = max(DEFAULT_DEADBAND_M, _uncertainty(source) + _uncertainty(target))
    result: list[str] = []
    if abs(delta[0]) > deadband:
        result.append("front" if delta[0] > 0 else "behind")
    if abs(delta[1]) > deadband:
        result.append("left" if delta[1] > 0 else "right")
    if not result and abs(delta[2]) > deadband:
        result.append("above" if delta[2] > 0 else "below")
    return result


def _direction_code(components: list[str]) -> str | None:
    if not components:
        return None
    xy = [item for item in components if item in {"front", "behind", "left", "right"}]
    if len(xy) >= 2:
        depth = next((item for item in xy if item in {"front", "behind"}), None)
        lateral = next((item for item in xy if item in {"left", "right"}), None)
        if depth and lateral:
            return f"{depth}-{lateral}"
    return components[0]


def _label_unique(point: dict[str, Any], points: list[dict[str, Any]]) -> bool:
    label = point["label"].strip().lower()
    return sum(p["label"].strip().lower() == label for p in points) == 1


def _candidate_base(
    family: str,
    category: str,
    subtype: str,
    frame_refs: dict[str, Any],
    resolved: Iterable[dict[str, Any]],
    landmarks: Iterable[dict[str, Any]],
    *,
    question_format: str = "direct_answer",
    metric: dict[str, Any] | None = None,
    evidence: dict[str, Any] | None = None,
    semantic_contract: dict[str, Any] | None = None,
    options: list[dict[str, str]] | None = None,
    correct_option: str | None = None,
    rationale_facts: list[str] | None = None,
) -> dict[str, Any]:
    resolved_list = list(resolved)
    landmark_list = list(landmarks)
    visibility_confidences = [
        float(p.get("visibility", {}).get("confidence") or 0.0)
        for p in [*resolved_list, *landmark_list]
    ]
    geometry_confidences = [
        float(p.get("geometry_confidence") or 1.0)
        for p in [*resolved_list, *landmark_list]
    ]
    confidence = min([*visibility_confidences, *geometry_confidences] or [0.0])
    row = {
        "slot_id": None,
        "task_family": family,
        "category": category,
        "subtype": subtype,
        "question_format": question_format,
        "frame_refs": frame_refs,
        "resolved_instance_ids": [p["instance_id"] for p in resolved_list],
        "landmark_instance_ids": [p["instance_id"] for p in landmark_list],
        "resolved_labels": [p["label"] for p in resolved_list],
        "landmark_labels": [p["label"] for p in landmark_list],
        "metric": metric,
        "evidence": evidence or {},
        "confidence": round(confidence, 4),
        "semantic_contract": semantic_contract or {},
        "options_contract": options or [],
        "correct_option": correct_option,
        "rationale_facts": rationale_facts or [],
    }
    if category in {
        "spatial_distance_reference", "spatial_distance", "complex_spatial_reasoning",
    }:
        # Also label the stored plan/delivery metadata: legacy direction fields
        # describe the planner's prior, not the direction finally judged by GPT.
        row["semantic_contract"] = {
            **row["semantic_contract"],
            "spatial_judgment_source": "clean_rgb_gpt",
            "computed_directions_are_priors": True,
        }
    return row


def _strict_disambiguation_evidence(
    candidate_instance_ids: Iterable[str],
    matching_instance_ids: Iterable[str],
) -> dict[str, Any]:
    """Record and enforce the operation-reference strike-out test.

    Removing the spatial phrase must leave at least two plausible candidates, while
    applying it must leave exactly one.  This is a rule-layer invariant rather than a
    wording preference delegated to the language model.
    """
    candidates = list(dict.fromkeys(str(value) for value in candidate_instance_ids))
    matches = list(dict.fromkeys(str(value) for value in matching_instance_ids))
    if len(candidates) < 2:
        raise ValueError("strict disambiguation requires at least two strike-out candidates")
    if len(matches) != 1 or matches[0] not in candidates:
        raise ValueError("strict disambiguation must resolve exactly one supplied candidate")
    return {
        "strikeout_test": {
            "candidate_instance_ids_without_spatial_constraint": candidates,
            "candidate_count_without_spatial_constraint": len(candidates),
            "matching_instance_ids_with_spatial_constraint": matches,
            "match_count_with_spatial_constraint": 1,
            "spatial_constraint_required_for_unique_reference": True,
        }
    }


def _point_evidence(point: dict[str, Any]) -> dict[str, Any]:
    evidence = {
        key: point[key]
        for key in (
            "instance_id", "label", "center_base_m", "uncertainty_p95_m",
            "geometry_source", "visibility",
        )
    }
    for key in (
        "geometry_confidence", "visual_audit_only", "geometry_advisory_only",
        "metric_geometry_allowed",
    ):
        if key in point:
            evidence[key] = point[key]
    return evidence


def _relation_signatures(
    target: dict[str, Any],
    landmark: dict[str, Any],
    *,
    dominant_only: bool = False,
) -> list[tuple[str, ...]]:
    components = _components(target, landmark)
    if dominant_only and components:
        delta = [
            a - b
            for a, b in zip(target["center_base_m"], landmark["center_base_m"])
        ]
        depth = next(
            (item for item in components if item in {"front", "behind"}), None
        )
        lateral = next(
            (item for item in components if item in {"left", "right"}), None
        )
        if depth and lateral:
            depth_magnitude = abs(delta[0])
            lateral_magnitude = abs(delta[1])
            if (
                min(depth_magnitude, lateral_magnitude)
                >= DIAGONAL_COMPONENT_RATIO * max(depth_magnitude, lateral_magnitude)
            ):
                return [(depth, lateral)]
        magnitude = {
            "front": abs(delta[0]),
            "behind": abs(delta[0]),
            "left": abs(delta[1]),
            "right": abs(delta[1]),
            "above": abs(delta[2]),
            "below": abs(delta[2]),
        }
        return [(max(components, key=lambda item: magnitude[item]),)]
    singles = [(item,) for item in components]
    combined = [tuple(components[:2])] if len(components) >= 2 else []
    return singles + combined


def _matching_relation(
    candidates: list[dict[str, Any]], landmark: dict[str, Any], signature: tuple[str, ...]
) -> list[dict[str, Any]]:
    return [
        point
        for point in candidates
        if point["instance_id"] != landmark["instance_id"]
        and all(item in _components(point, landmark) for item in signature)
    ]


def _relation_phrase(signature: tuple[str, ...]) -> tuple[str, str, str]:
    code = _direction_code(list(signature)) or signature[0]
    return code, DIR_EN[code], DIR_ZH[code]


def _distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    return math.dist(a["center_base_m"], b["center_base_m"])


def _operation_common(episode: Episode, target: dict[str, Any]) -> dict[str, Any]:
    return {
        "original_instruction": episode.instruction,
        "action_class": episode.action_class,
        "operated_label": target["label"],
        "question_surface_form": "complete_prospective_imperative_robot_command",
        "interrogative_question_forbidden": True,
        "spatial_constraint_must_appear_in_question": True,
        "answer_surface_form": "resolved_executable_robot_action",
        "answer_must_not_introduce_slot_spatial_constraint": True,
        "answer_requirement": (
            "Resolve the question's spatial reference, explicitly name the operated "
            "object, and state the same executable action and destination as the original "
            "instruction. When the question re-expresses the destination relative to a new "
            "landmark, answer_en should use the original instruction's destination wording "
            "rather than echo that newly constructed referring phrase."
        ),
    }


def _visual_operation_common(
    episode: Episode, upstream_target: dict[str, Any]
) -> dict[str, Any]:
    """Contract shared by non-metric 2.1 slots with a visually audited action.

    The scene-graph/object-list selection is useful as an identity and geometry prior,
    and the source instruction is a useful semantic prior, but either can be wrong.
    These slots already ask the multimodal model to judge non-metric relations from
    clean RGB, so the same one-call temporal audit may correct the operated object,
    action kind, and destination. Numeric and deterministic contracts deliberately
    continue to use :func:`_operation_common` and remain bound to their supplied ID.
    """
    return {
        "original_instruction": episode.instruction,
        "upstream_action_class_prior": episode.action_class,
        "upstream_operated_label_prior": upstream_target["label"],
        "actual_action_authority": "clean_rgb_temporal_manipulation",
        "original_instruction_is_prior": True,
        "upstream_operated_target_is_prior": True,
        "visual_target_correction_allowed": True,
        "visual_target_correction_scope": "nonmetric_model_visual_relative_2.1_only",
        "metric_target_substitution_forbidden": True,
        "question_surface_form": "complete_prospective_imperative_robot_command",
        "interrogative_question_forbidden": True,
        "spatial_constraint_must_appear_in_question": True,
        "answer_surface_form": "resolved_executable_robot_action",
        "answer_must_not_introduce_slot_spatial_constraint": True,
        "answer_requirement": (
            "Resolve the spatial reference and state the actual executable action audited "
            "from clean RGB. Preserve instruction details only where they agree with that "
            "action; on a clear conflict, correct the operated object, action, or destination "
            "rather than refusing merely because the priors disagree."
        ),
    }


def _visual_target_identity_prior(
    target: dict[str, Any], pre_action_frame_idx: int
) -> dict[str, Any]:
    """Expose target identity to visual slots without leaking pre-action geometry.

    A destination-location relation belongs to the final frame.  Supplying the
    operated object's pre-action centre beside that request can make a multimodal
    model reproduce the initial relation even when the final RGB clearly shows the
    opposite side.  Metric candidates retain their full point evidence elsewhere;
    non-metric visual candidates need only this explicitly time-bound identity prior.
    """
    return {
        "instance_id": target["instance_id"],
        "label": target["label"],
        "source_frame_idx": pre_action_frame_idx,
        "source_frame_role": "first_pre_action_identity_only",
        "metric_geometry_intentionally_omitted": True,
        "must_not_determine_destination_relation": True,
    }


def _visual_label(episode: Episode, instance_id: str) -> str:
    """Readable label for retained and mask-only visual priors.

    The mask cache is intentionally a superset of the 3D graph.  Its extra rows do
    not have entries in ``scene_graph_v3.instances``, but their stable SAM labels are
    still useful to GPT when it reconstructs the visible candidate set for 2.1.1.
    """
    instance = episode.instances.get(instance_id) or {}
    label = str(instance.get("label") or "").strip()
    if label:
        return label
    return re.sub(r"_\d+$", "", instance_id).replace("_", " ").strip()


def _visual_mask_inventory(
    episode: Episode, masks: MaskCache, frame_idx: int
) -> list[dict[str, Any]]:
    """Identity-only mask-superset hints for model-selected non-metric relations.

    These rows are not promoted to metric geometry.  They only make the old 0904
    open-world behaviour explicit: GPT may use a clearly visible mask-only object,
    and must reject a fragment or bad mask after checking the clean RGB.  Deliberately
    do not expose mask centroids or areas: those can bias the visual relation that GPT
    must judge from whole objects in clean RGB.
    """
    retained = episode.retained_ids
    rows: list[dict[str, Any]] = []
    for instance_id in sorted(set(masks.labels) | retained):
        mask = masks.mask(instance_id, frame_idx)
        rows.append({
            "instance_id": instance_id,
            "label": _visual_label(episode, instance_id),
            "retained_3d": instance_id in retained,
            "visible_mask": mask is not None,
        })
    return rows


def _visual_operation_relative_requests(
    episode: Episode,
    masks: MaskCache,
    target: dict[str, Any],
    frame_idx: int,
    final_frame_idx: int,
) -> list[dict[str, Any]]:
    """Build two simple, two comparison, and two counting 2.1 visual slots.

    Every slot belongs to the episode's single multimodal request. The instruction's
    action class may be wrong, so a distinct final frame exposes both reference sides
    and lets the model's RGB action audit decide whether a real destination exists. An
    operated-object reference is judged only in the first pre-action frame; a genuine
    destination or landing location is judged only in the last post-action frame.
    """
    first_inventory = _visual_mask_inventory(episode, masks, frame_idx)
    has_distinct_final = final_frame_idx > frame_idx
    final_inventory = (
        _visual_mask_inventory(episode, masks, final_frame_idx)
        if has_distinct_final
        else first_inventory
    )
    evidence_frames = (
        [frame_idx, final_frame_idx] if has_distinct_final else [frame_idx]
    )
    destination_sides = (
        ["operated_object", "destination"]
        if has_distinct_final
        else ["operated_object"]
    )
    common_evidence = {
        "first_pre_action_frame": frame_idx,
        "last_post_action_frame": final_frame_idx,
        "generation_mode": "model_visual_relative",
        "upstream_operated_target_prior": _visual_target_identity_prior(
            target, frame_idx
        ),
        "mask_superset_inventory_by_time": {
            "first_pre_action": first_inventory,
            "last_post_action": final_inventory,
        },
        "clean_rgb_is_authoritative": True,
        "mask_geometry_advisory_only": True,
        "graph_direction_preselection_forbidden": True,
        "sam_fault_alone_cannot_refuse_nonmetric_visual_slot": True,
        "whole_physical_objects_required": True,
        "attached_parts_forbidden_as_candidates_or_landmarks": True,
        "destination_reference_requires_visible_destination_action": True,
    }
    common_contract = {
        **_visual_operation_common(episode, target),
        "constraint_role": "visual_generation",
        "generation_mode": "model_visual_relative",
        "spatial_judgment_source": "clean_rgb_gpt",
        "candidate_scope_policy": "action_predicate_not_leaf_category",
        "unique_leaf_label_forbidden_in_question": True,
        "reference_mode_policy": (
            "operated_object_and_discrete_destination_require_disambiguating;"
            "continuous_destination_location_is_goal_specification_without_a_discrete_mode"
        ),
        "strict_uniqueness_policy": (
            "discrete_target_or_destination_requires_strikeout_uniqueness;"
            "continuous_destination_location_requires_one_unambiguous_verified_goal"
        ),
        "nonreferenced_action_role_must_remain_explicit_and_unambiguous": True,
        "allowed_reference_sides": destination_sides,
        "reference_frame_by_side": {
            "operated_object": frame_idx,
            **(
                {
                    "destination": final_frame_idx,
                    "destination_location": final_frame_idx,
                }
                if has_distinct_final
                else {}
            ),
        },
        "temporal_reference_policy": (
            "operated_object_uses_first_pre_action;"
            "destination_and_destination_location_use_last_post_action"
        ),
        "destination_relation_source": "last_post_action_clean_rgb_only",
        "pre_action_geometry_forbidden_for_destination_relation": True,
        "cross_slot_destination_baseline_policy": (
            "same_final_endpoint_and_landmark_share_one_current_relation_before_any_transform"
        ),
        "internal_clean_rgb_reasoning_required": True,
        "sam_role_for_nonmetric_visual_judgment": (
            "tag_to_upstream_metric_prior_only;clean_rgb_controls_identity_and_relation"
        ),
        "sam_fault_alone_cannot_refuse_nonmetric_visual_slot": True,
        "whole_physical_objects_required": True,
        "attached_parts_forbidden_as_candidates_or_landmarks": True,
        "destination_reference_requires_visible_destination_action": True,
    }
    requests: list[dict[str, Any]] = []
    for subcategory, subtype, goal, extra_contract in (
        (
            "1.a_relation_simple",
            "visual_simple_relation_request",
            "MUST use strict operated-object disambiguation from the first pre-action RGB "
            "whenever one visible local relation uniquely selects the target among two or more "
            "action-compatible objects under a neutral noun such as 'object'. A unique leaf "
            "type such as spoon does not invalidate that broader candidate set. Prefer the "
            "closest clear sensible landmark and use 'directly' or 'immediately' when truthful "
            "to express local adjacency without printing a distance. Faraway objects that share "
            "the same coarse half-plane then do not match that local phrase. Only if no such "
            "strict target reference exists "
            "may this slot fall back to an unambiguous last-frame placement goal, and only when "
            "the RGB sequence clearly shows a destination-capable action. The named landmark "
            "must have an unmistakable physical class; never use a generic name as a landmark "
            "or guess its class. Adjacency "
            "comes from clean RGB and has no 10 cm cutoff. Keep the non-referenced action "
            "role explicit and unambiguous. The alternate simple slot cannot reuse this same "
            "support/source fact merely by changing 'on' to 'from' or rewording it.",
            {
                "simple_priority": "primary",
                "preferred_reference_side": "operated_object",
                "preferred_reference_side_required_when_supported": True,
                "fallback_reference_side": "destination_location",
                "unique_leaf_type_does_not_shrink_neutral_candidate_set": True,
                "local_adjacency_modifier_allowed": ["directly", "immediately"],
                "same_referent_landmark_pair_single_relation": True,
                "allowed_reference_sides": (
                    ["operated_object", "destination", "destination_location"]
                    if has_distinct_final
                    else ["operated_object"]
                ),
            },
        ),
        (
            "1.a_relation_simple",
            "visual_simple_relation_alternate_request",
            "Use a second simple relation with different reference evidence from the primary. "
            "MUST use a final-frame destination-location goal whenever the RGB sequence clearly "
            "shows a destination-capable action and its endpoint is unambiguous. If the original "
            "instruction already gives a spatial relation to a "
            "destination landmark, reuse that relation only when final RGB independently "
            "confirms it under the camera-view axes. Otherwise choose another final-frame "
            "supported landmark and relation. When both simple slots are object-relative, "
            "their physical landmark objects must differ; a distinct verified work-surface "
            "goal region is also valid destination-location evidence. If no "
            "destination goal is supportable, fall back to strict first-frame operated-object "
            "disambiguation using a different real landmark. Whichever side carries the new "
            "spatial reference, keep the other action role explicit and unambiguous: a "
            "destination-location question must name the operated object rather than call it "
            "'object' or 'thing'. Never assign a second axis or relation to the same "
            "referent-landmark pair, and never refuse merely because SAM split, merged, "
            "missed, or imprecisely outlined an object that is unambiguous in clean RGB. Every "
            "named landmark needs an unmistakable physical class; never use or reclassify a "
            "generic name as a landmark. Reusing the primary slot's same on/from/support fact "
            "with another preposition is a duplicate, not different reference evidence.",
            {
                "simple_priority": "secondary_different_landmark",
                "preferred_reference_side": "destination_location",
                "preferred_reference_side_required_when_supported": True,
                "fallback_reference_side": "operated_object",
                "reuse_original_destination_relation_only_when_final_rgb_confirms": True,
                "visually_audited_destination_identity_and_structural_semantics_required": True,
                "distinct_from_primary_visual_slot": True,
                "different_object_landmark_when_both_object_relative_required": True,
                "distinct_verified_goal_region_allowed": True,
                "same_referent_landmark_pair_single_relation": True,
                "destination_location_fallback_required_before_refusal": (
                    has_distinct_final
                ),
                "original_destination_landmark_allowed_for_goal_specification": True,
                "allowed_reference_sides": (
                    ["operated_object", "destination", "destination_location"]
                    if has_distinct_final
                    else ["operated_object"]
                ),
            },
        ),
        (
            "1.b_comparison",
            "visual_comparison_request",
            "Use a visually clear nearest/farthest, named binary, or ranked comparison that "
            "uniquely resolves either the operated object at F0 or a discrete destination at "
            "F(L-1). A ranked comparison must state its complete reproducible named set, unique "
            "reference landmark, and true rank (for example, second-nearest); never choose set "
            "membership to force a desired rank. "
            "Compare distinct whole physical objects by their centers: two alias, overlapping, "
            "or attached-part SAM tags are not two candidates, and the landmark cannot also be "
            "an action candidate. A neutral generic head may hide the operated candidate type, "
            "but every named set, landmark, and resolved answer needs an unmistakable class. "
            "Never guess or reclassify a generic entity; do not print deciding distances; choose "
            "another comparison or refuse.",
            {"comparison_priority": "primary"},
        ),
        (
            "1.b_comparison",
            "visual_comparison_alternate_request",
            "Use a second clear whole-object comparison with a different eligible set, "
            "landmark, comparison shape, or action side. It may resolve the operated object "
            "at F0 or a discrete destination at F(L-1); apply the same physical-object dedupe, "
            "complete-set, true-rank, reliable-class, role-exclusivity, no-deciding-distance, "
            "and no-near-tie rules as the primary comparison.",
            {
                "comparison_priority": "secondary_distinct",
                "distinct_from_primary_visual_slot": True,
            },
        ),
        (
            "1.c_counting",
            "visual_counting_request",
            "Use a complete reproducible set of whole physical objects and an explicit "
            "left-to-right, right-to-left, nearest-to-farthest relative to the robot operating "
            "side, farthest-to-nearest relative to that side, or drawer vertical count. Merge "
            "alias/attached-part tags mentally, include sure unnumbered objects, and never guess "
            "or reclassify a generic entity to complete the set. The legend is a temporal tag "
            "union, not a simultaneous object list: build the set from the bound clean RGB frame "
            "and track one physical object only once even if its tag changes across rows. First "
            "derive the complete "
            "membership, axis, order, and true ordinal from RGB; if the referent is first, say "
            "first. Prefer a non-first ordinal only as a diversity tie-breaker among several "
            "independently valid questions, never as evidence for changing the set or order. "
            "For a destination-capable "
            "action, a count over eligible destination containers or places is as valid as "
            "a count over operated-object candidates.",
            {
                "counting_priority": "primary",
                "nonfirst_ordinal_is_diversity_tiebreaker_only": True,
            },
        ),
        (
            "1.c_counting",
            "visual_counting_alternate_request",
            "If the primary counting slot is valid, preferably count the same complete physical "
            "set in the exact opposite direction and recompute the target's ordinal. That "
            "reverse count is distinct. State the robot-operating-side anchor explicitly for "
            "every depth count. Otherwise use another valid set or action side. "
            "Refuse only when no second reliable count exists.",
            {
                "counting_priority": "secondary_reverse_preferred",
                "opposite_direction_is_distinct": True,
                "distinct_from_primary_visual_slot": True,
            },
        ),
    ):
        requests.append(_candidate_base(
            "spatial_operation_instruction",
            "spatial_relative_reference",
            subtype,
            {
                "kind": "pair" if has_distinct_final else "single",
                "frames": evidence_frames,
            },
            [],
            [],
            evidence=dict(common_evidence),
            semantic_contract={
                **common_contract,
                "requested_subcategory": subcategory,
                **extra_contract,
                "instruction_goal": goal,
            },
        ))
    return requests


def _visual_scene_relative_requests(
    episode: Episode, masks: MaskCache, frame_idx: int
) -> list[dict[str, Any]]:
    """Open-world 2.2 relative slots; no metric value is inferred from pixels."""
    inventory = _visual_mask_inventory(episode, masks, frame_idx)
    rows: list[dict[str, Any]] = []
    for subcategory, subtype, goal in (
        (
            "1.a_relation_simple",
            "visual_scene_simple_relation_request",
            "Ask one uniquely answerable simple relation between RGB-visible whole objects with "
            "unmistakable class names. Identify each entity without embedding the relation being "
            "asked in its name or descriptor; that would leak the answer. object/thing/item/"
            "shape/piece are forbidden here; never "
            "use a generic entity name or guess its class.",
        ),
        (
            "1.b_comparison",
            "visual_scene_comparison_request",
            "Ask one visually clear nearest/farthest, named binary, or ranked comparison. A "
            "binary comparison has two candidates plus a separate landmark; a ranked comparison "
            "states the complete reproducible named set, unique reference landmark, and true "
            "rank. Judge distinct whole physical objects by their centers and do not print the "
            "deciding distances. Resolve physical objects from clean RGB rather than mask "
            "overlap. Never reclassify a generic or uncertain tag to create the required set; "
            "object/thing/item/shape/piece are forbidden as candidates or landmarks. Use only "
            "unmistakable physical classes and avoid an entity if its class is unclear. "
            "Choose another triple or refuse if identity or distance ordering is uncertain.",
        ),
        (
            "1.c_counting",
            "visual_scene_counting_request",
            "Ask one spatial ordinal over a complete reproducible RGB-visible set of whole "
            "physical objects. Build membership from clean RGB and count each physical object "
            "once: overlapping tags neither prove one object nor create multiple objects. The "
            "legend is a temporal union, not a same-frame list; one object may change tags across "
            "rows and still counts once at the requested frame. Never "
            "reclassify an uncertain object to reach the minimum set size; refuse if fewer than "
            "two unmistakable members remain. object/thing/item/shape/piece are never set names "
            "or member names. State the direction explicitly; a depth count must say "
            "'relative to the robot operating side'. Choose another axis or refuse on a near-tie.",
        ),
    ):
        rows.append(_candidate_base(
            "spatial_relation_qa",
            "spatial_relative_relation",
            subtype,
            {"kind": "single", "frames": [frame_idx]},
            [],
            [],
            evidence={
                "frame_idx": frame_idx,
                "generation_mode": "model_visual_relative",
                "mask_superset_inventory": inventory,
                "clean_rgb_is_authoritative": True,
                "mask_geometry_advisory_only": True,
                "graph_direction_preselection_forbidden": True,
            },
            semantic_contract={
                "constraint_role": "visual_generation",
                "generation_mode": "model_visual_relative",
                "spatial_judgment_source": "clean_rgb_gpt",
                "requested_subcategory": subcategory,
                "internal_clean_rgb_reasoning_required": True,
                "question_goal": goal,
                "frame_prefix_required": True,
            },
        ))
    for subcategory, subtype, goal in (
        (
            "1.a_relation_simple",
            "visual_scene_simple_relation_alternate_request",
            "Ask a second uniquely answerable simple relation using a different object pair "
            "or axis from the primary simple slot. Do not identify either entity by the very "
            "relation being asked. Use only unmistakable physical class names; "
            "object/thing/item/shape/piece are forbidden here; never guess a class.",
        ),
        (
            "1.b_comparison",
            "visual_scene_comparison_alternate_request",
            "Ask a second clear whole-object comparison using a different set or landmark; "
            "apply the same RGB identity, complete-set, true-rank, reliable-class, "
            "no-generic-noun, physical-object, no-deciding-distance, and no-near-tie rules.",
        ),
        (
            "1.c_counting",
            "visual_scene_counting_alternate_request",
            "Ask a second spatial count using a different reproducible set, or the exact "
            "reverse direction with a recomputed ordinal. Count physical objects rather than SAM "
            "rows, make any depth anchor explicit, and do not paraphrase the primary count.",
        ),
    ):
        rows.append(_candidate_base(
            "spatial_relation_qa",
            "spatial_relative_relation",
            subtype,
            {"kind": "single", "frames": [frame_idx]},
            [],
            [],
            evidence={
                "frame_idx": frame_idx,
                "generation_mode": "model_visual_relative",
                "mask_superset_inventory": inventory,
                "clean_rgb_is_authoritative": True,
                "mask_geometry_advisory_only": True,
                "graph_direction_preselection_forbidden": True,
            },
            semantic_contract={
                "constraint_role": "visual_generation",
                "generation_mode": "model_visual_relative",
                "spatial_judgment_source": "clean_rgb_gpt",
                "requested_subcategory": subcategory,
                "internal_clean_rgb_reasoning_required": True,
                "distinct_from_primary_visual_slot": True,
                "question_goal": goal,
                "frame_prefix_required": True,
            },
        ))
    return rows


def _snapshot_endpoint_point(
    episode: Episode,
    target: dict[str, Any],
    which: str = "final",
) -> tuple[int, dict[str, Any]] | None:
    """Read the operated-object endpoint published by the successful graph.

    The final object is commonly hidden by the gripper, so a strict visible-mask gate
    discards otherwise strong motion evidence.  Successful V3 graphs publish a
    dedicated operated-object snapshot after temporal fusion.  We use it only when its
    own geometry confidence clears the dataset's metric admission floor and keep its
    provenance and uncertainty explicit. It does not substitute a per-frame mask for
    the temporally fused numeric endpoint.
    """
    snapshot = episode.snapshot(which)
    if not snapshot:
        return None
    frame_idx = snapshot.get("frame_idx")
    geometry = snapshot.get("geometry") or {}
    if not isinstance(frame_idx, int) or not isinstance(geometry, dict):
        return None
    centre = _vec3(geometry.get("center_base"))
    confidence = _finite(geometry.get("confidence"))
    if (centre is None or confidence is None
            or confidence < _metric_thresholds(episode).snapshot_confidence_min):
        return None

    instance = episode.instances.get(target["instance_id"]) or {}
    uncertainty = None
    for row in instance.get("frame_geometry") or []:
        if row.get("frame_idx") == frame_idx and row.get("valid") is True:
            uncertainty = _finite(row.get("uncertainty_p95_m"))
            break
    uncertainty = uncertainty if uncertainty is not None else _finite(
        instance.get("geometry_uncertainty_p95_m")
    )
    if uncertainty is None or uncertainty < 0:
        return None
    state = _state_at(instance, frame_idx) or {}
    return frame_idx, {
        "instance_id": target["instance_id"],
        "label": target["label"],
        "role": target.get("role"),
        "instruction_role": target.get("instruction_role"),
        "required_for_instruction": target.get("required_for_instruction"),
        "center_base_m": [round(value, 4) for value in centre],
        "uncertainty_p95_m": round(uncertainty, 4),
        "geometry_confidence": confidence,
        "geometry_source": f"scene_graph_{which}_snapshot",
        "visibility": {
            "published_visible_mask": bool(state.get("published_visible_mask")),
            "visible_fraction": _finite(state.get("visible_fraction")),
            "confidence": confidence,
            "robot_occlusion_overlap": _finite(state.get("robot_occlusion_overlap")),
            "visibility_state": "authoritative_temporally_fused_snapshot",
        },
        "motion_state": state.get("motion_state"),
        "interaction_state": state.get("interaction_state"),
    }


def _instruction_mentions_label(instruction: str, label: str) -> bool:
    """Conservatively identify an already named landmark by its head noun."""
    label_tokens = re.findall(r"[a-z0-9]+", label.lower())
    instruction_tokens = re.findall(r"[a-z0-9]+", instruction.lower())
    if not label_tokens:
        return False

    def root(token: str) -> str:
        if token.endswith("ies") and len(token) > 4:
            return token[:-3] + "y"
        if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
            return token[:-1]
        return token

    noun = root(label_tokens[-1])
    for raw in instruction_tokens:
        token = root(raw)
        if token == noun:
            return True
        # Fractal instructions say "counter" while the object list says
        # "countertop".  Require four characters before accepting this alias.
        if min(len(token), len(noun)) >= 4 and (
            token.startswith(noun) or noun.startswith(token)
        ):
            return True
    return False


def _destination_action_allowed(episode: Episode) -> bool:
    if episode.raw.get("dataset") == "droid":
        # Material/shape class does not determine whether the action is a translation.
        if _instruction_has_action(episode.instruction, {"fold", "unfold", "wrap", "open", "close"}):
            return False
        return _instruction_has_action(episode.instruction, DESTINATION_ACTION_WORDS)
    if episode.action_class in {"deformable", "articulated"}:
        return False
    return _instruction_has_action(episode.instruction, DESTINATION_ACTION_WORDS)


def _destination_location_facts(
    episode: Episode,
    target: dict[str, Any],
    points: list[dict[str, Any]],
    start_frame: int,
) -> list[dict[str, Any]]:
    """Alternative, demonstrated placement locations grounded at the final snapshot.

    A candidate is an *additional precision* on the original destination, never a new
    destination for pick-only/reach/open/close/fold tasks.  Already mentioned
    landmarks are excluded so the generated question cannot merely copy the source
    instruction.  Landmarks must be unique and stationary; the operated endpoint must
    clear the same confidence and uncertainty gates used for motion.
    """
    if not _destination_action_allowed(episode):
        return []
    endpoint = _snapshot_endpoint_point(episode, target)
    if not endpoint or endpoint[0] <= start_frame:
        return []
    end_frame, final_target = endpoint
    motion_threshold = max(
        MIN_MOTION_M,
        2.0 * (_uncertainty(target) + _uncertainty(final_target)),
    )
    if _distance(final_target, target) <= motion_threshold:
        return []

    metric_verified = bool(
        (episode.raw.get("metric_calibration") or {}).get("metric_verified")
    )
    containment = _containment_pairs_at(episode, end_frame)
    facts: list[dict[str, Any]] = []
    for landmark in points:
        iid = landmark["instance_id"]
        instance = episode.instances.get(iid) or {}
        if iid == target["instance_id"] or not ordinary(landmark):
            continue
        if landmark.get("role") == "manipulated_object":
            continue
        if any(
            row.get("state") in {"moving", "deforming"}
            for row in instance.get("motion_segments") or []
        ):
            continue
        if not _label_unique(landmark, points):
            continue
        if landmark.get("required_for_instruction") or _instruction_mentions_label(
            episode.instruction, landmark["label"]
        ):
            continue
        if _is_containment_pair(containment, final_target, landmark):
            continue
        code = _direction_code(_components(final_target, landmark))
        distance = _distance(final_target, landmark)
        if code is None or not (
            DESTINATION_METRIC_MIN_M <= distance <= DESTINATION_METRIC_MAX_M
        ):
            continue
        facts.append({
            "end_frame": end_frame,
            "target": final_target,
            "landmark": landmark,
            "direction_code": code,
            "direction_en": DIR_EN[code],
            "direction_zh": DIR_ZH[code],
            "distance_m": distance,
            "metric": metric_fact(
                distance,
                final_target,
                landmark,
                metric_verified=metric_verified,
                kind="verified_destination_to_landmark_distance",
            ),
            "within_simple_radius": distance <= SIMPLE_NEIGHBOUR_MAX_M,
            "motion_threshold_m": round(motion_threshold, 4),
        })
    facts.sort(
        key=lambda fact: (
            fact["distance_m"],
            fact["landmark"]["instance_id"],
            fact["direction_code"],
        )
    )
    return facts


def _pairwise_target_metric_facts(
    episode: Episode,
    target: dict[str, Any],
    points: list[dict[str, Any]],
    frame_idx: int,
    *,
    operated_candidates: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Find named two-object comparisons whose uncertainty intervals separate.

    Requiring the operated object to be globally nearest/farthest throws away the
    user's explicitly allowed form "between X and Y, take the one farther from Z".
    This helper keeps the candidate set explicit and only accepts uniquely named
    objects with non-overlapping metric intervals.
    """
    landmarks = [point for point in points if ordinary(point)]
    candidates = (
        list(operated_candidates)
        if operated_candidates is not None
        else landmarks
    )
    if not _label_unique(target, points) or len(candidates) < 2:
        return []
    containment = _containment_pairs_at(episode, frame_idx)
    verified = bool((episode.raw.get("metric_calibration") or {}).get("metric_verified"))
    facts: list[dict[str, Any]] = []
    for landmark in landmarks:
        if (
            landmark["instance_id"] == target["instance_id"]
            or not _label_unique(landmark, points)
            or _is_containment_pair(containment, target, landmark)
        ):
            continue
        target_metric = metric_fact(
            _distance(target, landmark), target, landmark, metric_verified=verified
        )
        alternatives = [
            point for point in candidates
            if point["instance_id"] not in {
                target["instance_id"], landmark["instance_id"]
            }
            and _label_unique(point, points)
            and not _is_containment_pair(containment, point, landmark)
        ]
        for competitor in alternatives:
            competitor_metric = metric_fact(
                _distance(competitor, landmark),
                competitor,
                landmark,
                metric_verified=verified,
            )
            if intervals_overlap(target_metric, competitor_metric):
                continue
            comparison = (
                "nearer" if target_metric["value_m"] < competitor_metric["value_m"]
                else "farther"
            )
            facts.append({
                "target": target,
                "competitor": competitor,
                "landmark": landmark,
                "target_metric": target_metric,
                "competitor_metric": competitor_metric,
                "comparison": comparison,
                "candidate_count_around_landmark": len(alternatives) + 1,
            })
    facts.sort(key=lambda fact: (
        fact["landmark"]["instance_id"],
        fact["competitor"]["instance_id"],
        fact["comparison"],
    ))
    return facts


def _pairwise_target_direction_facts(
    episode: Episode,
    target: dict[str, Any],
    points: list[dict[str, Any]],
    frame_idx: int,
    *,
    operated_candidates: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Simple <=10 cm relation that resolves one member of a named pair."""
    landmarks = [point for point in points if ordinary(point)]
    candidates = (
        list(operated_candidates)
        if operated_candidates is not None
        else landmarks
    )
    if not _label_unique(target, points) or len(candidates) < 2:
        return []
    containment = _containment_pairs_at(episode, frame_idx)
    facts: list[dict[str, Any]] = []
    for landmark in sorted(
        landmarks, key=lambda point: (_distance(target, point), point["instance_id"])
    ):
        if (
            landmark["instance_id"] == target["instance_id"]
            or not _label_unique(landmark, points)
            or _is_containment_pair(containment, target, landmark)
            or _distance(target, landmark) > SIMPLE_NEIGHBOUR_MAX_M
        ):
            continue
        for signature in _relation_signatures(target, landmark):
            for competitor in candidates:
                if (
                    competitor["instance_id"] in {
                        target["instance_id"], landmark["instance_id"]
                    }
                    or not _label_unique(competitor, points)
                    or _is_containment_pair(containment, competitor, landmark)
                ):
                    continue
                if all(
                    component in _components(competitor, landmark)
                    for component in signature
                ):
                    continue
                code, phrase_en, phrase_zh = _relation_phrase(signature)
                facts.append({
                    "target": target,
                    "competitor": competitor,
                    "landmark": landmark,
                    "signature": signature,
                    "direction_code": code,
                    "direction_en": phrase_en,
                    "direction_zh": phrase_zh,
                    "distance_m": _distance(target, landmark),
                })
                break
    facts.sort(key=lambda fact: (
        fact["distance_m"],
        fact["landmark"]["instance_id"],
        fact["competitor"]["instance_id"],
        fact["direction_code"],
    ))
    return facts


def _support_edge_facts(
    episode: Episode,
    target: dict[str, Any],
    points: list[dict[str, Any]],
    frame_idx: int,
    *,
    operated_candidates: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Use a work-surface edge only when it genuinely disambiguates the target."""
    containment = _containment_pairs_at(episode, frame_idx)
    if any(source == target["instance_id"] for source, _ in containment):
        return []
    initial = episode.snapshot("initial") or {}
    support_members: dict[str, set[str]] = {}
    for edge in initial.get("edges") or []:
        if edge.get("valid") is not True:
            continue
        source, destination = str(edge.get("source")), str(edge.get("target"))
        relations = set(edge.get("relations") or [])
        inverse = set(edge.get("inverse_relations") or [])
        if "on" in relations:
            support_members.setdefault(destination, set()).add(source)
        if "on" in inverse:
            support_members.setdefault(source, set()).add(destination)

    edge_names = {
        (0, 1): ("far edge of the work surface", "工作台远侧边缘", "far"),
        (0, -1): ("near edge of the work surface", "工作台近侧边缘", "near"),
        (1, 1): ("left edge of the work surface", "工作台左侧边缘", "left"),
        (1, -1): ("right edge of the work surface", "工作台右侧边缘", "right"),
    }
    instruction_tokens = set(re.findall(r"[a-z]+", episode.instruction.lower()))
    facts: list[dict[str, Any]] = []
    for support in points:
        members = support_members.get(support["instance_id"], set())
        if (
            support.get("role") != "support_surface"
            or target["instance_id"] not in members
            or float(support.get("geometry_confidence") or 0.0) < OBJECT_CONFIDENCE_MIN
        ):
            continue
        candidate_points = [
            point for point in (
                operated_candidates
                if operated_candidates is not None
                else points
            )
            if point["instance_id"] in members
            and ordinary(point)
            and not any(
                source == point["instance_id"] for source, _ in containment
            )
        ]
        if len(candidate_points) < 2:
            continue
        extents = _vec3((episode.instances.get(support["instance_id"]) or {}).get("extents_m"))
        if (
            extents is None
            or not (0.20 <= extents[0] <= 2.0)
            or not (0.20 <= extents[1] <= 2.0)
        ):
            continue
        for axis in (0, 1):
            delta = target["center_base_m"][axis] - support["center_base_m"][axis]
            half_extent = extents[axis] / 2.0
            edge_distance = half_extent - abs(delta)
            if edge_distance < 0 or edge_distance > SIMPLE_NEIGHBOUR_MAX_M:
                continue
            sign = 1 if delta >= 0 else -1
            edge_en, edge_zh, direction_word = edge_names[(axis, sign)]
            # Do not copy an edge already named in the source instruction.
            if direction_word in instruction_tokens and instruction_tokens & {
                "table", "counter", "countertop", "worktop", "surface"
            }:
                continue
            matching_points: list[dict[str, Any]] = []
            for point in candidate_points:
                point_delta = (
                    point["center_base_m"][axis]
                    - support["center_base_m"][axis]
                )
                point_sign = 1 if point_delta >= 0 else -1
                point_edge_distance = half_extent - abs(point_delta)
                if (
                    point_sign == sign
                    and 0 <= point_edge_distance <= SIMPLE_NEIGHBOUR_MAX_M
                ):
                    matching_points.append(point)
            if [point["instance_id"] for point in matching_points] != [
                target["instance_id"]
            ]:
                continue
            edge_point = dict(support)
            edge_point["center_base_m"] = list(target["center_base_m"])
            edge_point["center_base_m"][axis] = (
                support["center_base_m"][axis] + sign * half_extent
            )
            facts.append({
                "support": support,
                "edge_point": edge_point,
                "edge_en": edge_en,
                "edge_zh": edge_zh,
                "direction_word": direction_word,
                "distance_m": edge_distance,
                "candidate_instance_ids": [
                    point["instance_id"] for point in candidate_points
                ],
                "matching_instance_ids": [target["instance_id"]],
            })
    facts.sort(key=lambda fact: (fact["distance_m"], fact["edge_en"]))
    return facts


def _is_articulated_open_close(episode: Episode) -> bool:
    tokens = set(re.findall(r"[a-z]+", episode.instruction.lower()))
    return episode.action_class == "articulated" and bool(tokens & {"open", "close"})


def _articulated_relative_candidates(
    episode: Episode,
    target: dict[str, Any],
    points: list[dict[str, Any]],
    frame_idx: int,
) -> list[dict[str, Any]]:
    """Furniture-part references adapted from prompt-0904-manip_qa.

    Open/close scenes are not treated as loose-object tabletop tasks.  When several
    drawer/door parts are numerically available, a clear part ordering can resolve the
    target.  A single retained movable part cannot pass the strike-out test and therefore
    produces no spatial-reference pair.
    """
    target_words = set(re.findall(r"[a-z]+", target["label"].lower()))
    part_nouns = target_words & FURNITURE_PART_WORDS
    if not part_nouns:
        return []
    parts = [
        point for point in points
        if ordinary(point)
        and (
            (re.findall(r"[a-z]+", point["label"].lower()) or [""])[-1]
            in part_nouns
        )
    ]
    if target["instance_id"] not in {point["instance_id"] for point in parts}:
        return []

    if len(parts) >= 2:
        if "drawer" in part_nouns:
            direction_en, direction_zh, axis, reverse = (
                "from top to bottom", "从上到下", 2, True
            )
        else:
            direction_en, direction_zh, axis, reverse = (
                "from left to right", "从左到右", 1, True
            )
        ordered = sorted(
            parts,
            key=lambda point: (point["center_base_m"][axis], point["instance_id"]),
            reverse=reverse,
        )
        if all(
            abs(first["center_base_m"][axis] - second["center_base_m"][axis])
            > max(DEFAULT_DEADBAND_M, _uncertainty(first) + _uncertainty(second))
            for first, second in zip(ordered, ordered[1:])
        ):
            ordinal = next(
                index for index, point in enumerate(ordered, 1)
                if point["instance_id"] == target["instance_id"]
            )
            return [_candidate_base(
                "spatial_operation_instruction", "spatial_relative_reference",
                "articulated_part_counting",
                {"kind": "single", "frames": [frame_idx]},
                [target], [point for point in ordered if point is not target],
                evidence={
                    "frame_idx": frame_idx,
                    "furniture_part_ids": [point["instance_id"] for point in ordered],
                    "ordering": direction_en,
                    "ordinal": ordinal,
                    "adjacent_gaps_clear": True,
                    "loose_tabletop_objects_excluded": True,
                    **_strict_disambiguation_evidence(
                        [point["instance_id"] for point in ordered],
                        [target["instance_id"]],
                    ),
                },
                semantic_contract={
                    **_operation_common(episode, target),
                    "constraint_role": "referent_disambiguation",
                    "expected_reference_mode": "disambiguating",
                    "reference_side": "operated_furniture_part",
                    "count_direction": direction_en,
                    "count_direction_zh": direction_zh,
                    "ordinal": ordinal,
                    "instruction_goal": (
                        f"Identify the operated furniture part as number {ordinal} ordered "
                        f"{direction_en}; preserve the original open/close action and do not "
                        "use loose tabletop objects as candidates."
                    ),
                },
            )]
    return []


def _operation_relative_candidates(
    episode: Episode,
    target: dict[str, Any],
    points: list[dict[str, Any]],
    frame_idx: int,
) -> list[dict[str, Any]]:
    if _is_articulated_open_close(episode):
        return _articulated_relative_candidates(
            episode, target, points, frame_idx
        )
    landmarks = [p for p in points if ordinary(p)]
    candidates = _operation_target_candidates(episode, target, points)
    if len(candidates) < 2:
        return []
    metric_verified = bool((episode.raw.get("metric_calibration") or {}).get("metric_verified"))
    out: list[dict[str, Any]] = []
    used_landmarks: set[str] = set()
    containment = _containment_pairs_at(episode, frame_idx)

    # Preserve the tuned 1.a semantics: one relation, one nearby unique landmark.
    for landmark in sorted(landmarks, key=lambda p: (_distance(target, p), p["instance_id"])):
        if (landmark["instance_id"] == target["instance_id"]
                or not _label_unique(landmark, points)
                or (target["instance_id"], landmark["instance_id"]) in containment):
            continue
        distance = _distance(target, landmark)
        if distance > SIMPLE_NEIGHBOUR_MAX_M:
            continue
        for signature in _relation_signatures(target, landmark):
            matches = _matching_relation(candidates, landmark, signature)
            if [p["instance_id"] for p in matches] != [target["instance_id"]]:
                continue
            code, phrase_en, phrase_zh = _relation_phrase(signature)
            out.append(_candidate_base(
                "spatial_operation_instruction", "spatial_relative_reference",
                "simple_object_relation", {"kind": "single", "frames": [frame_idx]},
                [target], [landmark],
                metric=None,
                evidence={
                    "frame_idx": frame_idx,
                    "target": _point_evidence(target),
                    "landmark": _point_evidence(landmark),
                    "selection_distance_m": round(distance, 4),
                    "simple_relation_within_10cm": True,
                    "matching_candidate_ids": [target["instance_id"]],
                    "metric_context": metric_fact(distance, target, landmark, metric_verified=metric_verified),
                    **_strict_disambiguation_evidence(
                        [point["instance_id"] for point in candidates],
                        [target["instance_id"]],
                    ),
                },
                semantic_contract={
                    **_operation_common(episode, target),
                    "constraint_role": "referent_disambiguation",
                    "expected_reference_mode": "disambiguating",
                    "reference_side": "operated_object",
                    "target_noun_in_question": "object",
                    "relation_code": code,
                    "relation_en": phrase_en,
                    "relation_zh": phrase_zh,
                    "landmark_label": landmark["label"],
                    "instruction_goal": (
                        f"Refer to the operated object as the object {phrase_en} the "
                        f"{landmark['label']}; preserve the original action."
                    ),
                },
            ))
            used_landmarks.add(landmark["instance_id"])
            break

    for fact in _support_edge_facts(
        episode,
        target,
        points,
        frame_idx,
        operated_candidates=candidates,
    ):
        support = fact["support"]
        out.append(_candidate_base(
            "spatial_operation_instruction", "spatial_relative_reference",
            "support_edge_region",
            {"kind": "single", "frames": [frame_idx]},
            [target], [support],
            evidence={
                "frame_idx": frame_idx,
                "target": _point_evidence(target),
                "support": _point_evidence(support),
                "support_edge": fact["edge_en"],
                "target_center_to_edge_m": round(fact["distance_m"], 4),
                "within_10cm_edge_region": True,
                "support_geometry_confidence_gate": OBJECT_CONFIDENCE_MIN,
                "target_on_support_relation_required": True,
                "edge_not_copied_from_original_instruction": True,
                **_strict_disambiguation_evidence(
                    fact["candidate_instance_ids"],
                    fact["matching_instance_ids"],
                ),
            },
            semantic_contract={
                **_operation_common(episode, target),
                "constraint_role": "referent_disambiguation",
                "expected_reference_mode": "disambiguating",
                "reference_side": "operated_object",
                "surface_label": support["label"],
                "edge_region_en": fact["edge_en"],
                "edge_region_zh": fact["edge_zh"],
                "instruction_goal": (
                    f"Refer to the operated object as the object near the {fact['edge_en']}; "
                    "preserve the original action."
                ),
            },
        ))

    # Tuned 1.b semantics: the uncertainty-separated nearest/farthest object.
    for landmark in landmarks:
        if (landmark["instance_id"] == target["instance_id"]
                or not _label_unique(landmark, points)
                or (target["instance_id"], landmark["instance_id"]) in containment):
            continue
        ranked: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
        for item in candidates:
            if item["instance_id"] == landmark["instance_id"]:
                continue
            d = _distance(item, landmark)
            ranked.append((d, item, metric_fact(d, item, landmark, metric_verified=metric_verified)))
        if len(ranked) < 2:
            continue
        ranked.sort(key=lambda row: (row[0], row[1]["instance_id"]))
        choices = [("nearest", ranked[0], ranked[1:]), ("farthest", ranked[-1], ranked[:-1])]
        for comparison, winner, rest in choices:
            if winner[1]["instance_id"] != target["instance_id"]:
                continue
            if any(intervals_overlap(winner[2], row[2]) for row in rest):
                continue
            out.append(_candidate_base(
                "spatial_operation_instruction", "spatial_relative_reference",
                "distance_comparison", {"kind": "single", "frames": [frame_idx]},
                [target], [landmark],
                evidence={
                    "frame_idx": frame_idx,
                    "comparison": comparison,
                    "ranked_candidates": [
                        {"instance_id": item["instance_id"], "distance_interval_m": fact["interval_m"]}
                        for _, item, fact in ranked
                    ],
                    "intervals_non_overlapping": True,
                    **_strict_disambiguation_evidence(
                        [item["instance_id"] for _, item, _ in ranked],
                        [target["instance_id"]],
                    ),
                },
                semantic_contract={
                    **_operation_common(episode, target),
                    "constraint_role": "referent_disambiguation",
                    "expected_reference_mode": "disambiguating",
                    "reference_side": "operated_object",
                    "comparison": comparison,
                    "landmark_label": landmark["label"],
                    "instruction_goal": (
                        f"Refer to the operated object as the object {comparison} to the "
                        f"{landmark['label']}; preserve the original action."
                    ),
                },
            ))
            break

    # The allowed pairwise comparison form: explicitly restrict the candidate set
    # to two differently named objects, then let nearer/farther uniquely select the
    # real operated one.  With only two candidates this would duplicate the global
    # nearest/farthest row above, so retain it only in richer scenes.
    for fact in _pairwise_target_metric_facts(
        episode,
        target,
        points,
        frame_idx,
        operated_candidates=candidates,
    ):
        if fact["candidate_count_around_landmark"] <= 2:
            continue
        competitor = fact["competitor"]
        landmark = fact["landmark"]
        out.append(_candidate_base(
            "spatial_operation_instruction", "spatial_relative_reference",
            "pairwise_distance_comparison",
            {"kind": "single", "frames": [frame_idx]},
            [target], [competitor, landmark],
            evidence={
                "frame_idx": frame_idx,
                "operated_candidate": _point_evidence(target),
                "other_candidate": _point_evidence(competitor),
                "reference": _point_evidence(landmark),
                "operated_distance": fact["target_metric"],
                "other_distance": fact["competitor_metric"],
                "intervals_non_overlapping": True,
                "explicit_candidate_set_size": 2,
                **_strict_disambiguation_evidence(
                    [target["instance_id"], competitor["instance_id"]],
                    [target["instance_id"]],
                ),
            },
            semantic_contract={
                **_operation_common(episode, target),
                "constraint_role": "referent_disambiguation",
                "expected_reference_mode": "disambiguating",
                "reference_side": "operated_object",
                "comparison": fact["comparison"],
                "candidate_labels": [target["label"], competitor["label"]],
                "landmark_label": landmark["label"],
                "instruction_goal": (
                    f"Between the {target['label']} and {competitor['label']}, refer to the "
                    f"{fact['comparison']} one from the {landmark['label']}; preserve the original action."
                ),
            },
        ))

    for fact in _pairwise_target_direction_facts(
        episode,
        target,
        points,
        frame_idx,
        operated_candidates=candidates,
    ):
        competitor = fact["competitor"]
        landmark = fact["landmark"]
        out.append(_candidate_base(
            "spatial_operation_instruction", "spatial_relative_reference",
            "pairwise_direction_relation",
            {"kind": "single", "frames": [frame_idx]},
            [target], [competitor, landmark],
            evidence={
                "frame_idx": frame_idx,
                "operated_candidate": _point_evidence(target),
                "other_candidate": _point_evidence(competitor),
                "reference": _point_evidence(landmark),
                "relation_signature": list(fact["signature"]),
                "other_candidate_does_not_match_relation": True,
                "explicit_candidate_set_size": 2,
                "selection_distance_m": round(fact["distance_m"], 4),
                "simple_relation_within_10cm": True,
                **_strict_disambiguation_evidence(
                    [target["instance_id"], competitor["instance_id"]],
                    [target["instance_id"]],
                ),
            },
            semantic_contract={
                **_operation_common(episode, target),
                "constraint_role": "referent_disambiguation",
                "expected_reference_mode": "disambiguating",
                "reference_side": "operated_object",
                "candidate_labels": [target["label"], competitor["label"]],
                "relation_code": fact["direction_code"],
                "relation_en": fact["direction_en"],
                "relation_zh": fact["direction_zh"],
                "landmark_label": landmark["label"],
                "instruction_goal": (
                    f"Between the {target['label']} and {competitor['label']}, refer to the "
                    f"one {fact['direction_en']} the {landmark['label']}; preserve the original action."
                ),
            },
        ))

    count = _counting_fact(
        candidates,
        target["instance_id"],
        episode.raw.get("dataset") == "fractal",
        containment=containment,
    )
    if count:
        out.append(_candidate_base(
            "spatial_operation_instruction", "spatial_relative_reference",
            "spatial_counting", {"kind": "single", "frames": [frame_idx]},
            [target], [],
            evidence={
                "frame_idx": frame_idx,
                **count,
                "adjacent_gaps_clear": True,
                **_strict_disambiguation_evidence(
                    count["ordered_instance_ids"],
                    [target["instance_id"]],
                ),
            },
            semantic_contract={
                **_operation_common(episode, target),
                "constraint_role": "referent_disambiguation",
                "expected_reference_mode": "disambiguating",
                "reference_side": "operated_object",
                "count_direction": count["direction_en"],
                "count_direction_zh": count["direction_zh"],
                "ordinal": count["target_ordinal"],
                "set_label": count["set_label"],
                "instruction_goal": (
                    f"Refer to the operated object as number {count['target_ordinal']} among "
                    f"the {count['set_label']} ordered {count['direction_en']}; preserve the original action."
                ),
            },
        ))

    # Deterministic diversity: simple relations first, then one comparison/count.
    subtype_order = {
        "simple_object_relation": 0,
        "support_edge_region": 1,
        "pairwise_direction_relation": 2,
        "distance_comparison": 3,
        "pairwise_distance_comparison": 4,
        "spatial_counting": 5,
    }
    out.sort(key=lambda row: (subtype_order[row["subtype"]], row["landmark_instance_ids"], row["semantic_contract"].get("relation_code", "")))
    deduped: list[dict[str, Any]] = []
    keys: set[tuple[Any, ...]] = set()
    for row in out:
        key = (row["subtype"], tuple(row["landmark_instance_ids"]), row["semantic_contract"].get("relation_code"), row["semantic_contract"].get("comparison"))
        if key not in keys:
            deduped.append(row)
            keys.add(key)
    return deduped


def _counting_fact(
    points: list[dict[str, Any]],
    target_id: str,
    fractal: bool,
    *,
    containment: set[tuple[str, str]],
) -> dict[str, Any] | None:
    contained_ids = {source for source, _ in containment}
    target = next((p for p in points if p["instance_id"] == target_id), None)
    if target is None:
        return None

    drawers = [
        p for p in points
        if ordinary(p) and _counting_kind(p["label"]) == "drawer"
    ]
    if (
        fractal
        and len(drawers) >= 2
        and target_id in {p["instance_id"] for p in drawers}
    ):
        variants: list[tuple[str, str, int, bool, list[dict[str, Any]], str]] = [
            ("from top to bottom", "从上到下", 2, True, drawers, "drawers")
        ]
    else:
        target_kind = _counting_kind(target["label"])
        if target_kind is None:
            return None
        members = [
            p for p in points
            if _tabletop_candidate(p, contained_ids)
            and _counting_kind(p["label"]) == target_kind
        ]
        if len(members) < 2:
            return None
        set_label = _pluralize_counting_kind(target_kind)
        variants = [
            ("from left to right", "从左到右", 1, True, members, set_label),
            ("from nearest to farthest", "从近到远", 0, False, members, set_label),
        ]
    for direction_en, direction_zh, axis, reverse, members, set_label in variants:
        ordered = sorted(members, key=lambda p: (p["center_base_m"][axis], p["instance_id"]), reverse=reverse)
        clear = True
        for a, b in zip(ordered, ordered[1:]):
            gap = abs(a["center_base_m"][axis] - b["center_base_m"][axis])
            if gap <= max(DEFAULT_DEADBAND_M, _uncertainty(a) + _uncertainty(b)):
                clear = False
                break
        if not clear:
            continue
        ordinal = next(i for i, p in enumerate(ordered, 1) if p["instance_id"] == target_id)
        return {
            "set_label": set_label,
            "set_definition": "shared_visible_head_noun",
            "visual_inventory_audit_required": True,
            "direction_en": direction_en,
            "direction_zh": direction_zh,
            "ordered_instance_ids": [p["instance_id"] for p in ordered],
            "target_ordinal": ordinal,
        }
    return None


def _last_good_target(
    episode: Episode, masks: MaskCache, target_id: str, start: int
) -> tuple[int, dict[str, Any]] | None:
    for frame in range(episode.n_frames - 1, start, -1):
        point = point_at(episode, masks, target_id, frame)
        if point is not None:
            return frame, point
    return None


def _deformation_motion_fact(
    episode: Episode, target: dict[str, Any]
) -> dict[str, Any] | None:
    """Use a localized, robot-occlusion-excluded deformation event when available.

    A cloth's whole-mask centroid can become unavailable precisely while the gripper
    folds it.  Requiring a 70% full-object visible fraction at both endpoints would
    therefore throw away the strongest deformation evidence in the graph.  The
    upstream event already tracks active versus stationary cloth regions and excludes
    robot occlusion; we accept only a high-confidence event whose local displacement
    clears its own uncertainty.
    """
    if episode.action_class != "deformable":
        return None
    events = [
        row for row in (episode.graph.get("deformation_events") or [])
        if row.get("instance_id") == target["instance_id"]
        and float(row.get("confidence") or 0.0) >= OBJECT_CONFIDENCE_MIN
    ]
    events.sort(key=lambda row: (-float(row.get("confidence") or 0.0), int(row.get("start_frame") or 0)))
    for event in events:
        source_region = event.get("source_region") or {}
        target_region = event.get("target_region") or {}
        source_center = _vec3(source_region.get("center_base_m"))
        target_center = _vec3(target_region.get("center_base_m"))
        event_uncertainty = _finite(event.get("uncertainty_m"))
        if source_center is None or target_center is None or event_uncertainty is None:
            continue
        displacement = math.dist(source_center, target_center)
        threshold = max(0.03, 2.0 * event_uncertainty)
        if displacement <= threshold:
            continue
        confidence = float(event["confidence"])
        # ``uncertainty_m`` describes the displacement event, not each endpoint.
        endpoint_uncertainty = event_uncertainty / 2.0
        common = {
            "instance_id": target["instance_id"],
            "label": target["label"],
            "role": target.get("role"),
            "instruction_role": target.get("instruction_role"),
            "required_for_instruction": target.get("required_for_instruction"),
            "uncertainty_p95_m": round(endpoint_uncertainty, 4),
            "geometry_confidence": confidence,
            "geometry_source": "localized_deformation_event",
            "visibility": {
                "published_visible_mask": True,
                "visible_fraction": None,
                "confidence": confidence,
                "robot_occlusion_overlap": None,
                "visibility_state": "localized_region_robot_occlusion_excluded",
            },
            "motion_state": "deforming",
            "interaction_state": "actively_manipulated",
        }
        start = {
            **common,
            "center_base_m": [round(value, 4) for value in source_center],
        }
        end = {
            **common,
            "center_base_m": [round(value, 4) for value in target_center],
        }
        delta = [a - b for a, b in zip(target_center, source_center)]
        axis = max(range(3), key=lambda i: abs(delta[i]))
        code = (
            ("front" if delta[0] > 0 else "behind") if axis == 0 else
            ("left" if delta[1] > 0 else "right") if axis == 1 else
            ("above" if delta[2] > 0 else "below")
        )
        verified = bool((episode.raw.get("metric_calibration") or {}).get("metric_verified"))
        metric = metric_fact(
            displacement, start, end, metric_verified=verified,
            kind="localized_deformation_region_displacement",
        )
        return {
            "start_frame": int(source_region.get("frame_idx", event.get("start_frame", 0))),
            "end_frame": int(target_region.get("frame_idx", event.get("end_frame", 0))),
            "start": start,
            "end": end,
            "direction_code": code,
            "direction_en": DIR_EN[code],
            "direction_zh": DIR_ZH[code],
            "metric": metric,
            "deformable": True,
            "shape_evidence": event,
            "threshold_m": round(threshold, 4),
            "motion_evidence_kind": "localized_deformation_event",
        }
    return None


def _motion_fact(
    episode: Episode, masks: MaskCache, target: dict[str, Any], start_frame: int
) -> dict[str, Any] | None:
    deformation = _deformation_motion_fact(episode, target)
    if deformation is not None:
        return deformation
    # Prefer the graph's temporally fused endpoint.  It remains usable when the
    # gripper hides the object in the last RGB frame, provided the fused estimate
    # carries its own high confidence.  Fall back only when that snapshot is absent
    # or below threshold.
    end_row = _snapshot_endpoint_point(episode, target)
    evidence_kind = "snapshot_endpoint"
    if end_row is None:
        end_row = _last_good_target(episode, masks, target["instance_id"], start_frame)
        evidence_kind = "strict_visible_frame_endpoint"
    if not end_row:
        return None
    end_frame, end = end_row
    if end_frame <= start_frame:
        return None
    displacement = _distance(end, target)
    threshold = max(MIN_MOTION_M, 2.0 * (_uncertainty(target) + _uncertainty(end)))
    if displacement <= threshold:
        return None
    components = _components(end, target)
    code = _direction_code(components)
    if not code:
        # A 3D displacement can be significant while no single axis clears 3 cm.
        delta = [a - b for a, b in zip(end["center_base_m"], target["center_base_m"])]
        axis = max(range(3), key=lambda i: abs(delta[i]))
        code = (("front" if delta[0] > 0 else "behind") if axis == 0 else
                ("left" if delta[1] > 0 else "right") if axis == 1 else
                ("above" if delta[2] > 0 else "below"))
    verified = bool((episode.raw.get("metric_calibration") or {}).get("metric_verified"))
    metric = metric_fact(
        displacement, target, end, metric_verified=verified,
        kind="deformable_centroid_displacement" if episode.action_class == "deformable" else "object_displacement",
    )
    return {
        "start_frame": start_frame,
        "end_frame": end_frame,
        "start": target,
        "end": end,
        "direction_code": code,
        "direction_en": DIR_EN[code],
        "direction_zh": DIR_ZH[code],
        "metric": metric,
        "deformable": episode.action_class == "deformable",
        "shape_evidence": (episode.instances.get(target["instance_id"]) or {}).get("shape_evidence") or {},
        "threshold_m": round(threshold, 4),
        "motion_evidence_kind": evidence_kind,
    }


def _operation_distance_candidates(
    episode: Episode,
    masks: MaskCache,
    target: dict[str, Any],
    points: list[dict[str, Any]],
    frame_idx: int,
) -> list[dict[str, Any]]:
    ordinary_points = [p for p in points if ordinary(p)]
    operated_candidates = _operation_target_candidates(episode, target, points)
    verified = bool((episode.raw.get("metric_calibration") or {}).get("metric_verified"))
    out: list[dict[str, Any]] = []
    containment = _containment_pairs_at(episode, frame_idx)
    articulated_open_close = _is_articulated_open_close(episode)
    for landmark in ([] if articulated_open_close else ordinary_points):
        if (landmark["instance_id"] == target["instance_id"]
                or not _label_unique(landmark, points)
                or (target["instance_id"], landmark["instance_id"]) in containment):
            continue
        target_metric = metric_fact(_distance(target, landmark), target, landmark, metric_verified=verified)
        for signature in _relation_signatures(
            target, landmark, dominant_only=True
        ):
            # This direction is only a proposal. GPT must verify the camera view
            # (or a fixture's visible facing) and recheck uniqueness in clean RGB.
            matches = _matching_relation(operated_candidates, landmark, signature)
            competitors = [p for p in matches if p["instance_id"] != target["instance_id"]]
            if not competitors:
                continue  # the number must resolve ambiguity, not merely decorate it
            competitor_metrics = [
                metric_fact(_distance(p, landmark), p, landmark, metric_verified=verified)
                for p in competitors
            ]
            if any(intervals_overlap(target_metric, fact) for fact in competitor_metrics):
                continue
            code, phrase_en, phrase_zh = _relation_phrase(signature)
            out.append(_candidate_base(
                "spatial_operation_instruction", "spatial_distance_reference",
                "direction_plus_metric_reference", {"kind": "single", "frames": [frame_idx]},
                [target], [landmark], metric=target_metric,
                evidence={
                    "frame_idx": frame_idx,
                    "target": _point_evidence(target),
                    "landmark": _point_evidence(landmark),
                    "same_direction_competitor_ids": [p["instance_id"] for p in competitors],
                    "competitor_intervals_m": [fact["interval_m"] for fact in competitor_metrics],
                    "intervals_non_overlapping": True,
                    **_strict_disambiguation_evidence(
                        [target["instance_id"], *[
                            point["instance_id"] for point in competitors
                        ]],
                        [target["instance_id"]],
                    ),
                },
                semantic_contract={
                    **_operation_common(episode, target),
                    "constraint_role": "referent_disambiguation",
                    "expected_reference_mode": "disambiguating",
                    "reference_side": "operated_object",
                    "relation_code": code,
                    "relation_en": phrase_en,
                    "relation_zh": phrase_zh,
                    "landmark_label": landmark["label"],
                    "distance_cm": target_metric["value_cm"],
                    "instruction_goal": (
                        f"Refer to the operated object as the object about {target_metric['value_cm']} cm "
                        f"{phrase_en} the {landmark['label']}; preserve the original action."
                    ),
                },
            ))
            break

    target_reference_rows = list(out)
    pairwise_metric_rows: list[dict[str, Any]] = []
    pairwise_facts = [] if articulated_open_close else _pairwise_target_metric_facts(
        episode,
        target,
        points,
        frame_idx,
        operated_candidates=operated_candidates,
    )
    for fact in pairwise_facts:
        competitor = fact["competitor"]
        landmark = fact["landmark"]
        pairwise_metric_rows.append(_candidate_base(
            "spatial_operation_instruction", "spatial_distance_reference",
            "pairwise_metric_reference",
            {"kind": "single", "frames": [frame_idx]},
            [target], [competitor, landmark], metric=fact["target_metric"],
            evidence={
                "frame_idx": frame_idx,
                "operated_candidate": _point_evidence(target),
                "other_candidate": _point_evidence(competitor),
                "reference": _point_evidence(landmark),
                "operated_distance": fact["target_metric"],
                "other_distance": fact["competitor_metric"],
                "intervals_non_overlapping": True,
                "explicit_candidate_set_size": 2,
                **_strict_disambiguation_evidence(
                    [target["instance_id"], competitor["instance_id"]],
                    [target["instance_id"]],
                ),
            },
            semantic_contract={
                **_operation_common(episode, target),
                "constraint_role": "referent_disambiguation",
                "expected_reference_mode": "disambiguating",
                "reference_side": "operated_object",
                "candidate_labels": [target["label"], competitor["label"]],
                "landmark_label": landmark["label"],
                "distance_cm": fact["target_metric"]["value_cm"],
                "instruction_goal": (
                    f"Between the {target['label']} and {competitor['label']}, refer to the "
                    f"object about {fact['target_metric']['value_cm']} cm from the "
                    f"{landmark['label']}; preserve the original action."
                ),
            },
        ))
    destination_rows: list[dict[str, Any]] = []
    for fact in _destination_location_facts(episode, target, points, frame_idx):
        landmark = fact["landmark"]
        destination_rows.append(_candidate_base(
            "spatial_operation_instruction", "spatial_distance_reference",
            "destination_direction_plus_metric",
            {"kind": "range", "frames": [frame_idx, fact["end_frame"]]},
            [target], [landmark], metric=fact["metric"],
            evidence={
                "start_frame": frame_idx,
                "final_frame": fact["end_frame"],
                "verified_goal_target": _point_evidence(fact["target"]),
                "stationary_landmark": _point_evidence(landmark),
                "direction_code": fact["direction_code"],
                "landmark_absent_from_original_instruction": True,
                "destination_is_additional_precision_not_action_change": True,
                "operated_object_motion_threshold_m": fact["motion_threshold_m"],
            },
            semantic_contract={
                **_operation_common(episode, target),
                "constraint_role": "goal_specification",
                "reference_side": "destination",
                "relation_code": fact["direction_code"],
                "relation_en": fact["direction_en"],
                "relation_zh": fact["direction_zh"],
                "landmark_label": landmark["label"],
                "distance_cm": fact["metric"]["value_cm"],
                "instruction_goal": (
                    f"Preserve the original action and destination, and additionally locate its "
                    "verified goal location using prospective instruction language: place the "
                    f"object's center about {fact['metric']['value_cm']} cm "
                    f"{fact['direction_en']} the {landmark['label']}'s center. The final "
                    "snapshot is teacher-side evidence only; never mention a demonstration, "
                    "observation, final frame, ground truth, or episode in the QA. Put the "
                    "new center-to-center goal in question_en, then use the original "
                    "instruction's destination wording in answer_en."
                ),
            },
        ))

    motion_rows: list[dict[str, Any]] = []
    motion = _motion_fact(episode, masks, target, frame_idx)
    if motion:
        subtype = (
            "localized_deformation"
            if motion.get("motion_evidence_kind") == "localized_deformation_event"
            else "deformable_centroid_motion" if motion["deformable"] else "self_motion"
        )
        motion_rows.append(_candidate_base(
            "spatial_operation_instruction", "spatial_distance_reference", subtype,
            {"kind": "range", "frames": [motion["start_frame"], motion["end_frame"]]},
            [target], [], metric=motion["metric"],
            evidence={
                "start": _point_evidence(motion["start"]),
                "end": _point_evidence(motion["end"]),
                "motion_threshold_m": motion["threshold_m"],
                "shape_evidence": motion["shape_evidence"],
                "deformable_semantics_preserved": motion["deformable"],
                "motion_evidence_kind": motion.get("motion_evidence_kind"),
            },
            semantic_contract={
                **_operation_common(episode, target),
                "constraint_role": "motion_specification",
                "direction_code": motion["direction_code"],
                "direction_en": motion["direction_en"],
                "direction_zh": motion["direction_zh"],
                "distance_cm": motion["metric"]["value_cm"],
                "instruction_goal": (
                    (
                        "Describe the real fold so the tracked active cloth region shifts "
                        if motion.get("motion_evidence_kind") == "localized_deformation_event"
                        else "Describe the real deformation so the cloth centroid shifts "
                        if motion["deformable"]
                        else "Describe the real operated-object motion as moving "
                    )
                    + f"about {motion['metric']['value_cm']} cm {motion['direction_en']}; preserve the original action semantics."
                ),
            },
        ))
    # Put one genuinely different evidence family first before taking a second
    # landmark variant.  This prevents a rich target-reference pool from hiding the
    # demonstrated motion or destination under the category cap.
    ordered: list[dict[str, Any]] = []
    ordered.extend(target_reference_rows[:1])
    ordered.extend(motion_rows)
    ordered.extend(destination_rows[:1])
    ordered.extend(pairwise_metric_rows[:1])
    ordered.extend(target_reference_rows[1:])
    ordered.extend(destination_rows[1:])
    ordered.extend(pairwise_metric_rows[1:])
    return ordered


def _viewpoint_fact(
    points: list[dict[str, Any]],
    target_id: str,
    *,
    operated_candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    references = [p for p in points if ordinary(p)]
    candidates = (
        list(operated_candidates)
        if operated_candidates is not None
        else references
    )
    target = next((p for p in candidates if p["instance_id"] == target_id), None)
    if target is None or len(references) < 3:
        return None
    for observer in references:
        if observer["instance_id"] == target_id:
            continue
        for facing in references:
            if facing["instance_id"] in {observer["instance_id"], target_id}:
                continue
            answer_candidates = (
                [
                    item for item in candidates
                    if item["instance_id"] not in {
                        observer["instance_id"], facing["instance_id"]
                    }
                ]
                if operated_candidates is not None
                else candidates
            )
            if (
                operated_candidates is not None
                and (
                    len(answer_candidates) < 2
                    or target_id not in {
                        item["instance_id"] for item in answer_candidates
                    }
                )
            ):
                continue
            forward = [
                facing["center_base_m"][0] - observer["center_base_m"][0],
                facing["center_base_m"][1] - observer["center_base_m"][1],
            ]
            norm = math.hypot(*forward)
            if norm <= DEFAULT_DEADBAND_M:
                continue
            forward = [forward[0] / norm, forward[1] / norm]
            left_axis = [-forward[1], forward[0]]
            signed: list[tuple[float, dict[str, Any]]] = []
            for item in answer_candidates:
                if item["instance_id"] == observer["instance_id"]:
                    continue
                rel = [
                    item["center_base_m"][0] - observer["center_base_m"][0],
                    item["center_base_m"][1] - observer["center_base_m"][1],
                ]
                lateral = rel[0] * left_axis[0] + rel[1] * left_axis[1]
                signed.append((lateral, item))
            target_lateral = next(value for value, item in signed if item["instance_id"] == target_id)
            threshold = max(DEFAULT_DEADBAND_M, _uncertainty(target) + _uncertainty(observer))
            if abs(target_lateral) <= threshold:
                continue
            side = "left" if target_lateral > 0 else "right"
            matches = [item for value, item in signed if (value > threshold) == (side == "left") and abs(value) > threshold]
            if [item["instance_id"] for item in matches] != [target_id]:
                continue
            return {
                "observer": observer,
                "facing": facing,
                "target": target,
                "side": side,
                "signed_lateral_m": round(target_lateral, 4),
                "matching_ids": [target_id],
                "candidate_ids": [
                    item["instance_id"] for item in answer_candidates
                ],
            }
    return None


def _pairwise_viewpoint_fact(
    points: list[dict[str, Any]],
    target_id: str,
    *,
    operated_candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """A viewpoint reference over an explicit, visually named two-object set."""
    references = [point for point in points if ordinary(point)]
    candidates = (
        list(operated_candidates)
        if operated_candidates is not None
        else references
    )
    target = next(
        (point for point in candidates if point["instance_id"] == target_id), None
    )
    if target is None or not _label_unique(target, points) or len(references) < 4:
        return None
    for competitor in candidates:
        if (
            competitor["instance_id"] == target_id
            or not _label_unique(competitor, points)
        ):
            continue
        excluded = {target_id, competitor["instance_id"]}
        for observer in references:
            if observer["instance_id"] in excluded or not _label_unique(observer, points):
                continue
            for facing in references:
                if (
                    facing["instance_id"] in excluded | {observer["instance_id"]}
                    or not _label_unique(facing, points)
                ):
                    continue
                forward = [
                    facing["center_base_m"][0] - observer["center_base_m"][0],
                    facing["center_base_m"][1] - observer["center_base_m"][1],
                ]
                norm = math.hypot(*forward)
                if norm <= DEFAULT_DEADBAND_M:
                    continue
                forward = [forward[0] / norm, forward[1] / norm]
                left_axis = [-forward[1], forward[0]]

                def lateral(point: dict[str, Any]) -> float:
                    rel = [
                        point["center_base_m"][0] - observer["center_base_m"][0],
                        point["center_base_m"][1] - observer["center_base_m"][1],
                    ]
                    return rel[0] * left_axis[0] + rel[1] * left_axis[1]

                target_lateral = lateral(target)
                competitor_lateral = lateral(competitor)
                target_threshold = max(
                    DEFAULT_DEADBAND_M,
                    _uncertainty(target) + _uncertainty(observer),
                )
                competitor_threshold = max(
                    DEFAULT_DEADBAND_M,
                    _uncertainty(competitor) + _uncertainty(observer),
                )
                if (
                    abs(target_lateral) <= target_threshold
                    or abs(competitor_lateral) <= competitor_threshold
                    or (target_lateral > 0) == (competitor_lateral > 0)
                ):
                    continue
                return {
                    "observer": observer,
                    "facing": facing,
                    "target": target,
                    "competitor": competitor,
                    "side": "left" if target_lateral > 0 else "right",
                    "target_lateral_m": round(target_lateral, 4),
                    "competitor_lateral_m": round(competitor_lateral, 4),
                    "matching_ids": [target_id],
                }
    return None


def _pairwise_camera_rotation_fact(
    episode: Episode,
    points: list[dict[str, Any]],
    target_id: str,
    *,
    operated_candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Select one of two named objects after a trusted hypothetical camera yaw."""
    matrix = _trusted_r_cb(episode)
    candidates = (
        list(operated_candidates)
        if operated_candidates is not None
        else [point for point in points if ordinary(point)]
    )
    target = next(
        (point for point in candidates if point["instance_id"] == target_id), None
    )
    if matrix is None or target is None or not _label_unique(target, points):
        return None
    old_right = [matrix[0][0], matrix[1][0]]
    norm = math.hypot(*old_right)
    if norm <= 1e-6:
        return None
    old_right = [value / norm for value in old_right]
    for competitor in candidates:
        if (
            competitor["instance_id"] == target_id
            or not _label_unique(competitor, points)
        ):
            continue
        for turn, degrees in _ordered_camera_turns(episode, target_id):
            new_right = _rotate_xy(old_right, math.radians(degrees))
            target_projection = sum(
                target["center_base_m"][axis] * new_right[axis]
                for axis in range(2)
            )
            competitor_projection = sum(
                competitor["center_base_m"][axis] * new_right[axis]
                for axis in range(2)
            )
            separation = target_projection - competitor_projection
            threshold = max(
                DEFAULT_DEADBAND_M,
                _uncertainty(target) + _uncertainty(competitor),
            )
            if abs(separation) <= threshold:
                continue
            return {
                "target": target,
                "competitor": competitor,
                "turn": turn,
                "rotation_degrees": degrees,
                "side": "right" if separation > 0 else "left",
                "projected_separation_m": round(separation, 4),
                "matching_ids": [target_id],
                "R_cb": matrix,
            }
    return None


def _operation_complex_candidates(
    episode: Episode, target: dict[str, Any], points: list[dict[str, Any]], frame_idx: int
) -> list[dict[str, Any]]:
    if _is_articulated_open_close(episode):
        return []
    choices: list[dict[str, Any]] = []
    operated_candidates = _operation_target_candidates(episode, target, points)
    if len(operated_candidates) < 2:
        return []
    fact = _viewpoint_fact(
        points,
        target["instance_id"],
        operated_candidates=operated_candidates,
    )
    if fact:
        choices.append(_candidate_base(
            "spatial_operation_instruction", "complex_spatial_reasoning", "viewpoint_change",
            {"kind": "single", "frames": [frame_idx]}, [target], [fact["observer"], fact["facing"]],
            evidence={
                "frame_idx": frame_idx,
                "observer": _point_evidence(fact["observer"]),
                "facing": _point_evidence(fact["facing"]),
                "target": _point_evidence(target),
                "signed_lateral_m": fact["signed_lateral_m"],
                "matching_candidate_ids": fact["matching_ids"],
                **_strict_disambiguation_evidence(
                    fact["candidate_ids"], fact["matching_ids"]
                ),
            },
            semantic_contract={
                **_operation_common(episode, target),
                "constraint_role": "referent_disambiguation",
                "expected_reference_mode": "disambiguating",
                "viewpoint_origin_label": fact["observer"]["label"],
                "facing_label": fact["facing"]["label"],
                "target_side": fact["side"],
                "instruction_goal": (
                    f"The imperative question MUST explicitly state that the operator stands at "
                    f"the {fact['observer']['label']} facing the {fact['facing']['label']} before "
                    f"referring to the operated object as the only object on that operator's "
                    f"{fact['side']}. Keep that viewpoint premise in the question and preserve "
                    "the original action; hide only the derivation, never the premise."
                ),
            },
            rationale_facts=[
                f"The new forward axis points from {fact['observer']['label']} to {fact['facing']['label']}.",
                f"The operated {target['label']} has the only clear {fact['side']} lateral projection in that frame.",
            ],
        ))
    camera = _camera_rotation_fact(
        episode,
        points,
        target["instance_id"],
        require_unique=True,
        operated_candidates=operated_candidates,
    )
    if camera:
        choices.append(_candidate_base(
            "spatial_operation_instruction", "complex_spatial_reasoning", "camera_rotation",
            {"kind": "single", "frames": [frame_idx]}, [target], [camera["landmark"]],
            evidence={
                "frame_idx": frame_idx,
                "target": _point_evidence(target),
                "landmark": _point_evidence(camera["landmark"]),
                "camera_rotation_trusted": True,
                "rotation_degrees": camera["rotation_degrees"],
                "R_cb": camera["R_cb"],
                "signed_lateral_m_after_rotation": camera["signed_lateral_m"],
                "matching_candidate_ids": camera["matching_ids"],
                **_strict_disambiguation_evidence(
                    camera["candidate_ids"], camera["matching_ids"]
                ),
            },
            semantic_contract={
                **_operation_common(episode, target),
                "constraint_role": "referent_disambiguation",
                "expected_reference_mode": "disambiguating",
                "camera_turn": camera["turn"],
                "camera_rotation_degrees": camera["rotation_degrees"],
                "landmark_label": camera["landmark"]["label"],
                "target_side": camera["side"],
                "instruction_goal": (
                    f"The imperative question MUST literally state 'After the camera turns "
                    f"{camera['turn']} by 90 degrees' and then "
                    f"refer to the operated object as the only object {camera['side']} of the "
                    f"{camera['landmark']['label']}. Name that landmark explicitly, preserve the "
                    "original action, and hide only the derivation, never the camera-turn premise."
                ),
            },
            rationale_facts=[
                f"Rotate the trusted camera basis {camera['turn']} by 90 degrees about robot-base +z.",
                f"The operated {target['label']} is the only candidate on the transformed {camera['side']} side of the {camera['landmark']['label']}.",
            ],
        ))
    pairwise_viewpoint = _pairwise_viewpoint_fact(
        points,
        target["instance_id"],
        operated_candidates=operated_candidates,
    )
    if pairwise_viewpoint:
        competitor = pairwise_viewpoint["competitor"]
        observer = pairwise_viewpoint["observer"]
        facing = pairwise_viewpoint["facing"]
        choices.append(_candidate_base(
            "spatial_operation_instruction", "complex_spatial_reasoning",
            "pairwise_viewpoint_change",
            {"kind": "single", "frames": [frame_idx]},
            [target], [competitor, observer, facing],
            evidence={
                "frame_idx": frame_idx,
                "target": _point_evidence(target),
                "other_candidate": _point_evidence(competitor),
                "observer": _point_evidence(observer),
                "facing": _point_evidence(facing),
                "target_signed_lateral_m": pairwise_viewpoint["target_lateral_m"],
                "other_signed_lateral_m": pairwise_viewpoint["competitor_lateral_m"],
                "matching_candidate_ids": pairwise_viewpoint["matching_ids"],
                "explicit_candidate_set_size": 2,
                **_strict_disambiguation_evidence(
                    [target["instance_id"], competitor["instance_id"]],
                    pairwise_viewpoint["matching_ids"],
                ),
            },
            semantic_contract={
                **_operation_common(episode, target),
                "constraint_role": "referent_disambiguation",
                "expected_reference_mode": "disambiguating",
                "candidate_labels": [target["label"], competitor["label"]],
                "viewpoint_origin_label": observer["label"],
                "facing_label": facing["label"],
                "target_side": pairwise_viewpoint["side"],
                "instruction_goal": (
                    f"The imperative question MUST name both the {target['label']} and "
                    f"{competitor['label']} without revealing which one wins, and MUST explicitly "
                    f"state that the operator stands at the {observer['label']} facing the "
                    f"{facing['label']}; "
                    f"refer to the one on that operator's {pairwise_viewpoint['side']} and "
                    "preserve the original action. Hide only the derivation, never the premise."
                ),
            },
            rationale_facts=[
                f"The new forward axis points from {observer['label']} to {facing['label']}.",
                f"Within the explicit two-object set, only {target['label']} has a clear {pairwise_viewpoint['side']} projection.",
            ],
        ))
    pairwise_camera = _pairwise_camera_rotation_fact(
        episode,
        points,
        target["instance_id"],
        operated_candidates=operated_candidates,
    )
    if pairwise_camera:
        competitor = pairwise_camera["competitor"]
        choices.append(_candidate_base(
            "spatial_operation_instruction", "complex_spatial_reasoning",
            "pairwise_camera_rotation",
            {"kind": "single", "frames": [frame_idx]},
            [target], [competitor],
            evidence={
                "frame_idx": frame_idx,
                "target": _point_evidence(target),
                "other_candidate": _point_evidence(competitor),
                "camera_rotation_trusted": True,
                "rotation_degrees": pairwise_camera["rotation_degrees"],
                "R_cb": pairwise_camera["R_cb"],
                "projected_separation_m_after_rotation": pairwise_camera["projected_separation_m"],
                "matching_candidate_ids": pairwise_camera["matching_ids"],
                "explicit_candidate_set_size": 2,
                **_strict_disambiguation_evidence(
                    [target["instance_id"], competitor["instance_id"]],
                    pairwise_camera["matching_ids"],
                ),
            },
            semantic_contract={
                **_operation_common(episode, target),
                "constraint_role": "referent_disambiguation",
                "expected_reference_mode": "disambiguating",
                "candidate_labels": [target["label"], competitor["label"]],
                "camera_turn": pairwise_camera["turn"],
                "camera_rotation_degrees": pairwise_camera["rotation_degrees"],
                "target_side": pairwise_camera["side"],
                "instruction_goal": (
                    f"The imperative question MUST literally state 'After the camera turns "
                    f"{pairwise_camera['turn']} by 90 degrees', name both candidate types without "
                    f"revealing which one wins, and choose "
                    f"between the {target['label']} and {competitor['label']} by referring to "
                    f"the {pairwise_camera['side']} one. Preserve the original action and hide "
                    "only the derivation, never the camera-turn premise."
                ),
            },
            rationale_facts=[
                f"Rotate the trusted camera basis {pairwise_camera['turn']} by 90 degrees about robot-base +z.",
                f"Within the explicit pair, {target['label']} lies clearly to the transformed {pairwise_camera['side']} side.",
            ],
        ))
    composition = _relation_composition_fact(
        points,
        source_id=target["instance_id"],
        require_unique_answer=True,
        excluded_pairs=_containment_pairs_at(episode, frame_idx),
        operated_candidates=operated_candidates,
    )
    if composition:
        middle = composition["middle"]
        endpoint = composition["endpoint"]
        answer = composition["answer"]
        choices.append(_candidate_base(
            "spatial_operation_instruction", "complex_spatial_reasoning",
            "relation_composition",
            {"kind": "single", "frames": [frame_idx]},
            [target], [middle, endpoint],
            evidence={
                "frame_idx": frame_idx,
                "source": _point_evidence(target),
                "middle": _point_evidence(middle),
                "endpoint": _point_evidence(endpoint),
                "premise_1_direction": composition["premise_1"],
                "premise_2_direction": composition["premise_2"],
                "composed_answer_direction": answer,
                "matching_candidate_ids": composition["matching_ids"],
                "requires_two_relations": True,
                **_strict_disambiguation_evidence(
                    composition["candidate_ids"], composition["matching_ids"]
                ),
            },
            semantic_contract={
                **_operation_common(episode, target),
                "constraint_role": "referent_disambiguation",
                "expected_reference_mode": "disambiguating",
                "premise_1_direction": composition["premise_1"],
                "premise_2_direction": composition["premise_2"],
                "composed_target_direction": answer,
                "middle_label": middle["label"],
                "endpoint_label": endpoint["label"],
                "instruction_goal": (
                    f"The imperative question MUST explicitly state both supplied binary premises: "
                    f"the operated object is {DIR_EN[composition['premise_1']]} the "
                    f"{middle['label']}, and the {middle['label']} is "
                    f"{DIR_EN[composition['premise_2']]} the {endpoint['label']}. Then use their "
                    f"composition to refer to the operated object as {DIR_EN[answer]} the "
                    f"{endpoint['label']} while preserving the original executable action. Both "
                    "premises must remain visible in the question; hide only the derivation."
                ),
            },
            rationale_facts=[
                f"The operated {target['label']} is {DIR_EN[composition['premise_1']]} the {middle['label']}.",
                f"The {middle['label']} is {DIR_EN[composition['premise_2']]} the {endpoint['label']}.",
                f"Those orthogonal relations compose to {answer}.",
            ],
        ))
    if not choices:
        return []
    # Keep at most two genuinely different complex contracts.  Rotate the starting
    # point by episode so the corpus does not collapse onto one template.
    start = episode.idx % len(choices)
    return [choices[(start + offset) % len(choices)] for offset in range(min(2, len(choices)))]


def _visual_destination_complex_requests(
    episode: Episode,
    masks: MaskCache,
    target: dict[str, Any],
    start_frame_idx: int,
    final_frame_idx: int,
) -> list[dict[str, Any]]:
    """Ask for one complex instruction that constrains the real final endpoint.

    Unlike deterministic target-side complex candidates, the continuous destination
    has no object ID and its non-metric direction must be read from final clean RGB.
    The planner fixes only the demonstrated final frame and a balanced quarter turn;
    GPT selects one stationary landmark and the endpoint's current planar relation,
    then applies the shared exact turn map.
    """
    if (
        final_frame_idx <= start_frame_idx
    ):
        return []
    turn, degrees = _ordered_camera_turns(
        episode, f"{target['instance_id']}:destination_location"
    )[0]
    return [_candidate_base(
        "spatial_operation_instruction",
        "complex_spatial_reasoning",
        "visual_destination_camera_rotation_request",
        {"kind": "single", "frames": [final_frame_idx]},
        [],
        [],
        evidence={
            "frame_idx": final_frame_idx,
            "start_frame": start_frame_idx,
            "final_frame": final_frame_idx,
            "generation_mode": "model_visual_relative",
            "upstream_operated_target_prior": _visual_target_identity_prior(
                target, start_frame_idx
            ),
            "mask_superset_inventory": _visual_mask_inventory(
                episode, masks, final_frame_idx
            ),
            "clean_rgb_is_authoritative": True,
            "mask_geometry_advisory_only": True,
            "graph_direction_preselection_forbidden": True,
            "sam_fault_alone_cannot_refuse_nonmetric_visual_slot": True,
            "whole_physical_objects_required": True,
            "attached_parts_forbidden_as_landmarks": True,
            "destination_inference_source": "final_clean_rgb",
            "pre_action_geometry_forbidden_for_destination_relation": True,
            "verified_endpoint_must_be_preserved": True,
            "destination_reference_requires_visible_destination_action": True,
            "camera_turn": turn,
            "camera_rotation_degrees": degrees,
        },
        semantic_contract={
            **_visual_operation_common(episode, target),
            "constraint_role": "visual_generation",
            "generation_mode": "model_visual_relative",
            "spatial_judgment_source": "clean_rgb_gpt",
            "requested_subcategory": "camera_rotation",
            "allowed_reference_modes": [],
            "allowed_reference_sides": ["destination_location"],
            "internal_clean_rgb_reasoning_required": True,
            "internal_grounding_role": "goal_specification",
            "internal_referent_kind": "location",
            "camera_turn": turn,
            "camera_rotation_degrees": degrees,
            "destination_observation_frame": final_frame_idx,
            "reference_frame_by_side": {
                "destination_location": final_frame_idx,
            },
            "temporal_reference_policy": (
                "destination_location_uses_last_post_action"
            ),
            "destination_relation_source": "last_post_action_clean_rgb_only",
            "pre_action_geometry_forbidden_for_destination_relation": True,
            "cross_slot_destination_baseline_policy": (
                "reuse_the_same_current_relation_for_the_same_final_endpoint_and_landmark"
            ),
            "landmark_must_be_stationary": True,
            "directional_identifiers_require_explicit_frame": True,
            "camera_turn_premise_must_appear_in_question": True,
            "relative_relation_must_name_landmark": True,
            "original_destination_landmark_allowed": True,
            "visually_audited_destination_identity_and_structural_semantics_required": True,
            "original_planar_relation_requires_final_rgb_confirmation": True,
            "sam_role_for_nonmetric_visual_judgment": (
                "tag_to_upstream_metric_prior_only;clean_rgb_controls_identity_and_relation"
            ),
            "sam_fault_alone_cannot_refuse_nonmetric_visual_slot": True,
            "visually_audited_destination_may_be_reexpressed_not_changed": True,
            "instruction_goal": (
                "Use this slot only when the RGB sequence clearly shows a destination-capable "
                "action; otherwise refuse it. Use the supplied final clean RGB only as "
                "teacher-side evidence to recover "
                "the operated object's verified goal location and choose one visually unique "
                "stationary whole-object landmark, including the original instruction's "
                "destination landmark when its planar relation is independently confirmed in "
                "the final clean RGB under the camera-view axes. Otherwise choose another "
                "final-frame-supported stationary landmark. SAM defects "
                "alone are never a refusal reason when clean RGB makes the endpoint and "
                "landmark unambiguous. Internally record the goal's current camera-view "
                "planar relation once: use a cardinal direction when one component clearly "
                "dominates and a diagonal when both are comparable. If another visual destination slot uses the same final "
                "endpoint and landmark, reuse that exact pre-rotation relation. Never borrow "
                "the operated object's first-frame centre or relation for this final goal. "
                f"Then apply the exact 90-degree {turn} camera-turn mapping. The imperative "
                f"question MUST literally begin with 'After the camera turns {turn} by 90 "
                "degrees' and must express the transformed goal as a complete relation to the "
                "explicitly named landmark, for example 'in front of the cup' rather than bare "
                "'front'. Never omit the turn premise. Identify each landmark by an invariant "
                "visual name where possible. 'Rightmost', 'leftmost', 'upper/lower', and "
                "directional identifiers such as 'right burner' are relations, not permanent "
                "names. In Q, every such initial-view identifier MUST either be explicitly "
                "marked 'in the original view', or be transformed too, naming its "
                "reference (for example the other burner). Never mix unchanged original-view "
                "identifiers with rotated-view "
                "relations silently, or invent an unanchored 'front-right burner'. Never write "
                "demonstrated, observed, final-frame, location shown, ground truth, or episode "
                "in the question or answer. Internally treat this as destination-location "
                "goal specification; the question uses the transformed landmark-relative goal, "
                "while the answer "
                "resolves it back to the RGB-audited action in the ORIGINAL camera view. "
                "Refuse if the endpoint, landmark, baseline direction, or goal equivalence is "
                "ambiguous."
            ),
        },
        rationale_facts=[
            "The requested goal has one camera-view planar relation to the selected landmark.",
            f"Apply the exact 90-degree {turn} camera-turn lookup to that relation.",
        ],
    )]


def _trusted_r_cb(episode: Episode) -> list[list[float]] | None:
    alignment = episode.raw.get("alignment_3d") or {}
    matrix = alignment.get("R_cb")
    if alignment.get("calibration_valid") is not True or alignment.get("quality_status") not in {"ok", "trusted"}:
        return None
    if not isinstance(matrix, list) or len(matrix) != 3:
        return None
    rows: list[list[float]] = []
    for row in matrix:
        values = [_finite(item) for item in row] if isinstance(row, list) and len(row) == 3 else []
        if len(values) != 3 or any(item is None for item in values):
            return None
        rows.append([float(item) for item in values])
    return rows


def _rotate_xy(vector: list[float], angle_rad: float) -> list[float]:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return [c * vector[0] - s * vector[1], s * vector[0] + c * vector[1]]


def _ordered_camera_turns(
    episode: Episode, source_id: str
) -> tuple[tuple[str, int], tuple[str, int]]:
    """Return a reproducible, corpus-balanced preference over the two yaw turns.

    Both hypothetical 90-degree turns are geometrically legitimate.  Trying right
    first and returning the first valid result made pairwise camera questions
    right-only, because the left solution is its equally valid mirror.  A stable
    hash avoids run-to-run randomness while distributing the preferred turn across
    episodes and operated instances.  Callers still try the other turn if the
    preferred one fails their uniqueness/evidence gates.
    """
    key = f"camera-turn-v1:{episode.idx}:{source_id}".encode("utf-8")
    prefer_left = bool(hashlib.sha256(key).digest()[0] & 1)
    if prefer_left:
        return (("left", 90), ("right", -90))
    return (("right", -90), ("left", 90))


def _camera_relation_after_turn(relation: str, turn: str) -> str | None:
    """Map one current-view planar relation through an exact 90-degree yaw.

    The mapping is intentionally discrete and shared with validation.  Read the
    current directions in the order [front, left, behind, right].  A right turn maps
    them to [left, behind, right, front], while a left turn maps them to
    [right, front, left, behind].  This avoids independently projecting one noisy
    graph axis before and after the hypothetical turn.
    """
    mapping = {
        "right": {
            "front": "left",
            "left": "behind",
            "behind": "right",
            "right": "front",
        },
        "left": {
            "front": "right",
            "left": "front",
            "behind": "left",
            "right": "behind",
        },
    }
    turn_mapping = mapping.get(turn, {})
    if relation in turn_mapping:
        return turn_mapping[relation]
    parts = relation.split("-")
    if len(parts) != 2 or any(part not in turn_mapping for part in parts):
        return None
    return _direction_code([turn_mapping[part] for part in parts])


def _camera_rotation_fact(
    episode: Episode,
    points: list[dict[str, Any]],
    source_id: str,
    *,
    require_unique: bool,
    operated_candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Resolve left/right after a trusted hypothetical camera yaw."""
    matrix = _trusted_r_cb(episode)
    references = [p for p in points if ordinary(p)]
    candidates = (
        list(operated_candidates)
        if operated_candidates is not None
        else references
    )
    source = next((p for p in candidates if p["instance_id"] == source_id), None)
    if matrix is None or source is None:
        return None
    # Camera +x is its right axis. Project it onto the robot-base tabletop plane.
    old_right = [matrix[0][0], matrix[1][0]]
    norm = math.hypot(*old_right)
    if norm <= 1e-6:
        return None
    old_right = [value / norm for value in old_right]
    for turn, degrees in _ordered_camera_turns(episode, source_id):
        new_right = _rotate_xy(old_right, math.radians(degrees))
        for landmark in references:
            if landmark["instance_id"] == source_id or not _label_unique(landmark, points):
                continue
            answer_candidates = [
                item for item in candidates
                if item["instance_id"] != landmark["instance_id"]
            ]
            if (
                operated_candidates is not None
                and (
                    len(answer_candidates) < 2
                    or source_id not in {
                        item["instance_id"] for item in answer_candidates
                    }
                )
            ):
                continue
            rel = [
                source["center_base_m"][0] - landmark["center_base_m"][0],
                source["center_base_m"][1] - landmark["center_base_m"][1],
            ]
            lateral = rel[0] * new_right[0] + rel[1] * new_right[1]
            threshold = max(DEFAULT_DEADBAND_M, _uncertainty(source) + _uncertainty(landmark))
            if abs(lateral) <= threshold:
                continue
            side = "right" if lateral > 0 else "left"
            matching: list[str] = []
            for item in answer_candidates:
                if item["instance_id"] == landmark["instance_id"]:
                    continue
                item_rel = [
                    item["center_base_m"][0] - landmark["center_base_m"][0],
                    item["center_base_m"][1] - landmark["center_base_m"][1],
                ]
                value = item_rel[0] * new_right[0] + item_rel[1] * new_right[1]
                item_threshold = max(DEFAULT_DEADBAND_M, _uncertainty(item) + _uncertainty(landmark))
                if abs(value) > item_threshold and ((value > 0) == (side == "right")):
                    matching.append(item["instance_id"])
            if require_unique and matching != [source_id]:
                continue
            return {
                "source": source,
                "landmark": landmark,
                "turn": turn,
                "rotation_degrees": degrees,
                "side": side,
                "signed_lateral_m": round(lateral, 4),
                "matching_ids": matching,
                "candidate_ids": [
                    item["instance_id"] for item in answer_candidates
                ],
                "R_cb": matrix,
            }
    return None


def _scene_visual_camera_rotation_fact(
    episode: Episode,
    masks: MaskCache,
    points: list[dict[str, Any]],
    frame_idx: int,
) -> dict[str, Any] | None:
    """Choose a visually clear object pair without choosing its direction answer.

    The pair and balanced turn are deterministic, while GPT must inspect the clean
    RGB to decide the pair's current cardinal-or-diagonal planar relation.  We use mask
    centroids only to prefer a pair with one clearly dominant image axis; the
    centroid never becomes an answer or a metric label, and validation can still
    refuse a visually bad mask.
    """
    excluded = _containment_pairs_at(episode, frame_idx)
    visible: list[tuple[dict[str, Any], tuple[float, float]]] = []
    for point in points:
        if not ordinary(point) or not _label_unique(point, points):
            continue
        centre = mask_centroid(masks.mask(point["instance_id"], frame_idx))
        if centre is not None:
            visible.append((point, (float(centre[0]), float(centre[1]))))

    ranked: list[tuple[float, float, str, str, dict[str, Any], dict[str, Any]]] = []
    for source, source_px in visible:
        for landmark, landmark_px in visible:
            if source["instance_id"] == landmark["instance_id"]:
                continue
            pair = (source["instance_id"], landmark["instance_id"])
            if pair in excluded or pair[::-1] in excluded:
                continue
            dx = source_px[0] - landmark_px[0]
            dy = source_px[1] - landmark_px[1]
            major = max(abs(dx), abs(dy))
            minor = min(abs(dx), abs(dy))
            dominance = major - minor
            if major < 16.0 or dominance < 8.0:
                continue
            ranked.append((
                dominance,
                major,
                str(source["instance_id"]),
                str(landmark["instance_id"]),
                source,
                landmark,
            ))
    if not ranked:
        return None
    _, _, _, _, source, landmark = max(ranked)
    turn, degrees = _ordered_camera_turns(episode, source["instance_id"])[0]
    return {
        "source": source,
        "landmark": landmark,
        "turn": turn,
        "rotation_degrees": degrees,
    }


def _direction_options(code: str, seed: str) -> tuple[list[dict[str, str]], str]:
    if code in {"front-left", "front-right", "behind-left", "behind-right"}:
        codes = ["front-left", "front-right", "behind-left", "behind-right"]
    elif code in {"left", "right"}:
        codes = ["left", "right", "front", "behind"]
    elif code in {"front", "behind"}:
        codes = ["front", "behind", "left", "right"]
    else:
        codes = ["above", "below", "left", "right"]
    # Each fixed layout above keys a whole direction to one letter -- every "left" answer
    # would be A, every "right" answer B.  Rotate onto this question's own slot for the
    # same reason `_numeric_options` does.
    slot = _key_slot(seed)
    start = (codes.index(code) - slot) % 4
    codes = codes[start:] + codes[:start]
    options = [
        {"letter": chr(65 + idx), "semantic": item, "en": DIR_EN[item], "zh": DIR_ZH[item]}
        for idx, item in enumerate(codes)
    ]
    return options, options[codes.index(code)]["letter"]


def _scene_direct_relations(points: list[dict[str, Any]], frame_idx: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source in points:
        if not ordinary(source) or not _label_unique(source, points):
            continue
        for target in points:
            if source["instance_id"] == target["instance_id"] or not ordinary(target) or not _label_unique(target, points):
                continue
            code = _direction_code(_components(source, target))
            if not code:
                continue
            options, correct = _direction_options(
                code, f"{source['instance_id']}|{target['instance_id']}|{frame_idx}"
            )
            rows.append(_candidate_base(
                "spatial_relation_qa", "spatial_relative_relation", "simple_relation",
                {"kind": "single", "frames": [frame_idx]}, [source], [target],
                question_format="multiple_choice" if not rows else "direct_answer",
                options=options if not rows else [], correct_option=correct if not rows else None,
                evidence={
                    "frame_idx": frame_idx,
                    "source": _point_evidence(source),
                    "landmark": _point_evidence(target),
                    "direction_code": code,
                    "axis_separation_clears_deadband": True,
                },
                semantic_contract={
                    "question_goal": f"Ask where the {source['label']} is relative to the {target['label']}.",
                    "answer_direction_code": code,
                    "answer_direction_en": DIR_EN[code],
                    "answer_direction_zh": DIR_ZH[code],
                    "frame_prefix_required": True,
                },
            ))
    rows.sort(key=lambda row: (-row["confidence"], row["resolved_instance_ids"], row["landmark_instance_ids"]))
    if rows:
        # Sorting moved the MCQ marker; make the first selected relation the MCQ.
        for idx, row in enumerate(rows):
            code = row["semantic_contract"]["answer_direction_code"]
            if idx == 0:
                row["question_format"] = "multiple_choice"
                row["options_contract"], row["correct_option"] = _direction_options(
                    code,
                    f"{row['resolved_instance_ids'][0]}"
                    f"|{row['landmark_instance_ids'][0]}|{frame_idx}",
                )
            else:
                row["question_format"] = "direct_answer"
                row["options_contract"], row["correct_option"] = [], None
    return rows


def _scene_containment_relations(
    episode: Episode, points: list[dict[str, Any]], frame_idx: int
) -> list[dict[str, Any]]:
    by_id = {point["instance_id"]: point for point in points}
    rows: list[dict[str, Any]] = []
    for contained_id, container_id in sorted(_containment_pairs_at(episode, frame_idx)):
        contained = by_id.get(contained_id)
        container = by_id.get(container_id)
        if not contained or not container:
            continue
        if not _label_unique(contained, points) or not _label_unique(container, points):
            continue
        rows.append(_candidate_base(
            "spatial_relation_qa", "spatial_relative_relation", "containment_relation",
            {"kind": "single", "frames": [frame_idx]}, [contained], [container],
            evidence={
                "frame_idx": frame_idx,
                "contained": _point_evidence(contained),
                "container": _point_evidence(container),
                "categorical_relation": "in",
                "container_center_distance_not_used": True,
            },
            semantic_contract={
                "question_goal": f"Ask where the {contained['label']} is relative to the {container['label']}.",
                "answer_direction_code": "inside",
                "answer_direction_en": "inside",
                "answer_direction_zh": "在里面",
                "frame_prefix_required": True,
            },
        ))
    return rows


def _comparison_facts(
    episode: Episode, points: list[dict[str, Any]], frame_idx: int
) -> list[dict[str, Any]]:
    ordinary_points = [p for p in points if ordinary(p) and _label_unique(p, points)]
    verified = bool((episode.raw.get("metric_calibration") or {}).get("metric_verified"))
    containment = _containment_pairs_at(episode, frame_idx)
    rows: list[dict[str, Any]] = []
    for landmark in ordinary_points:
        items = [
            p for p in ordinary_points
            if p["instance_id"] != landmark["instance_id"]
            and not _is_containment_pair(containment, p, landmark)
        ]
        for i, a in enumerate(items):
            for b in items[i + 1:]:
                ma = metric_fact(_distance(a, landmark), a, landmark, metric_verified=verified)
                mb = metric_fact(_distance(b, landmark), b, landmark, metric_verified=verified)
                if intervals_overlap(ma, mb):
                    continue
                nearer, farther = (a, b) if ma["value_m"] < mb["value_m"] else (b, a)
                rows.append(_candidate_base(
                    "spatial_relation_qa", "spatial_relative_relation", "distance_comparison",
                    {"kind": "single", "frames": [frame_idx]}, [nearer], [a, b, landmark],
                    evidence={
                        "frame_idx": frame_idx,
                        "candidate_a": _point_evidence(a),
                        "candidate_b": _point_evidence(b),
                        "reference": _point_evidence(landmark),
                        "distance_a": ma,
                        "distance_b": mb,
                        "intervals_non_overlapping": True,
                    },
                    semantic_contract={
                        "question_goal": f"Ask which is nearer to the {landmark['label']}: the {a['label']} or the {b['label']}.",
                        "answer_label": nearer["label"],
                        "comparison": "nearer",
                        "frame_prefix_required": True,
                    },
                ))
    rows.sort(key=lambda row: (-row["confidence"], row["landmark_instance_ids"]))
    return rows


def _key_slot(seed: str) -> int:
    """Which of the four letters this question's answer belongs in, 0-3.

    Every multiple-choice contract used to place the true value at index 1, so the key
    was ``B`` for every shipped MCQ in the corpus -- a shortcut a trained model learns
    long before it learns the geometry.  The slot is derived instead from a hash of the
    question's own identity, so it is stable across reruns (the same episode regenerates
    the same paper) yet carries no pattern a reader can exploit.  Hashing the question
    rather than the episode also keeps two MCQs of one episode from sharing a key.
    """
    return int(hashlib.sha256(seed.encode()).hexdigest(), 16) % 4


def _numeric_options(metric: dict[str, Any], seed: str) -> tuple[list[dict[str, str]], str]:
    value = max(1, int(metric["value_cm"]))
    half = max(value - float(metric["interval_cm"][0]), float(metric["interval_cm"][1]) - value)
    step = max(5, int(math.ceil(2 * half + 1)))
    # Balance two independent shortcuts.  `_key_slot(seed)` controls the A/B/C/D answer
    # letter, while a separately salted hash controls where the true value ranks after a
    # reader sorts all four numbers.  Previously the letter varied but the true value was
    # always the second-smallest option, which exposed an equally strong numeric shortcut.
    # Very small true distances cannot have several positive, uncertainty-separated
    # distractors below them, so choose uniformly among the ranks that are physically
    # feasible for this value instead of clamping an impossible requested rank.
    feasible_below = min(3, (value - 1) // step)
    below_count = _key_slot(f"{seed}|numeric-rank") % (feasible_below + 1)
    above_count = 3 - below_count
    sorted_values = [
        value - offset * step for offset in range(below_count, 0, -1)
    ] + [value] + [
        value + offset * step for offset in range(1, above_count + 1)
    ]

    # Rotate the already well-spaced ladder so the true reading lands on its separately
    # selected answer letter without changing its numeric rank.
    slot = _key_slot(seed)
    rotation = (below_count - slot) % 4
    values = sorted_values[rotation:] + sorted_values[:rotation]
    options = [
        {"letter": chr(65 + idx), "semantic": f"{number}cm", "en": f"about {number} cm", "zh": f"约{number}厘米"}
        for idx, number in enumerate(values)
    ]
    return options, chr(65 + slot)


def _scene_distance_candidates(
    episode: Episode,
    motion: dict[str, Any] | None,
    points: list[dict[str, Any]],
    frame_idx: int,
) -> list[dict[str, Any]]:
    ordinary_points = [p for p in points if ordinary(p) and _label_unique(p, points)]
    verified = bool((episode.raw.get("metric_calibration") or {}).get("metric_verified"))
    containment = _containment_pairs_at(episode, frame_idx)
    pairs: list[tuple[float, dict[str, Any], dict[str, Any], dict[str, Any], str | None]] = []
    for i, source in enumerate(ordinary_points):
        for target in ordinary_points[i + 1:]:
            if _is_containment_pair(containment, source, target):
                continue
            distance = _distance(source, target)
            metric = metric_fact(distance, source, target, metric_verified=verified)
            code = _direction_code(_components(source, target))
            pairs.append((distance, source, target, metric, code))
    pairs.sort(key=lambda row: (row[0], row[1]["instance_id"], row[2]["instance_id"]))
    out: list[dict[str, Any]] = []
    if pairs:
        _, source, target, metric, code = pairs[0]
        options, correct = _numeric_options(
            metric,
            f"{episode.idx}|object_distance|{source['instance_id']}"
            f"|{target['instance_id']}|{frame_idx}",
        )
        out.append(_candidate_base(
            "spatial_relation_qa", "spatial_distance", "object_distance",
            {"kind": "single", "frames": [frame_idx]}, [source], [target],
            question_format="multiple_choice", options=options, correct_option=correct,
            metric=metric,
            evidence={
                "frame_idx": frame_idx,
                "source": _point_evidence(source),
                "target": _point_evidence(target),
            },
            semantic_contract={
                "question_goal": f"Ask the approximate centre-to-centre distance from the {source['label']} to the {target['label']}.",
                "answer_distance_cm": metric["value_cm"],
                "frame_prefix_required": True,
            },
        ))
    if motion:
        target = motion["start"]
        out.append(_candidate_base(
            "spatial_relation_qa", "spatial_distance",
            (
                "localized_deformation"
                if motion.get("motion_evidence_kind") == "localized_deformation_event"
                else "deformable_centroid_motion" if motion["deformable"] else "self_motion"
            ),
            {"kind": "range", "frames": [motion["start_frame"], motion["end_frame"]]},
            [target], [], metric=motion["metric"],
            evidence={
                "start": _point_evidence(motion["start"]),
                "end": _point_evidence(motion["end"]),
                "motion_threshold_m": motion["threshold_m"],
                "shape_evidence": motion["shape_evidence"],
                "deformable_semantics_preserved": motion["deformable"],
            },
            semantic_contract={
                "question_goal": (
                    f"Ask which direction and approximately how far the {target['label']}'s "
                    + (
                        "tracked active region moved while it was folded."
                        if motion.get("motion_evidence_kind") == "localized_deformation_event"
                        else "centroid moved while it deformed."
                        if motion["deformable"]
                        else "centre moved."
                    )
                ),
                "answer_direction_code": motion["direction_code"],
                "answer_direction_en": motion["direction_en"],
                "answer_direction_zh": motion["direction_zh"],
                "answer_distance_cm": motion["metric"]["value_cm"],
                "frame_prefix_required": True,
            },
        ))
    if len(pairs) > 1:
        _, source, target, metric, code = next((row for row in pairs[1:] if row[4]), pairs[1])
        out.append(_candidate_base(
            "spatial_relation_qa", "spatial_distance", "direction_plus_distance",
            {"kind": "single", "frames": [frame_idx]}, [source], [target], metric=metric,
            evidence={"frame_idx": frame_idx, "source": _point_evidence(source), "target": _point_evidence(target), "direction_code": code},
            semantic_contract={
                "question_goal": f"Ask the direction and approximate distance of the {source['label']} relative to the {target['label']}.",
                "answer_direction_code": code,
                "answer_direction_en": DIR_EN.get(code or "", ""),
                "answer_direction_zh": DIR_ZH.get(code or "", ""),
                "answer_distance_cm": metric["value_cm"],
                "frame_prefix_required": True,
            },
        ))
    return out


def _relation_composition_fact(
    points: list[dict[str, Any]],
    *,
    source_id: str | None = None,
    require_unique_answer: bool = False,
    excluded_pairs: set[tuple[str, str]] | None = None,
    operated_candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    ordinary_points = [p for p in points if ordinary(p)]
    unique = [p for p in ordinary_points if _label_unique(p, points)]
    sources = (
        [p for p in ordinary_points if p["instance_id"] == source_id]
        if source_id is not None
        else unique
    )
    excluded_pairs = excluded_pairs or set()
    for source in sources:
        for middle in unique:
            if middle["instance_id"] == source["instance_id"]:
                continue
            if _is_containment_pair(excluded_pairs, source, middle):
                continue
            first = _direction_code(_components(source, middle))
            if first not in {"front", "behind", "left", "right"}:
                continue
            for endpoint in unique:
                if endpoint["instance_id"] in {source["instance_id"], middle["instance_id"]}:
                    continue
                if _is_containment_pair(excluded_pairs, middle, endpoint):
                    continue
                second = _direction_code(_components(middle, endpoint))
                if second not in {"front", "behind", "left", "right"}:
                    continue
                if ({first, second} <= {"front", "behind"}) or ({first, second} <= {"left", "right"}):
                    continue
                answer = _direction_code(_components(source, endpoint))
                if answer not in {"front-left", "front-right", "behind-left", "behind-right"}:
                    continue
                if first not in answer.split("-") or second not in answer.split("-"):
                    continue
                answer_candidates = (
                    [
                        point for point in operated_candidates
                        if point["instance_id"] not in {
                            middle["instance_id"], endpoint["instance_id"]
                        }
                    ]
                    if operated_candidates is not None
                    else ordinary_points
                )
                if (
                    operated_candidates is not None
                    and (
                        len(answer_candidates) < 2
                        or source["instance_id"] not in {
                            point["instance_id"] for point in answer_candidates
                        }
                    )
                ):
                    continue
                matching_ids = [
                    point["instance_id"]
                    for point in answer_candidates
                    if point["instance_id"] != endpoint["instance_id"]
                    and not _is_containment_pair(excluded_pairs, point, endpoint)
                    and _direction_code(_components(point, endpoint)) == answer
                ]
                if require_unique_answer and matching_ids != [source["instance_id"]]:
                    continue
                return {
                    "source": source,
                    "middle": middle,
                    "endpoint": endpoint,
                    "premise_1": first,
                    "premise_2": second,
                    "answer": answer,
                    "matching_ids": matching_ids,
                    "candidate_ids": [
                        point["instance_id"] for point in answer_candidates
                    ],
                }
    return None


def _scene_complex_candidates(
    episode: Episode,
    masks: MaskCache,
    points: list[dict[str, Any]],
    frame_idx: int,
) -> list[dict[str, Any]]:
    choices: list[dict[str, Any]] = []
    ordinary_points = [p for p in points if ordinary(p)]
    for target in ordinary_points:
        fact = _viewpoint_fact(points, target["instance_id"])
        if not fact:
            continue
        choices.append(_candidate_base(
            "spatial_relation_qa", "complex_spatial_reasoning", "viewpoint_change",
            {"kind": "single", "frames": [frame_idx]}, [target], [fact["observer"], fact["facing"]],
            evidence={
                "frame_idx": frame_idx,
                "observer": _point_evidence(fact["observer"]),
                "facing": _point_evidence(fact["facing"]),
                "target": _point_evidence(target),
                "signed_lateral_m": fact["signed_lateral_m"],
            },
            semantic_contract={
                "question_goal": (
                    f"The question MUST explicitly ask: if standing at the "
                    f"{fact['observer']['label']} facing the "
                    f"{fact['facing']['label']}, on which side is the {target['label']}?"
                ),
                "answer_direction_code": fact["side"],
                "answer_direction_en": DIR_EN[fact["side"]],
                "answer_direction_zh": DIR_ZH[fact["side"]],
                "frame_prefix_required": True,
            },
            rationale_facts=[
                f"Forward points from {fact['observer']['label']} toward {fact['facing']['label']}.",
                f"The lateral projection of {target['label']} is on the {fact['side']} side.",
            ],
        ))
        break

    camera = _scene_visual_camera_rotation_fact(
        episode, masks, points, frame_idx
    )
    if camera:
        target = camera["source"]
        choices.append(_candidate_base(
            "spatial_relation_qa", "complex_spatial_reasoning", "camera_rotation",
            {"kind": "single", "frames": [frame_idx]}, [target], [camera["landmark"]],
            evidence={
                "frame_idx": frame_idx,
                "source": _point_evidence(target),
                "landmark": _point_evidence(camera["landmark"]),
                "camera_rotation_trusted": True,
                "rotation_degrees": camera["rotation_degrees"],
                "clean_rgb_relation_required": True,
                "graph_direction_not_authoritative": True,
            },
            semantic_contract={
                "constraint_role": "visual_generation",
                "generation_mode": "model_visual_relative",
                "requested_subcategory": "camera_rotation",
                "internal_clean_rgb_reasoning_required": True,
                "question_goal": (
                    f"Inspect clean RGB to decide the current camera-view planar relation of "
                    f"the {target['label']} to the {camera['landmark']['label']}; then make the "
                    f"question literally state 'After the camera turns {camera['turn']} by 90 "
                    "degrees' and ask for that same source relative to that explicitly named "
                    "landmark. The direct answer must state the complete transformed relation, "
                    "such as 'the source is in front of the landmark', not a bare direction."
                ),
                "camera_turn": camera["turn"],
                "camera_rotation_degrees": camera["rotation_degrees"],
                "baseline_relation_source": "clean_rgb",
                "allowed_baseline_relations": [
                    "left", "right", "front", "behind",
                    "front-left", "front-right", "behind-left", "behind-right",
                ],
                "rotation_mapping": {
                    relation: _camera_relation_after_turn(relation, camera["turn"])
                    for relation in (
                        "left", "right", "front", "behind",
                        "front-left", "front-right", "behind-left", "behind-right",
                    )
                },
                "fixed_source_instance_id": target["instance_id"],
                "fixed_landmark_instance_id": camera["landmark"]["instance_id"],
                "frame_prefix_required": True,
            },
            rationale_facts=[
                "First state the current camera-view planar relation seen in clean RGB.",
                f"Then apply the supplied exact 90-degree {camera['turn']} turn mapping.",
            ],
        ))

    composition = _relation_composition_fact(points)
    if composition:
        source = composition["source"]
        middle = composition["middle"]
        endpoint = composition["endpoint"]
        answer = composition["answer"]
        choices.append(_candidate_base(
            "spatial_relation_qa", "complex_spatial_reasoning", "relation_composition",
            {"kind": "single", "frames": [frame_idx]}, [source], [middle, endpoint],
            evidence={
                "frame_idx": frame_idx,
                "source": _point_evidence(source),
                "middle": _point_evidence(middle),
                "endpoint": _point_evidence(endpoint),
                "premise_1_direction": composition["premise_1"],
                "premise_2_direction": composition["premise_2"],
                "composed_answer_direction": answer,
                "requires_two_relations": True,
            },
            semantic_contract={
                "question_goal": (
                    f"The question MUST explicitly state both premises: the {source['label']} is "
                    f"{DIR_EN[composition['premise_1']]} the "
                    f"{middle['label']} and that the {middle['label']} is {DIR_EN[composition['premise_2']]} "
                    f"the {endpoint['label']}; then ask where the {source['label']} is relative "
                    f"to the {endpoint['label']}. Keep both premises in the question and hide "
                    "only the derivation."
                ),
                "answer_direction_code": answer,
                "answer_direction_en": DIR_EN[answer],
                "answer_direction_zh": DIR_ZH[answer],
                "frame_prefix_required": True,
            },
            rationale_facts=[
                f"Combine {source['label']} {composition['premise_1']} {middle['label']} with {middle['label']} {composition['premise_2']} {endpoint['label']}.",
                f"The two axes compose to {answer} for {source['label']} relative to {endpoint['label']}.",
            ],
        ))
    if not choices:
        return []
    # Rotate the first choice for corpus diversity, but keep the other valid
    # subtypes as reserve candidates.  Post-validation delivery still keeps only
    # the requested number of 2.2 complex questions.
    offset = episode.idx % len(choices)
    return choices[offset:] + choices[:offset]


def _operation_state_candidate(
    episode: Episode, target: dict[str, Any], frame_idx: int
) -> list[dict[str, Any]]:
    trajectory = ((episode.raw.get("dynamic_3d") or {}).get("gripper_trajectory") or {}).get("positions_base") or []
    if frame_idx >= len(trajectory):
        return []
    eef = _vec3(trajectory[frame_idx])
    if eef is None:
        return []
    delta = [a - b for a, b in zip(target["center_base_m"], eef)]
    axis = max(range(3), key=lambda idx: abs(delta[idx]))
    if abs(delta[axis]) <= DEFAULT_DEADBAND_M:
        return []
    code = (("front" if delta[0] > 0 else "behind") if axis == 0 else
            ("left" if delta[1] > 0 else "right") if axis == 1 else
            ("above" if delta[2] > 0 else "below"))
    distance = math.dist(eef, target["center_base_m"])
    direction_row = _candidate_base(
        "spatial_relation_qa", "operation_state", "next_gripper_direction",
        {"kind": "single", "frames": [frame_idx]}, [target], [],
        evidence={
            "frame_idx": frame_idx,
            "eef_position_base_m": [round(v, 4) for v in eef],
            "target": _point_evidence(target),
            "eef_to_target_delta_m": [round(v, 4) for v in delta],
            "eef_to_target_distance_m": round(distance, 4),
            "upstream_selected_instance_ids": episode.selected_ids,
            "target_matches_upstream_selection": target["instance_id"] in episode.selected_ids,
            "target_is_fallible_upstream_metric_prior": True,
        },
        semantic_contract={
            "question_goal": (
                "First verify from the clean RGB sequence that the supplied "
                f"{target['label']} is the same physical object as the visually "
                "audited actual operated object. Only if it matches, ask which main "
                "robot-base direction the gripper should move next to approach it; "
                "otherwise refuse this slot."
            ),
            "visual_actual_operated_target_match_required": True,
            "target_mismatch_policy": (
                "accepted=false; never ask about the displaced upstream target and "
                "never transfer its geometry to the corrected object"
            ),
            "answer_direction_code": code,
            "answer_direction_en": DIR_EN[code],
            "answer_direction_zh": DIR_ZH[code],
            "frame_prefix_required": True,
        },
    )
    eef_point = {
        "instance_id": "gripper_eef",
        "label": "gripper",
        "role": "manipulator",
        "center_base_m": eef,
        "uncertainty_p95_m": 0.01,
        "geometry_confidence": 1.0,
        "geometry_source": "robot_state",
        "visibility": {"confidence": 1.0},
    }
    verified = bool(
        (episode.raw.get("metric_calibration") or {}).get("metric_verified")
    )
    distance_metric = metric_fact(
        distance,
        eef_point,
        target,
        metric_verified=verified,
        kind="gripper_to_target_distance",
    )
    distance_row = _candidate_base(
        "spatial_relation_qa",
        "operation_state",
        "next_gripper_distance",
        {"kind": "single", "frames": [frame_idx]},
        [target],
        [],
        metric=distance_metric,
        evidence={
            "frame_idx": frame_idx,
            "eef_position_base_m": [round(v, 4) for v in eef],
            "target": _point_evidence(target),
            "eef_to_target_distance_m": round(distance, 4),
            "upstream_selected_instance_ids": episode.selected_ids,
            "target_matches_upstream_selection": target["instance_id"] in episode.selected_ids,
            "target_is_fallible_upstream_metric_prior": True,
        },
        semantic_contract={
            "question_goal": (
                "First verify from the clean RGB sequence that the supplied "
                f"{target['label']} is the same physical object as the visually "
                "audited actual operated object. Only if it matches, ask approximately "
                "how far the gripper should move to reach it; otherwise refuse this "
                "slot."
            ),
            "visual_actual_operated_target_match_required": True,
            "target_mismatch_policy": (
                "accepted=false; never ask about the displaced upstream target and "
                "never transfer its geometry to the corrected object"
            ),
            "answer_distance_cm": distance_metric["value_cm"],
            "frame_prefix_required": True,
        },
    )
    return [direction_row, distance_row]


def _assert_operation_contracts(
    pools: dict[tuple[str, str], list[dict[str, Any]]]
) -> None:
    """Fail closed if a generated operation contract violates the agreed taxonomy."""
    for (family, category), rows in pools.items():
        if family != "spatial_operation_instruction":
            continue
        for row in rows:
            contract = row.get("semantic_contract") or {}
            role = contract.get("constraint_role")
            if category == "spatial_relative_reference" and not (
                role == "visual_generation"
                and contract.get("generation_mode") == "model_visual_relative"
                and contract.get("spatial_judgment_source") == "clean_rgb_gpt"
                and contract.get("internal_clean_rgb_reasoning_required") is True
            ):
                raise ValueError(
                    f"operation-relative candidate {row.get('subtype')} is not clean-RGB visual generation"
                )
            if (
                role == "visual_generation"
                and contract.get("generation_mode") == "model_visual_relative"
                and contract.get("internal_clean_rgb_reasoning_required") is True
            ):
                continue
            if role not in {
                "referent_disambiguation", "motion_specification", "goal_specification"
            }:
                raise ValueError(
                    f"operation candidate {row.get('subtype')} has no valid constraint_role"
                )
            if category == "spatial_relative_reference" and role != "referent_disambiguation":
                raise ValueError(
                    f"operation-relative candidate {row.get('subtype')} is not strict disambiguation"
                )
            if role != "referent_disambiguation":
                continue
            if contract.get("expected_reference_mode") != "disambiguating":
                raise ValueError(
                    f"operation reference candidate {row.get('subtype')} has no strict reference mode"
                )
            strikeout = (row.get("evidence") or {}).get("strikeout_test") or {}
            candidates = strikeout.get(
                "candidate_instance_ids_without_spatial_constraint"
            )
            matches = strikeout.get(
                "matching_instance_ids_with_spatial_constraint"
            )
            if (
                not isinstance(candidates, list)
                or len(candidates) < 2
                or not isinstance(matches, list)
                or matches != row.get("resolved_instance_ids")
                or strikeout.get("spatial_constraint_required_for_unique_reference")
                is not True
            ):
                raise ValueError(
                    f"operation candidate {row.get('subtype')} failed the strike-out contract"
                )


def _taxonomy(row: dict[str, Any]) -> dict[str, str]:
    """Map implementation subtypes onto the user-facing demand.md taxonomy."""
    family = row["task_family"]
    category = row["category"]
    subtype = row["subtype"]
    requested = (row.get("semantic_contract") or {}).get("requested_subcategory")
    if family == "spatial_operation_instruction":
        if category == "spatial_relative_reference":
            small = {
                "1.a_relation_simple": "simple_relation",
                "1.b_comparison": "comparison",
                "1.c_counting": "counting",
            }.get(requested)
            if small is None:
                if "count" in subtype:
                    small = "counting"
                elif "comparison" in subtype:
                    small = "comparison"
                else:
                    small = "simple_relation"
            return {"section": "2.1", "category": "2.1.1", "subcategory": small}
        if category == "spatial_distance_reference":
            small = (
                "self_motion"
                if subtype in SELF_MOTION_SUBTYPES
                else "relative_direction_and_distance"
            )
            return {"section": "2.1", "category": "2.1.2", "subcategory": small}
        small = (
            "camera_rotation" if "camera_rotation" in subtype
            else "relation_composition" if subtype == "relation_composition"
            else "viewpoint_change"
        )
        return {"section": "2.1", "category": "2.1.3", "subcategory": small}

    if category == "spatial_relative_relation":
        small = {
            "1.a_relation_simple": "simple_relation",
            "1.b_comparison": "comparison",
            "1.c_counting": "counting",
        }.get(requested)
        if small is None:
            small = (
                "counting" if "count" in subtype
                else "comparison" if "comparison" in subtype
                else "simple_relation"
            )
        return {"section": "2.2", "category": "2.2.1", "subcategory": small}
    if category == "spatial_distance":
        small = (
            "self_motion"
            if subtype in SELF_MOTION_SUBTYPES
            else "direction_and_distance" if subtype == "direction_plus_distance"
            else "object_distance"
        )
        return {"section": "2.2", "category": "2.2.2", "subcategory": small}
    if category == "complex_spatial_reasoning":
        small = (
            "camera_rotation" if "camera_rotation" in subtype
            else "relation_composition" if subtype == "relation_composition"
            else "viewpoint_change"
        )
        return {"section": "2.2", "category": "2.2.3", "subcategory": small}
    small = (
        "action_consequence" if "consequence" in subtype
        else "instruction_resolution" if "instruction" in subtype
        else "action_decision"
    )
    return {"section": "2.2", "category": "2.2.4", "subcategory": small}


def _take_diverse(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Prefer one row from each demand.md subcategory before close variants."""
    ordered = list(rows)
    for row in ordered:
        row["taxonomy"] = _taxonomy(row)
    chosen: list[dict[str, Any]] = []
    used: set[str] = set()
    for row in ordered:
        key = row["taxonomy"]["subcategory"]
        if key in used:
            continue
        chosen.append(row)
        used.add(key)
        if len(chosen) == limit:
            return chosen
    for row in ordered:
        if row not in chosen:
            chosen.append(row)
            if len(chosen) == limit:
                break
    return chosen


def _assign_slots(
    pools: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    metric_geometry_usable: bool = True,
    dataset: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if metric_geometry_usable:
        quotas = {
            "spatial_operation_instruction": {
                "spatial_relative_reference": {"min": 1, "target": 2, "max": 6},
                "spatial_distance_reference": {"min": 2, "target": 5, "max": 5},
                "complex_spatial_reasoning": {"min": 0, "target": 2, "max": 2},
            },
            "spatial_relation_qa": {
                "spatial_relative_relation": {"min": 0, "target": 3, "max": 4},
                "spatial_distance": {"min": 0, "target": 2, "max": 2},
                "complex_spatial_reasoning": {"min": 0, "target": 1, "max": 2},
            },
        }
        # The six visual relative candidates are audited in the same model request:
        # two simple, two comparison, and two counting.  They are a bounded reserve
        # pool, not six additional delivered QAs; final delivery still keeps at most
        # six 2.1 pairs across relative, distance, and complex categories.
        request_caps = {
            "spatial_operation_instruction": {
                "spatial_relative_reference": 6,
                "spatial_distance_reference": 5,
                "complex_spatial_reasoning": 2,
            },
            "spatial_relation_qa": {
                "spatial_relative_relation": 5,
                "spatial_distance": 2,
                "complex_spatial_reasoning": 2,
            },
        }
    else:
        quotas = {
            "spatial_operation_instruction": {
                "spatial_relative_reference": {"min": 4, "target": 5, "max": 6},
                "spatial_distance_reference": {"min": 0, "target": 0, "max": 0},
                "complex_spatial_reasoning": {"min": 0, "target": 1, "max": 2},
            },
            "spatial_relation_qa": {
                "spatial_relative_relation": {"min": 0, "target": 4, "max": 6},
                "spatial_distance": {"min": 0, "target": 1, "max": 1},
                "complex_spatial_reasoning": {"min": 0, "target": 1, "max": 2},
            },
        }
        request_caps = {
            "spatial_operation_instruction": {
                "spatial_relative_reference": 6,
                "spatial_distance_reference": 0,
                "complex_spatial_reasoning": 2,
            },
            "spatial_relation_qa": {
                "spatial_relative_relation": 6,
                "spatial_distance": 1,
                "complex_spatial_reasoning": 2,
            },
        }
    if dataset == "droid":
        # Same single call and delivery caps; distinct visual fallback tasks have
        # honest simple-relation taxonomy, not mislabelled count/comparison QAs.
        request_caps["spatial_operation_instruction"]["spatial_relative_reference"] = 8
        request_caps["spatial_relation_qa"]["spatial_relative_relation"] = 10
        # A weak/missing F0 target must not hide valid AFTER endpoint distances
        # or unrelated scene pairs. Each candidate carries its own measured evidence.
        request_caps["spatial_operation_instruction"]["spatial_distance_reference"] = 5
        request_caps["spatial_relation_qa"]["spatial_distance"] = 2
        quotas["spatial_operation_instruction"]["spatial_distance_reference"]["max"] = 5
        if not metric_geometry_usable:
            quotas["spatial_operation_instruction"]["spatial_distance_reference"]["target"] = min(
                2, len(pools.get(("spatial_operation_instruction", "spatial_distance_reference"), []))
            )
        quotas["spatial_relation_qa"]["spatial_distance"]["max"] = 2
    candidates: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []
    quota_status: dict[str, Any] = {}
    for family, categories in quotas.items():
        chosen_by_category: dict[str, list[dict[str, Any]]] = {
            category: _take_diverse(
                list(pools.get((family, category), [])),
                request_caps[family][category],
            )
            for category, quota in categories.items()
        }

        family_status: dict[str, Any] = {}
        for category, quota in categories.items():
            pool = pools.get((family, category), [])
            chosen = chosen_by_category[category]
            prefix = SLOT_PREFIX[(family, category)]
            for index, row in enumerate(chosen, 1):
                row["slot_id"] = f"{prefix}.{index:02d}"
                canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                row["semantic_checksum"] = hashlib.sha256(canonical.encode()).hexdigest()[:16]
                candidates.append(row)
            for index in range(len(chosen) + 1, quota["target"] + 1):
                refused.append({
                    "slot_id": f"{prefix}.{index:02d}",
                    "task_family": family,
                    "category": category,
                    "reason": "insufficient_unambiguous_rule_evidence",
                    "stage": "rule_planning",
                })
            family_status[category] = {
                **quota,
                "planned": len(chosen),
                "request_cap": request_caps[family][category],
                "status": "target_met" if len(chosen) >= quota["target"] else "partial",
            }
        if family == "spatial_operation_instruction":
            planned = sum(len(rows) for rows in chosen_by_category.values())
            lower, upper = OPERATION_TOTAL_QUOTA["soft_range"]
            family_status["overall"] = {
                **OPERATION_TOTAL_QUOTA,
                "planned": planned,
                "status": (
                    "target_met" if planned >= OPERATION_TOTAL_QUOTA["target_average"]
                    else "within_soft_range" if planned >= lower
                    else "evidence_limited"
                ),
                "reserve_candidates_requested": max(
                    0, planned - OPERATION_TOTAL_QUOTA["target_average"]
                ),
                "padding_used": False,
                "evidence_limited_counts_below_soft_range_allowed": True,
                "delivery_max": upper,
            }
        else:
            planned = sum(len(rows) for rows in chosen_by_category.values())
            family_status["overall"] = {
                "target": 6,
                "max": 6,
                "planned": planned,
                "reserve_candidates_requested": max(0, planned - 6),
                "status": "target_met" if planned >= 6 else "evidence_limited",
            }
        quota_status[family] = family_status
    quota_status["planned_total"] = len(candidates)
    quota_status["metric_geometry_usable"] = metric_geometry_usable
    quota_status["request_caps"] = request_caps
    quota_status["target_total"] = 12
    operation_planned = sum(
        1 for row in candidates
        if row["task_family"] == "spatial_operation_instruction"
    )
    relation_planned = len(candidates) - operation_planned
    quota_status["operation_planned_total"] = operation_planned
    quota_status["operation_target_average"] = OPERATION_TOTAL_QUOTA["target_average"]
    quota_status["scene_relation_planned_total"] = relation_planned
    quota_status["status"] = (
        "complete" if operation_planned >= 6 and relation_planned >= 6 else "partial"
    )
    return candidates, refused, quota_status


@dataclass
class RulePlan:
    ref: EpisodeRef
    eligibility: dict[str, Any]
    keyframes: list[dict[str, Any]]
    candidates: list[dict[str, Any]]
    planning_refusals: list[dict[str, Any]]
    quotas: dict[str, Any]
    context: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.ref.dataset,
            "episode_idx": self.ref.episode_idx,
            "eligibility": self.eligibility,
            "keyframes": self.keyframes,
            "candidates": self.candidates,
            "planning_refusals": self.planning_refusals,
            "quotas": self.quotas,
            "context": self.context,
        }


def build_rule_plan(ref: EpisodeRef, episode: Episode, masks: MaskCache) -> RulePlan:
    dataset = str(episode.raw.get("dataset") or ref.dataset).lower()
    if dataset != ref.dataset:
        raise ValueError(f"{ref.key}: annotation dataset is {dataset!r}")
    if episode.raw.get("dataset") != dataset:
        # Older releases may omit this field. Resolve it from the explicit route,
        # without mutating the caller's source JSON or sharing mutable thresholds.
        episode = Episode(idx=episode.idx, raw={**episode.raw, "dataset": dataset})
    if dataset == "droid":
        from .v4_droid_metrics import normalized_episode

        # Normalize BEFORE any candidate is constructed; do not mutate source JSON.
        episode = normalized_episode(episode)
    thresholds = _metric_thresholds(episode)
    eligibility = episode_eligibility(ref, episode)
    keyframes = select_keyframes(episode)
    if not eligibility["eligible"]:
        return RulePlan(ref, eligibility, keyframes, [], [], {"status": "ineligible"}, {})

    relation_frame = keyframes[0]["frame_idx"]
    points = _points_at(episode, masks, relation_frame)
    target_id = episode.selected_ids[0]
    metric_target = next(
        (p for p in points if p["instance_id"] == target_id), None
    )
    target_gate_failures: list[str] = []
    if metric_target is None:
        target_gate_failures = _target_gate_failures(
            episode, masks, target_id, relation_frame
        )
        eligibility["audit_warnings"].append(
            "operated_object_fails_visibility_geometry_gate_at_pre_action"
        )
        target = _visual_audit_target_anchor(episode, target_id, relation_frame)
        metric_geometry_usable = False
    else:
        target = metric_target
        metric_geometry_usable = True

    # A failed target gate suppresses only contracts that would turn that weak
    # geometry into a numeric or transformed answer.  It never suppresses the RGB
    # storyboards or the model call.  Scene-only metric QA may still use other points
    # that independently pass the strict gate.
    pools: dict[tuple[str, str], list[dict[str, Any]]] = {
        ("spatial_operation_instruction", "spatial_relative_reference"):
            _visual_operation_relative_requests(
                episode,
                masks,
                target,
                relation_frame,
                _final_observation_frame(episode),
            ),
        ("spatial_operation_instruction", "spatial_distance_reference"):
            (
                [
                    row for row in _operation_distance_candidates(
                        episode, masks, metric_target, points, relation_frame
                    )
                    if row["subtype"] not in SELF_MOTION_SUBTYPES
                ]
                if metric_target is not None
                else []
            ),
        ("spatial_operation_instruction", "complex_spatial_reasoning"): [
            *_visual_destination_complex_requests(
                episode,
                masks,
                target,
                relation_frame,
                _final_observation_frame(episode),
            ),
            *(
                _operation_complex_candidates(
                    episode, metric_target, points, relation_frame
                )
                if metric_target is not None
                else []
            ),
        ],
        ("spatial_relation_qa", "spatial_relative_relation"): [],
        ("spatial_relation_qa", "spatial_distance"): [
            row
            for row in _scene_distance_candidates(
                episode, None, points, relation_frame
            )
            if row["subtype"] not in SELF_MOTION_SUBTYPES
        ],
        ("spatial_relation_qa", "complex_spatial_reasoning"):
            _scene_complex_candidates(episode, masks, points, relation_frame),
    }
    # Scene-graph directions and SAM-mask centroids are useful diagnostics, but they
    # are not ground truth for any non-metric 2.1.1/2.2.1 relation.  In particular,
    # a noisy centre crossing a fixed deadband must never manufacture a front/behind
    # label that GPT is forbidden to correct.  Let GPT judge simple, comparison, and
    # counting relations from clean RGB.  Numeric distances remain deterministic and
    # retain their uncertainty metadata.
    pools[("spatial_relation_qa", "spatial_relative_relation")] = (
        _visual_scene_relative_requests(episode, masks, relation_frame)
    )

    if ref.dataset == "droid":
        from .v4_droid_policy import adapt_droid_pools, complete_droid_pools

        pools = complete_droid_pools(pools, episode, masks, relation_frame, _final_observation_frame(episode))
        pools = adapt_droid_pools(pools, _visual_scene_relative_requests(
            episode, masks, _final_observation_frame(episode)
        )[0])
    _assert_operation_contracts(pools)
    candidates, refusals, quotas = _assign_slots(
        pools, metric_geometry_usable=metric_geometry_usable, dataset=ref.dataset
    )
    metric_calibration = episode.raw.get("metric_calibration") or {}
    context = {
        "original_instruction": episode.instruction,
        "action_class": episode.action_class,
        "upstream_selected_instance_ids": episode.selected_ids,
        "coordinate_frame": episode.graph.get("coordinate_frame"),
        "metric_calibration": {
            "status": metric_calibration.get("status"),
            "metric_verified": bool(metric_calibration.get("metric_verified")),
            "applied_scale": metric_calibration.get("applied_scale"),
        },
        "visibility_gate": {
            "mode": "metric_candidate_only",
            "never_blocks_model_call": True,
            "published_mask_required": True,
            "visible_fraction_min": thresholds.visible_fraction_min,
            "object_confidence_min": thresholds.object_confidence_min,
            "robot_occlusion_overlap_max": thresholds.robot_occlusion_overlap_max,
        },
        "geometry_gate": {
            "mode": "metric_candidate_only",
            "never_blocks_model_call": True,
            "default_deadband_m": DEFAULT_DEADBAND_M,
            "simple_neighbour_max_m": SIMPLE_NEIGHBOUR_MAX_M,
            "metric_uncertainty_rule": "max(0.15*d, source_u95 + target_u95)",
            "interval_non_overlap_required_for_comparison_rank_and_metric_reference": True,
        },
        "metric_geometry_usable": metric_geometry_usable,
        "operated_target_pre_action_audit": {
            "instance_id": target_id,
            "frame_idx": relation_frame,
            "strict_metric_usable": metric_target is not None,
            "failures": target_gate_failures,
            "fallback": (
                None
                if metric_target is not None
                else "advisory_geometry_and_rgb_model_audit"
            ),
            "model_call_blocked": False,
        },
        "eligible_objects_at_relation_frame": [
            {
                "instance_id": point["instance_id"],
                "label": point["label"],
                "role": point["role"],
                "center_base_m": point["center_base_m"],
                "uncertainty_p95_m": point["uncertainty_p95_m"],
            }
            for point in points
        ],
        "object_inventory_prior": {
            "closed_world": False,
            "retained_instance_ids": sorted(episode.retained_ids),
            "mask_cache_instance_ids": sorted(masks.labels),
            "mask_cache_rows_not_retained": sorted(
                set(masks.labels) - set(episode.retained_ids)
            ),
            "retained_ids_mean": (
                "3D relation-eligible known instances, not every object visible in RGB"
            ),
            "unretained_mask_rows_mean": (
                "visual hints only; each may be a real omitted object or a bad fragment"
            ),
            "rgb_audit_required": True,
        },
        "deformable": episode.action_class == "deformable",
        "deformation_events": episode.graph.get("deformation_events") or [],
    }
    if ref.dataset == "bridge":
        context["geometry_gate"]["snapshot_confidence_min"] = thresholds.snapshot_confidence_min
    elif ref.dataset == "droid":
        context["visibility_gate"] = {
            "mode": "published_calibrated_gt_depth_with_rgb_identity_review",
            "never_blocks_model_call": True, "published_mask_required": True,
            "secondary_view_requires_explicit_namespace_and_reference_frame": True,
            "sam_confidence_is_advisory_not_depth_uncertainty": True,
            "trajectory_prediction_is_not_metric_observation": True,
        }
        if metric_target is None:
            context["operated_target_pre_action_audit"]["failures"] = [
                "droid_published_gt_depth_or_frame_identity_binding_unavailable"
            ]
    return RulePlan(ref, eligibility, keyframes, candidates, refusals, quotas, context)
