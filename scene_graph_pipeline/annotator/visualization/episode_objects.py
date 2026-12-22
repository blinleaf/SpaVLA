"""Shared object selection and segmentation for episode visualizations."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import cv2

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover - scipy is present in the production env
    linear_sum_assignment = None

from annotator.utils.object_list import load_episode_objects


@dataclass(frozen=True)
class ObjectSelection:
    """Resolved object names and their provenance for one episode."""

    labels: Tuple[str, ...]
    support_surface_name: Optional[str]
    source: str
    interaction_object: Optional[str] = None
    task_instruction: Optional[str] = None
    reference_frame_indices: Tuple[int, ...] = ()
    surface_description: Optional[str] = None


@dataclass
class TrackedObjectInstance:
    """One episode-local semantic instance with a stable video identity."""

    instance_id: str
    label: str
    display_name: str
    masks: List[Optional[np.ndarray]]
    scores: List[float]
    # ``raw_masks`` preserves the detector/propagator output. ``masks`` is the
    # publishable visible footprint and may be repaired after the episode's
    # dynamic-object set is finalized. ``amodal_masks`` stores the stable full
    # footprint used while a static object is partly hidden by the robot.
    raw_masks: List[Optional[np.ndarray]] = field(default_factory=list)
    # DROID may have a human-reviewed mask whose visible pixels are reliable
    # even when the depth under those pixels is missing or disagrees across
    # the two fixed cameras.  Keep the strictly metric-gated subset separate
    # so visibility/identity repair can never smuggle rejected depth into the
    # 3-D graph.  Other datasets leave this empty and retain ``raw_masks`` as
    # their geometry source.
    metric_masks: List[Optional[np.ndarray]] = field(default_factory=list)
    amodal_masks: List[Optional[np.ndarray]] = field(default_factory=list)
    amodal_mask_confidence: float = 0.0
    reference_frame_indices: Tuple[int, ...] = ()
    first_visible_frame: Optional[int] = None
    last_visible_frame: Optional[int] = None
    identity_confidence: float = 0.0
    semantic_confidence: float = 0.0
    identity_flags: List[str] = field(default_factory=list)
    # ``display_index`` is global within an episode and never renumbered after
    # flow re-identification.  This keeps badges stable even when a weak alias
    # is merged into an earlier identity.
    display_index: Optional[int] = None
    temporal_states: List[Dict[str, Any]] = field(default_factory=list)
    motion_state: str = "unknown"
    motion_evidence: Dict[str, Any] = field(default_factory=dict)
    motion_segments: List[Dict[str, Any]] = field(default_factory=list)
    identity_events: List[Dict[str, Any]] = field(default_factory=list)
    # Collection-like manipulated targets (pellets, beads, pieces, ...)
    # remain one graph identity while retaining per-frame component counts.
    instance_kind: str = "object"
    aggregate_component_counts: List[int] = field(default_factory=list)
    recovery_diagnostics: Dict[str, Any] = field(default_factory=dict)

    def seed_at(self, frame_idx: int) -> Optional[Dict[str, Any]]:
        """Return a seed-object envelope compatible with scene estimation."""
        if frame_idx < 0 or frame_idx >= len(self.masks):
            return None
        mask = self.masks[frame_idx]
        if mask is None or int(np.asarray(mask).sum()) == 0:
            return None
        return {
            "mask": np.asarray(mask).astype(bool),
            "score": float(self.scores[frame_idx]),
            "label": self.label,
            "instance_id": self.instance_id,
            "display_name": self.display_name,
        }


@dataclass
class _InstanceTracklet:
    label: str
    reference_frame_idx: int
    reference_candidate_idx: int
    masks: List[Optional[np.ndarray]]
    scores: List[float]
    reference_hits: set = field(default_factory=set)
    reference_scores: Dict[int, float] = field(default_factory=dict)
    identity_flags: List[str] = field(default_factory=list)
    # Some pipelines directly observe known-static context only on a bounded
    # set of frames.  Confidence must be measured against the frames that were
    # actually queried, not against the full video length.  The default keeps
    # the historical every-frame behaviour for all existing callers.
    expected_observation_count: Optional[int] = None

    @property
    def quality(self) -> float:
        valid_scores = [
            float(score)
            for mask, score in zip(self.masks, self.scores)
            if mask is not None and int(np.asarray(mask).sum()) >= 20
        ]
        if not valid_scores:
            return 0.0
        coverage = len(valid_scores) / max(
            int(self.expected_observation_count or len(self.masks)), 1,
        )
        return float(np.clip(np.median(valid_scores) * min(1.0, coverage / 0.5), 0.0, 1.0))


@dataclass
class RobotOccluderTrack:
    """Episode-level robot-arm silhouette, separate from EEF calibration.

    The EEF/gripper masks remain the source for CAD depth alignment.  This
    track is used only to explain visibility loss and to clip publishable
    object masks, so a whole-arm grounding result cannot bias calibration.
    """

    masks: List[Optional[np.ndarray]]
    scores: List[float]
    source: str
    reference_frame_indices: Tuple[int, ...] = ()
    coverage: float = 0.0
    eef_containment: float = 0.0
    degraded: bool = False
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def _parse_object_override(objects_override) -> Tuple[str, ...]:
    if isinstance(objects_override, str):
        values = objects_override.split(",")
    else:
        values = objects_override or ()
    return tuple(str(value).strip() for value in values if str(value).strip())


def resolve_episode_objects(
    episode: int,
    seed_image,
    objects_override=None,
    object_list_path: Optional[str] = None,
    llm_client=None,
) -> ObjectSelection:
    """Resolve objects using CLI override, object-list JSON, then the LLM."""
    labels = _parse_object_override(objects_override)
    if labels:
        return ObjectSelection(labels, None, "cli")

    if object_list_path:
        info = load_episode_objects(episode, object_list_path)
        if info is not None and info.objects:
            return ObjectSelection(
                tuple(info.objects), info.support_surface_name, "object_list",
                interaction_object=info.interaction_object,
                task_instruction=info.task_instruction,
                reference_frame_indices=tuple(info.frame_indices),
                surface_description=info.surface_description,
            )

    if llm_client is None:
        from annotator.utils.llm_client import LLMClient

        llm_client = LLMClient()
    from annotator.pipeline.scene_graph import ObjectIdentifier

    identified = ObjectIdentifier(llm_client).identify(seed_image)
    return ObjectSelection(_parse_object_override(identified), None, "llm")


def build_grounding_prompt(labels: Sequence[str]) -> str:
    """Build the period-delimited GroundingDINO prompt used by the services."""
    return " . ".join(labels) + " ." if labels else ""


def resolve_reference_frames(
    n_frames: int,
    requested: Optional[Sequence[int]] = None,
    *,
    minimum_count: int = 4,
) -> List[int]:
    """Retain curated references and fill temporal gaps up to four frames."""
    if n_frames <= 0:
        return []
    references = sorted(set(
        int(index)
        for index in (requested or ())
        if 0 <= int(index) < n_frames
    ))
    target = min(max(int(minimum_count), 1), n_frames)
    candidates = sorted(set(
        int(round(value))
        for value in np.linspace(0, n_frames - 1, target)
    ))
    while len(references) < target:
        remaining = [index for index in candidates if index not in references]
        if not remaining:
            remaining = [
                index for index in range(n_frames) if index not in references
            ]
        if not remaining:
            break
        if not references:
            selected = remaining[len(remaining) // 2]
        else:
            selected = max(
                remaining,
                key=lambda index: (
                    min(abs(index - existing) for existing in references),
                    index,
                ),
            )
        references.append(selected)
        references.sort()
    return references


def select_best_detections(
    segmentation_result: Mapping,
    allowed_labels: Optional[Sequence[str]] = None,
    min_mask_area: int = 100,
) -> dict:
    """Keep the highest-scoring valid mask for every normalized label."""
    label_key = "phrases" if "phrases" in segmentation_result else "labels"
    allowed = set(allowed_labels) if allowed_labels is not None else None
    best = {}
    for index in range(int(segmentation_result.get("num_detections", 0))):
        label = str(segmentation_result[label_key][index]).strip()
        if allowed is not None and label not in allowed:
            continue
        mask = np.asarray(segmentation_result["masks"][index]).astype(bool)
        if int(mask.sum()) < min_mask_area:
            continue
        score = float(segmentation_result["detection_scores"][index])
        if label not in best or score > best[label]["score"]:
            best[label] = {"mask": mask, "score": score}
    return best


def select_instance_detections(
    segmentation_result: Mapping,
    *,
    query_label: str,
    min_mask_area: int = 100,
    mask_nms_iou: float = 0.85,
) -> List[Dict[str, Any]]:
    """Return every non-duplicate instance proposed for one semantic query.

    Grounding services do not consistently echo the exact query phrase, so the
    canonical label is supplied by the caller instead of being inferred from
    ``phrases``. Mask NMS removes duplicate boxes for the same physical object
    without collapsing distinct same-class instances.
    """
    candidates: List[Dict[str, Any]] = []
    scores = segmentation_result.get("detection_scores", [])
    masks = segmentation_result.get("masks", [])
    boxes = segmentation_result.get("boxes", [])
    count = min(
        int(segmentation_result.get("num_detections", len(masks))),
        len(masks),
    )
    order = sorted(
        range(count),
        key=lambda index: float(scores[index]) if index < len(scores) else 0.0,
        reverse=True,
    )
    for index in order:
        mask = np.asarray(masks[index]).astype(bool)
        if int(mask.sum()) < min_mask_area:
            continue
        duplicate = False
        for kept in candidates:
            other = kept["mask"]
            union = int(np.logical_or(mask, other).sum())
            iou = (
                float(np.logical_and(mask, other).sum() / union)
                if union else 0.0
            )
            if iou >= mask_nms_iou:
                duplicate = True
                break
        if duplicate:
            continue
        if index < len(boxes):
            box = np.asarray(boxes[index], dtype=np.float64)
        else:
            rows, cols = np.where(mask)
            box = np.array([cols.min(), rows.min(), cols.max(), rows.max()])
        candidates.append({
            "label": str(query_label),
            "mask": mask,
            "score": float(scores[index]) if index < len(scores) else 0.0,
            "box": box,
        })
    return candidates


def _valid_mask(mask) -> bool:
    return mask is not None and int(np.asarray(mask).sum()) >= 20


def _mask_iou(mask_a, mask_b) -> Optional[float]:
    if not _valid_mask(mask_a) or not _valid_mask(mask_b):
        return None
    first = np.asarray(mask_a).astype(bool)
    second = np.asarray(mask_b).astype(bool)
    union = int(np.logical_or(first, second).sum())
    if union == 0:
        return None
    return float(np.logical_and(first, second).sum() / union)


def _tracklet_similarity(first: _InstanceTracklet, second: _InstanceTracklet) -> float:
    """Robust overlap score for two propagated same-label tracklets."""
    if first.label != second.label:
        return 0.0
    ious = [
        value
        for value in (
            _mask_iou(mask_a, mask_b)
            for mask_a, mask_b in zip(first.masks, second.masks)
        )
        if value is not None
    ]
    if not ious:
        return 0.0
    robust_iou = float(np.median(ious))
    peak_iou = float(np.percentile(ious, 90))
    return float(np.clip(0.7 * robust_iou + 0.3 * peak_iou, 0.0, 1.0))


def _merge_tracklets(
    target: _InstanceTracklet,
    incoming: _InstanceTracklet,
) -> _InstanceTracklet:
    """Merge observations without changing the target track identity."""
    masks: List[Optional[np.ndarray]] = []
    scores: List[float] = []
    for mask_a, score_a, mask_b, score_b in zip(
        target.masks, target.scores, incoming.masks, incoming.scores,
    ):
        if not _valid_mask(mask_a):
            masks.append(
                None if mask_b is None else np.asarray(mask_b).astype(bool)
            )
            scores.append(float(score_b))
        elif not _valid_mask(mask_b) or float(score_a) >= float(score_b):
            masks.append(np.asarray(mask_a).astype(bool))
            scores.append(float(score_a))
        else:
            masks.append(np.asarray(mask_b).astype(bool))
            scores.append(float(score_b))
    target.masks = masks
    target.scores = scores
    target.reference_hits.update(incoming.reference_hits)
    target.reference_scores.update(incoming.reference_scores)
    target.identity_flags = sorted(set(
        target.identity_flags + incoming.identity_flags
    ))
    if incoming.expected_observation_count is not None:
        target.expected_observation_count = max(
            int(target.expected_observation_count or 0),
            int(incoming.expected_observation_count),
        )
    return target


def _associate_reference_tracklets(
    canonical: List[_InstanceTracklet],
    incoming: List[_InstanceTracklet],
    *,
    merge_threshold: float,
) -> List[_InstanceTracklet]:
    """Associate one reference frame's tracklets with existing identities."""
    if not canonical:
        return list(incoming)
    if not incoming:
        return canonical

    output = list(canonical)
    labels = sorted(set(
        [item.label for item in canonical] + [item.label for item in incoming]
    ))
    for label in labels:
        existing_indices = [
            index for index, item in enumerate(output) if item.label == label
        ]
        new_items = [item for item in incoming if item.label == label]
        if not new_items:
            continue
        if not existing_indices:
            output.extend(new_items)
            continue

        similarity = np.asarray([
            [
                _tracklet_similarity(output[existing_index], item)
                for item in new_items
            ]
            for existing_index in existing_indices
        ], dtype=np.float64)
        if linear_sum_assignment is None:
            assignments = []
            used_rows, used_cols = set(), set()
            for flat_index in np.argsort(similarity, axis=None)[::-1]:
                row, col = np.unravel_index(flat_index, similarity.shape)
                if row not in used_rows and col not in used_cols:
                    assignments.append((row, col))
                    used_rows.add(row)
                    used_cols.add(col)
        else:
            rows, cols = linear_sum_assignment(1.0 - similarity)
            assignments = list(zip(rows.tolist(), cols.tolist()))

        merged_new_indices = set()
        for row, col in assignments:
            score = float(similarity[row, col])
            if score < merge_threshold:
                continue
            output_index = existing_indices[row]
            output[output_index] = _merge_tracklets(
                output[output_index], new_items[col],
            )
            merged_new_indices.add(col)
        for index, item in enumerate(new_items):
            if index not in merged_new_indices:
                item.identity_flags.append("unmatched_reference_tracklet")
                output.append(item)
    return output


def _mask_center_x(mask) -> float:
    if not _valid_mask(mask):
        return float("inf")
    _, columns = np.where(np.asarray(mask).astype(bool))
    return float(np.median(columns)) if len(columns) else float("inf")


def _slugify_label(label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(label).strip().lower()).strip("_")
    return slug or "object"


def _finalize_instances(
    tracklets: Sequence[_InstanceTracklet],
    reference_frame_indices: Sequence[int],
) -> List[TrackedObjectInstance]:
    """Assign deterministic left-to-right episode-local instance IDs."""
    reference_order = tuple(dict.fromkeys(int(index) for index in reference_frame_indices))
    grouped: Dict[str, List[_InstanceTracklet]] = {}
    for tracklet in tracklets:
        grouped.setdefault(tracklet.label, []).append(tracklet)

    instances: List[TrackedObjectInstance] = []
    for label in sorted(grouped):
        same_label = grouped[label]

        def weak_seed_only(item):
            visible_count = sum(_valid_mask(mask) for mask in item.masks)
            return (
                "seed_only_propagation_failed" in item.identity_flags
                and len(item.reference_hits) <= 1
                and visible_count <= 2
                and item.quality < 0.10
            )

        # A one-frame proposal that failed propagation is an observation, not
        # a stable episode identity.  Drop it when the same semantic query has
        # any tracked candidate.  If every proposal is weak, retain only the
        # best one so a temporarily visible object/support is not erased.
        tracked = [item for item in same_label if not weak_seed_only(item)]
        if tracked:
            same_label = tracked
        elif same_label:
            same_label = [max(same_label, key=lambda item: item.quality)]

        def sort_key(item):
            for frame_idx in reference_order:
                if frame_idx < len(item.masks) and _valid_mask(item.masks[frame_idx]):
                    return frame_idx, _mask_center_x(item.masks[frame_idx])
            for frame_idx, mask in enumerate(item.masks):
                if _valid_mask(mask):
                    return frame_idx, _mask_center_x(mask)
            return len(item.masks), float("inf")

        same_label.sort(key=sort_key)
        slug = _slugify_label(label)
        for number, tracklet in enumerate(same_label, start=1):
            visible = [
                index for index, mask in enumerate(tracklet.masks)
                if _valid_mask(mask)
            ]
            reference_hits = tuple(sorted(tracklet.reference_hits))
            identity_flags = set(tracklet.identity_flags)
            if len(reference_hits) >= 2:
                identity_flags.discard("unmatched_reference_tracklet")
                reference_factor = 1.0
            else:
                identity_flags.add("single_reference_identity")
                reference_factor = 0.55
            direct_semantic_scores = [
                float(score)
                for mask, score in zip(tracklet.masks, tracklet.scores)
                if _valid_mask(mask) and np.isfinite(score)
            ]
            if tracklet.reference_scores:
                semantic_confidence = float(np.median(
                    list(tracklet.reference_scores.values())
                ))
            elif direct_semantic_scores:
                # Every mask here is a direct result of the label-specific
                # SAM3.1 query.  An operated target can be absent at all
                # sparse context reference frames yet appear repeatedly near
                # contact; assigning semantic confidence 0 in that case made
                # acceptance depend on an arbitrary reference schedule.
                semantic_confidence = float(np.median(
                    direct_semantic_scores
                ))
                identity_flags.add(
                    "semantic_confidence_from_direct_prompt_scores"
                )
            else:
                semantic_confidence = 0.0
            instance_id = f"{slug}_{number:02d}"
            instances.append(TrackedObjectInstance(
                instance_id=instance_id,
                label=label,
                display_name=f"{label} #{number}",
                masks=[
                    None if mask is None else np.asarray(mask, dtype=bool).copy()
                    for mask in tracklet.masks
                ],
                scores=[float(value) for value in tracklet.scores],
                raw_masks=[
                    None if mask is None else np.asarray(mask, dtype=bool).copy()
                    for mask in tracklet.masks
                ],
                reference_frame_indices=reference_hits,
                first_visible_frame=visible[0] if visible else None,
                last_visible_frame=visible[-1] if visible else None,
                identity_confidence=float(
                    np.clip(tracklet.quality * reference_factor, 0.0, 1.0)
                ),
                semantic_confidence=semantic_confidence,
                identity_flags=sorted(identity_flags),
            ))
    for display_index, instance in enumerate(instances, start=1):
        instance.display_index = display_index
    return instances


def _tracklets_from_propagation(
    candidates: Sequence[Mapping[str, Any]],
    propagated: Optional[Mapping],
    *,
    reference_frame_idx: int,
    n_frames: int,
) -> List[_InstanceTracklet]:
    tracklets = []
    for object_id, candidate in enumerate(candidates):
        raw_masks = (
            propagated.get("masks", {}).get(
                object_id,
                propagated.get("masks", {}).get(str(object_id), []),
            )
            if propagated is not None else []
        )
        raw_scores = (
            propagated.get("scores", {}).get(
                object_id,
                propagated.get("scores", {}).get(str(object_id), []),
            )
            if propagated is not None else []
        )
        if len(raw_masks) == n_frames:
            masks = [
                np.asarray(mask).astype(bool) if mask is not None else None
                for mask in raw_masks
            ]
            scores = [
                float(raw_scores[index]) if index < len(raw_scores) else 0.0
                for index in range(n_frames)
            ]
        else:
            masks = [None] * n_frames
            scores = [0.0] * n_frames
        seed_mask = np.asarray(candidate["mask"]).astype(bool)
        seed_area = max(int(seed_mask.sum()), 1)
        image_area = int(seed_mask.shape[0] * seed_mask.shape[1])
        # SAM2 can occasionally let a small object id absorb most of the
        # background in a crowded multi-object state. Reject those frames
        # before they poison metric aggregation and identity association.
        for frame_idx, mask in enumerate(masks):
            if mask is None:
                continue
            area = int(mask.sum())
            implausible = (
                area > max(seed_area * 8, seed_area + 1500)
                or area > 0.45 * image_area
                or area < 0.05 * seed_area
            )
            if implausible and frame_idx != reference_frame_idx:
                masks[frame_idx] = None
                scores[frame_idx] = 0.0
        masks[reference_frame_idx] = seed_mask
        scores[reference_frame_idx] = float(candidate["score"])
        tracklets.append(_InstanceTracklet(
            label=str(candidate["label"]),
            reference_frame_idx=reference_frame_idx,
            reference_candidate_idx=object_id,
            masks=masks,
            scores=scores,
            reference_hits={reference_frame_idx},
            reference_scores={
                reference_frame_idx: float(candidate["score"]),
            },
            identity_flags=(
                ["seed_only_propagation_failed"]
                if propagated is None else []
            ),
        ))
    return tracklets


def _validate_reference_candidates(
    canonical: List[_InstanceTracklet],
    candidates: Sequence[Mapping[str, Any]],
    *,
    reference_frame_idx: int,
    match_iou: float = 0.25,
) -> List[Dict[str, Any]]:
    """Match grounded reference masks directly against propagated identities."""
    unmatched: List[Dict[str, Any]] = []
    labels = sorted(set(str(item["label"]) for item in candidates))
    for label in labels:
        existing_indices = [
            index for index, item in enumerate(canonical)
            if item.label == label
        ]
        new_items = [
            dict(item) for item in candidates
            if str(item["label"]) == label
        ]
        if not existing_indices:
            unmatched.extend(new_items)
            continue
        similarity = np.asarray([
            [
                _mask_iou(
                    canonical[existing_index].masks[reference_frame_idx],
                    item["mask"],
                ) or 0.0
                for item in new_items
            ]
            for existing_index in existing_indices
        ], dtype=np.float64)
        if similarity.size == 0:
            unmatched.extend(new_items)
            continue
        if linear_sum_assignment is None:
            assignments = []
            used_rows, used_cols = set(), set()
            for flat_index in np.argsort(similarity, axis=None)[::-1]:
                row, col = np.unravel_index(flat_index, similarity.shape)
                if row not in used_rows and col not in used_cols:
                    assignments.append((row, col))
                    used_rows.add(row)
                    used_cols.add(col)
        else:
            rows, cols = linear_sum_assignment(1.0 - similarity)
            assignments = list(zip(rows.tolist(), cols.tolist()))
        matched_columns = set()
        for row, col in assignments:
            if float(similarity[row, col]) < match_iou:
                continue
            tracklet = canonical[existing_indices[row]]
            candidate = new_items[col]
            # Preserve the exact grounded observation at each reference.
            tracklet.masks[reference_frame_idx] = np.asarray(
                candidate["mask"]
            ).astype(bool)
            tracklet.scores[reference_frame_idx] = float(candidate["score"])
            tracklet.reference_hits.add(reference_frame_idx)
            tracklet.reference_scores[reference_frame_idx] = float(
                candidate["score"]
            )
            matched_columns.add(col)
        unmatched.extend(
            item for index, item in enumerate(new_items)
            if index not in matched_columns
        )
    return unmatched


def _adaptive_reference_propagation(
    logger,
    segmentation_client,
    frames_np: Sequence[np.ndarray],
    references: Sequence[int],
    reference_candidates: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    merge_threshold: float,
    allow_expansion: bool = True,
) -> Optional[List[TrackedObjectInstance]]:
    """Propagate one anchor reference, then only genuinely new candidates.

    This avoids putting duplicate seeds for the same real object into one
    40+-object SAM2 state.  Reference detections still validate identity and
    newly visible same-class instances receive one bounded second propagation.
    """
    nonempty = [
        int(reference) for reference in references
        if reference_candidates.get(int(reference))
    ]
    if not nonempty:
        return []
    midpoint = (len(frames_np) - 1) / 2.0

    def anchor_quality(reference):
        candidates = reference_candidates[reference]
        label_count = len(set(str(item["label"]) for item in candidates))
        top_score_sum = sum(
            max(
                float(item["score"]) for item in candidates
                if str(item["label"]) == label
            )
            for label in set(str(item["label"]) for item in candidates)
        )
        return (
            label_count,
            top_score_sum,
            -len(candidates),
            -abs(reference - midpoint),
        )

    anchor = max(nonempty, key=anchor_quality)
    anchor_candidates = list(reference_candidates[anchor])
    try:
        propagated = segmentation_client.propagate_video_masks(
            frames=frames_np,
            init_masks={
                object_id: candidate["mask"]
                for object_id, candidate in enumerate(anchor_candidates)
            },
            init_frame_idx=anchor,
        )
        if "error" in propagated:
            raise RuntimeError(str(propagated["error"]))
    except Exception as exc:
        logger.warning("  adaptive anchor propagation failed: %s", exc)
        return None

    canonical = _tracklets_from_propagation(
        anchor_candidates,
        propagated,
        reference_frame_idx=anchor,
        n_frames=len(frames_np),
    )
    unmatched_by_reference = {}
    for reference in references:
        if reference == anchor:
            continue
        unmatched_by_reference[reference] = _validate_reference_candidates(
            canonical,
            reference_candidates.get(reference, ()),
            reference_frame_idx=reference,
        )

    # One bounded expansion pass handles objects that enter after the anchor.
    expansion_candidates = [
        (reference, candidates)
        for reference, candidates in unmatched_by_reference.items()
        if candidates
    ]
    if expansion_candidates and allow_expansion:
        expansion_reference, candidates = max(
            expansion_candidates,
            key=lambda item: (
                len(set(str(value["label"]) for value in item[1])),
                sum(float(value["score"]) for value in item[1]),
                -len(item[1]),
            ),
        )
        # Bound false-positive cost while retaining up to two same-text
        # instances per semantic query in the expansion session.
        bounded = []
        per_label_count: Dict[str, int] = {}
        for candidate in sorted(
            candidates,
            key=lambda item: float(item["score"]),
            reverse=True,
        ):
            label = str(candidate["label"])
            if per_label_count.get(label, 0) >= 2:
                continue
            bounded.append(candidate)
            per_label_count[label] = per_label_count.get(label, 0) + 1
        try:
            expansion = segmentation_client.propagate_video_masks(
                frames=frames_np,
                init_masks={
                    object_id: candidate["mask"]
                    for object_id, candidate in enumerate(bounded)
                },
                init_frame_idx=expansion_reference,
            )
            if "error" in expansion:
                raise RuntimeError(str(expansion["error"]))
            incoming = _tracklets_from_propagation(
                bounded,
                expansion,
                reference_frame_idx=expansion_reference,
                n_frames=len(frames_np),
            )
            canonical = _associate_reference_tracklets(
                canonical,
                incoming,
                merge_threshold=min(merge_threshold, 0.45),
            )
            unmatched_by_reference[expansion_reference] = []
        except Exception as exc:
            logger.warning("  adaptive expansion propagation failed: %s", exc)

        # Re-validate all non-anchor references against the expanded identity
        # set. Any remaining candidate is retained as explicit seed-only
        # evidence, but does not trigger an unbounded third video pass.
        for reference in references:
            if reference == anchor:
                continue
            unmatched_by_reference[reference] = _validate_reference_candidates(
                canonical,
                unmatched_by_reference.get(reference, ()),
                reference_frame_idx=reference,
            )

    for reference, candidates in unmatched_by_reference.items():
        canonical.extend(_tracklets_from_propagation(
            candidates,
            None,
            reference_frame_idx=reference,
            n_frames=len(frames_np),
        ))

    logger.info(
        "  Adaptive SAM2 propagation: anchor=%d (%d candidates), "
        "final_tracklets=%d",
        anchor,
        len(anchor_candidates),
        len(canonical),
    )
    return _finalize_instances(canonical, references)


def segment_seed_objects(
    segmentation_client,
    seed_image,
    grounding_prompt: str,
    object_labels: Optional[Sequence[str]] = None,
    box_threshold: float = 0.25,
    text_threshold: float = 0.20,
    min_mask_area: int = 100,
) -> dict:
    """Segment and de-duplicate objects on the seed frame.

    When canonical object labels are available, each object is grounded with a
    separate prompt. GroundingDINO can otherwise return merged phrases such as
    ``white tray dish rack``, which loses the one-to-one object-list mapping.
    """
    labels = tuple(object_labels or ())
    if labels:
        objects = {}
        for label in labels:
            result = segmentation_client.detect_and_segment(
                image=seed_image,
                text_prompt=build_grounding_prompt((label,)),
                box_threshold=box_threshold,
                text_threshold=text_threshold,
            )
            detections = select_best_detections(
                result, min_mask_area=min_mask_area,
            )
            if not detections:
                continue
            best = max(detections.values(), key=lambda item: item["score"])
            objects[label] = best
        return objects

    result = segmentation_client.detect_and_segment(
        image=seed_image,
        text_prompt=grounding_prompt,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
    )
    return select_best_detections(result, min_mask_area=min_mask_area)


def segment_objects_across_frames(
    logger,
    segmentation_client,
    images: Sequence,
    seed_idx: int,
    seed_objects: Mapping[str, Mapping],
    grounding_prompt: str,
    box_threshold: float = 0.25,
    text_threshold: float = 0.20,
    min_mask_area: int = 100,
    separate_prompts: bool = True,
) -> dict:
    """Run per-frame segmentation and return ``label -> masks by frame``."""
    labels = tuple(seed_objects.keys())
    per_frame_masks = {label: [None] * len(images) for label in labels}
    for label in labels:
        per_frame_masks[label][seed_idx] = np.asarray(
            seed_objects[label]["mask"],
        ).astype(bool)

    mode = "per-object prompts" if separate_prompts else "combined prompt"
    logger.info(
        "Per-frame segmentation of %d objects across %d frames (%s)...",
        len(labels), len(images), mode,
    )
    for frame_idx, image in enumerate(images):
        if frame_idx == seed_idx:
            continue
        if separate_prompts:
            for label in labels:
                try:
                    result = segmentation_client.detect_and_segment(
                        image=image,
                        text_prompt=build_grounding_prompt((label,)),
                        box_threshold=box_threshold,
                        text_threshold=text_threshold,
                    )
                except Exception as exc:
                    logger.warning(
                        "  frame %d object %r segmentation failed: %s",
                        frame_idx, label, exc,
                    )
                    continue
                detections = select_best_detections(
                    result, min_mask_area=min_mask_area,
                )
                if detections:
                    best = max(
                        detections.values(), key=lambda item: item["score"],
                    )
                    per_frame_masks[label][frame_idx] = best["mask"]
            continue

        try:
            result = segmentation_client.detect_and_segment(
                image=image,
                text_prompt=grounding_prompt,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
            )
        except Exception as exc:
            logger.warning("  frame %d segmentation failed: %s", frame_idx, exc)
            continue
        detections = select_best_detections(
            result,
            allowed_labels=labels,
            min_mask_area=min_mask_area,
        )
        for label, detection in detections.items():
            per_frame_masks[label][frame_idx] = detection["mask"]
    return per_frame_masks


def _latest_track_observations(
    tracklet: _InstanceTracklet,
    frame_idx: int,
    *,
    limit: int = 2,
) -> List[Tuple[int, np.ndarray]]:
    """Return the latest valid masks before ``frame_idx`` for association."""
    observations = []
    for index in range(min(int(frame_idx), len(tracklet.masks)) - 1, -1, -1):
        mask = tracklet.masks[index]
        if not _valid_mask(mask):
            continue
        observations.append((index, np.asarray(mask).astype(bool)))
        if len(observations) >= max(1, int(limit)):
            break
    return observations


def _mask_geometry(mask) -> Tuple[np.ndarray, float]:
    """Return XY centroid and area for one valid mask."""
    boolean = np.asarray(mask).astype(bool)
    rows, columns = np.where(boolean)
    if not len(rows):
        return np.array([np.nan, np.nan], dtype=np.float64), 0.0
    return np.array([
        float(columns.mean()), float(rows.mean()),
    ], dtype=np.float64), float(len(rows))


def _per_frame_association_score(
    tracklet: _InstanceTracklet,
    candidate: Mapping[str, Any],
    frame_idx: int,
    image_diagonal: float,
) -> Tuple[float, Dict[str, float]]:
    """Score a SAM3.1 frame detection against one persistent identity."""
    observations = _latest_track_observations(tracklet, frame_idx, limit=2)
    if not observations:
        return 0.0, {
            "iou": 0.0, "center_similarity": 0.0, "area_similarity": 0.0,
        }
    last_frame, last_mask = observations[0]
    candidate_mask = np.asarray(candidate["mask"]).astype(bool)
    iou = float(_mask_iou(last_mask, candidate_mask) or 0.0)
    last_center, last_area = _mask_geometry(last_mask)
    candidate_center, candidate_area = _mask_geometry(candidate_mask)
    gap = max(1, int(frame_idx) - int(last_frame))
    predicted_center = last_center.copy()
    if len(observations) >= 2:
        previous_frame, previous_mask = observations[1]
        previous_center, _ = _mask_geometry(previous_mask)
        time_delta = max(1, int(last_frame) - int(previous_frame))
        velocity = (last_center - previous_center) / float(time_delta)
        predicted_center = last_center + velocity * float(gap)
    center_distance = float(np.linalg.norm(
        candidate_center - predicted_center,
    )) / max(float(image_diagonal), 1.0)
    # A longer missing interval allows more motion, but never makes a remote
    # same-text proposal a strong identity match by itself.
    center_radius = min(0.45, 0.20 + 0.025 * max(gap - 1, 0))
    center_similarity = max(0.0, 1.0 - center_distance / center_radius)
    area_similarity = (
        min(last_area, candidate_area) / max(last_area, candidate_area)
        if last_area > 0 and candidate_area > 0 else 0.0
    )
    score = (
        0.72 * iou
        + 0.20 * center_similarity
        + 0.08 * area_similarity
    )
    return float(np.clip(score, 0.0, 1.0)), {
        "iou": iou,
        "center_similarity": center_similarity,
        "area_similarity": area_similarity,
    }


def _merge_duplicate_every_frame_tracklets(
    tracklets: Sequence[_InstanceTracklet],
    *,
    merge_threshold: float = 0.68,
    fragment_merge_threshold: float = 0.45,
) -> List[_InstanceTracklet]:
    """Merge duplicate framewise tracks while retaining distinct instances."""

    def fragment_similarity(
        first: _InstanceTracklet,
        second: _InstanceTracklet,
    ) -> float:
        first_frames = [
            index for index, mask in enumerate(first.masks) if _valid_mask(mask)
        ]
        second_frames = [
            index for index, mask in enumerate(second.masks) if _valid_mask(mask)
        ]
        if not first_frames or not second_frames:
            return 0.0
        if set(first_frames).intersection(second_frames):
            return 0.0
        if max(first_frames) < min(second_frames):
            early, late = first, second
            early_frame, late_frame = max(first_frames), min(second_frames)
        elif max(second_frames) < min(first_frames):
            early, late = second, first
            early_frame, late_frame = max(second_frames), min(first_frames)
        else:
            return 0.0
        gap = int(late_frame) - int(early_frame)
        maximum_gap = max(4, int(round(len(first.masks) * 0.25)))
        if gap > maximum_gap:
            return 0.0
        early_mask = early.masks[early_frame]
        late_mask = late.masks[late_frame]
        iou = float(_mask_iou(early_mask, late_mask) or 0.0)
        early_center, early_area = _mask_geometry(early_mask)
        late_center, late_area = _mask_geometry(late_mask)
        height, width = np.asarray(early_mask).shape[:2]
        distance = float(np.linalg.norm(
            early_center - late_center,
        )) / max(float(np.hypot(width, height)), 1.0)
        center_similarity = max(0.0, 1.0 - distance / 0.25)
        area_similarity = (
            min(early_area, late_area) / max(early_area, late_area)
            if early_area > 0 and late_area > 0 else 0.0
        )
        return float(
            0.72 * iou + 0.20 * center_similarity + 0.08 * area_similarity
        )

    output: List[_InstanceTracklet] = []
    for incoming in sorted(tracklets, key=lambda item: item.quality, reverse=True):
        best_index = None
        best_score = 0.0
        best_is_fragment = False
        for index, existing in enumerate(output):
            score = _tracklet_similarity(existing, incoming)
            is_fragment = False
            if score == 0.0:
                score = fragment_similarity(existing, incoming)
                is_fragment = score > 0.0
            if score > best_score:
                best_index, best_score = index, score
                best_is_fragment = is_fragment
        required = (
            float(fragment_merge_threshold)
            if best_is_fragment else float(merge_threshold)
        )
        if best_index is not None and best_score >= required:
            output[best_index] = _merge_tracklets(
                output[best_index], incoming,
            )
            if best_is_fragment:
                output[best_index].identity_flags.append(
                    "sam31_temporal_fragment_reidentified",
                )
        else:
            output.append(incoming)
    return output


def _suppress_isolated_articulated_area_outliers(
    tracklet: _InstanceTracklet,
    *,
    maximum_neighbor_gap: int = 4,
    outlier_ratio: float = 2.25,
    neighbor_consistency_ratio: float = 1.80,
) -> _InstanceTracklet:
    """Drop one-frame part-to-cabinet mask switches from a direct track.

    Articulation legitimately changes projected area, so there is no global
    size prior.  A sample is removed only when close direct observations on
    both sides agree with each other and the middle mask alone changes by more
    than ``outlier_ratio``.  Missing runs and monotonic door rotation are left
    untouched.
    """
    valid = [
        index for index, mask in enumerate(tracklet.masks)
        if _valid_mask(mask)
    ]
    rejected = []
    for position in range(1, len(valid) - 1):
        previous, current, following = valid[
            position - 1
        ], valid[position], valid[position + 1]
        if (
            current - previous > int(maximum_neighbor_gap)
            or following - current > int(maximum_neighbor_gap)
        ):
            continue
        areas = [
            float(np.asarray(tracklet.masks[index], dtype=bool).sum())
            for index in (previous, current, following)
        ]
        neighbor_min = min(areas[0], areas[2])
        neighbor_max = max(areas[0], areas[2])
        if neighbor_min <= 0 or (
            neighbor_max / neighbor_min
            > float(neighbor_consistency_ratio)
        ):
            continue
        isolated_large = areas[1] > float(outlier_ratio) * neighbor_max
        isolated_small = areas[1] * float(outlier_ratio) < neighbor_min
        if not (isolated_large or isolated_small):
            continue
        tracklet.masks[current] = None
        tracklet.scores[current] = 0.0
        rejected.append(int(current))
    if rejected:
        tracklet.identity_flags.extend([
            "sam31_articulated_local_area_consistency",
            "sam31_isolated_part_mask_outlier_rejected",
        ])
        tracklet.identity_flags = sorted(set(tracklet.identity_flags))
    return tracklet


def _stitch_disjoint_articulated_part_tracklets(
    tracklets: Sequence[_InstanceTracklet],
    *,
    adjacent_center_distance_ratio: float = 0.14,
) -> List[_InstanceTracklet]:
    """Join mutually exclusive direct-mask fragments with bounded evidence.

    The articulated part resolver emits at most one named part proposal per
    frame.  A contour/centroid discontinuity can nevertheless start a new
    association track.  Mutual exclusion alone is not sufficient: a one-frame
    SAM fragment elsewhere in the image is also disjoint.  Weak singletons are
    quarantined first.  Sparse remaining runs must meet their nearest dominant
    observation within a bounded image-diagonal distance; strong mutually
    exclusive tracks may also be joined when their direct observations cover
    at least 80% of the video.  No pixels are propagated or modified.
    """
    output = list(tracklets)
    if len(output) <= 1:
        return output
    frame_count = max((len(tracklet.masks) for tracklet in output), default=0)
    if any(
        sum(
            frame_idx < len(tracklet.masks)
            and _valid_mask(tracklet.masks[frame_idx])
            for tracklet in output
        ) > 1
        for frame_idx in range(frame_count)
    ):
        return output

    def valid_frames(tracklet: _InstanceTracklet) -> List[int]:
        return [
            index for index, mask in enumerate(tracklet.masks)
            if _valid_mask(mask)
        ]

    def contiguous_runs(indices: Sequence[int]) -> List[Tuple[int, int]]:
        runs: List[Tuple[int, int]] = []
        for index in indices:
            if not runs or index > runs[-1][1] + 1:
                runs.append((int(index), int(index)))
            else:
                runs[-1] = (runs[-1][0], int(index))
        return runs

    def boundary_continuous(
        target: _InstanceTracklet,
        fragment: _InstanceTracklet,
    ) -> bool:
        target_frames = valid_frames(target)
        fragment_frames = valid_frames(fragment)
        if not target_frames or not fragment_frames:
            return False
        checks: List[bool] = []
        for start, stop in contiguous_runs(fragment_frames):
            previous = max(
                (index for index in target_frames if index < start),
                default=None,
            )
            following = min(
                (index for index in target_frames if index > stop),
                default=None,
            )
            for target_index, fragment_index in (
                (previous, start), (following, stop),
            ):
                if target_index is None:
                    continue
                target_mask = target.masks[target_index]
                fragment_mask = fragment.masks[fragment_index]
                target_center, _ = _mask_geometry(target_mask)
                fragment_center, _ = _mask_geometry(fragment_mask)
                height, width = np.asarray(fragment_mask).shape[:2]
                normalized_distance = float(np.linalg.norm(
                    target_center - fragment_center,
                )) / max(float(np.hypot(width, height)), 1.0)
                gap = abs(int(target_index) - int(fragment_index))
                allowed = min(
                    0.20,
                    float(adjacent_center_distance_ratio)
                    + 0.015 * max(gap - 1, 0),
                )
                checks.append(normalized_distance <= allowed)
        return bool(checks) and all(checks)

    strong_output = [
        item for item in output if len(valid_frames(item)) >= 2
    ]
    weak_singletons = [
        item for item in output if len(valid_frames(item)) < 2
    ]
    if not strong_output:
        return output
    dense_direct_sequence = (
        sum(len(valid_frames(item)) for item in strong_output)
        / max(frame_count, 1)
        >= 0.80
    )
    stitched = max(
        strong_output,
        key=lambda item: (len(valid_frames(item)), item.quality),
    )
    remaining = [item for item in strong_output if item is not stitched]

    def run_tracklet(
        source: _InstanceTracklet,
        start: int,
        stop: int,
    ) -> _InstanceTracklet:
        masks: List[Optional[np.ndarray]] = [None] * len(source.masks)
        scores = [0.0] * len(source.scores)
        for frame_index in range(start, stop + 1):
            if _valid_mask(source.masks[frame_index]):
                masks[frame_index] = np.asarray(
                    source.masks[frame_index]
                ).astype(bool)
                scores[frame_index] = float(source.scores[frame_index])
        references = {
            index for index in source.reference_hits
            if start <= int(index) <= stop
        }
        return _InstanceTracklet(
            label=source.label,
            reference_frame_idx=(
                min(references) if references else int(start)
            ),
            reference_candidate_idx=source.reference_candidate_idx,
            masks=masks,
            scores=scores,
            reference_hits=references,
            reference_scores={
                index: score
                for index, score in source.reference_scores.items()
                if start <= int(index) <= stop
            },
            identity_flags=list(source.identity_flags),
        )

    # Association tracks can alternate after a sharp projected-area change.
    # Judge each contiguous direct run independently so one bad run does not
    # quarantine fifty later correct door observations.
    remaining_runs: List[_InstanceTracklet] = []
    for fragment in remaining:
        for start, stop in contiguous_runs(valid_frames(fragment)):
            remaining_runs.append(run_tracklet(fragment, start, stop))
    remaining_runs.sort(key=lambda item: valid_frames(item)[0])
    rejected: List[_InstanceTracklet] = list(weak_singletons)
    merged_any = False
    for fragment in remaining_runs:
        if dense_direct_sequence or boundary_continuous(stitched, fragment):
            stitched = _merge_tracklets(stitched, fragment)
            merged_any = True
        else:
            rejected.append(fragment)
    if merged_any:
        stitched.identity_flags.extend([
            "sam31_articulated_disjoint_fragment_stitch",
            "sam31_articulated_direct_masks_only",
            *(
                ["sam31_articulated_dense_direct_sequence"]
                if dense_direct_sequence else []
            ),
        ])
        stitched.identity_flags = sorted(set(stitched.identity_flags))
    return [stitched, *rejected]


def discover_and_track_instances_every_frame(
    logger,
    segmentation_client,
    images: Sequence,
    object_labels: Sequence[str],
    reference_frame_indices: Optional[Sequence[int]] = None,
    *,
    box_threshold: float = 0.25,
    text_threshold: float = 0.20,
    min_mask_area: int = 100,
    max_candidates_per_label: int = 3,
    max_instances_per_label: int = 1,
    requested_label: Optional[str] = None,
    task_instruction: Optional[str] = None,
    max_requested_instances: int = 3,
    max_tracklets_per_label: int = 8,
    batch_items: int = 128,
    retry_simplified_prompts: bool = True,
    retry_excluded_labels: Sequence[str] = (),
    query_frame_indices_by_label: Optional[
        Mapping[str, Sequence[int]]
    ] = None,
) -> Tuple[List[TrackedObjectInstance], str]:
    """Run SAM3.1 on every frame and associate masks into stable identities.

    Object detections intentionally use the direct SAM3.1 primary client so
    an empty frame remains explicit occlusion evidence instead of silently
    invoking the Grounded-SAM2 image fallback. EEF detection and every other
    pipeline service continue to use the resilient production client.
    """
    n_frames = len(images)
    if n_frames == 0:
        return [], "empty"
    labels = tuple(dict.fromkeys(
        str(label).strip() for label in object_labels if str(label).strip()
    ))
    if not labels:
        return [], "empty_labels"
    references = [
        int(index) for index in (reference_frame_indices or ())
        if 0 <= int(index) < n_frames
    ]
    references = list(dict.fromkeys(references))
    if not references:
        references = [n_frames // 2]
    reference_set = set(references)

    primary = getattr(segmentation_client, "primary", None)
    primary_name = str(getattr(primary, "backend_name", "")).lower()
    primary_batch_method = getattr(
        segmentation_client, "detect_and_segment_batch_primary", None,
    )
    primary_item_method = getattr(
        segmentation_client, "detect_and_segment_primary", None,
    )
    detection_client = (
        segmentation_client
        if callable(primary_batch_method)
        else primary
        if primary is not None and primary_name in {"sam3", "sam3.1"}
        else segmentation_client
    )
    configured_query_frames = {
        str(label).strip().lower(): tuple(dict.fromkeys(
            int(frame_idx) for frame_idx in frame_indices
            if 0 <= int(frame_idx) < n_frames
        ))
        for label, frame_indices in (
            query_frame_indices_by_label or {}
        ).items()
    }
    query_frames_by_label = {
        label: configured_query_frames.get(
            label.lower(), tuple(range(n_frames)),
        )
        for label in labels
    }
    query_frame_sets_by_label = {
        label: set(frame_indices)
        for label, frame_indices in query_frames_by_label.items()
    }
    request_meta = [
        (frame_idx, label)
        for frame_idx in range(n_frames)
        for label in labels
        if frame_idx in query_frame_sets_by_label[label]
    ]
    requests = [
        {
            "image": images[frame_idx],
            "text_prompt": build_grounding_prompt((label,)),
            "box_threshold": box_threshold,
            "text_threshold": text_threshold,
            "max_detections": max_candidates_per_label,
            "group_key": frame_idx,
        }
        for frame_idx, label in request_meta
    ]
    batch_method = (
        primary_batch_method
        if detection_client is segmentation_client
        and callable(primary_batch_method)
        else getattr(detection_client, "detect_and_segment_batch", None)
    )
    chunk_size = max(1, int(batch_items))

    def execute_queries(query_requests):
        query_results: List[Optional[Mapping[str, Any]]] = [
            None
        ] * len(query_requests)
        for start in range(0, len(query_requests), chunk_size):
            stop = min(start + chunk_size, len(query_requests))
            chunk = query_requests[start:stop]
            try:
                if not callable(batch_method):
                    raise AttributeError("batch detection unavailable")
                chunk_results = batch_method(chunk)
                if len(chunk_results) != len(chunk):
                    raise RuntimeError(
                        f"SAM3.1 returned {len(chunk_results)} results for "
                        f"{len(chunk)} frame queries"
                    )
                query_results[start:stop] = list(chunk_results)
            except Exception as exc:
                logger.warning(
                    "  every-frame SAM3.1 batch %d:%d failed; retrying "
                    "individually: %s", start, stop, exc,
                )
                for offset, item in enumerate(chunk, start=start):
                    try:
                        query_results[offset] = (
                            (
                                primary_item_method
                                if detection_client is segmentation_client
                                and callable(primary_item_method)
                                else detection_client.detect_and_segment
                            )(
                                image=item["image"],
                                text_prompt=item["text_prompt"],
                                box_threshold=box_threshold,
                                text_threshold=text_threshold,
                                max_detections=max_candidates_per_label,
                            )
                        )
                    except Exception as item_exc:
                        logger.warning(
                            "  framewise SAM3.1 query %d failed: %s",
                            offset, item_exc,
                        )
                        raise RuntimeError(
                            "SAM3.1 every-frame item execution failed"
                        ) from item_exc
        return query_results

    started = time.perf_counter()
    results = execute_queries(requests)
    elapsed = time.perf_counter() - started

    candidates_by_label: Dict[str, List[List[Dict[str, Any]]]] = {
        label: [[] for _ in range(n_frames)] for label in labels
    }
    empty_queries = 0
    for (frame_idx, label), result in zip(request_meta, results):
        if result is None:
            empty_queries += 1
            continue
        candidates = select_instance_detections(
            result,
            query_label=label,
            min_mask_area=min_mask_area,
        )[:max(1, int(max_candidates_per_label))]
        if set(_semantic_tokens(label)) & _RECOVERY_COLOR_TOKENS:
            colour_ranked = [
                (
                    _rgb_color_consistency(
                        np.asarray(images[frame_idx], dtype=np.uint8),
                        np.asarray(candidate["mask"], dtype=bool),
                        label,
                    ),
                    candidate,
                )
                for candidate in candidates
            ]
            colour_ranked = [
                (colour, candidate)
                for colour, candidate in colour_ranked
                if colour >= 0.08
            ]
            colour_ranked.sort(
                key=lambda item: (
                    float(item[0]), float(item[1].get("score", 0.0)),
                ),
                reverse=True,
            )
            candidates = [candidate for _colour, candidate in colour_ranked]
        if not candidates:
            empty_queries += 1
        candidates_by_label[label][frame_idx] = candidates
    logger.info(
        "  Every-frame SAM3.1: %d image/prompt queries in %.3fs "
        "(%d empty)",
        len(requests), elapsed, empty_queries,
    )

    # SAM3.1 is often more reliable with the head noun than with long
    # color/material descriptions. Retry only labels with poor episode-level
    # recall, and adopt the retry only when it improves visible-frame coverage.
    retry_labels = []
    retry_identity_flags: Dict[str, List[str]] = {}
    articulated_retry_prompts: Dict[str, str] = {}
    retry_excluded = {
        str(value).strip().lower()
        for value in retry_excluded_labels
        if str(value).strip()
    }
    if retry_simplified_prompts:
        for label in labels:
            visible = sum(bool(value) for value in candidates_by_label[label])
            minimum_retry_coverage = max(
                2,
                int(np.ceil(len(query_frames_by_label[label]) * 0.15)),
            )
            articulated_prompt = _articulated_part_prompt(
                label,
                requested_label=requested_label,
                task_instruction=task_instruction,
            )
            simplified = articulated_prompt or _simplified_retry_prompt(
                label,
                requested_label=requested_label,
                task_instruction=task_instruction,
            )
            if (
                label.lower() not in retry_excluded
                and (
                    visible < minimum_retry_coverage
                    or articulated_prompt is not None
                )
                and simplified is not None
                and simplified.lower() != label.lower()
            ):
                retry_labels.append((label, simplified))
                if articulated_prompt is not None:
                    articulated_retry_prompts[label] = articulated_prompt
    if retry_labels:
        # Query a shared head noun only once per frame. Previously labels such
        # as ``green fork`` and ``red fork`` each issued the same ``fork``
        # request, then independently adopted the highest-scoring mask. That
        # copied one physical object into several semantic identities.
        prompt_groups: Dict[str, List[str]] = {}
        for label, prompt in retry_labels:
            prompt_groups.setdefault(prompt, []).append(label)
        retry_prompts = list(prompt_groups)
        retry_request_meta = [
            (frame_idx, prompt)
            for frame_idx in range(n_frames)
            for prompt in retry_prompts
            if any(
                frame_idx in query_frame_sets_by_label[label]
                for label in prompt_groups[prompt]
            )
        ]
        retry_requests = [
            {
                "image": images[frame_idx],
                "text_prompt": build_grounding_prompt((prompt,)),
                "box_threshold": box_threshold,
                "text_threshold": text_threshold,
                "max_detections": max(
                    max_candidates_per_label, len(prompt_groups[prompt]),
                ),
                "group_key": frame_idx,
            }
            for frame_idx, prompt in retry_request_meta
        ]
        retry_started = time.perf_counter()
        retry_results = execute_queries(retry_requests)
        retry_elapsed = time.perf_counter() - retry_started
        retried_by_label: Dict[str, List[List[Dict[str, Any]]]] = {
            label: [[] for _ in range(n_frames)]
            for label, _prompt in retry_labels
        }
        for (frame_idx, prompt), result in zip(
            retry_request_meta, retry_results,
        ):
            grouped_labels = [
                label for label in prompt_groups[prompt]
                if frame_idx in query_frame_sets_by_label[label]
            ]
            shared_candidates = select_instance_detections(
                result or {}, query_label=prompt,
                min_mask_area=min_mask_area,
            )[:max(
                1, int(max_candidates_per_label), len(grouped_labels),
            )]
            if not shared_candidates:
                continue
            candidate_colors = np.asarray([
                    [
                        _rgb_color_consistency(
                            np.asarray(images[frame_idx], dtype=np.uint8),
                            np.asarray(candidate["mask"], dtype=bool),
                            label,
                        )
                        for candidate in shared_candidates
                    ]
                    for label in grouped_labels
            ], dtype=np.float64)
            label_has_color = [
                    bool(set(_semantic_tokens(label)) & _RECOVERY_COLOR_TOKENS)
                    for label in grouped_labels
            ]
            if len(grouped_labels) == 1:
                label = grouped_labels[0]
                ranked = list(range(len(shared_candidates)))
                if label_has_color[0]:
                    ranked.sort(
                            key=lambda index: (
                                float(candidate_colors[0, index]),
                                float(shared_candidates[index]["score"]),
                            ),
                            reverse=True,
                    )
                    ranked = [
                            index for index in ranked
                            if float(candidate_colors[0, index]) >= 0.08
                    ]
                retried_by_label[label][frame_idx] = [
                    {**shared_candidates[index], "label": label}
                    for index in ranked[:max(1, int(max_candidates_per_label))]
                ]
                continue

                # A generic prompt cannot distinguish non-colour modifiers
                # such as ``hollow`` versus ``tall``. Those labels stay
                # unresolved instead of cloning one mask into both identities.
            coloured_rows = [
                row for row, has_color in enumerate(label_has_color)
                if has_color
            ]
            if not coloured_rows:
                continue
            utility = np.asarray([
                    [
                        0.85 * candidate_colors[row, column]
                        + 0.15 * float(shared_candidates[column]["score"])
                        for column in range(len(shared_candidates))
                    ]
                    for row in coloured_rows
            ], dtype=np.float64)
            if linear_sum_assignment is None:
                assignments = []
                used_rows, used_columns = set(), set()
                for flat_index in np.argsort(utility, axis=None)[::-1]:
                    row, column = np.unravel_index(
                            flat_index, utility.shape,
                    )
                    if row in used_rows or column in used_columns:
                        continue
                    assignments.append((row, column))
                    used_rows.add(row)
                    used_columns.add(column)
            else:
                rows, columns = linear_sum_assignment(-utility)
                assignments = list(zip(rows.tolist(), columns.tolist()))
            for local_row, column in assignments:
                label_row = coloured_rows[local_row]
                if float(candidate_colors[label_row, column]) < 0.08:
                    continue
                label = grouped_labels[label_row]
                retried_by_label[label][frame_idx] = [{
                    **shared_candidates[column], "label": label,
                }]

        for label, prompt in retry_labels:
            retried = retried_by_label[label]
            original_coverage = sum(
                bool(value) for value in candidates_by_label[label]
            )
            if label in articulated_retry_prompts:
                merged = [
                    _merge_articulated_part_candidates(
                        original,
                        retry,
                        label=label,
                        task_instruction=task_instruction,
                    )
                    for original, retry in zip(
                        candidates_by_label[label], retried,
                    )
                ]
            else:
                merged = [
                    original if original else retry
                    for original, retry in zip(
                        candidates_by_label[label], retried,
                    )
                ]
            retry_coverage = sum(bool(value) for value in merged)
            articulated_part_frames = sum(
                any(
                    candidate.get("sam31_prompt_role")
                    == "articulated_part"
                    for candidate in frame_candidates
                )
                for frame_candidates in merged
            )
            if (
                retry_coverage > original_coverage
                or articulated_part_frames > 0
            ):
                candidates_by_label[label] = merged
                retry_identity_flags[label] = [
                    "sam31_simplified_prompt_retry",
                    *(
                        ["sam31_articulated_part_prompt"]
                        if articulated_part_frames > 0 else []
                    ),
                    *(
                        ["sam31_shared_prompt_color_assignment"]
                        if len(prompt_groups[prompt]) > 1 else []
                    ),
                ]
                logger.info(
                    "  SAM3.1 prompt retry %r -> %r improved coverage "
                    "%d/%d -> %d/%d",
                    label, prompt,
                    original_coverage, n_frames,
                    retry_coverage, n_frames,
                )
                if articulated_part_frames:
                    logger.info(
                        "  SAM3.1 articulated part prompt %r -> %r bound "
                        "%d/%d frames",
                        label, prompt, articulated_part_frames, n_frames,
                    )
        logger.info(
            "  SAM3.1 simplified-prompt retries: %d shared queries in %.3fs",
            len(retry_requests), retry_elapsed,
        )

    height, width = np.asarray(images[0]).shape[:2]
    image_diagonal = float(np.hypot(width, height))
    all_tracklets: List[_InstanceTracklet] = []
    for label in labels:
        tracklets: List[_InstanceTracklet] = []
        for frame_idx, candidates in enumerate(candidates_by_label[label]):
            eligible_indices = [
                index for index, tracklet in enumerate(tracklets)
                if _latest_track_observations(tracklet, frame_idx, limit=1)
            ]
            matched_candidates = set()
            if eligible_indices and candidates:
                similarity = np.zeros(
                    (len(eligible_indices), len(candidates)), dtype=np.float64,
                )
                diagnostics: Dict[Tuple[int, int], Dict[str, float]] = {}
                for row, tracklet_index in enumerate(eligible_indices):
                    for column, candidate in enumerate(candidates):
                        score, evidence = _per_frame_association_score(
                            tracklets[tracklet_index], candidate, frame_idx,
                            image_diagonal,
                        )
                        similarity[row, column] = score
                        diagnostics[(row, column)] = evidence
                if linear_sum_assignment is None:
                    assignments = []
                    used_rows, used_columns = set(), set()
                    for flat_index in np.argsort(similarity, axis=None)[::-1]:
                        row, column = np.unravel_index(
                            flat_index, similarity.shape,
                        )
                        if row in used_rows or column in used_columns:
                            continue
                        assignments.append((row, column))
                        used_rows.add(row)
                        used_columns.add(column)
                else:
                    rows, columns = linear_sum_assignment(1.0 - similarity)
                    assignments = list(zip(rows.tolist(), columns.tolist()))
                single_identity_case = (
                    len(eligible_indices) == 1 and len(candidates) == 1
                )
                articulated_part_case = bool(
                    label in articulated_retry_prompts
                    and len(candidates) == 1
                    and candidates[0].get("sam31_prompt_role")
                    in {
                        "articulated_part",
                        "articulated_exact_fallback",
                    }
                )
                for row, column in assignments:
                    evidence = diagnostics[(row, column)]
                    accepted = (
                        evidence["iou"] >= 0.03
                        or (
                            evidence["center_similarity"] >= 0.55
                            and evidence["area_similarity"] >= 0.25
                        )
                        or (
                            single_identity_case
                            and evidence["center_similarity"] >= 0.20
                            and evidence["area_similarity"] >= 0.12
                        )
                        or (
                            articulated_part_case
                            # The semantic sibling order has already bound
                            # this one direct part mask to the task target.
                            # A door rotating edge-on can have nearly zero IoU
                            # and a large apparent-area change between adjacent
                            # 3 Hz frames, while its centroid remains locally
                            # continuous.  This gate joins those observations
                            # without manufacturing any propagated pixels.
                            and evidence["center_similarity"] >= 0.05
                            and evidence["area_similarity"] >= 0.08
                        )
                    )
                    if not accepted:
                        continue
                    tracklet = tracklets[eligible_indices[row]]
                    candidate = candidates[column]
                    tracklet.masks[frame_idx] = np.asarray(
                        candidate["mask"]
                    ).astype(bool)
                    tracklet.scores[frame_idx] = float(candidate["score"])
                    if frame_idx in reference_set:
                        tracklet.reference_hits.add(frame_idx)
                        tracklet.reference_scores[frame_idx] = float(
                            candidate["score"]
                        )
                    matched_candidates.add(column)

            for candidate_index, candidate in enumerate(candidates):
                if candidate_index in matched_candidates:
                    continue
                if len(tracklets) >= max(1, int(max_tracklets_per_label)):
                    continue
                masks: List[Optional[np.ndarray]] = [None] * n_frames
                scores = [0.0] * n_frames
                masks[frame_idx] = np.asarray(candidate["mask"]).astype(bool)
                scores[frame_idx] = float(candidate["score"])
                is_reference = frame_idx in reference_set
                tracklets.append(_InstanceTracklet(
                    label=label,
                    reference_frame_idx=frame_idx,
                    reference_candidate_idx=candidate_index,
                    masks=masks,
                    scores=scores,
                    reference_hits={frame_idx} if is_reference else set(),
                    reference_scores=(
                        {frame_idx: float(candidate["score"])}
                        if is_reference else {}
                    ),
                    identity_flags=[
                        "sam31_every_frame_iou_centroid_association",
                        *(
                            ["sam31_sparse_static_context_direct"]
                            if len(query_frames_by_label[label]) < n_frames
                            else []
                        ),
                        *retry_identity_flags.get(label, ()),
                    ],
                    expected_observation_count=len(
                        query_frames_by_label[label]
                    ),
                ))

        tracklets = _merge_duplicate_every_frame_tracklets(tracklets)
        if label in articulated_retry_prompts:
            tracklets = [
                _suppress_isolated_articulated_area_outliers(tracklet)
                for tracklet in tracklets
            ]
        persistent_observations = max(
            3,
            int(np.ceil(len(query_frames_by_label[label]) * 0.25)),
        )
        persistent = [
            tracklet for tracklet in tracklets
            if (
                sum(_valid_mask(mask) for mask in tracklet.masks)
                >= persistent_observations
                or len(tracklet.reference_hits) >= 2
            )
        ]
        # If at least one persistent identity exists for this semantic label,
        # short one-reference proposals are usually transient subdivisions of
        # a support surface or robot-induced fragments. A label seen only
        # briefly still survives through the all-weak fallback below.
        requested_semantic = _requested_label_match(label, requested_label)
        if persistent and not requested_semantic:
            tracklets = persistent
        elif requested_semantic and tracklets:
            # Coverage is not an operated-object identity test.  A persistent
            # static same-class distractor must not erase a shorter track that
            # appears only while the gripper exposes or moves the true target.
            viable = [
                tracklet for tracklet in tracklets
                if (
                    sum(_valid_mask(mask) for mask in tracklet.masks) >= 2
                    or len(tracklet.reference_hits) >= 1
                )
            ]
            tracklets = viable or [max(tracklets, key=lambda item: item.quality)]
        elif tracklets:
            tracklets = [max(tracklets, key=lambda item: item.quality)]
        if label in articulated_retry_prompts and tracklets:
            tracklets = _stitch_disjoint_articulated_part_tracklets(
                tracklets,
            )
            tracklets = [
                _suppress_isolated_articulated_area_outliers(tracklet)
                for tracklet in tracklets
            ]
            if requested_semantic and len(tracklets) > 1:
                # The language contract names one articulated target.  A
                # fragment that fails direct-mask boundary continuity is an
                # ambiguous SAM proposal, not another scene-graph object.
                selected_tracklet = max(
                    tracklets,
                    key=lambda item: (
                        sum(_valid_mask(mask) for mask in item.masks),
                        item.quality,
                    ),
                )
                selected_tracklet.identity_flags.append(
                    "sam31_articulated_unmerged_fragment_quarantine",
                )
                selected_tracklet.identity_flags = sorted(set(
                    selected_tracklet.identity_flags
                ))
                tracklets = [selected_tracklet]
        instance_limit = (
            max(1, int(max_requested_instances))
            if requested_semantic else max(1, int(max_instances_per_label))
        )
        tracklets = sorted(
            tracklets, key=lambda item: item.quality, reverse=True,
        )[:instance_limit]
        all_tracklets.extend(tracklets)
        logger.info(
            "  Every-frame identity association %r: %d instances, "
            "coverage=%s",
            label,
            len(tracklets),
            [
                sum(_valid_mask(mask) for mask in tracklet.masks)
                for tracklet in tracklets
            ],
        )

    instances = _finalize_instances(all_tracklets, references)
    logger.info(
        "Every-frame SAM3.1 instance tracking: %d semantic queries -> "
        "%d persistent instances",
        len(labels), len(instances),
    )
    sparse_context = any(
        len(frame_indices) < n_frames
        for frame_indices in query_frames_by_label.values()
    )
    return instances, (
        "sam31_target_every_frame_static_context_sampled"
        if sparse_context else "sam31_every_frame_iou_centroid"
    )


_RECOVERY_COLOR_TOKENS = {
    "black", "blue", "brown", "copper", "gray", "green", "grey", "orange",
    "pink", "purple", "red", "silver", "white", "yellow",
}
_AGGREGATE_TARGET_HINTS = {
    "pellet", "pellets", "bead", "beads", "bean", "beans", "pieces",
    "granules", "pile", "piles",
}
_AGGREGATE_ACTION_HINTS = (
    "sweep", "push", "gather", "spread", "move", "scatter",
)
_TRANSLATION_ACTION_HINTS = (
    "carry", "insert", "lift", "move", "pick", "place", "put",
    "remove", "take", "transfer",
)
_REFERENCE_RELATION_HINTS = {
    "around", "from", "in", "inside", "into", "off", "on", "onto",
    "out", "over", "to", "under",
}
_MIN_DIRECT_TRANSLATION_DIAGONAL_RATIO = 0.025
_MIN_SAME_LABEL_TRANSLATION_MARGIN = 0.025
_STRUCTURAL_RECOVERY_HINTS = (
    "table", "surface", "counter", "countertop", "floor", "wall",
)
_RECOVERY_SYNONYMS = {
    "spatula": ("turner",),
    "pan": ("frying pan", "skillet"),
    "pot": ("cooking pot",),
    "cup": ("mug",),
    "soap": ("bar of soap",),
    "broccoli": ("broccoli floret",),
    "pear": ("pear fruit",),
    # The movable chrome outlet on a kitchen fixture is labelled ``spout``
    # in reviewed DROID object lists, while SAM3.1 reliably grounds the same
    # pixels as ``faucet``.  This alias is used only by bounded target
    # recovery and must still satisfy EEF contact, motion and robot-collision
    # gates before it can acquire the canonical spout identity.
    "spout": ("faucet", "tap spout"),
    # Small striped wallets/card cases are frequently described as a generic
    # rectangular ``case`` in reviewed DROID object lists.  SAM's visual
    # vocabulary grounds the literal appearance more reliably.  These
    # aliases are still confined to bounded operated-target recovery and must
    # pass the existing colour/contact/motion/collision/metric gates.
    "case": ("striped wallet", "card case", "wallet"),
    "pellets": ("small pellets", "granules"),
    "pellet": ("small pellets", "granules"),
}
_RECOVERY_EQUIVALENT_HEAD_FAMILIES = (
    # Bridge annotations use ``pan`` and ``pot`` inconsistently for the same
    # handled metal vessel.  This family is deliberately narrow: geometric
    # modifiers such as ``hollow``/``tall`` are never aliases.
    {"pan", "pot", "skillet"},
)
_RECOVERY_HANDLE_HINTS = {
    "brush", "fork", "knife", "rod", "spatula", "spoon", "stick",
    "screwdriver", "tool", "utensil",
}
_LOW_VALUE_SIMPLIFIED_HEADS = {
    # Exact phrases are still queried on every frame.  These heads merely
    # suppress a second, weaker request such as ``drawer unit -> unit`` or
    # ``dark gray table -> table``.  Required instruction references have a
    # separate bounded recovery pass, so skipping a generic background retry
    # does not weaken the formal contract.
    "cabinet", "cable", "chair", "counter", "countertop", "floor",
    "refrigerator", "surface", "table", "unit", "wall",
}

_ARTICULATED_PART_ACTIONS = {
    "close", "closing", "open", "opening", "pull", "pulling",
    "push", "pushing", "shut", "slide", "sliding",
}


def _semantic_tokens(value: Optional[str]) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", str(value or "").lower())
    return [token[:-1] if len(token) > 3 and token.endswith("s") else token
            for token in tokens]


def _requested_label_match(label: str, requested: Optional[str]) -> bool:
    requested_tokens = set(_semantic_tokens(requested))
    label_tokens = set(_semantic_tokens(label))
    if not requested_tokens or not label_tokens:
        return False
    requested_colors = requested_tokens & _RECOVERY_COLOR_TOKENS
    label_colors = label_tokens & _RECOVERY_COLOR_TOKENS
    if requested_colors and label_colors and requested_colors != label_colors:
        return False
    return bool(
        requested_tokens == label_tokens
        or requested_tokens.issubset(label_tokens)
        or label_tokens.issubset(requested_tokens)
    )


def _recovery_semantic_alias_compatible(
    requested_label: str,
    candidate_label: str,
) -> bool:
    """Return true only for a controlled, colour-compatible category alias."""
    requested_tokens = set(_semantic_tokens(requested_label))
    candidate_tokens = set(_semantic_tokens(candidate_label))
    if not requested_tokens or not candidate_tokens:
        return False
    requested_colours = requested_tokens & _RECOVERY_COLOR_TOKENS
    candidate_colours = candidate_tokens & _RECOVERY_COLOR_TOKENS
    if (
        requested_colours
        and candidate_colours
        and requested_colours.isdisjoint(candidate_colours)
    ):
        return False
    return any(
        bool(requested_tokens & family)
        and bool(candidate_tokens & family)
        for family in _RECOVERY_EQUIVALENT_HEAD_FAMILIES
    )


def _merge_verified_target_alias(
    target: TrackedObjectInstance,
    alias: TrackedObjectInstance,
    requested_label: str,
    diagnostics: Mapping[str, Any],
) -> TrackedObjectInstance:
    """Rename one proven continuous alias track without synthesising pixels."""
    alias_masks = alias.raw_masks or alias.masks
    alias_scores = list(alias.scores)
    frame_count = len(alias_masks)
    if len(alias_scores) < frame_count:
        alias_scores.extend([0.0] * (frame_count - len(alias_scores)))
    flags = set(getattr(target, "identity_flags", ()))
    flags.update(getattr(alias, "identity_flags", ()))
    flags.update({
        "target_recovery_direct_anchors",
        "task_verified_semantic_alias_merge",
    })
    return TrackedObjectInstance(
        instance_id=target.instance_id,
        label=str(requested_label),
        display_name=target.display_name,
        masks=[
            None if mask is None else np.asarray(mask, dtype=bool).copy()
            for mask in alias_masks
        ],
        scores=alias_scores[:frame_count],
        raw_masks=[
            None if mask is None else np.asarray(mask, dtype=bool).copy()
            for mask in alias_masks
        ],
        reference_frame_indices=tuple(sorted(set(
            tuple(getattr(target, "reference_frame_indices", ()))
            + tuple(getattr(alias, "reference_frame_indices", ()))
        ))),
        first_visible_frame=getattr(alias, "first_visible_frame", None),
        last_visible_frame=getattr(alias, "last_visible_frame", None),
        identity_confidence=max(
            0.55,
            min(
                float(getattr(alias, "identity_confidence", 0.0)),
                float(getattr(target, "semantic_confidence", 0.0)),
            ),
        ),
        semantic_confidence=max(
            0.55, float(getattr(target, "semantic_confidence", 0.0)),
        ),
        identity_flags=sorted(flags),
        display_index=getattr(target, "display_index", None),
        instance_kind=getattr(target, "instance_kind", "object"),
        recovery_diagnostics=dict(diagnostics),
    )


def _instruction_target_aliases(
    label: str,
    task_instruction: Optional[str],
) -> List[str]:
    """Extract narrow same-head aliases from the authoritative task text."""
    task_words = re.findall(
        r"[a-z0-9]+", str(task_instruction or "").strip().lower(),
    )
    label_tokens = _semantic_tokens(label)
    if not task_words or not label_tokens:
        return []
    head = label_tokens[-1]
    label_colors = set(label_tokens) & _RECOVERY_COLOR_TOKENS
    aliases: List[str] = []
    for index, raw_word in enumerate(task_words):
        word = raw_word[:-1] if len(raw_word) > 3 and raw_word.endswith("s") else raw_word
        if word != head:
            continue
        # Three modifiers preserve Fractal retail descriptions such as
        # ``green jalapeno chip bag``.  Action/preposition tokens are removed
        # below, so short instructions such as ``knock orange can over`` still
        # reduce to the clean visual phrase ``orange can``.
        prefix = task_words[max(0, index - 3):index]
        prefix = [
            token for token in prefix
            if token not in {
                "a", "an", "and", "close", "from", "grab", "into", "knock",
                "align", "lift", "move", "near", "of", "on", "open", "over", "pick",
                "place", "pull", "push", "put", "remove", "rotate", "slide", "sweep",
                "take", "the", "to", "turn", "with",
            }
        ]
        # A task can mention the same category twice with different visual
        # identities (``put the orange block on the green block``).  The
        # second noun phrase is a reference, never a retry alias for the
        # authoritative object-list target.  A colourless head prompt remains
        # available later and is independently colour-filtered per mask.
        phrase_colors = set(prefix) & _RECOVERY_COLOR_TOKENS
        if (
            label_colors
            and phrase_colors
            and label_colors.isdisjoint(phrase_colors)
        ):
            continue
        aliases.append(" ".join([*prefix, raw_word]).strip())
    # RT-1 product names often replace the visual category entirely.
    if "rxbar" in task_words:
        aliases.extend([
            "rxbar chocolate" if "chocolate" in task_words else "rxbar",
            "protein bar",
        ])
    if "7up" in task_words:
        aliases.append("7up can")
    if "coke" in task_words:
        aliases.append("coke can")
    return list(dict.fromkeys(alias for alias in aliases if alias))


def _target_recovery_aliases(
    label: str,
    task_instruction: Optional[str] = None,
) -> List[str]:
    words = re.findall(r"[a-z0-9]+", str(label).strip().lower())
    if not words:
        return []
    colors = [word for word in words if word in _RECOVERY_COLOR_TOKENS]
    head = words[-1]
    aliases = [" ".join(words)]
    tokens = set(_semantic_tokens(label))
    if "baseball" in tokens and "cap" in tokens:
        # The same DROID cap is often grounded as ``cap`` before grasp but as
        # ``hat`` after it has been rotated and placed.  Keep the visual
        # synonym ahead of the generic instruction-derived ``cap`` retry so
        # both endpoint appearances are queried.  These masks still pass the
        # normal colour, contact, motion, collision, and temporal gates before
        # they can bind to the reviewed target identity.
        visual_modifier = colors[0] if colors else (
            "dark" if "dark" in words else None
        )
        aliases.extend([
            f"{visual_modifier} baseball hat"
            if visual_modifier else "baseball hat",
            "baseball hat",
            f"{visual_modifier} hat" if visual_modifier else "hat",
        ])
    if head == "can" and "copper" in colors:
        # SAM3.1 commonly interprets ``copper can`` as a material/category
        # phrase, while the literal colour wording grounds the same orange-
        # brown beverage can in small DROID crops.
        aliases.extend(["copper colored can", "orange copper can"])
    # The episode instruction is authoritative for product aliases (for
    # example object-list ``shiny aluminum can`` versus task ``orange can``),
    # so it precedes generic category fallbacks in the four-prompt budget.
    aliases.extend(_instruction_target_aliases(label, task_instruction))
    semantic_words = _semantic_tokens(label)
    singular_head = semantic_words[-1] if semantic_words else head
    # A collection is intentionally represented by one aggregate node.  Its
    # plural visual head (``pellets``, ``beads``, ...) is a materially better
    # SAM prompt than the artificial singular introduced for semantic
    # matching, and must remain inside the two-prompt aggregate budget.
    if head in _AGGREGATE_TARGET_HINTS:
        aliases.append(head)
    if singular_head != head:
        aliases.extend([
            " ".join([*words[:-1], singular_head]),
            singular_head,
        ])

    if "drawer" in tokens:
        # A closed drawer is usually grounded as its front panel, while an
        # opened small drawer is often grounded by SAM3.1 as a coloured box.
        # Keep both visual states inside the four-prompt production budget.
        # Put them ahead of the instruction-derived generic ``drawer`` alias;
        # otherwise that alias consumes the budget before the post-action
        # state is queried.
        aliases = [
            aliases[0],
            f"{colors[0]} drawer front" if colors else "drawer front",
            "drawer front",
            *([f"{colors[0]} box"] if colors else []),
            *aliases[1:],
        ]
    elif "lever" in tokens:
        aliases.extend([
            "toaster switch" if "toaster" in tokens else "switch lever",
            "switch",
            "lever handle",
        ])
    elif "switch" in tokens:
        aliases.extend([
            f"{colors[0]} switch" if colors else "switch",
            "switch button",
        ])
    elif "screwdriver" in tokens:
        aliases.extend([
            f"{colors[0]} handled tool" if colors else "handled screwdriver",
            f"{colors[0]} tool" if colors else "screwdriver tool",
            "screwdriver handle",
        ])
    elif "wrapper" in tokens:
        aliases.extend([
            "clear plastic wrapper" if "clear" in tokens else "plastic wrapper",
            "plastic sheet",
            "clear plastic sheet" if "clear" in tokens else "thin plastic",
        ])
    elif "towel" in tokens:
        aliases.extend([
            f"{colors[0]} cloth" if colors else "cloth",
            "striped cloth" if "striped" in tokens else "fabric cloth",
            "fabric towel",
        ])
    elif "pen" in tokens:
        aliases.extend([
            f"{colors[0]} marker" if colors else "marker pen",
            "pen marker",
        ])
    elif "marker" in tokens:
        aliases.extend([
            f"{colors[0]} pen" if colors else "marker pen",
            "felt tip pen",
        ])

    # Fractal contains retail product names that are poor open-vocabulary
    # prompts (``rxbar chocolate``) and plural/category variants that SAM3.1
    # recognises inconsistently.  These aliases are deliberately narrow.  They
    # never create another graph node: masks are relabelled to the canonical
    # upstream target only after the existing colour, contact, motion,
    # collision, and temporal-margin gates pass.
    if "rxbar" in tokens:
        # SAM3.1's text encoder did not ground the retail/product terms on
        # Fractal ep0, while the visually literal packaging phrase produced
        # repeatable high-confidence masks at the pre/post manipulation poses.
        aliases.extend([
            "black snack package", "protein bar", "snack bar",
            "chocolate bar",
        ])
    elif "protein" in tokens and "bar" in tokens:
        aliases.extend([
            f"{colors[0]} protein bar" if colors else "protein bar",
            "protein bar",
            "snack bar",
        ])
    elif "chip" in tokens and "bag" in tokens:
        aliases.extend([
            f"{colors[0]} food package" if colors else "food package",
            f"{colors[0]} object" if colors else "packaged food object",
            f"{colors[0]} snack bag" if colors else "snack bag",
            "chip bag",
            "snack bag",
        ])
    elif "sponge" in tokens:
        aliases.extend([
            f"{colors[0]} cleaning pad" if colors else "cleaning pad",
            f"{colors[0]} foam sponge" if colors else "foam sponge",
            f"{colors[0]} cleaning sponge" if colors else "cleaning sponge",
            "cleaning sponge",
            "sponge",
        ])
    elif "banana" in tokens:
        aliases.extend([
            f"{colors[0]} banana" if colors else "banana",
            "banana",
            "fruit",
        ])
    elif "can" in tokens:
        aliases.extend([
            f"{colors[0]} can" if colors else "drink can",
            "beverage can",
            "can",
        ])
    elif "bottle" in tokens:
        aliases.extend([
            f"{colors[0]} bottle" if colors else "water bottle",
            "water bottle",
            "bottle",
        ])
    if colors:
        aliases.append(f"{colors[0]} {head}")
    aliases.append(head)
    for word in reversed(words):
        for synonym in _RECOVERY_SYNONYMS.get(word, ()):
            aliases.append(f"{colors[0]} {synonym}" if colors else synonym)
    # SAM3.1 often recognises only the visible coloured handle while the
    # semantic head is inside the gripper.  These generic aliases are used
    # only inside the bounded target ROI and still have to pass colour,
    # interaction, temporal-margin, robot-overlap, and collision gates.
    if colors:
        aliases.append(f"{colors[0]} object")
        if head in _RECOVERY_HANDLE_HINTS:
            aliases.append(f"{colors[0]} handle")
    return list(dict.fromkeys(alias for alias in aliases if alias))[:4]


def _simplified_retry_prompt(
    label: str,
    *,
    requested_label: Optional[str] = None,
    task_instruction: Optional[str] = None,
) -> Optional[str]:
    """Choose one useful retry prompt without issuing generic background work."""
    words = re.findall(r"[a-z0-9]+", str(label).strip().lower())
    if not words:
        return None
    is_requested = _requested_label_match(label, requested_label)
    if words[-1] in _LOW_VALUE_SIMPLIFIED_HEADS and not is_requested:
        return None
    aliases = _target_recovery_aliases(
        label,
        task_instruction if is_requested else None,
    )
    exact = " ".join(words)
    return next((alias for alias in aliases if alias != exact), None)


def _articulated_part_prompt(
    label: str,
    *,
    requested_label: Optional[str],
    task_instruction: Optional[str],
) -> Optional[str]:
    """Return a stable visual-part prompt for an explicit joint target.

    Fractal names an articulated *stateful object* (``middle drawer`` or
    ``right fridge door``), while SAM3.1 alternates between the moving front,
    the exposed drawer interior, and the complete cabinet.  A part prompt
    gives a substantially more stable metric surface.  It is only enabled for
    the requested open/close target; using ``drawer front`` for every static
    drawer would duplicate the cabinet scene graph and waste inference.
    """
    if not _requested_label_match(label, requested_label):
        return None
    label_tokens = set(_semantic_tokens(label))
    task_tokens = set(_semantic_tokens(task_instruction))
    if not label_tokens or not task_tokens & _ARTICULATED_PART_ACTIONS:
        return None
    if "drawer" in label_tokens:
        return "drawer front"
    if "door" in label_tokens and label_tokens & {"fridge", "refrigerator"}:
        # The transparent panel is the rigid moving part and remains visually
        # separable from the stationary refrigerator body at both endpoints.
        return "glass door"
    return None


def _candidate_axis_center(candidate: Mapping[str, Any], axis: int) -> float:
    center = _mask_center_uv(candidate.get("mask"))
    return float(center[axis]) if center is not None else float("inf")


def _select_articulated_part_candidate(
    original: Sequence[Mapping[str, Any]],
    part_candidates: Sequence[Mapping[str, Any]],
    *,
    label: str,
    task_instruction: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Bind a generic part proposal to the named drawer/door instance.

    Ordinals are authoritative when SAM returns the complete sibling set.
    Otherwise an exact-prompt mask localizes the part by containment/IoU.  The
    final extreme-position fallback is deliberately limited to left/right and
    top/bottom; two visible drawer fronts cannot identify ``middle`` safely.
    """
    candidates = [
        {**candidate, "label": str(label),
         "sam31_prompt_role": "articulated_part"}
        for candidate in part_candidates
        if _valid_mask(candidate.get("mask"))
    ]
    if not candidates:
        return None
    tokens = set(_semantic_tokens(label))
    task_tokens = set(_semantic_tokens(task_instruction))
    # The Fractal object list intentionally uses a visual alias such as
    # ``glass fridge door``.  Preserve that phrase for SAM, but recover the
    # authoritative side/ordinal from ``open right fridge door`` when binding
    # a generic part proposal.  Only open/close-style tasks reach this helper,
    # so reference drawers in pick/place instructions cannot leak into the
    # operated-object identity.
    binding_tokens = tokens | task_tokens
    ordinal = next((
        value for value in ("top", "middle", "bottom", "left", "right")
        if value in binding_tokens
    ), None)
    # Drawers are usually stacked vertically, but DROID also contains explicit
    # "drawer on the left/right" tasks.  In that case the instruction fixes a
    # horizontal sibling ordering.  Treating every drawer as vertical both
    # selects the wrong axis and used to index the top/middle/bottom map with
    # ``left`` or ``right``.
    vertical = "drawer" in tokens and ordinal not in {"left", "right"}
    axis = 1 if vertical else 0
    ordered = sorted(
        candidates,
        key=lambda candidate: _candidate_axis_center(candidate, axis),
    )

    # First use the exact semantic prompt as a localizer.  This matters when an
    # operated door becomes edge-on or partly leaves the image: ``glass door``
    # may still return two large refrigerator openings, while ``left fridge
    # door`` retains the narrow true edge.  For a visual alias that omitted the
    # task ordinal, select the named exact sibling before measuring overlap.
    exact_candidates = [
        dict(candidate) for candidate in original
        if _valid_mask(candidate.get("mask"))
    ]
    label_ordinal = next((
        value for value in ("top", "middle", "bottom", "left", "right")
        if value in tokens
    ), None)
    exact_localizers = exact_candidates
    if exact_candidates and ordinal is not None:
        exact_ordered = sorted(
            exact_candidates,
            key=lambda candidate: _candidate_axis_center(candidate, axis),
        )
        if vertical and len(exact_ordered) >= 3:
            exact_localizers = [{
                "top": exact_ordered[0],
                "middle": exact_ordered[len(exact_ordered) // 2],
                "bottom": exact_ordered[-1],
            }[ordinal]]
        elif not vertical and len(exact_ordered) >= 2:
            exact_localizers = [
                exact_ordered[0] if ordinal == "left" else exact_ordered[-1]
            ]
        elif len(exact_ordered) == 1:
            exact_localizers = exact_ordered
    overlaps = [
        max((
            _mask_duplicate_similarity(
                candidate.get("mask"), exact.get("mask"),
            )
            for exact in exact_localizers
        ), default=0.0)
        for candidate in candidates
    ]
    best = max(
        range(len(candidates)),
        key=lambda index: (
            overlaps[index], float(candidates[index].get("score", 0.0)),
        ),
    )
    ordered_overlaps = sorted(overlaps, reverse=True)
    overlap_is_unique = (
        len(ordered_overlaps) == 1
        or ordered_overlaps[0] - ordered_overlaps[1] >= 0.08
    )
    if overlaps[best] >= 0.45 and overlap_is_unique:
        return candidates[best]
    if overlaps[best] >= 0.45 and not overlap_is_unique:
        # A whole-cabinet exact mask can contain every front equally.  In that
        # specific tied-localizer case the complete sibling ordering is the
        # discriminative evidence.
        if vertical and len(ordered) >= 3 and ordinal in {
            "top", "middle", "bottom",
        }:
            return {
                "top": ordered[0],
                "middle": ordered[len(ordered) // 2],
                "bottom": ordered[-1],
            }[ordinal]
        if not vertical and len(ordered) >= 2 and ordinal in {"left", "right"}:
            return ordered[0] if ordinal == "left" else ordered[-1]

    # When the exact prompt itself contains the ordinal, a non-overlapping part
    # mask is not an improvement.  Returning ``None`` makes the caller retain
    # that exact direct mask instead of switching to a sibling/opening.
    if label_ordinal is not None and exact_candidates:
        return None

    # A complete sibling set makes the semantic order observable without
    # relying on detector confidence (which often favours the largest part).
    if vertical and len(ordered) >= 3 and ordinal in {"top", "middle", "bottom"}:
        return {
            "top": ordered[0],
            "middle": ordered[len(ordered) // 2],
            "bottom": ordered[-1],
        }[ordinal]
    if not vertical and len(ordered) >= 2 and ordinal in {"left", "right"}:
        return ordered[0] if ordinal == "left" else ordered[-1]
    if vertical and ordinal in {"top", "bottom"}:
        # Drawer fronts keep a fixed vertical order even when SAM detects only
        # part of the stack.  The extreme remains identifiable; unlike a door
        # that has left the image, it cannot be replaced by a refrigerator
        # opening on the other side of the scene.
        return ordered[0] if ordinal == "top" else ordered[-1]
    # One generic proposal cannot establish a named sibling when the exact
    # prompt is empty.  Treat it as missing rather than inventing identity.
    if ordinal is not None:
        return None
    if len(candidates) == 1:
        return candidates[0]
    return None


def _merge_articulated_part_candidates(
    original: Sequence[Mapping[str, Any]],
    part_candidates: Sequence[Mapping[str, Any]],
    *,
    label: str,
    task_instruction: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return the single part mask bound to the named articulated target.

    Exact-prompt proposals have already served as localization evidence inside
    ``_select_articulated_part_candidate``.  Retaining a non-overlapping exact
    proposal here recreates the sibling door/whole-cabinet ambiguity that the
    part binding is meant to resolve.
    """
    selected = _select_articulated_part_candidate(
        original,
        part_candidates,
        label=label,
        task_instruction=task_instruction,
    )
    if selected is None:
        exact = [
            {**candidate, "label": str(label),
             "sam31_prompt_role": "articulated_exact_fallback"}
            for candidate in original
            if _valid_mask(candidate.get("mask"))
        ]
        if not exact:
            return []
        binding_tokens = set(_semantic_tokens(label)) | set(
            _semantic_tokens(task_instruction)
        )
        ordinal = next((
            value for value in ("top", "middle", "bottom", "left", "right")
            if value in binding_tokens
        ), None)
        vertical = "drawer" in binding_tokens
        ordered = sorted(
            exact,
            key=lambda candidate: _candidate_axis_center(
                candidate, 1 if vertical else 0,
            ),
        )
        if vertical and len(ordered) >= 3 and ordinal in {
            "top", "middle", "bottom",
        }:
            return [{
                "top": ordered[0],
                "middle": ordered[len(ordered) // 2],
                "bottom": ordered[-1],
            }[ordinal]]
        if not vertical and len(ordered) >= 2 and ordinal in {"left", "right"}:
            return [ordered[0] if ordinal == "left" else ordered[-1]]
        return [max(exact, key=lambda candidate: float(
            candidate.get("score", 0.0)
        ))]
    return [selected]


def _mask_center_uv(mask: Any) -> Optional[np.ndarray]:
    if not _valid_mask(mask):
        return None
    rows, columns = np.where(np.asarray(mask, dtype=bool))
    if not len(rows):
        return None
    return np.asarray(
        [float(np.median(columns)), float(np.median(rows))], dtype=np.float64,
    )


def _mask_bbox_xyxy(mask: Any) -> Optional[np.ndarray]:
    if not _valid_mask(mask):
        return None
    rows, columns = np.where(np.asarray(mask, dtype=bool))
    return np.asarray(
        [columns.min(), rows.min(), columns.max() + 1, rows.max() + 1],
        dtype=np.float64,
    )


def _square_recovery_crop(
    center: Sequence[float],
    desired_side: float,
    width: int,
    height: int,
    *,
    minimum_side: float = 96.0,
) -> Tuple[int, int, int, int]:
    minimum = min(float(minimum_side), float(min(width, height)))
    maximum = min(192.0, float(max(width, height)))
    side = int(round(np.clip(desired_side, minimum, maximum)))
    side = max(8, min(side, width, height))
    cx, cy = float(center[0]), float(center[1])
    x1 = int(round(cx - side / 2.0))
    y1 = int(round(cy - side / 2.0))
    x1 = int(np.clip(x1, 0, max(width - side, 0)))
    y1 = int(np.clip(y1, 0, max(height - side, 0)))
    return x1, y1, x1 + side, y1 + side


def _stationary_contact_dwell_frames(
    centers: Sequence[Optional[np.ndarray]],
    *,
    image_diagonal: float,
    maximum_frames: int = 8,
) -> List[int]:
    """Select a late, approached EEF dwell for tiny articulated controls.

    A push does not provide a gripper-close interval.  On DROID the useful
    evidence is instead the several-second TCP dwell while the button/switch
    is contacted.  This routine only schedules fixed-camera SAM crops: it
    cannot create a mask, an identity, or geometry.  Requiring both a long
    low-speed run and a substantial approach from the episode start prevents
    an idle arm from turning arbitrary static detections into targets.
    """
    count = len(centers)
    if count < 6 or maximum_frames < 1:
        return []
    points = np.full((count, 2), np.nan, dtype=np.float64)
    for index, center in enumerate(centers):
        if center is None:
            continue
        value = np.asarray(center, dtype=np.float64).reshape(-1)
        if value.size >= 2 and np.isfinite(value[:2]).all():
            points[index] = value[:2]
    valid_steps = np.isfinite(points[:-1]).all(axis=1) & np.isfinite(
        points[1:]
    ).all(axis=1)
    steps = np.full(count - 1, np.nan, dtype=np.float64)
    steps[valid_steps] = np.linalg.norm(
        points[1:][valid_steps] - points[:-1][valid_steps], axis=1,
    )
    finite_steps = steps[np.isfinite(steps)]
    if finite_steps.size < 4:
        return []
    smoothed = np.full_like(steps, np.nan)
    for index in range(len(steps)):
        window = steps[max(0, index - 1):min(len(steps), index + 2)]
        window = window[np.isfinite(window)]
        if window.size:
            smoothed[index] = float(np.median(window))
    speed_threshold = max(
        1.25,
        min(3.0, float(np.percentile(finite_steps, 35.0))),
    )
    slow = np.zeros(count, dtype=bool)
    finite_smoothed = np.isfinite(smoothed)
    slow[:-1] = finite_smoothed & (smoothed <= speed_threshold)
    slow[-1] = bool(slow[-2] and np.isfinite(points[-1]).all())

    runs: List[Tuple[int, int]] = []
    start = None
    for index, value in enumerate([*slow.tolist(), False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index - 1))
            start = None
    minimum_run = max(5, int(math.ceil(0.08 * count)))
    initial = points[:min(8, count)]
    initial = initial[np.isfinite(initial).all(axis=1)]
    if initial.size == 0:
        return []
    initial_center = np.median(initial, axis=0)
    diagonal = max(float(image_diagonal), 1.0)
    eligible = []
    for start, stop in runs:
        run_points = points[start:stop + 1]
        run_points = run_points[np.isfinite(run_points).all(axis=1)]
        if len(run_points) < minimum_run:
            continue
        approach = float(np.linalg.norm(
            np.median(run_points, axis=0) - initial_center,
        )) / diagonal
        if approach < 0.04:
            continue
        eligible.append((stop - start + 1, approach, start, stop))
    if not eligible:
        return []
    _, _, start, stop = max(eligible)
    budget = min(max(1, int(maximum_frames)), stop - start + 1)
    return list(dict.fromkeys(
        int(round(value)) for value in np.linspace(start, stop, budget)
    ))


def _rgb_color_consistency(image: np.ndarray, mask: np.ndarray, label: str) -> float:
    colors = set(_semantic_tokens(label)) & _RECOVERY_COLOR_TOKENS
    if not colors or not _valid_mask(mask):
        return 1.0
    image_rgb = np.asarray(image, dtype=np.uint8)
    rgb = image_rgb[np.asarray(mask, dtype=bool)]
    if not len(rgb):
        return 0.0

    def score_pixels(pixel_rgb: np.ndarray) -> float:
        hsv = cv2.cvtColor(
            np.asarray(pixel_rgb, dtype=np.uint8).reshape(-1, 1, 3),
            cv2.COLOR_RGB2HSV,
        ).reshape(-1, 3)
        hue = hsv[:, 0].astype(np.float64)
        saturation = hsv[:, 1].astype(np.float64) / 255.0
        value = hsv[:, 2].astype(np.float64) / 255.0
        tests = {
            "black": value <= 0.30,
            "white": (saturation <= 0.28) & (value >= 0.62),
            "gray": (saturation <= 0.30) & (value > 0.22) & (value < 0.82),
            "grey": (saturation <= 0.30) & (value > 0.22) & (value < 0.82),
            "silver": (saturation <= 0.32) & (value >= 0.42),
            "red": ((hue <= 12) | (hue >= 170)) & (saturation >= 0.28),
            "orange": (hue >= 5) & (hue <= 24) & (saturation >= 0.30),
            "yellow": (hue >= 18) & (hue <= 38) & (saturation >= 0.25),
            "green": (hue >= 35) & (hue <= 90) & (saturation >= 0.22),
            "blue": (hue >= 88) & (hue <= 135) & (saturation >= 0.22),
            "purple": (hue >= 125) & (hue <= 165) & (saturation >= 0.20),
            "pink": ((hue >= 160) | (hue <= 8)) & (saturation >= 0.15),
            "brown": (
                (hue >= 4) & (hue <= 25) & (saturation >= 0.22)
                & (value <= 0.72)
            ),
            "copper": (
                (hue >= 3) & (hue <= 25) & (saturation >= 0.22)
                & (value >= 0.24) & (value <= 0.90)
            ),
        }
        fractions = [
            float(np.mean(tests[color])) for color in colors
            if color in tests
        ]
        return max(fractions, default=1.0)

    raw_score = score_pixels(rgb)
    # Fractal's Google-robot camera is strongly tungsten-tinted: a visually
    # yellow sponge has raw HSV hue ~=15 and a green packet can appear brown.
    # Estimate a conservative scene illuminant from the per-channel 90th
    # percentile and score both raw and compensated colours.  Reject the
    # correction when the image has no usable neutral support (for example a
    # synthetic all-orange frame); this preserves the wrong-colour guard.
    illuminant = np.percentile(
        image_rgb.reshape(-1, 3).astype(np.float64), 90.0, axis=0,
    )
    if (
        np.isfinite(illuminant).all()
        and float(np.min(illuminant)) >= 32.0
        and float(np.max(illuminant) / np.min(illuminant)) <= 2.5
    ):
        neutral = float(np.exp(np.mean(np.log(illuminant))))
        gains = np.clip(neutral / illuminant, 0.60, 1.80)
        compensated = np.clip(
            rgb.astype(np.float64) * gains[None, :], 0.0, 255.0,
        ).astype(np.uint8)
        return max(raw_score, score_pixels(compensated))
    return raw_score


def _tiny_mask_color_unverifiable(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    maximum_area_ratio: float = 0.003,
) -> bool:
    """Return whether compression makes named colour evidence unobservable.

    A 5 Hz DROID exterior frame is only 320x180.  A released pen or utensil
    can occupy roughly 50 pixels and become an achromatic, sub-pixel blend
    even though SAM3.1 continues to recognise its visual category.  That is
    different from a clearly chromatic *wrong* object.  This helper only
    classifies very small, predominantly neutral/dim masks as unverifiable;
    saturated contradictory masks remain ordinary colour failures.
    """
    if not _valid_mask(mask):
        return False
    image_rgb = np.asarray(image, dtype=np.uint8)
    mask_array = np.asarray(mask, dtype=bool)
    area = int(mask_array.sum())
    maximum_area = max(
        96,
        int(round(float(maximum_area_ratio) * image_rgb.shape[0] * image_rgb.shape[1])),
    )
    if area > maximum_area:
        return False
    rgb = image_rgb[mask_array]
    if not len(rgb):
        return False
    hsv = cv2.cvtColor(
        rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV,
    ).reshape(-1, 3)
    saturation = hsv[:, 1].astype(np.float64) / 255.0
    value = hsv[:, 2].astype(np.float64) / 255.0
    reliable_chromatic = (
        (saturation >= 0.35) & (value >= 0.20) & (value <= 0.98)
    )
    return bool(
        float(np.median(saturation)) <= 0.25
        and float(np.mean(reliable_chromatic)) <= 0.20
    )


def _component_count(mask: Any, minimum_area: int = 4) -> int:
    if not _valid_mask(mask):
        return 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.asarray(mask, dtype=np.uint8), connectivity=8,
    )
    return int(sum(
        int(stats[index, cv2.CC_STAT_AREA]) >= int(minimum_area)
        for index in range(1, count)
    ))


def _mask_overlap(first: Any, second: Any) -> float:
    if not _valid_mask(first) or not _valid_mask(second):
        return 0.0
    first_array = np.asarray(first, dtype=bool)
    second_array = np.asarray(second, dtype=bool)
    union = int(np.logical_or(first_array, second_array).sum())
    return (
        float(np.logical_and(first_array, second_array).sum() / union)
        if union else 0.0
    )


def _mask_duplicate_similarity(first: Any, second: Any) -> float:
    """Treat nested whole-object/visible-handle masks as one candidate."""
    if not _valid_mask(first) or not _valid_mask(second):
        return 0.0
    first_array = np.asarray(first, dtype=bool)
    second_array = np.asarray(second, dtype=bool)
    intersection = int(np.logical_and(first_array, second_array).sum())
    minimum_area = min(int(first_array.sum()), int(second_array.sum()))
    return max(
        _mask_overlap(first_array, second_array),
        float(intersection / minimum_area) if minimum_area else 0.0,
    )


def _recovery_target_conflict(
    target_instances: Sequence[TrackedObjectInstance],
    other_instances: Sequence[TrackedObjectInstance],
) -> bool:
    return bool(_recovery_target_conflicting_instances(
        target_instances, other_instances,
    ))


def _recovery_target_conflicting_instances(
    target_instances: Sequence[TrackedObjectInstance],
    other_instances: Sequence[TrackedObjectInstance],
) -> List[TrackedObjectInstance]:
    """Return non-target identities that repeatedly duplicate the target."""
    conflicts: List[TrackedObjectInstance] = []
    for target in target_instances:
        target_masks = target.raw_masks or target.masks
        for other in other_instances:
            other_masks = other.raw_masks or other.masks
            overlaps = [
                _mask_overlap(first, second)
                for first, second in zip(target_masks, other_masks)
                if _valid_mask(first) and _valid_mask(second)
            ]
            if len(overlaps) >= 3 and float(np.median(overlaps)) >= 0.80:
                if all(
                    existing.instance_id != other.instance_id
                    for existing in conflicts
                ):
                    conflicts.append(other)
    return conflicts


_DEFORMATION_ACTION_HINTS = (
    "fold", "crumpl", "wrinkl", "bend", "stretch", "twist", "deform",
)


def _task_requires_deformation(task_instruction: Optional[str]) -> bool:
    task = str(task_instruction or "").strip().lower()
    return any(hint in task for hint in _DEFORMATION_ACTION_HINTS)


def _task_mentions_specific_label(
    label: str,
    task_instruction: Optional[str],
) -> bool:
    """Require a colour-qualified mention when the label contains a colour."""
    label_tokens = set(_semantic_tokens(label))
    task_tokens = set(_semantic_tokens(task_instruction))
    if not label_tokens or not task_tokens:
        return False
    label_colours = label_tokens & _RECOVERY_COLOR_TOKENS
    if label_colours and not label_colours.issubset(task_tokens):
        return False
    semantic_tokens = label_tokens - _RECOVERY_COLOR_TOKENS
    return bool(semantic_tokens and semantic_tokens.issubset(task_tokens))


def _long_direct_mask_gaps(
    masks: Sequence[Any],
) -> Tuple[List[Tuple[int, int]], int]:
    """Return long missing runs that need independent metric anchors."""
    n_frames = len(masks)
    if n_frames == 0:
        return [], 0
    minimum_gap = max(4, int(math.ceil(0.20 * n_frames)))
    missing = [not _valid_mask(mask) for mask in masks]
    runs: List[Tuple[int, int]] = []
    start = None
    for frame_idx in range(n_frames + 1):
        is_missing = frame_idx < n_frames and missing[frame_idx]
        if is_missing and start is None:
            start = frame_idx
        if not is_missing and start is not None:
            end = frame_idx - 1
            if end - start + 1 >= minimum_gap:
                runs.append((int(start), int(end)))
            start = None
    return runs, minimum_gap


def _unexplained_temporal_mask_frames(
    temporal_object: Any,
) -> Tuple[List[int], Dict[int, np.ndarray]]:
    """Find frames that the formal visible-mask contract would reject.

    This intentionally delegates categorical occlusion inference to the same
    summary routine used by the graph validator.  Returned centres are only
    ROI scheduling priors; a repair frame still requires a fresh direct
    SAM3.1 mask before it can enter the metric graph.
    """
    if temporal_object is None:
        return [], {}
    states = list(getattr(temporal_object, "temporal_states", ()) or ())
    if not states:
        return [], {}
    from annotator.pipeline.scene_graph.temporal_object_graph import (
        summarize_mask_timeline,
    )

    summarized = summarize_mask_timeline(states).get("temporal_states", ())
    missing_sources = {"none", "flow_rejected", "flow_predicted_occluded"}
    frames: List[int] = []
    centers: Dict[int, np.ndarray] = {}
    for state in summarized:
        if (
            str(state.get("mask_source") or "none") not in missing_sources
            or state.get("publication_visibility_state") is not None
        ):
            continue
        try:
            frame_idx = int(state.get("frame_idx"))
        except (TypeError, ValueError):
            continue
        frames.append(frame_idx)
        try:
            center = np.asarray(
                state.get("center_uv"), dtype=np.float64,
            ).reshape(-1)
        except (TypeError, ValueError):
            continue
        if center.size >= 2 and np.isfinite(center[:2]).all():
            centers[frame_idx] = center[:2]
    return sorted(set(frames)), centers


def _metric_mask_gap_recovery_frames(
    instance: Optional[TrackedObjectInstance],
    *,
    maximum_frames: int = 16,
) -> List[int]:
    """Choose bounded fresh-SAM probes inside visibility-only metric gaps.

    ``raw_masks`` may contain reviewed target visibility that is deliberately
    absent from DROID's ``metric_masks``.  The reviewed pixels must never be
    back-projected directly, but their locations can schedule a new SAM3.1
    query.  One probe per four-frame run is sufficient for the downstream
    three-frame metric interpolator when the probe passes GT depth; leading
    and trailing runs retain their boundary frame so endpoint coverage is not
    systematically lost.
    """
    if instance is None:
        return []
    raw_masks = (
        instance.raw_masks
        if len(instance.raw_masks) == len(instance.masks)
        else instance.masks
    )
    metric_masks = getattr(instance, "metric_masks", ())
    n_frames = len(raw_masks)
    if n_frames == 0 or len(metric_masks) != n_frames:
        return []
    missing = [
        frame_idx for frame_idx in range(n_frames)
        if _valid_mask(raw_masks[frame_idx])
        and not _valid_mask(metric_masks[frame_idx])
    ]
    if not missing:
        return []
    runs: List[Tuple[int, int]] = []
    start = previous = missing[0]
    for frame_idx in missing[1:]:
        if frame_idx != previous + 1:
            runs.append((start, previous))
            start = frame_idx
        previous = frame_idx
    runs.append((start, previous))

    probes: List[int] = []
    for start, stop in runs:
        length = stop - start + 1
        count = max(1, int(math.ceil(length / 4.0)))
        if start == 0:
            # Keep the first endpoint, then one anchor every four frames so
            # the next direct observation is never more than four steps away.
            positions = np.asarray(
                [min(stop, start + 4 * offset) for offset in range(count)],
                dtype=int,
            )
        elif stop == n_frames - 1:
            positions = np.asarray(sorted(
                max(start, stop - 4 * offset) for offset in range(count)
            ), dtype=int)
        else:
            positions = np.linspace(
                start, stop, count + 2,
            )[1:-1].round().astype(int)
        probes.extend(int(value) for value in positions)
    probes = sorted(set(probes))
    limit = max(1, int(maximum_frames))
    if len(probes) > limit:
        probes = [
            probes[index]
            for index in sorted(set(
                int(round(value)) for value in np.linspace(
                    0, len(probes) - 1, limit,
                )
            ))
        ]
    return probes


def _sparse_occlusion_displacement_override(
    *,
    selected: Sequence[Mapping[str, Any]],
    direct_count_before: int,
    minimum_direct_frames: int,
    requested_label: Optional[str],
    task_instruction: Optional[str],
    action_class: str,
    median_score: float,
    median_margin: float,
    minimum_margin: float,
    interaction_frames: int,
    robot_contact_frames: int,
    clean_robot_frames: int,
    collision_median: float,
    color_median: float,
    span_ratio: float,
    image_diagonal: float,
) -> Tuple[bool, float]:
    """Accept one-contact motion only when sparse occlusion evidence is exact.

    This is deliberately not a lower global interaction threshold.  It covers
    a small operated object that is independently visible before/after a long
    gripper occlusion: one direct contact observation plus a large displacement
    across strong, unambiguous SAM anchors.  A persistent static same-label
    distractor is excluded by the pre-recovery sparsity and displacement gates.
    """
    centers = [
        _mask_center_uv(item.get("mask")) for item in selected
        if _valid_mask(item.get("mask"))
    ]
    centers = [center for center in centers if center is not None]
    displacement_ratio = max((
        float(np.linalg.norm(first - second)) / max(image_diagonal, 1.0)
        for index, first in enumerate(centers)
        for second in centers[index + 1:]
    ), default=0.0)
    task_tokens = _semantic_tokens(task_instruction)
    translation_named = any(
        token == hint or token.startswith(hint)
        for token in task_tokens for hint in _TRANSLATION_ACTION_HINTS
    )
    accepted = bool(
        action_class == "free_rigid"
        and translation_named
        and _task_mentions_specific_label(
            str(requested_label or ""), task_instruction,
        )
        and direct_count_before < minimum_direct_frames
        and len(selected) >= minimum_direct_frames
        and interaction_frames == 1
        and robot_contact_frames >= 1
        and median_score >= 0.70
        and median_margin >= minimum_margin
        and clean_robot_frames >= 2
        and collision_median < 0.50
        and color_median >= 0.35
        and span_ratio >= 0.30
        and displacement_ratio >= 0.08
    )
    return accepted, float(displacement_ratio)


def _unique_category_motion_margin_override(
    *,
    available_labels: Sequence[str],
    requested_label: Optional[str],
    task_instruction: Optional[str],
    action_class: str,
    selected_count: int,
    minimum_direct_frames: int,
    median_score: float,
    median_margin: float,
    minimum_margin: float,
    interaction_frames: int,
    motion_interaction_frames: int,
    robot_contact_frames: int,
    clean_robot_frames: int,
    collision_median: float,
    color_median: float,
    span_ratio: float,
    displacement_ratio: float,
) -> bool:
    """Resolve a narrowly missed detector margin with independent action proof.

    Dataset object lists often add a colour modifier that the language omits
    (for example ``blue can`` versus ``move the can``).  A 0.15 per-frame SAM
    candidate margin is useful when two physical instances share a category,
    but it should not veto the only category instance after motion, contact and
    large displacement all agree.  This is an evidence conjunction, not a
    lower global margin threshold.
    """
    requested_words = _semantic_tokens(requested_label)
    task_words = _semantic_tokens(task_instruction)
    if not requested_words or not task_words:
        return False
    requested_head = requested_words[-1]
    same_head_labels = [
        label for label in available_labels
        if _semantic_tokens(label)
        and _semantic_tokens(label)[-1] == requested_head
    ]
    translation_named = any(
        token == hint or token.startswith(hint)
        for token in task_words for hint in _TRANSLATION_ACTION_HINTS
    )
    requested_colors = set(requested_words) & _RECOVERY_COLOR_TOKENS
    task_colors = set(task_words) & _RECOVERY_COLOR_TOKENS
    if requested_colors and task_colors and not requested_colors & task_colors:
        return False
    minimum_color = 0.35 if task_colors else 0.15
    generic_coloured_object = bool(
        "object" in task_words
        and requested_colors
        and requested_colors.intersection(task_colors)
    )
    common = bool(
        action_class == "free_rigid"
        and translation_named
        and (requested_head in task_words or generic_coloured_object)
        and len(same_head_labels) == 1
        and collision_median < 0.50
    )
    standard_motion_proof = bool(
        selected_count >= max(5, minimum_direct_frames)
        # Four independent contact/proximity frames plus at least two motion
        # frames are sufficient for a tiny DROID tool.  Requiring five made a
        # one-frame difference override otherwise overwhelming evidence.
        and interaction_frames >= 4
        and motion_interaction_frames >= 2
        and robot_contact_frames >= 3
        and median_score >= 0.64
        and median_margin >= max(0.10, 0.65 * minimum_margin)
        and clean_robot_frames >= 3
        and color_median >= minimum_color
        and span_ratio >= 0.50
        and displacement_ratio >= 0.12
    )
    # Generic language such as "put the blue object" can omit the category
    # supplied by the independently authored object list.  Permit a slightly
    # narrower detector margin only when the recovered direct masks exhibit a
    # very large trajectory and are corroborated by motion, robot contact and
    # clean colour evidence.  This branch does not lower the global margin.
    high_displacement_generic_proof = bool(
        generic_coloured_object
        and selected_count >= max(6, minimum_direct_frames)
        and interaction_frames >= 5
        and motion_interaction_frames >= 3
        and robot_contact_frames >= 2
        and median_score >= 0.68
        and median_margin >= max(0.075, 0.50 * minimum_margin)
        and clean_robot_frames >= max(
            6, int(math.ceil(0.75 * selected_count)),
        )
        and collision_median < 0.25
        # JPEG/chroma subsampling around a 10--20 px control can lower a
        # genuinely red/green mask just below 0.80.  This remains a strong
        # colour-majority check and is coupled to six other independent gates.
        and color_median >= 0.78
        and span_ratio >= 0.30
        and displacement_ratio >= 0.25
    )
    return bool(common and (
        standard_motion_proof or high_displacement_generic_proof
    ))


def _sparse_articulated_control_direct_override(
    *,
    available_labels: Sequence[str],
    requested_label: Optional[str],
    task_instruction: Optional[str],
    action_class: str,
    direct_count_before: int,
    selected_count: int,
    minimum_direct_frames: int,
    median_score: float,
    median_margin: float,
    minimum_margin: float,
    interaction_frames: int,
    robot_contact_frames: int,
    clean_robot_frames: int,
    anchored_direct_frames: int,
    auxiliary_semantic_frames: int,
    collision_median: float,
    color_median: float,
    span_ratio: float,
    contact_dwell_frames: int = 0,
    selected_contact_dwell_frames: int = 0,
    centroid_jitter_ratio: float = math.inf,
) -> bool:
    """Allow three direct masks for a tiny stationary switch/button only.

    Controls are articulated state targets rather than translated objects, so
    a long trajectory does not create more independent visible poses.  The
    one-frame relaxation is valid only when the object-list category is unique,
    the wrist view independently supplies semantic timing, and all three fixed
    camera SAM masks coincide with repeated robot contact at well-separated
    times.  It does not relax colour, collision, or metric-depth validation.
    """
    requested_words = _semantic_tokens(requested_label)
    task_words = _semantic_tokens(task_instruction)
    if not requested_words or not task_words:
        return False
    requested_head = requested_words[-1]
    same_head_labels = [
        label for label in available_labels
        if _semantic_tokens(label)
        and _semantic_tokens(label)[-1] == requested_head
    ]
    contact_dwell_proof = bool(
        contact_dwell_frames >= 6
        and selected_contact_dwell_frames >= 5
        and selected_contact_dwell_frames
        >= int(math.ceil(0.70 * contact_dwell_frames))
        and centroid_jitter_ratio <= 0.025
        and span_ratio >= 0.08
    )
    strong_repeated_contact_margin = bool(
        selected_count >= max(6, minimum_direct_frames)
        and anchored_direct_frames >= 4
        and auxiliary_semantic_frames >= 3
        and interaction_frames >= 5
        and robot_contact_frames >= 4
        and clean_robot_frames >= 6
        and median_score >= 0.68
        and median_margin >= max(0.075, 0.50 * minimum_margin)
        and collision_median < 0.10
        # SAM3.1 runs on JPEG-decoded LeRobot frames.  Tiny red controls are
        # only a few pixels wide, so 4:2:0 chroma subsampling makes a strict
        # 0.80 colour score unstable even when eight independent masks agree.
        # This 0.78 floor is available only inside the full repeated-contact
        # conjunction (unique category, fixed-view masks, wrist semantics,
        # TCP contact, zero collision and low centroid jitter).
        and color_median >= 0.78
        and (span_ratio >= 0.80 or contact_dwell_proof)
    )
    return bool(
        action_class == "articulated"
        and requested_head in task_words
        and len(same_head_labels) == 1
        and direct_count_before == 0
        and 4 <= minimum_direct_frames <= 6
        and selected_count >= 3
        and selected_count >= minimum_direct_frames - 1
        and anchored_direct_frames >= 3
        and auxiliary_semantic_frames >= 3
        and interaction_frames >= 3
        and robot_contact_frames >= 3
        and clean_robot_frames >= 3
        and median_score >= 0.64
        and (
            median_margin >= minimum_margin
            or strong_repeated_contact_margin
        )
        and collision_median < 0.25
        and color_median >= 0.35
        and (span_ratio >= 0.40 or contact_dwell_proof)
    )


def _unique_deformable_contact_margin_override(
    *,
    available_labels: Sequence[str],
    requested_label: Optional[str],
    task_instruction: Optional[str],
    action_class: str,
    selected_count: int,
    minimum_direct_frames: int,
    median_score: float,
    median_margin: float,
    minimum_margin: float,
    interaction_frames: int,
    robot_contact_frames: int,
    clean_robot_frames: int,
    auxiliary_semantic_frames: int,
    collision_median: float,
    color_median: float,
    span_ratio: float,
    robust_endpoint_displacement_ratio: float,
) -> bool:
    """Resolve a deformable target only with full-span contact evidence.

    Cloth and towels often yield two plausible SAM components while folded or
    draped.  A low per-frame candidate margin is therefore expected.  It is
    safe to select the operated component only when the object-list category
    is unique and fixed-view direct masks, wrist semantics, robot contact,
    endpoint displacement, colour and collision checks all agree.
    """
    requested_words = _semantic_tokens(requested_label)
    task_words = _semantic_tokens(task_instruction)
    if not requested_words or not task_words:
        return False
    requested_head = requested_words[-1]
    same_head_labels = [
        label for label in available_labels
        if _semantic_tokens(label)
        and _semantic_tokens(label)[-1] == requested_head
    ]
    return bool(
        action_class == "deformable"
        and requested_head in task_words
        and len(same_head_labels) == 1
        and selected_count >= max(8, minimum_direct_frames)
        and interaction_frames >= 4
        and robot_contact_frames >= 4
        and clean_robot_frames >= max(
            6, int(math.ceil(0.70 * selected_count)),
        )
        and auxiliary_semantic_frames >= 3
        and median_score >= 0.67
        and median_margin >= max(0.085, 0.55 * minimum_margin)
        and collision_median < 0.25
        and color_median >= 0.20
        and span_ratio >= 0.75
        and robust_endpoint_displacement_ratio >= 0.08
    )


def _long_episode_one_frame_direct_override(
    *,
    available_labels: Sequence[str],
    requested_label: Optional[str],
    task_instruction: Optional[str],
    action_class: str,
    published_direct_count: int,
    minimum_direct_frames: int,
    median_score: float,
    median_margin: float,
    minimum_margin: float,
    interaction_frames: int,
    robot_contact_frames: int,
    clean_robot_frames: int,
    auxiliary_semantic_frames: int,
    collision_median: float,
    color_median: float,
    span_ratio: float,
    robust_endpoint_displacement_ratio: float,
) -> bool:
    """Permit exactly one missing direct mask in a long deformable episode.

    The normal eight-percent observation rule rounds 195 frames up to 16.
    Rejecting 15 independently segmented, full-span masks is a discretisation
    artefact when wrist semantics, repeated contact, colour, motion and a
    unique reviewed category all agree.  This changes the count by one only;
    it does not relax any metric-completeness requirement downstream.
    """
    requested_words = _semantic_tokens(requested_label)
    task_words = _semantic_tokens(task_instruction)
    if not requested_words or not task_words:
        return False
    requested_head = requested_words[-1]
    same_head_labels = [
        label for label in available_labels
        if _semantic_tokens(label)
        and _semantic_tokens(label)[-1] == requested_head
    ]
    return bool(
        action_class == "deformable"
        and requested_head in task_words
        and len(same_head_labels) == 1
        and minimum_direct_frames >= 12
        and published_direct_count == minimum_direct_frames - 1
        and interaction_frames >= max(
            6, int(math.ceil(0.75 * published_direct_count)),
        )
        and robot_contact_frames >= 3
        and clean_robot_frames >= int(math.ceil(
            0.80 * published_direct_count,
        ))
        and auxiliary_semantic_frames >= 3
        and median_score >= 0.70
        and median_margin >= minimum_margin
        and collision_median < 0.25
        and color_median >= 0.20
        and span_ratio >= 0.75
        and robust_endpoint_displacement_ratio >= 0.08
    )


def _unique_articulated_motion_margin_override(
    *,
    available_labels: Sequence[str],
    requested_label: Optional[str],
    task_instruction: Optional[str],
    action_class: str,
    direct_count_before: int,
    selected_count: int,
    minimum_direct_frames: int,
    median_score: float,
    median_margin: float,
    minimum_margin: float,
    interaction_frames: int,
    robot_contact_frames: int,
    clean_robot_frames: int,
    anchored_direct_frames: int,
    collision_median: float,
    color_median: float,
    span_ratio: float,
    displacement_ratio: float,
    robust_endpoint_displacement_ratio: float,
) -> bool:
    """Resolve a moving door/drawer margin using direct action evidence.

    A door that sweeps through the image naturally produces a second partial
    SAM proposal and therefore a small per-frame candidate margin.  The margin
    alone may be bypassed only for one uniquely reviewed, colour-qualified
    articulated assembly with repeated robot contact and large displacement in
    both the maximum-pair and robust endpoint estimates.
    """
    requested_words = _semantic_tokens(requested_label)
    task_words = _semantic_tokens(task_instruction)
    structural = {"cabinet", "door", "drawer", "lid", "panel"}
    if not requested_words or not task_words:
        return False
    requested_head = requested_words[-1]
    same_head_labels = [
        label for label in available_labels
        if _semantic_tokens(label)
        and _semantic_tokens(label)[-1] == requested_head
    ]
    requested_colors = set(requested_words) & _RECOVERY_COLOR_TOKENS
    return bool(
        action_class == "articulated"
        and bool(set(task_words) & _ARTICULATED_PART_ACTIONS)
        and bool(set(requested_words) & set(task_words) & structural)
        and bool(requested_colors)
        and len(same_head_labels) == 1
        and direct_count_before == 0
        and selected_count >= max(8, minimum_direct_frames)
        and interaction_frames >= 5
        and robot_contact_frames >= 4
        and clean_robot_frames >= int(math.ceil(0.75 * selected_count))
        and anchored_direct_frames >= 3
        and median_score >= 0.70
        and median_margin >= max(0.05, minimum_margin / 3.0)
        and collision_median < 0.10
        and color_median >= 0.80
        and span_ratio >= 0.75
        and displacement_ratio >= 0.20
        and robust_endpoint_displacement_ratio >= 0.15
    )


def _object_list_target_identity_unique(
    expected_object_labels: Sequence[str],
    requested_label: Optional[str],
    *,
    authoritative_color_identity: bool = False,
) -> bool:
    """Whether the requested object is unique under the declared contract.

    Same-head objects remain ambiguous by default.  An exact upstream visual
    target may disambiguate them only when every alternative carries a
    different explicit colour (for example ``copper can`` versus
    ``silver can``); a generic ``metal can`` cannot be silently excluded.
    """

    requested_words = _semantic_tokens(requested_label)
    if not requested_words:
        return False
    requested_head = requested_words[-1]
    same_head = [
        str(label) for label in expected_object_labels
        if _semantic_tokens(label)
        and _semantic_tokens(label)[-1] == requested_head
    ]
    if len(same_head) == 1:
        return True
    if not authoritative_color_identity:
        return False
    requested_colors = set(requested_words) & _RECOVERY_COLOR_TOKENS
    if not requested_colors:
        return False
    alternatives = [
        label for label in same_head
        if not _requested_label_match(label, requested_label)
    ]
    return bool(alternatives) and all(
        bool(set(_semantic_tokens(label)) & _RECOVERY_COLOR_TOKENS)
        and requested_colors.isdisjoint(
            set(_semantic_tokens(label)) & _RECOVERY_COLOR_TOKENS
        )
        for label in alternatives
    )


def _validated_static_phase_direct_anchors(
    *,
    target_instances: Sequence[TrackedObjectInstance],
    quarantined_target_instances: Sequence[TrackedObjectInstance],
    selected_recovery: Sequence[Mapping[str, Any]],
    target_validation: Mapping[str, Any],
    requested_label: Optional[str],
    expected_object_labels: Sequence[str],
    persistent_target_points_2d: Optional[Sequence[Any]],
    robot_masks: Optional[Sequence[Any]],
    minimum_direct_frames: int,
    image_diagonal: float,
    instruction_reference_endpoint_verified: bool = False,
    authoritative_color_identity: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Preserve a verified target's static phase across recovery.

    A common DROID failure mode is a correct, high-coverage target track before
    grasp followed by complete hand occlusion.  Motion-only validation used to
    quarantine that static prefix and the recovery pass then published only a
    few contact/release masks.  We may join the phases only when the object-list
    category is unique and the old direct track either overlaps a fresh
    recovery mask or repeatedly lies at the independently projected grasp
    location.  Projected robot points remain scheduling/identity evidence:
    every retained mask is still a direct SAM3.1 observation.
    """
    diagnostics: Dict[str, Any] = {
        "accepted": False,
        "reason": "no_eligible_static_phase",
        "instance_ids": [],
        "frame_indices": [],
    }
    requested_words = _semantic_tokens(requested_label)
    if not requested_words or not selected_recovery:
        return [], diagnostics
    if not _object_list_target_identity_unique(
        expected_object_labels,
        requested_label,
        authoritative_color_identity=authoritative_color_identity,
    ):
        diagnostics["reason"] = "object_list_category_not_unique"
        return [], diagnostics

    candidate_by_id = {
        str(item.get("instance_id")): item
        for item in target_validation.get("candidates", ())
        if isinstance(item, Mapping)
    }
    selected_by_frame = {
        int(item["frame_idx"]): item
        for item in selected_recovery
        if item.get("frame_idx") is not None and _valid_mask(item.get("mask"))
    }
    quarantined_ids = {id(instance) for instance in quarantined_target_instances}
    retained: List[Dict[str, Any]] = []
    accepted_instances: List[str] = []
    evidence_rows: List[Dict[str, Any]] = []

    for instance in target_instances:
        if id(instance) not in quarantined_ids:
            continue
        candidate = candidate_by_id.get(str(instance.instance_id), {})
        negative_flags = set(candidate.get("negative_flags") or ())
        if (
            not _requested_label_match(instance.label, requested_label)
            or int(candidate.get("direct_frames", 0)) < minimum_direct_frames
            or float(candidate.get("semantic_confidence", 0.0)) < 0.45
            or str(candidate.get("color_evidence_status")) == "contradictory"
            or not negative_flags
            or not negative_flags.issubset({"target_behavior_mismatch"})
            or float(candidate.get(
                "direct_endpoint_displacement_ratio", 1.0,
            )) > 0.04
        ):
            continue

        raw_masks = instance.raw_masks or instance.masks
        observed = [
            (frame_idx, np.asarray(mask, dtype=bool))
            for frame_idx, mask in enumerate(raw_masks)
            if _valid_mask(mask)
        ]
        if len(observed) < minimum_direct_frames:
            continue
        overlap_ious = [
            float(_mask_overlap(mask, selected_by_frame[frame_idx]["mask"]))
            for frame_idx, mask in observed
            if frame_idx in selected_by_frame
        ]
        observed_centers = [
            center for _, mask in observed
            for center in [_mask_center_uv(mask)] if center is not None
        ]
        recovery_centers = [
            center for item in selected_recovery
            for center in [_mask_center_uv(item.get("mask"))]
            if center is not None
        ]
        continuity_distances = []
        if observed_centers and recovery_centers:
            static_center = np.median(np.stack(observed_centers), axis=0)
            continuity_distances = sorted(
                float(np.linalg.norm(center - static_center)
                      / max(image_diagonal, 1.0))
                for center in recovery_centers
            )
        anchor_distances = []
        if persistent_target_points_2d is not None:
            for frame_idx, mask in observed:
                if frame_idx >= len(persistent_target_points_2d):
                    continue
                try:
                    point = np.asarray(
                        persistent_target_points_2d[frame_idx],
                        dtype=np.float64,
                    ).reshape(-1)
                except (TypeError, ValueError):
                    continue
                center = _mask_center_uv(mask)
                if (
                    point.size >= 2 and center is not None
                    and np.isfinite(point[:2]).all()
                ):
                    anchor_distances.append(float(
                        np.linalg.norm(center - point[:2])
                        / max(image_diagonal, 1.0)
                    ))
        close_anchor_count = sum(value <= 0.10 for value in anchor_distances)
        overlap_supported = bool(overlap_ious and max(overlap_ious) >= 0.30)
        anchor_supported = bool(
            close_anchor_count >= 2
            and float(np.median(sorted(anchor_distances)[:close_anchor_count]))
            <= 0.08
        )
        continuity_supported = bool(
            len(continuity_distances) >= 2
            and continuity_distances[1] <= 0.06
        )
        reference_endpoint_supported = bool(
            instruction_reference_endpoint_verified
            and sum(
                str(item.get("source", "")).startswith(
                    "instruction_reference_endpoint:"
                )
                for item in selected_recovery
            ) >= 2
        )
        candidate_evidence = {
            "instance_id": str(instance.instance_id),
            "maximum_same_frame_iou": (
                round(max(overlap_ious), 4) if overlap_ious else None
            ),
            "grasp_anchor_close_frames": int(close_anchor_count),
            "grasp_anchor_distance_median_diagonal_ratio": (
                round(float(np.median(anchor_distances)), 5)
                if anchor_distances else None
            ),
            "recovery_continuity_second_nearest_diagonal_ratio": (
                round(float(continuity_distances[1]), 5)
                if len(continuity_distances) >= 2 else None
            ),
            "identity_link": (
                "same_frame_mask_overlap" if overlap_supported
                else "projected_grasp_anchor" if anchor_supported
                else "fixed_camera_track_continuity"
                if continuity_supported
                else "task_reference_endpoint_transition"
                if reference_endpoint_supported else None
            ),
        }
        if not (
            overlap_supported or anchor_supported or continuity_supported
            or reference_endpoint_supported
        ):
            evidence_rows.append({
                **candidate_evidence,
                "accepted": False,
                "reason": "no_cross_phase_identity_link",
            })
            continue

        added_frames = []
        for frame_idx, mask in observed:
            if frame_idx in selected_by_frame:
                continue
            robot_overlap = 0.0
            if (
                robot_masks is not None and frame_idx < len(robot_masks)
                and _valid_mask(robot_masks[frame_idx])
            ):
                robot_array = np.asarray(robot_masks[frame_idx], dtype=bool)
                robot_overlap = float(
                    np.logical_and(mask, robot_array).sum()
                    / max(int(mask.sum()), 1)
                )
            if robot_overlap > 0.50:
                continue
            retained.append({
                "frame_idx": int(frame_idx),
                "mask": mask.copy(),
                "score": (
                    float(instance.scores[frame_idx])
                    if frame_idx < len(instance.scores) else
                    float(candidate.get("semantic_confidence", 0.0))
                ),
                "track_score": (
                    float(instance.scores[frame_idx])
                    if frame_idx < len(instance.scores) else
                    float(candidate.get("semantic_confidence", 0.0))
                ),
                "source": "verified_static_phase_observation",
                "component_count": _component_count(mask, 4),
            })
            added_frames.append(int(frame_idx))
        if not added_frames:
            continue
        accepted_instances.append(str(instance.instance_id))
        evidence_rows.append({
            **candidate_evidence,
            "accepted": True,
            "added_frames": added_frames,
        })

    retained.sort(key=lambda item: int(item["frame_idx"]))
    diagnostics.update({
        "accepted": bool(retained),
        "reason": (
            "unique_object_list_target_direct_static_phase_verified"
            if retained else "static_phase_identity_not_cross_validated"
        ),
        "instance_ids": accepted_instances,
        "frame_indices": [int(item["frame_idx"]) for item in retained],
        "evidence": evidence_rows,
    })
    return retained, diagnostics


def _recovered_required_visible_frames(
    published_direct: Sequence[Mapping[str, Any]],
    required_visible_mask_frames: Sequence[int],
) -> List[int]:
    """Return required visible gaps backed by a newly verified direct mask.

    ``published_direct`` includes both the new recovery detections and an old
    static phase that has just been cross-validated against those detections.
    The latter is therefore valid evidence for a required early-frame gap.
    Unreviewed pre-existing SAM observations remain excluded.
    """

    required = {int(value) for value in required_visible_mask_frames}
    return sorted({
        int(item["frame_idx"])
        for item in published_direct
        if int(item["frame_idx"]) in required
        and str(item.get("source")) != "existing_sam31_observation"
    })


def _instruction_reference_endpoint_phase(
    task_instruction: Optional[str],
) -> Optional[str]:
    """Return the only endpoint phase safe for task-reference recovery.

    This is intentionally narrower than the general instruction parser.  A
    destination endpoint must contain an explicit placement verb and spatial
    preposition; a source endpoint must explicitly remove/take an object from
    somewhere.  Ambiguous ``move near`` language receives no special path.
    """

    words = _semantic_tokens(task_instruction)
    if not words or not set(words).intersection(_REFERENCE_RELATION_HINTS):
        return None
    task = " ".join(words)
    destination = bool(
        any(verb in words for verb in ("drop", "insert", "place", "put"))
        and any(token in words for token in (
            "around", "in", "inside", "into", "on", "onto", "over",
            "under",
        ))
    )
    if destination:
        return "destination"
    source = bool(
        any(verb in words for verb in ("remove", "take"))
        and ("from" in words or "out" in words or "out of" in task)
    )
    return "source" if source else None


def _instruction_reference_endpoint_regions(
    instances: Sequence[TrackedObjectInstance],
    requested_label: Optional[str],
    task_instruction: Optional[str],
    *,
    image_shape: Tuple[int, int],
) -> List[Dict[str, Any]]:
    """Build stable fixed-camera ROIs around named endpoint references.

    The ROI only schedules another direct SAM3.1 query.  It never contributes
    pixels or metric coordinates to the operated object.  Large structural
    surfaces and unstable reference tracks are excluded because their crops do
    not add useful identity information.
    """

    phase = _instruction_reference_endpoint_phase(task_instruction)
    if phase is None:
        return []
    height, width = (int(image_shape[0]), int(image_shape[1]))
    diagonal = max(float(math.hypot(width, height)), 1.0)
    task_words = _semantic_tokens(task_instruction)
    instance_heads = [
        words[-1] for instance in instances
        for words in [_semantic_tokens(instance.label)] if words
    ]
    regions: List[Dict[str, Any]] = []
    for instance in instances:
        label_words = _semantic_tokens(instance.label)
        unique_task_head = bool(
            label_words
            and label_words[-1] in task_words
            and instance_heads.count(label_words[-1]) == 1
        )
        if (
            _requested_label_match(instance.label, requested_label)
            or not (
                _task_mentions_reference_label(
                    instance.label, task_instruction,
                )
                or unique_task_head
            )
        ):
            continue
        observations = []
        for frame_idx, mask in enumerate(instance.raw_masks or instance.masks):
            bbox = _mask_bbox_xyxy(mask)
            center = _mask_center_uv(mask)
            if bbox is None or center is None:
                continue
            bbox = np.asarray(bbox, dtype=np.float64)
            area_ratio = float(
                max(0.0, bbox[2] - bbox[0])
                * max(0.0, bbox[3] - bbox[1])
                / max(height * width, 1)
            )
            observations.append((int(frame_idx), bbox, center, area_ratio))
        if len(observations) < 3:
            continue
        areas = np.asarray([item[3] for item in observations], dtype=np.float64)
        # A tabletop/counter can be a legitimate relation node, but its nearly
        # full-frame box is not a discriminative target-recovery crop.
        if float(np.median(areas)) > 0.35:
            continue
        centers = np.stack([item[2] for item in observations])
        center_median = np.median(centers, axis=0)
        jitter = float(np.percentile(
            np.linalg.norm(centers - center_median, axis=1), 90,
        )) / diagonal
        if jitter > 0.08:
            continue
        bbox = np.median(
            np.stack([item[1] for item in observations]), axis=0,
        )
        if not np.isfinite(bbox).all():
            continue
        # Ten pixels plus the recovery loop's standard 32px context yields an
        # ~80px crop for a 25px DROID pot: enough context for the text encoder,
        # while retaining a tight containment gate below.
        crop_bbox = np.asarray([
            bbox[0] - 10.0, bbox[1] - 10.0,
            bbox[2] + 10.0, bbox[3] + 10.0,
        ], dtype=np.float64)
        regions.append({
            "label": str(instance.label),
            "instance_id": str(instance.instance_id),
            "phase": phase,
            "bbox": bbox,
            "crop_bbox": crop_bbox,
            "direct_frames": len(observations),
            "centroid_jitter_diagonal_ratio": jitter,
        })
    regions.sort(key=lambda item: (
        -int(item["direct_frames"]),
        float(item["centroid_jitter_diagonal_ratio"]),
        str(item["instance_id"]),
    ))
    return regions[:2]


def _instruction_reference_endpoint_frames(
    n_frames: int,
    phase: Optional[str],
    persistent_anchor_frames: Sequence[int],
    *,
    maximum_frames: int = 4,
) -> List[int]:
    """Select well-spaced direct-query frames at one semantic endpoint."""

    if n_frames <= 0 or phase not in {"source", "destination"}:
        return []
    budget = min(max(2, int(maximum_frames)), n_frames)
    anchors = sorted(set(
        int(value) for value in persistent_anchor_frames
        if 0 <= int(value) < n_frames
    ))
    if phase == "destination":
        pool = anchors or list(range(max(0, n_frames - max(6, budget)), n_frames))
    else:
        source_end = min(n_frames, max(6, budget))
        pool = list(range(source_end))
    positions = np.linspace(0, len(pool) - 1, min(budget, len(pool))).round().astype(int)
    return list(dict.fromkeys(pool[int(position)] for position in positions))


def _validated_instruction_reference_endpoint_recovery(
    *,
    selected_recovery: Sequence[Mapping[str, Any]],
    target_instances: Sequence[TrackedObjectInstance],
    quarantined_target_instances: Sequence[TrackedObjectInstance],
    target_validation: Mapping[str, Any],
    requested_label: Optional[str],
    expected_object_labels: Sequence[str],
    task_instruction: Optional[str],
    minimum_direct_frames: int,
    auxiliary_semantic_frames: int,
    n_frames: int,
    image_diagonal: float,
    authoritative_color_identity: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Verify a static-prefix -> named-destination identity transition.

    This narrow override exists for small objects that disappear inside the
    gripper and become visible only after being placed in a named container.
    It requires a unique object-list category, one strong static pre-grasp
    track, repeated exact-phrase SAM3.1 masks inside the stable reference ROI,
    independent wrist timing, and a genuine endpoint displacement.  It does
    not copy the reference mask or use its 2-D location as metric geometry.
    """

    diagnostics: Dict[str, Any] = {
        "accepted": False,
        "reason": "reference_endpoint_evidence_insufficient",
        "frame_indices": [],
    }
    if _instruction_reference_endpoint_phase(task_instruction) != "destination":
        diagnostics["reason"] = "not_an_explicit_destination_instruction"
        return [], diagnostics
    requested_words = _semantic_tokens(requested_label)
    if not requested_words:
        return [], diagnostics
    if not _object_list_target_identity_unique(
        expected_object_labels,
        requested_label,
        authoritative_color_identity=authoritative_color_identity,
    ):
        diagnostics["reason"] = "object_list_category_not_unique"
        return [], diagnostics

    candidate_by_id = {
        str(item.get("instance_id")): item
        for item in target_validation.get("candidates", ())
        if isinstance(item, Mapping)
    }
    quarantined_ids = {id(value) for value in quarantined_target_instances}
    static_candidates = []
    for instance in target_instances:
        if id(instance) not in quarantined_ids:
            continue
        candidate = candidate_by_id.get(str(instance.instance_id), {})
        negative = set(candidate.get("negative_flags") or ())
        if (
            int(candidate.get("direct_frames", 0)) < minimum_direct_frames
            or float(candidate.get("semantic_confidence", 0.0)) < 0.45
            or str(candidate.get("color_evidence_status")) == "contradictory"
            or negative != {"target_behavior_mismatch"}
            or float(candidate.get(
                "direct_endpoint_displacement_ratio", 1.0,
            )) > 0.04
        ):
            continue
        observed = [
            (frame_idx, np.asarray(mask, dtype=bool))
            for frame_idx, mask in enumerate(instance.raw_masks or instance.masks)
            if _valid_mask(mask)
        ]
        if len(observed) >= minimum_direct_frames:
            static_candidates.append((instance, observed))
    if len(static_candidates) != 1:
        diagnostics["reason"] = "static_target_phase_not_unique"
        return [], diagnostics

    raw_endpoints = [
        dict(item) for item in selected_recovery
        if str(item.get("source", "")).startswith(
            "instruction_reference_endpoint:"
        )
        and _valid_mask(item.get("mask"))
        and " ".join(_semantic_tokens(item.get("prompt_alias")))
        == " ".join(requested_words)
    ]
    diagnostics.update({
        "raw_exact_candidate_count": int(len(raw_endpoints)),
        "raw_exact_candidate_frames": sorted(set(
            int(item["frame_idx"]) for item in raw_endpoints
        )),
    })
    static_instance, observed = static_candidates[0]
    static_area = float(np.median([int(mask.sum()) for _, mask in observed]))

    # Endpoint candidates must not be lost merely because an EEF-centred crop
    # produced a higher-scoring distractor in the same frame.  Select a
    # repeated, compact cluster directly from the exact-prompt reference-ROI
    # detections.  Candidate quality includes direct detector confidence,
    # colour, clean robot separation, and similarity to the already observed
    # target area; no reference pixels or 2-D point is copied into the mask.
    prepared_endpoints = []
    for item in raw_endpoints:
        center = _mask_center_uv(item.get("mask"))
        if center is None:
            continue
        area = float(np.asarray(item["mask"], dtype=bool).sum())
        area_similarity = min(static_area, area) / max(static_area, area, 1.0)
        robot_overlap = float(
            (item.get("features") or {}).get("robot_overlap", 0.0)
        )
        quality = (
            0.55 * float(item.get("score", 0.0))
            + 0.20 * float(item.get("color_score", 1.0))
            + 0.15 * area_similarity
            + 0.10 * (1.0 - min(max(robot_overlap, 0.0), 1.0))
        )
        prepared_endpoints.append({
            **item,
            "_endpoint_center": center,
            "_endpoint_area_similarity": area_similarity,
            "_endpoint_quality": quality,
        })

    best_cluster = []
    best_cluster_key = None
    maximum_pair_distance = 0.05 * max(image_diagonal, 1.0)
    for seed in prepared_endpoints:
        seed_center = seed["_endpoint_center"]
        seed_reference = str(seed.get("reference_label") or "").strip()
        cluster = []
        for frame_idx in sorted(set(
            int(item["frame_idx"]) for item in prepared_endpoints
        )):
            choices = [
                item for item in prepared_endpoints
                if int(item["frame_idx"]) == frame_idx
                and str(item.get("reference_label") or "").strip()
                == seed_reference
                and float(np.linalg.norm(
                    item["_endpoint_center"] - seed_center,
                )) <= maximum_pair_distance
            ]
            if choices:
                cluster.append(max(
                    choices,
                    key=lambda item: (
                        float(item["_endpoint_quality"])
                        - 0.10 * float(np.linalg.norm(
                            item["_endpoint_center"] - seed_center,
                        )) / max(maximum_pair_distance, 1.0)
                    ),
                ))
        if not cluster:
            continue
        cluster_centers = np.stack([
            item["_endpoint_center"] for item in cluster
        ])
        cluster_median = np.median(cluster_centers, axis=0)
        cluster_spread = float(np.max(np.linalg.norm(
            cluster_centers - cluster_median, axis=1,
        ))) / max(image_diagonal, 1.0)
        cluster_key = (
            len(cluster),
            float(np.median([
                item["_endpoint_quality"] for item in cluster
            ])),
            -cluster_spread,
        )
        if best_cluster_key is None or cluster_key > best_cluster_key:
            best_cluster_key = cluster_key
            best_cluster = cluster
    endpoints = [
        {
            key: value for key, value in item.items()
            if not str(key).startswith("_endpoint_")
        }
        for item in best_cluster
    ]
    endpoint_frames = sorted(set(int(item["frame_idx"]) for item in endpoints))
    if len(endpoint_frames) < 2:
        diagnostics["reason"] = "fewer_than_two_exact_endpoint_masks"
        return [], diagnostics
    raw_reference_labels = [item.get("reference_label") for item in endpoints]
    reference_labels = {
        str(value).strip() for value in raw_reference_labels
        if value is not None and str(value).strip()
    }
    if len(reference_labels) != 1 or len(reference_labels) != len(set(
        str(value).strip() for value in raw_reference_labels
    )):
        diagnostics["reason"] = "endpoint_reference_ambiguous"
        return [], diagnostics
    if min(endpoint_frames) < int(math.floor(0.60 * max(n_frames - 1, 1))):
        diagnostics["reason"] = "destination_masks_not_in_late_phase"
        return [], diagnostics
    if auxiliary_semantic_frames < 2:
        diagnostics["reason"] = "wrist_semantic_timing_insufficient"
        return [], diagnostics

    centers = [
        _mask_center_uv(item["mask"]) for item in endpoints
    ]
    if any(center is None for center in centers):
        return [], diagnostics
    center_stack = np.stack(centers)
    endpoint_center = np.median(center_stack, axis=0)
    endpoint_spread = float(np.max(np.linalg.norm(
        center_stack - endpoint_center, axis=1,
    ))) / max(image_diagonal, 1.0)
    detector_median = float(np.median([
        float(item.get("score", 0.0)) for item in endpoints
    ]))
    color_median = float(np.median([
        float(item.get("color_score", 1.0)) for item in endpoints
    ]))
    clean_frames = sum(
        float((item.get("features") or {}).get("robot_overlap", 0.0)) <= 0.50
        for item in endpoints
    )
    static_centers = [
        center for _, mask in observed
        for center in [_mask_center_uv(mask)] if center is not None
    ]
    static_center = np.median(np.stack(static_centers), axis=0)
    displacement = float(np.linalg.norm(
        endpoint_center - static_center,
    )) / max(image_diagonal, 1.0)
    endpoint_area = float(np.median([
        int(np.asarray(item["mask"], dtype=bool).sum()) for item in endpoints
    ]))
    area_ratio = min(static_area, endpoint_area) / max(
        static_area, endpoint_area, 1.0,
    )
    requested_colors = set(requested_words) & _RECOVERY_COLOR_TOKENS
    static_color_consistency = float(
        candidate_by_id.get(str(static_instance.instance_id), {}).get(
            "color_consistency", 1.0,
        )
    )
    required_endpoint_color_consistency = max(
        0.10, 0.50 * static_color_consistency,
    )
    accepted = bool(
        detector_median >= 0.50
        and endpoint_spread <= 0.025
        and displacement >= 0.06
        and area_ratio >= 0.10
        and clean_frames >= 2
        # Absolute RGB colour scores are illumination-sensitive: the same
        # white marker scores about 0.25 before grasp and 0.19 inside a shiny
        # metal pot.  Compare the named endpoint against this episode's own
        # already validated direct-target baseline while retaining a hard
        # contradiction floor.  This cannot rescue a colour-inconsistent
        # static prefix because that was rejected above.
        and (
            not requested_colors
            or color_median >= required_endpoint_color_consistency
        )
        and max(frame_idx for frame_idx, _ in observed) < min(endpoint_frames)
    )
    diagnostics.update({
        "accepted": accepted,
        "reason": (
            "unique_target_reobserved_at_named_destination"
            if accepted else "reference_endpoint_quality_gate_failed"
        ),
        "static_instance_id": str(static_instance.instance_id),
        "reference_label": next(iter(reference_labels)),
        "frame_indices": endpoint_frames,
        "exact_prompt_masks": len(endpoints),
        "detector_score_median": round(detector_median, 4),
        "color_consistency_median": round(color_median, 4),
        "static_color_consistency": round(static_color_consistency, 4),
        "required_endpoint_color_consistency": round(
            required_endpoint_color_consistency, 4,
        ),
        "centroid_spread_diagonal_ratio": round(endpoint_spread, 5),
        "endpoint_displacement_diagonal_ratio": round(displacement, 5),
        "static_endpoint_area_similarity": round(area_ratio, 4),
        "clean_robot_frames": int(clean_frames),
        "auxiliary_semantic_frames": int(auxiliary_semantic_frames),
    })
    return (endpoints if accepted else []), diagnostics


def _unique_category_contact_displacement_margin_override(
    *,
    available_labels: Sequence[str],
    requested_label: Optional[str],
    task_instruction: Optional[str],
    action_class: str,
    direct_count_before: int,
    selected_count: int,
    minimum_direct_frames: int,
    median_score: float,
    median_margin: float,
    minimum_margin: float,
    interaction_frames: int,
    robot_contact_frames: int,
    clean_robot_frames: int,
    collision_median: float,
    color_median: float,
    span_ratio: float,
    displacement_ratio: float,
    robust_endpoint_displacement_ratio: float,
) -> bool:
    """Resolve a missed motion proposal only with strong independent proof.

    CoTracker can miss a small object that is initially inside a container and
    then mostly hidden by the gripper.  In that case the normal motion-channel
    conjunction is unavailable even though direct SAM observations before and
    after contact establish a large displacement.  This override is confined
    to a previously absent, uniquely named coloured category and requires
    repeated robot-boundary contacts plus both maximum and robust endpoint
    displacement.  It only clears the detector-candidate margin gate.
    """
    requested_words = _semantic_tokens(requested_label)
    task_words = _semantic_tokens(task_instruction)
    if not requested_words or not task_words:
        return False
    requested_head = requested_words[-1]
    same_head_labels = [
        label for label in available_labels
        if _semantic_tokens(label)
        and _semantic_tokens(label)[-1] == requested_head
    ]
    translation_named = any(
        token == hint or token.startswith(hint)
        for token in task_words for hint in _TRANSLATION_ACTION_HINTS
    )
    requested_colors = set(requested_words) & _RECOVERY_COLOR_TOKENS
    task_colors = set(task_words) & _RECOVERY_COLOR_TOKENS
    if not requested_colors or (
        task_colors and not requested_colors & task_colors
    ):
        return False
    return bool(
        action_class == "free_rigid"
        and translation_named
        and requested_head in task_words
        and len(same_head_labels) == 1
        and direct_count_before == 0
        and selected_count >= max(8, minimum_direct_frames)
        and interaction_frames >= 5
        and robot_contact_frames >= 4
        and median_score >= 0.68
        and median_margin >= max(0.075, 0.50 * minimum_margin)
        and clean_robot_frames >= max(8, int(math.ceil(0.80 * selected_count)))
        and collision_median < 0.25
        and color_median >= 0.90
        and span_ratio >= 0.90
        and displacement_ratio >= 0.20
        and robust_endpoint_displacement_ratio >= 0.14
    )


def _explicit_target_dominates_collision(
    validation: Mapping[str, Any],
    minimum_direct_frames: int,
) -> bool:
    """Resolve a duplicate label only with strong identity and action proof."""
    if validation.get("status") != "verified":
        return False
    selected_id = str(validation.get("selected_instance_id") or "")
    candidate = next((
        item for item in validation.get("candidates", ())
        if str(item.get("instance_id") or "") == selected_id
    ), None)
    if candidate is None:
        return False
    channels = set(candidate.get("positive_channels") or ())
    action_channels = {
        "camera_compensated_flow", "mask_motion", "nonrigid_shape_change",
        "articulated_contour_motion", "verified_target_recovery",
        "aggregate_component_motion",
    }
    action_class = str(candidate.get("action_class") or "")
    minimum_semantic_confidence = (
        0.75 if action_class == "articulated" else 0.80
    )
    action_supported = bool(channels & action_channels)
    if action_class == "reach":
        action_supported = "eef_reach_contact" in channels
    standard_identity_proof = bool(
        float(candidate.get("semantic_confidence", 0.0))
        >= minimum_semantic_confidence
        and float(candidate.get("color_consistency", 0.0)) >= 0.20
        and float(candidate.get("selection_score", 0.0)) >= 0.35
    )
    # A translated, colour-qualified target can be small/partly occluded and
    # therefore receive a modest detector confidence.  Repeated direct masks,
    # large endpoint displacement, EEF contact and strong colour agreement are
    # independent identity channels.  This branch only removes an overlapping
    # label that the instruction did not name; it cannot choose between two
    # task-mentioned objects.
    color_motion_identity_proof = bool(
        action_class == "free_rigid"
        and int(candidate.get("direct_frames", 0))
        >= max(6, 2 * minimum_direct_frames)
        and float(candidate.get("semantic_confidence", 0.0)) >= 0.50
        and float(candidate.get("color_consistency", 0.0)) >= 0.55
        and float(candidate.get("selection_score", 0.0)) >= 0.12
        and float(candidate.get(
            "direct_endpoint_displacement_ratio", 0.0,
        )) >= 0.08
    )
    return bool(
        int(candidate.get("direct_frames", 0)) >= minimum_direct_frames
        and "eef_boundary_contact" in channels
        and action_supported
        and (standard_identity_proof or color_motion_identity_proof)
    )


def _post_temporal_duplicate_quarantine_ids(
    instances: Sequence[TrackedObjectInstance],
    validation: Mapping[str, Any],
    requested_label: Optional[str],
    task_instruction: Optional[str],
    *,
    minimum_direct_frames: int,
) -> List[str]:
    """Find weak semantic tracks that propagated onto a verified target.

    Direct masks can be non-overlapping (for example one erroneous blue-can
    detection and many red-can detections), so the pre-recovery collision gate
    cannot see the duplicate. CoTracker may later propagate that one weak
    identity over the verified target and create a false cross-object
    collision. Quarantine only when the target passes the full formal action
    contract, the other label is absent from the task, its independent direct
    support is at most one quarter of the target's, and at least 15% of the
    episode has strongly overlapping propagated masks.
    """
    if not _explicit_target_dominates_collision(
        validation, minimum_direct_frames,
    ):
        return []
    selected_id = str(validation.get("selected_instance_id") or "")
    target = next((
        instance for instance in instances
        if str(instance.instance_id) == selected_id
    ), None)
    if target is None or not _requested_label_match(
        target.label, requested_label,
    ):
        return []
    target_direct = sum(
        _valid_mask(mask) for mask in (target.raw_masks or target.masks)
    )
    if target_direct < minimum_direct_frames:
        return []
    target_masks = list(target.masks or ())
    minimum_common = max(3, int(math.ceil(0.15 * len(target_masks))))
    maximum_other_direct = max(2, int(math.floor(0.25 * target_direct)))
    quarantined = []
    for other in instances:
        if other is target or _task_mentions_specific_label(
            other.label, task_instruction,
        ):
            continue
        other_direct = sum(
            _valid_mask(mask) for mask in (other.raw_masks or other.masks)
        )
        if other_direct > maximum_other_direct:
            continue
        overlaps = [
            _mask_overlap(first, second)
            for first, second in zip(target_masks, other.masks or ())
            if _valid_mask(first) and _valid_mask(second)
        ]
        if (
            len(overlaps) >= minimum_common
            and float(np.median(overlaps)) >= 0.85
            and float(np.percentile(overlaps, 25)) >= 0.75
        ):
            quarantined.append(str(other.instance_id))
    return sorted(set(quarantined))


def _validate_temporal_target_candidates(
    instances: Sequence[TrackedObjectInstance],
    requested_label: Optional[str],
    task_instruction: Optional[str],
    temporal_analysis: Any,
    images: Sequence[Any],
    *,
    minimum_direct_frames: int,
    minimum_margin: float,
) -> Dict[str, Any]:
    """Verify semantic target identities using independent behaviour channels."""
    from annotator.pipeline.scene_graph.temporal_object_graph import (
        MANIPULATED_OBJECT_VALIDATION_VERSION,
        classify_manipulation_action,
    )

    requested = [
        instance for instance in instances
        if _requested_label_match(instance.label, requested_label)
    ]
    # Keep the normalized words in their original order.  ``_semantic_tokens``
    # returns a set and therefore cannot be used for phrase/suffix checks (for
    # example, ``place ... upright`` must not be treated as a translation-only
    # instruction).
    normalized_task = " ".join(
        re.findall(r"[a-z0-9]+", str(task_instruction or "").lower())
    )
    task_words = _semantic_tokens(task_instruction)
    translation_requested = bool(
        any(
            token == hint or token.startswith(hint)
            for token in task_words for hint in _TRANSLATION_ACTION_HINTS
        )
        and not normalized_task.endswith(" upright")
    )
    candidates = []
    for instance in requested:
        temporal = (
            getattr(temporal_analysis, "objects", {}).get(instance.instance_id)
            if temporal_analysis is not None else None
        )
        motion = dict(
            getattr(temporal, "motion_evidence", {})
            if temporal is not None else getattr(instance, "motion_evidence", {})
        )
        masks = instance.raw_masks or instance.masks
        direct_frames = sum(_valid_mask(mask) for mask in masks)
        semantic_score = float(getattr(instance, "semantic_confidence", 0.0))
        coverage = direct_frames / max(len(images), 1)
        colour_values = [
            _rgb_color_consistency(
                np.asarray(images[frame_idx], dtype=np.uint8),
                np.asarray(mask, dtype=bool),
                str(requested_label),
            )
            for frame_idx, mask in enumerate(masks[:len(images)])
            if _valid_mask(mask)
        ]
        colour = float(np.median(colour_values)) if colour_values else 0.0
        action_class = classify_manipulation_action(
            instance.label,
            task_instruction,
            instance_kind=str(getattr(instance, "instance_kind", "object")),
        )
        flow = bool(
            motion.get("raw_moving")
            or motion.get("selection_moving")
            or int(motion.get("flow_sustained_frames", 0)) >= 3
        )
        mask_motion = int(motion.get("mask_motion_frames", 0)) >= 3
        direct_centers = [
            (frame_idx, _mask_center_uv(mask))
            for frame_idx, mask in enumerate(masks[:len(images)])
            if _valid_mask(mask)
        ]
        direct_centers = [
            (frame_idx, center) for frame_idx, center in direct_centers
            if center is not None
        ]
        direct_endpoint_displacement_ratio = 0.0
        if len(direct_centers) >= 4 and images:
            direct_centers.sort(key=lambda item: item[0])
            endpoint_count = max(2, min(3, len(direct_centers) // 3))
            early = np.median(np.stack([
                item[1] for item in direct_centers[:endpoint_count]
            ]), axis=0)
            late = np.median(np.stack([
                item[1] for item in direct_centers[-endpoint_count:]
            ]), axis=0)
            image_height, image_width = np.asarray(images[0]).shape[:2]
            image_diagonal = max(
                float(math.hypot(image_width, image_height)), 1.0,
            )
            direct_endpoint_displacement_ratio = float(
                np.linalg.norm(late - early) / image_diagonal
            )
        identity_flags = set(getattr(instance, "identity_flags", ()))
        formal_target_identity = bool(
            "identity_bound_robointer_box_plus_droid_gt_depth"
            in identity_flags
            or "identity_bound_robointer_box_without_metric_depth"
            in identity_flags
        )
        reviewed_metric_identity = bool(
            "robointer_human_reviewed_sam2_direct_mask" in identity_flags
            and "reviewed_mask_intersected_with_droid_gt_depth"
            in identity_flags
        )
        reviewed_identity = bool(
            "robointer_human_reviewed_sam2_direct_mask" in identity_flags
            and (
                reviewed_metric_identity
                or "reviewed_visibility_separate_from_metric_masks"
                in identity_flags
            )
        )
        reviewed_annotation_contact = bool(
            reviewed_identity
            and "robointer_contact_point_mask_verified" in identity_flags
        )
        recovered = bool(motion.get("target_recovery_verified"))
        recovery_diagnostics = dict(
            getattr(instance, "recovery_diagnostics", {}) or {}
        )
        recovery_contact_frames = int(
            recovery_diagnostics.get("robot_contact_frames", 0) or 0
        )
        sparse_control_contact = bool(
            recovered
            and "target_recovery_sparse_articulated_control" in identity_flags
            and recovery_diagnostics.get("accepted") is True
            and recovery_diagnostics.get(
                "sparse_articulated_control_direct_override"
            ) is True
            and recovery_contact_frames >= 3
        )
        contact_frames = int(motion.get(
            "eef_boundary_interaction_frames",
            motion.get("eef_interaction_frames", 0),
        ))
        contact = bool(contact_frames >= 2 or sparse_control_contact)
        reviewed_contact_identity = bool(
            reviewed_identity
            and direct_frames >= minimum_direct_frames
            and semantic_score >= 0.55
            and (contact or reviewed_annotation_contact)
        )
        deformable_contact = bool(
            contact or (
                contact_frames >= 1
                and bool(str(task_instruction or "").strip())
            )
        )
        articulated = bool(
            int(motion.get("articulated_contour_frames", 0)) >= 2
        )
        # A reviewed deformable mask can retain a clear residual contour
        # change while area/aspect statistics remain almost constant (a towel
        # unfolding into a similarly sized silhouette is the common DROID
        # case).  Treat that contour signal as deformation only under the
        # complete formal chain: exact human-reviewed target masks intersected
        # with GT depth, repeated EEF contact, camera-compensated flow, mask
        # motion, and an instruction that explicitly requests deformation.
        # Generic SAM masks or ordinary cloth translations cannot use this
        # override.
        reviewed_contour_deformation = bool(
            action_class == "deformable"
            and _task_requires_deformation(task_instruction)
            and reviewed_metric_identity
            and reviewed_contact_identity
            and articulated
            and flow
            and mask_motion
        )
        deformation = bool(
            motion.get("raw_deforming")
            or (
                int(motion.get("deformation_positive_signals", 0)) >= 2
                and int(motion.get("shape_evidence_frames", 0)) >= 5
            )
            or reviewed_contour_deformation
        )
        release_colour_unverifiable = bool(
            recovered
            and direct_frames >= minimum_direct_frames
            and "target_recovery_tiny_release_color_unverifiable"
            in set(getattr(instance, "identity_flags", ()))
            and recovery_diagnostics.get("accepted") is True
            and recovery_diagnostics.get(
                "persistent_release_color_unverifiable_override"
            ) is True
        )
        aggregate_motion = bool(
            recovered
            or "tool_mediated_motion" in identity_flags
        )
        channels = [
            name for name, present in (
                ("camera_compensated_flow", flow),
                ("mask_motion", mask_motion),
                ("eef_boundary_contact", contact),
                ("target_recovery_contact", sparse_control_contact),
                (
                    "robointer_reviewed_metric_contact",
                    reviewed_metric_identity and reviewed_contact_identity,
                ),
                (
                    "robointer_reviewed_identity_contact",
                    reviewed_contact_identity,
                ),
                (
                    "robointer_reviewed_contact_point",
                    reviewed_annotation_contact,
                ),
                (
                    "robointer_reviewed_contour_deformation",
                    reviewed_contour_deformation,
                ),
                ("eef_reach_contact", contact and action_class == "reach"),
                (
                    "eef_boundary_contact_partial",
                    contact_frames == 1 and action_class == "deformable",
                ),
                ("nonrigid_shape_change", deformation),
                ("articulated_contour_motion", articulated),
                ("verified_target_recovery", recovered),
                ("aggregate_component_motion", aggregate_motion),
            )
            if present
        ]
        identity_supported = bool(
            direct_frames >= minimum_direct_frames
            and semantic_score >= 0.55
        )
        direct_translation = bool(
            mask_motion
            and direct_endpoint_displacement_ratio
            >= _MIN_DIRECT_TRANSLATION_DIAGONAL_RATIO
        )
        flow_translation_ratio = max(
            float(motion.get("flow_total_diagonal_ratio", 0.0) or 0.0),
            float(motion.get(
                "flow_p80_step_diagonal_ratio", 0.0,
            ) or 0.0),
        )
        translation_motion_ratio = max(
            direct_endpoint_displacement_ratio if direct_translation else 0.0,
            flow_translation_ratio if flow else 0.0,
        )
        translation_verified = bool(
            recovered
            or (
                identity_supported
                and contact
                and (
                    flow or direct_translation
                    if action_class == "free_rigid" and translation_requested
                    else flow or mask_motion or articulated
                )
            )
        )
        if action_class == "reach":
            # The object is a stationary goal; direct semantic identity plus
            # repeated gripper proximity is the expected behaviour evidence.
            behaviour_verified = identity_supported and contact
        elif action_class == "deformable":
            if _task_requires_deformation(task_instruction):
                behaviour_verified = deformation and (
                    deformable_contact or flow or recovered
                )
            else:
                # Cloth/towels are deformable objects, but ordinary ``move``
                # and ``put`` episodes often translate them without a
                # measurable shape change.  Do not require a deformation
                # event unless the language actually requests one.
                behaviour_verified = bool(
                    translation_verified
                    or deformation and (deformable_contact or flow or recovered)
                )
        elif action_class == "articulated":
            # A button/switch can change state without measurable translation
            # at 5 Hz.  The human-reviewed target contact point is an
            # independent interaction observation and is stronger than a
            # missing pixel-motion signal once the same mask has also passed
            # the identity-bound reviewed-mask gate.  Metric publication is
            # still checked independently downstream.
            articulated_contact = bool(contact or reviewed_annotation_contact)
            behaviour_verified = articulated_contact and (
                articulated or mask_motion or recovered
                or reviewed_contact_identity
            )
        elif action_class == "aggregate":
            behaviour_verified = aggregate_motion and (contact or flow or recovered)
        else:
            # Camera-compensated flow is one independent motion channel, not
            # a mandatory oracle.  Small/occluded tools commonly lose flow
            # while their semantic mask and gripper contact remain stable.
            behaviour_verified = bool(
                translation_verified or reviewed_contact_identity
            )
        negative_flags = []
        if temporal is None:
            negative_flags.append("temporal_evidence_unavailable")
        if direct_frames < minimum_direct_frames and not recovered:
            negative_flags.append("direct_mask_support_sparse")
        if (
            set(_semantic_tokens(requested_label)) & _RECOVERY_COLOR_TOKENS
            and colour < 0.10
            and not release_colour_unverifiable
            and not reviewed_identity
        ):
            negative_flags.append("color_contradiction")
        if not behaviour_verified:
            negative_flags.append("target_behavior_mismatch")
        eligible = bool(
            behaviour_verified
            and temporal is not None
            and (direct_frames >= minimum_direct_frames or recovered)
            and "color_contradiction" not in negative_flags
        )
        selection_score = float(motion.get("selection_score", 0.0))
        candidates.append({
            "instance_id": instance.instance_id,
            "label": instance.label,
            "status": "verified" if eligible else "recovery_required",
            "action_class": action_class,
            "direct_frames": int(direct_frames),
            "semantic_confidence": round(semantic_score, 4),
            "color_consistency": round(colour, 4),
            "color_evidence_status": (
                "advisory_human_reviewed_identity"
                if reviewed_identity and colour < 0.10
                else
                "unverifiable_tiny_release"
                if release_colour_unverifiable
                else "consistent" if colour >= 0.10
                else "contradictory"
            ),
            "reviewed_metric_identity": bool(reviewed_metric_identity),
            "formal_target_identity": bool(formal_target_identity),
            "reviewed_identity": bool(reviewed_identity),
            "reviewed_depth_validated_identity": bool(
                reviewed_metric_identity
            ),
            "reviewed_metric_contact": bool(
                reviewed_metric_identity and reviewed_contact_identity
            ),
            "reviewed_identity_contact": bool(reviewed_contact_identity),
            "reviewed_contact_point": bool(reviewed_annotation_contact),
            "selection_score": round(selection_score, 4),
            "direct_endpoint_displacement_ratio": round(
                direct_endpoint_displacement_ratio, 5,
            ),
            "translation_motion_ratio": round(
                translation_motion_ratio, 5,
            ),
            "translation_requested": bool(translation_requested),
            "coverage": round(float(coverage), 4),
            "positive_channels": channels,
            "negative_flags": negative_flags,
            "rank_key": [
                int(eligible),
                int(formal_target_identity),
                int(reviewed_identity),
                round(translation_motion_ratio, 5)
                if action_class == "free_rigid" and translation_requested
                else len(channels),
                len(channels), round(selection_score, 4),
                round(semantic_score, 4), round(float(coverage), 4),
            ],
        })
    candidates.sort(key=lambda item: tuple(item["rank_key"]), reverse=True)
    verified = [item for item in candidates if item["status"] == "verified"]
    ambiguous = False
    margin = None
    translation_motion_margin = None
    if len(verified) >= 2:
        first, second = verified[:2]
        same_evidence_count = (
            len(first["positive_channels"]) == len(second["positive_channels"])
        )
        margin = float(first["selection_score"] - second["selection_score"])
        if (
            bool(first.get("formal_target_identity"))
            and not bool(second.get("formal_target_identity"))
        ):
            # A target-owned RoboInter box is bound to the exact raw episode,
            # camera and operated-object subtask.  Once that instance also
            # passes the independent behaviour gate, apparent motion from a
            # generic same-label proposal cannot replace its identity.
            ambiguous = False
        elif (
            bool(first.get("reviewed_identity"))
            and not bool(second.get("reviewed_identity"))
        ):
            # The reviewed mask is identity-bound to this exact episode and
            # view.  A generic same-label proposal cannot make that identity
            # ambiguous merely because its apparent 2-D motion is larger.
            ambiguous = False
        elif bool(first.get("translation_requested")) and str(
            first.get("action_class")
        ) == "free_rigid":
            translation_motion_margin = float(
                first.get("translation_motion_ratio", 0.0)
                - second.get("translation_motion_ratio", 0.0)
            )
            ambiguous = bool(
                float(first.get("translation_motion_ratio", 0.0))
                < _MIN_DIRECT_TRANSLATION_DIAGONAL_RATIO
                or translation_motion_margin
                < _MIN_SAME_LABEL_TRANSLATION_MARGIN
            )
        else:
            ambiguous = bool(same_evidence_count and margin < minimum_margin)
    selected = verified[0] if verified and not ambiguous else None
    return {
        "version": MANIPULATED_OBJECT_VALIDATION_VERSION,
        "status": "verified" if selected is not None else "recovery_required",
        "requested_label": requested_label,
        "action_class": (
            selected["action_class"] if selected is not None
            else candidates[0]["action_class"] if candidates else
            classify_manipulation_action(requested_label, task_instruction)
        ),
        "selected_instance_id": (
            selected["instance_id"] if selected is not None else None
        ),
        "selection_margin": (
            round(margin, 4) if margin is not None else None
        ),
        "translation_motion_margin": (
            round(translation_motion_margin, 5)
            if translation_motion_margin is not None else None
        ),
        "ambiguous": bool(ambiguous),
        "candidates": candidates,
        "reason": (
            "target_behavior_verified" if selected is not None
            else "manipulated_instance_ambiguous" if ambiguous
            else "target_never_detected" if not candidates
            else "target_behavior_mismatch"
        ),
    }


def _recovered_metric_mask_timeline(
    previous: Optional[TrackedObjectInstance],
    published_direct: Sequence[Mapping[str, Any]],
    n_frames: int,
) -> Tuple[List[Optional[np.ndarray]], List[int]]:
    """Merge only fresh direct recovery masks into an existing metric contract.

    DROID keeps reviewed/propagated visibility masks separate from masks that
    may be back-projected through GT depth.  Target recovery runs after that
    separation, so copying only the earlier metric snapshot drops new direct
    SAM observations.  Preserve the snapshot and overlay detector-backed
    recovery masks explicitly marked at their point of creation.  Without an
    existing metric timeline, retain the caller's original empty-contract
    behaviour rather than promoting ordinary visualization masks implicitly.
    """
    if (
        previous is None
        or len(getattr(previous, "metric_masks", ())) != int(n_frames)
    ):
        return [], []
    metric_masks = [
        None if mask is None else np.asarray(mask, dtype=bool).copy()
        for mask in getattr(previous, "metric_masks", ())
    ]
    recovered_frames: List[int] = []
    for item in published_direct:
        if not bool(item.get("metric_direct_candidate", False)):
            continue
        frame_idx = int(item.get("frame_idx", -1))
        mask = item.get("mask")
        if not (0 <= frame_idx < int(n_frames)) or not _valid_mask(mask):
            continue
        metric_masks[frame_idx] = np.asarray(mask, dtype=bool).copy()
        recovered_frames.append(frame_idx)
    return metric_masks, sorted(set(recovered_frames))


def recover_requested_manipulated_object(
    logger,
    segmentation_client,
    images: Sequence,
    instances: Sequence[TrackedObjectInstance],
    requested_label: Optional[str],
    *,
    temporal_analysis: Any = None,
    task_instruction: Optional[str] = None,
    eef_points_2d: Optional[Sequence[Any]] = None,
    eef_masks: Optional[Sequence[Any]] = None,
    robot_masks: Optional[Sequence[Any]] = None,
    gripper_states: Optional[Sequence[float]] = None,
    authoritative_target_identity: bool = False,
    auxiliary_target_visible_frames: Optional[Sequence[int]] = None,
    persistent_target_points_2d: Optional[Sequence[Any]] = None,
    persistent_target_anchor_frames: Optional[Sequence[int]] = None,
    target_grasp_frame: Optional[int] = None,
    target_release_frame: Optional[int] = None,
    expected_object_labels: Optional[Sequence[str]] = None,
    enabled: bool = True,
    aggregate_enabled: bool = True,
    max_frames: int = 8,
    max_seconds: float = 10.0,
    box_threshold: float = 0.20,
    text_threshold: float = 0.15,
    minimum_direct_ratio: float = 0.08,
    minimum_track_score: float = 0.55,
    minimum_margin: float = 0.15,
    batch_items: int = 128,
) -> Tuple[List[TrackedObjectInstance], Dict[str, Any], bool]:
    """Run one bounded SAM3.1 ROI pass for a missing/sparse requested target."""
    started = time.perf_counter()
    n_frames = len(images)
    diagnostics: Dict[str, Any] = {
        "enabled": bool(enabled),
        "attempted": False,
        "accepted": False,
        "requested_label": requested_label,
        "reason": "not_requested",
    }
    if not enabled or not requested_label or n_frames == 0:
        diagnostics["reason"] = "disabled" if not enabled else "not_requested"
        return list(instances), diagnostics, False
    normalized_task = str(task_instruction or "").strip().lower()
    if any(phrase in normalized_task for phrase in (
        "did not move", "does not move", "no movement", "nothing moved",
    )):
        diagnostics["reason"] = "no_action_instruction"
        diagnostics["failure_code"] = "no_action"
        return list(instances), diagnostics, False
    requested_tokens = set(_semantic_tokens(requested_label))
    requested_words = _semantic_tokens(requested_label)
    requested_head = requested_words[-1] if requested_words else None
    task_words = _semantic_tokens(task_instruction)
    available_recovery_labels = list(
        expected_object_labels
        if expected_object_labels is not None
        else [instance.label for instance in instances]
    )
    same_head_labels = [
        label for label in available_recovery_labels
        if requested_head is not None
        and _semantic_tokens(label)
        and _semantic_tokens(label)[-1] == requested_head
    ]
    persistent_release_semantic_contract = bool(
        requested_head is not None
        and requested_head in task_words
        and len(same_head_labels) == 1
    )
    aggregate = bool(
        aggregate_enabled
        and requested_tokens & {
            token[:-1] if token.endswith("s") else token
            for token in _AGGREGATE_TARGET_HINTS
        }
        and any(hint in normalized_task for hint in _AGGREGATE_ACTION_HINTS)
    )
    from annotator.pipeline.scene_graph.temporal_object_graph import (
        classify_manipulation_action,
    )
    recovery_action_class = classify_manipulation_action(
        requested_label, task_instruction,
        instance_kind="aggregate" if aggregate else "object",
    )
    minimum_direct = max(3, int(math.ceil(minimum_direct_ratio * n_frames)))
    # Dispersed collections need enough direct observations to cover a long
    # sweep.  Ordinary recovery normally uses eight frames.  Raise that budget
    # toward the direct-anchor acceptance contract, keep two spare detector
    # attempts, and cap the exceptional pass at 16 so one unusually long hard
    # episode cannot monopolise the shared segmentation lane.
    ordinary_frame_budget = max(
        max(1, int(max_frames)), min(16, minimum_direct + 2),
    )
    effective_max_frames = min(
        n_frames,
        max(int(max_frames), 32) if aggregate else ordinary_frame_budget,
    )

    target_instances = [
        instance for instance in instances
        if _requested_label_match(instance.label, requested_label)
    ]
    target_object_ids = {id(instance) for instance in target_instances}
    other_instances = [
        instance for instance in instances
        if id(instance) not in target_object_ids
    ]
    direct_count = max((sum(
        _valid_mask(mask) for mask in (instance.raw_masks or instance.masks)
    ) for instance in target_instances), default=0)
    conflicting_instances = _recovery_target_conflicting_instances(
        target_instances, other_instances,
    )
    repeated_conflict = bool(conflicting_instances)
    target_validation = _validate_temporal_target_candidates(
        target_instances,
        requested_label,
        task_instruction,
        temporal_analysis,
        images,
        minimum_direct_frames=minimum_direct,
        minimum_margin=minimum_margin,
    )
    # A continuous mover can carry a synonymous detector label while the
    # sparse task-labelled track supplies the semantic identity.  Merge only
    # when the two masks repeatedly coincide, the task names exactly one side,
    # and the alias is the temporal analyser's selected operated object.  This
    # repairs pan/pot naming drift without permitting same-head modifier swaps
    # such as hollow/tall cylinders.
    selected_temporal_ids = {
        str(value) for value in (
            getattr(temporal_analysis, "manipulated_objects", ()) or ()
        )
    }
    verified_target_candidates = {
        str(item.get("instance_id")): item
        for item in target_validation.get("candidates", ())
        if item.get("status") == "verified"
    }
    alias_conflicts = [
        instance for instance in conflicting_instances
        if instance.instance_id in selected_temporal_ids
        and _recovery_semantic_alias_compatible(
            str(requested_label), instance.label,
        )
        and not _task_mentions_specific_label(
            instance.label, task_instruction,
        )
    ]
    target_for_alias = next((
        instance for instance in target_instances
        if str(instance.instance_id) in verified_target_candidates
    ), None)
    target_alias_evidence = (
        verified_target_candidates.get(str(target_for_alias.instance_id), {})
        if target_for_alias is not None else {}
    )
    target_alias_channels = set(
        target_alias_evidence.get("positive_channels") or ()
    )
    if (
        len(alias_conflicts) == 1
        and target_for_alias is not None
        and _task_mentions_specific_label(
            str(requested_label), task_instruction,
        )
        and int(target_alias_evidence.get("direct_frames", 0))
        >= minimum_direct
        and float(target_alias_evidence.get("semantic_confidence", 0.0))
        >= 0.70
        and "eef_boundary_contact" in target_alias_channels
        and bool(target_alias_channels & {
            "camera_compensated_flow", "mask_motion",
            "articulated_contour_motion", "nonrigid_shape_change",
        })
    ):
        alias = alias_conflicts[0]
        alias_evidence = getattr(
            temporal_analysis, "objects", {},
        ).get(alias.instance_id)
        interaction_frames = [
            int(state.get("frame_idx", frame_idx))
            for frame_idx, state in enumerate(
                getattr(alias_evidence, "temporal_states", ()) or ()
            )
            if str(state.get("interaction_state"))
            in {"actively_manipulated", "passively_moved"}
        ]
        alias_direct = sum(
            _valid_mask(mask) for mask in (alias.raw_masks or alias.masks)
        )
        diagnostics.update({
            "attempted": False,
            "accepted": True,
            "reason": "target_semantic_alias_collision_resolved",
            "pre_validation": target_validation,
            "selected_instance_id": target_for_alias.instance_id,
            "semantic_alias_instance_id": alias.instance_id,
            "semantic_alias_label": alias.label,
            "direct_frames_before": int(direct_count),
            "direct_frames_after": int(alias_direct),
            "minimum_direct_frames": int(minimum_direct),
            "interaction_frame_indices": interaction_frames,
            "collision_resolution": (
                "task_target+pixel_overlap+unique_temporal_mover"
            ),
        })
        merged = _merge_verified_target_alias(
            target_for_alias, alias, str(requested_label), diagnostics,
        )
        removed_ids = {
            id(instance) for instance in [*target_instances, alias]
        }
        output = [
            instance for instance in instances if id(instance) not in removed_ids
        ]
        output.append(merged)
        output.sort(key=lambda instance: (
            int(instance.display_index or 10_000), instance.instance_id,
        ))
        return output, diagnostics, True
    removable_conflicts = [
        instance for instance in conflicting_instances
        if not _task_mentions_specific_label(
            instance.label, task_instruction,
        )
    ]
    unresolved_conflicts = [
        instance for instance in conflicting_instances
        if instance not in removable_conflicts
    ]
    resolved_conflict_ids: set[str] = set()
    if (
        repeated_conflict
        and not unresolved_conflicts
        and removable_conflicts
        and _explicit_target_dominates_collision(
            target_validation, minimum_direct,
        )
    ):
        removed_ids = {
            instance.instance_id for instance in removable_conflicts
        }
        diagnostics.update({
            "attempted": False,
            "reason": "target_cross_label_collision_resolved",
            "pre_validation": target_validation,
            "selected_instance_id": target_validation.get(
                "selected_instance_id"
            ),
            "conflicting_instance_ids": sorted(removed_ids),
            "removed_conflicting_instance_ids": sorted(removed_ids),
            "collision_resolution": "explicit_target_strong_evidence",
        })
        resolved_conflict_ids = set(removed_ids)
        instances = [
            instance for instance in instances
            if instance.instance_id not in removed_ids
        ]
        other_instances = [
            instance for instance in other_instances
            if instance.instance_id not in removed_ids
        ]
        conflicting_instances = []
        repeated_conflict = False
    if repeated_conflict:
        target_validation["status"] = "recovery_required"
        target_validation["reason"] = "target_cross_label_collision"
        target_validation["selected_instance_id"] = None
        diagnostics["conflicting_instance_ids"] = sorted(
            instance.instance_id for instance in conflicting_instances
        )
    diagnostics["pre_validation"] = target_validation
    required_visible_mask_frames: List[int] = []
    required_visible_mask_centers: Dict[int, np.ndarray] = {}
    required_metric_mask_frames: List[int] = []
    required_metric_mask_centers: Dict[int, np.ndarray] = {}
    if target_validation.get("status") == "verified":
        selected_id = str(target_validation.get("selected_instance_id") or "")
        selected_target = next((
            instance for instance in target_instances
            if str(instance.instance_id) == selected_id
        ), None)
        selected_masks = (
            selected_target.raw_masks or selected_target.masks
            if selected_target is not None else ()
        )
        coverage_gaps, minimum_coverage_gap = _long_direct_mask_gaps(
            selected_masks,
        )
        temporal_target = (
            getattr(temporal_analysis, "objects", {}).get(selected_id)
            if temporal_analysis is not None else None
        )
        (
            required_visible_mask_frames,
            required_visible_mask_centers,
        ) = _unexplained_temporal_mask_frames(temporal_target)
        required_metric_mask_frames = (
            _metric_mask_gap_recovery_frames(selected_target)
            if coverage_gaps or required_visible_mask_frames else []
        )
        required_metric_mask_centers = {
            int(frame_idx): center
            for frame_idx in required_metric_mask_frames
            for center in [_mask_center_uv(selected_masks[frame_idx])]
            if center is not None
        }
        if (
            not coverage_gaps
            and not required_visible_mask_frames
            and not required_metric_mask_frames
        ):
            diagnostics.update({
                "reason": (
                    "target_cross_label_collision_resolved"
                    if resolved_conflict_ids
                    else "target_behavior_verified"
                ),
                "direct_frames": int(direct_count),
                "minimum_direct_frames": int(minimum_direct),
                "selected_instance_id": selected_id,
                "coverage_completion_required": False,
                "visible_mask_gap_recovery_required": False,
            })
            return list(instances), diagnostics, bool(resolved_conflict_ids)
        # Identity and behaviour are already proven.  Continue only to obtain
        # direct observations inside long endpoint/interior gaps needed by the
        # metric trajectory; do not quarantine or replace the trusted anchors.
        diagnostics.update({
            "reason": "verified_target_metric_coverage_sparse",
            "selected_instance_id": selected_id,
            "coverage_completion_required": True,
            "coverage_gaps_before": [list(gap) for gap in coverage_gaps],
            "minimum_coverage_gap_frames": int(minimum_coverage_gap),
            "visible_mask_gap_recovery_required": bool(
                required_visible_mask_frames
            ),
            "unexplained_visible_mask_frames_before": list(
                required_visible_mask_frames
            ),
            "metric_mask_gap_frames_before": list(
                required_metric_mask_frames
            ),
        })
        required_direct_recovery_count = len(set([
            *required_metric_mask_frames,
            *required_visible_mask_frames,
        ]))
        if required_direct_recovery_count:
            effective_max_frames = min(
                n_frames,
                max(
                    effective_max_frames,
                    min(16, required_direct_recovery_count),
                ),
            )
    else:
        coverage_gaps = []
    candidate_by_id = {
        str(item.get("instance_id")): item
        for item in target_validation.get("candidates", ())
    }
    quarantined_target_instances = []
    for instance in target_instances:
        candidate = candidate_by_id.get(str(instance.instance_id), {})
        candidate_direct = int(candidate.get("direct_frames", sum(
            _valid_mask(mask)
            for mask in (instance.raw_masks or instance.masks)
        )))
        candidate_collision = bool(
            repeated_conflict
            and _recovery_target_conflict([instance], other_instances)
        )
        reviewed_identity = bool(
            candidate.get("reviewed_identity")
        )
        if candidate_collision or (
            candidate_direct >= minimum_direct
            and "target_behavior_mismatch"
            in set(candidate.get("negative_flags") or ())
            and not reviewed_identity
        ):
            quarantined_target_instances.append(instance)
    quarantined_object_ids = {
        id(instance) for instance in quarantined_target_instances
    }
    recovery_anchor_instances = [
        instance for instance in target_instances
        if id(instance) not in quarantined_object_ids
    ]
    quarantine_existing_target = bool(quarantined_target_instances)
    if quarantine_existing_target:
        # High-coverage semantic masks that fail the behaviour contract are
        # distractors, not recovery anchors.  Keep them only as collision
        # negatives so the ROI pass cannot select the same physical object.
        # A separate sparse same-label candidate remains a positive anchor.
        other_instances = [*other_instances, *quarantined_target_instances]
    diagnostics.update({
        "attempted": True,
        "reason": (
            "verified_target_metric_coverage_sparse"
            if (
                coverage_gaps
                or required_visible_mask_frames
                or required_metric_mask_frames
            )
            else "target_cross_label_collision" if repeated_conflict
            else "target_never_detected" if direct_count == 0
            else str(target_validation.get("reason") or "target_sparse")
        ),
        "quarantined_existing_target": quarantine_existing_target,
        "quarantined_instance_ids": [
            instance.instance_id for instance in quarantined_target_instances
        ],
        "recovery_anchor_instance_ids": [
            instance.instance_id for instance in recovery_anchor_instances
        ],
        "direct_frames_before": int(direct_count),
        "minimum_direct_frames": int(minimum_direct),
    })

    frame_arrays = [np.asarray(image, dtype=np.uint8) for image in images]
    height, width = frame_arrays[0].shape[:2]
    diagonal = max(float(np.hypot(width, height)), 1.0)
    reference_endpoint_regions = _instruction_reference_endpoint_regions(
        other_instances,
        requested_label,
        task_instruction,
        image_shape=(height, width),
    )
    reference_region_sources = {
        f"instruction_reference_endpoint:{index}": region
        for index, region in enumerate(reference_endpoint_regions)
    }
    motion_proposals = list(
        getattr(temporal_analysis, "motion_policy", {}).get(
            "unassigned_motion_proposals", (),
        ) if temporal_analysis is not None else ()
    )
    proposals_by_frame: Dict[int, List[Mapping[str, Any]]] = {}
    for proposal in motion_proposals:
        frame_idx = int(proposal.get("frame_idx", -1))
        if 0 <= frame_idx < n_frames:
            proposals_by_frame.setdefault(frame_idx, []).append(proposal)

    def eef_center(frame_idx: int) -> Optional[np.ndarray]:
        if eef_points_2d is not None and frame_idx < len(eef_points_2d):
            point = eef_points_2d[frame_idx]
            if point is not None:
                array = np.asarray(point, dtype=np.float64).reshape(-1)
                if len(array) >= 2 and np.isfinite(array[:2]).all():
                    return array[:2]
        if eef_masks is not None and frame_idx < len(eef_masks):
            return _mask_center_uv(eef_masks[frame_idx])
        return None

    priority_frames: List[int] = []
    existing_observations = []
    for instance in recovery_anchor_instances:
        masks = instance.raw_masks or instance.masks
        for frame_idx, mask in enumerate(masks):
            if _valid_mask(mask):
                score = (
                    float(instance.scores[frame_idx])
                    if frame_idx < len(instance.scores) else 0.0
                )
                existing_observations.append((score, frame_idx))
    existing_priority = [
        frame_idx
        for _, frame_idx in sorted(existing_observations, reverse=True)[:2]
    ]
    motion_priority = [
        int(item["frame_idx"]) for item in sorted(
            motion_proposals,
            key=lambda item: float(item.get("score", 0.0)), reverse=True,
        )[:2]
    ]
    centers = [eef_center(frame_idx) for frame_idx in range(n_frames)]
    articulated_contact_priority = (
        _stationary_contact_dwell_frames(
            centers,
            image_diagonal=diagonal,
            maximum_frames=effective_max_frames,
        )
        if direct_count == 0 and recovery_action_class == "articulated"
        else []
    )
    activity = np.zeros(n_frames, dtype=np.float64)
    for frame_idx in range(1, n_frames):
        if centers[frame_idx] is not None and centers[frame_idx - 1] is not None:
            value = float(np.linalg.norm(centers[frame_idx] - centers[frame_idx - 1]))
            activity[frame_idx - 1:frame_idx + 1] = np.maximum(
                activity[frame_idx - 1:frame_idx + 1], value,
            )
    if gripper_states is not None:
        openings = np.asarray(gripper_states, dtype=np.float64).reshape(-1)
        for frame_idx in range(1, min(len(openings), n_frames)):
            if np.isfinite(openings[frame_idx - 1:frame_idx + 1]).all():
                activity[frame_idx - 1:frame_idx + 1] += (
                    abs(float(openings[frame_idx] - openings[frame_idx - 1]))
                    * diagonal
                )
    activity_priority = np.argsort(activity)[::-1][:2].tolist()
    auxiliary_priority = list(dict.fromkeys(
        int(frame_idx) for frame_idx in (
            auxiliary_target_visible_frames or ()
        )
        if 0 <= int(frame_idx) < n_frames
    ))
    persistent_anchor_priority = list(dict.fromkeys(
        int(frame_idx) for frame_idx in (
            persistent_target_anchor_frames or ()
        )
        if 0 <= int(frame_idx) < n_frames
    ))
    reference_endpoint_priority = _instruction_reference_endpoint_frames(
        n_frames,
        (
            reference_endpoint_regions[0]["phase"]
            if reference_endpoint_regions else None
        ),
        persistent_anchor_priority,
    )
    low_robot_priority: List[int] = []
    if robot_masks is not None:
        robot_area = [
            int(np.asarray(robot_masks[index], dtype=bool).sum())
            if index < len(robot_masks) and robot_masks[index] is not None
            else 0
            for index in range(n_frames)
        ]
        low_robot_priority = np.argsort(robot_area)[:2].tolist()
    # Reserve temporal coverage before filling evidence-driven slots.  The
    # previous ordering could spend all eight slots on adjacent activity
    # peaks and never query an independent middle or endpoint observation.
    gap_priority: List[int] = []
    for gap_start, gap_end in coverage_gaps:
        gap_priority.extend(
            int(round(value)) for value in np.linspace(
                gap_start, gap_end, min(4, gap_end - gap_start + 1),
            )
        )
    required_visible_priority = list(required_visible_mask_frames)
    if len(required_visible_priority) > 16:
        required_visible_priority = [
            required_visible_priority[index]
            for index in sorted(set(
                int(round(value)) for value in np.linspace(
                    0, len(required_visible_priority) - 1, 16,
                )
            ))
        ]
    required_metric_priority = list(required_metric_mask_frames)
    semantic_discovery_count = (
        min(effective_max_frames, max(4, minimum_direct + 2))
        if direct_count == 0 and not aggregate else
        min(4, effective_max_frames)
    )
    evenly_spaced = [
        int(round(value)) for value in np.linspace(
            0, n_frames - 1,
            effective_max_frames if aggregate else semantic_discovery_count,
        )
    ]
    semantic_discovery_frames = (
        set(evenly_spaced) if direct_count == 0 and not aggregate else set()
    )
    articulated_phase_priority: List[int] = []
    articulated_preaction_priority: List[int] = []
    articulated_interaction_priority: List[int] = []
    articulated_postaction_priority: List[int] = []
    if articulated_contact_priority:
        # Articulated controls are most visible before contact and often
        # change appearance after the action (closed drawer front -> open
        # drawer box).  Spending every recovery slot on the contact dwell
        # samples precisely the interval with the strongest arm occlusion.
        # Reserve a phase-balanced schedule instead: enough unobstructed
        # pre-action observations to establish identity, one/two contact
        # observations, and two post-action observations when a release
        # transition exists.  All are still direct SAM queries and retain the
        # normal colour/contact/margin gates below.
        budget = int(effective_max_frames)
        release_valid = bool(
            target_release_frame is not None
            and 0 <= int(target_release_frame) < n_frames
        )
        post_budget = min(2, budget) if release_valid else 0
        # A grasp/release schedule already provides post-action masks close to
        # the calibrated TCP; those observations carry the interaction signal
        # without spending another slot in the maximally occluded dwell.  For
        # push-style controls without a release, retain explicit dwell slots.
        contact_budget = (
            0 if release_valid
            else min(max(1, budget // 3), budget - post_budget)
        )
        pre_budget = max(0, budget - post_budget - contact_budget)
        contact_start = min(articulated_contact_priority)
        # Prefer the first half of the approach-free prefix.  The second half
        # commonly already contains a large approaching arm even though the
        # TCP has not reached its dwell point yet.
        unobstructed_stop = max(
            0, int(round(0.5 * max(0, contact_start - 1))),
        )
        if pre_budget:
            articulated_preaction_priority = list(dict.fromkeys(
                int(round(value)) for value in np.linspace(
                    0, unobstructed_stop, pre_budget,
                )
            ))
        if contact_budget:
            positions = np.linspace(
                0, len(articulated_contact_priority) - 1, contact_budget,
            ).round().astype(int)
            articulated_interaction_priority = [
                int(articulated_contact_priority[int(position)])
                for position in positions
            ]
        if post_budget:
            post_candidates = [
                int(frame_idx) for frame_idx in persistent_anchor_priority
                if int(frame_idx) >= int(target_release_frame)
            ]
            if not post_candidates:
                post_candidates = list(range(
                    int(target_release_frame), n_frames,
                ))
            if post_candidates:
                positions = np.linspace(
                    0, len(post_candidates) - 1,
                    min(post_budget, len(post_candidates)),
                ).round().astype(int)
                articulated_postaction_priority = [
                    int(post_candidates[int(position)])
                    for position in positions
                ]
        articulated_phase_priority = list(dict.fromkeys([
            *articulated_preaction_priority,
            *articulated_interaction_priority,
            *articulated_postaction_priority,
        ]))
        # Baseline observations need the global semantic view.  Interaction
        # and release frames retain the tighter calibrated TCP crops below.
        semantic_discovery_frames.update(articulated_preaction_priority)
    # The moving wrist view contributes timing only.  Reserving these frames
    # before the ordinary evenly-spaced budget lets the fixed camera query an
    # EEF-centred crop exactly when a tiny/contained target is known to be
    # visible, without ever importing wrist pixels or wrist geometry.
    # A fixed-camera release anchor is stronger than a generic temporal
    # sample: after the gripper opens, the released object remains near that
    # base-frame point while the arm moves away.  Reserve those frames first
    # when the ordinary text pass found no target.  This is only a crop
    # schedule; the object still needs a direct SAM3.1 mask and all existing
    # semantic/motion/metric validation before publication.
    # Articulated tasks use the phase-balanced schedule above.  When no
    # reliable release exists (for example a push switch), its remaining
    # budget is filled from the contact dwell below.
    # Direct sightings in the wrist stream are the only semantic timing
    # evidence available when both fixed-camera full-frame passes miss a tiny
    # operated object.  Reserve those bounded frames before the articulated
    # phase sampler; otherwise the latter can consume the complete eight-frame
    # budget and silently starve the calibrated target-centred crops.
    # Once target identity/behaviour is already verified, unexplained metric
    # visibility gaps are the reason this pass exists.  Reserve those frames
    # before wrist-timing hints; otherwise four early auxiliary frames can
    # consume the budget and systematically starve a late endpoint gap.  The
    # gap list is bounded and temporally spread above, and every retained frame
    # still needs a fresh SAM mask plus the ordinary GT-depth gates.
    required_direct_priority = list(dict.fromkeys([
        *required_metric_priority,
        *required_visible_priority,
    ]))
    if required_direct_priority:
        priority_frames.extend(required_metric_priority)
        priority_frames.extend(required_visible_priority)
        priority_frames.extend(auxiliary_priority)
    else:
        priority_frames.extend(auxiliary_priority)
    priority_frames.extend(articulated_phase_priority)
    if (
        articulated_contact_priority
        and len(articulated_phase_priority) < effective_max_frames
    ):
        priority_frames.extend(articulated_contact_priority)
    if target_validation.get("status") != "verified":
        priority_frames.extend(reference_endpoint_priority)
    if direct_count == 0 and not articulated_contact_priority:
        priority_frames.extend(persistent_anchor_priority)
    priority_frames.extend(gap_priority)
    priority_frames.extend(evenly_spaced)
    priority_frames.extend(existing_priority)
    priority_frames.extend(motion_priority)
    priority_frames.extend(activity_priority)
    priority_frames.extend(low_robot_priority)
    priority_frames.append(n_frames // 2)
    keyframes = list(dict.fromkeys(
        int(frame_idx) for frame_idx in priority_frames
        if 0 <= int(frame_idx) < n_frames
    ))[:effective_max_frames]
    global_context_frames = set(semantic_discovery_frames)
    if not aggregate:
        # A verified target with one long direct-observation gap needs a new
        # semantic anchor inside that gap, not another crop around an EEF
        # location inferred from the already-missing mask.  These frames are
        # bounded by the existing gap sampler and still pass the same target
        # behaviour, colour, collision, and metric contracts.
        global_context_frames.update(
            int(frame_idx) for frame_idx in gap_priority
            if int(frame_idx) in keyframes
        )

    target_by_frame: Dict[int, Any] = {}
    for instance in recovery_anchor_instances:
        masks = instance.raw_masks or instance.masks
        for frame_idx, mask in enumerate(masks):
            if _valid_mask(mask) and frame_idx not in target_by_frame:
                target_by_frame[frame_idx] = mask
    crop_records = []

    def persistent_center(frame_idx: int) -> Optional[np.ndarray]:
        if persistent_target_points_2d is None:
            return None
        if not 0 <= frame_idx < len(persistent_target_points_2d):
            return None
        value = np.asarray(
            persistent_target_points_2d[frame_idx], dtype=np.float64,
        ).reshape(-1)
        if value.size < 2 or not np.isfinite(value[:2]).all():
            return None
        if not (0 <= value[0] < width and 0 <= value[1] < height):
            return None
        return value[:2]

    for frame_idx in keyframes:
        boxes = []
        if aggregate:
            # Two overlapping 192px tiles cover a dispersed collection much
            # more faithfully than one gripper-centred crop.  Components from
            # both tiles are unioned below into one aggregate identity.
            tile_centers = (
                ((0.25 * width, 0.5 * height),
                 (0.75 * width, 0.5 * height))
                if width >= height else
                ((0.5 * width, 0.25 * height),
                 (0.5 * width, 0.75 * height))
            )
            for tile_center in tile_centers:
                crop = _square_recovery_crop(
                    tile_center, 192.0, width, height,
                )
                boxes.append((
                    "aggregate_tile", np.asarray(crop, dtype=np.float64),
                ))
        else:
            if frame_idx in reference_endpoint_priority:
                boxes.extend(
                    (source, np.asarray(region["crop_bbox"], dtype=np.float64))
                    for source, region in reference_region_sources.items()
                )
            if frame_idx in required_direct_priority:
                metric_gap_frame = frame_idx in required_metric_priority
                center = (
                    required_metric_mask_centers.get(frame_idx)
                    if metric_gap_frame else
                    required_visible_mask_centers.get(frame_idx)
                )
                if center is not None:
                    prior_box = np.asarray([
                        center[0] - 64.0, center[1] - 64.0,
                        center[0] + 64.0, center[1] + 64.0,
                    ], dtype=np.float64)
                    boxes.append((
                        "metric_mask_gap_prior" if metric_gap_frame
                        else "temporal_visible_gap_prior",
                        prior_box,
                    ))
                eef_gap_center = eef_center(frame_idx)
                if eef_gap_center is not None:
                    eef_gap_box = np.asarray([
                        eef_gap_center[0] - 48.0,
                        eef_gap_center[1] - 48.0,
                        eef_gap_center[0] + 48.0,
                        eef_gap_center[1] + 48.0,
                    ], dtype=np.float64)
                    boxes.append(("eef_visible_gap_prior", eef_gap_box))
            elif frame_idx in global_context_frames:
                # A missing operated object is commonly still sitting in its
                # drawer while the gripper approaches it.  An EEF-only crop
                # therefore cannot discover the very identity needed to
                # establish later contact.  Query the full frame with the
                # same narrow task aliases as a semantic anchor; behavioural
                # validation below still requires motion/contact evidence,
                # so this does not turn a static look-alike into the target.
                boxes.append((
                    "global_context",
                    np.asarray([0, 0, width, height], dtype=np.float64),
                ))
            else:
                center = eef_center(frame_idx)
                if center is not None:
                    eef_box = (
                        _mask_bbox_xyxy(eef_masks[frame_idx])
                        if eef_masks is not None
                        and frame_idx < len(eef_masks) else None
                    )
                    eef_size = (
                        4.0 * max(
                            eef_box[2] - eef_box[0],
                            eef_box[3] - eef_box[1],
                        )
                        if eef_box is not None else
                        0.5 * min(width, height)
                    )
                    crop = _square_recovery_crop(
                        center, eef_size, width, height,
                    )
                    boxes.append((
                        "eef_contact", np.asarray(crop, dtype=np.float64),
                    ))
                for proposal in sorted(
                    proposals_by_frame.get(frame_idx, ()),
                    key=lambda item: float(item.get("score", 0.0)),
                    reverse=True,
                )[:2]:
                    bbox = np.asarray(
                        proposal.get("bbox_uv"), dtype=np.float64,
                    )
                    if bbox.shape == (4,) and np.isfinite(bbox).all():
                        boxes.append(("unassigned_motion", bbox))
            target_box = _mask_bbox_xyxy(target_by_frame.get(frame_idx))
            if target_box is not None:
                boxes.append(("target_seed", target_box))
        anchor_center = persistent_center(frame_idx)
        if anchor_center is not None:
            anchor_box = np.asarray([
                anchor_center[0] - 32.0, anchor_center[1] - 32.0,
                anchor_center[0] + 32.0, anchor_center[1] + 32.0,
            ], dtype=np.float64)
            # Put the fixed manipulation anchor ahead of the full-frame query.
            # On 320x180 DROID frames a 10px object is often below the global
            # text detector's resolution but is stable in a 96px crop.
            insertion = (
                1
                if boxes
                and boxes[0][0] in {
                    "metric_mask_gap_prior", "temporal_visible_gap_prior",
                }
                else 0
            )
            boxes.insert(
                insertion,
                ("persistent_manipulation_anchor", anchor_box),
            )
        if not boxes:
            side = 0.65 * min(width, height)
            boxes.append((
                "center_prior",
                np.asarray(_square_recovery_crop(
                    (width / 2.0, height / 2.0), side, width, height,
                ), dtype=np.float64),
            ))
        crops_for_frame = []
        for source, box in boxes:
            if source == "global_context":
                crop = (0, 0, width, height)
            else:
                center_uv = np.asarray(
                    [(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0],
                )
                side = (
                    max(float(box[2] - box[0]), float(box[3] - box[1]))
                    + 32.0
                )
                crop = _square_recovery_crop(
                    center_uv, side, width, height,
                    # A named stable destination is already spatially
                    # constrained.  Keeping the global 96px minimum made a
                    # 10px DROID object too small for its exact SAM3.1 phrase;
                    # the intended ~80px crop recovers the direct mask.  Other
                    # recovery sources retain the conservative 96px context.
                    minimum_side=(
                        64.0
                        if str(source).startswith(
                            "instruction_reference_endpoint:"
                        )
                        else 96.0
                    ),
                )
            if any(
                _mask_overlap(
                    np.pad(np.ones((old[3] - old[1], old[2] - old[0]), bool),
                           ((old[1], height - old[3]), (old[0], width - old[2]))),
                    np.pad(np.ones((crop[3] - crop[1], crop[2] - crop[0]), bool),
                           ((crop[1], height - crop[3]), (crop[0], width - crop[2]))),
                ) >= 0.85
                for _, old in crops_for_frame
            ):
                continue
            crops_for_frame.append((source, crop))
            if len(crops_for_frame) >= 2:
                break
        for source, crop in crops_for_frame:
            crop_records.append((frame_idx, source, crop))

    aliases = _target_recovery_aliases(
        requested_label, task_instruction=task_instruction,
    )
    if aggregate:
        # Aggregate recovery already spends two spatial tiles on each of 32
        # temporally distributed frames.  Four synonymous prompts create 256
        # requests, so a 128-item production batch plus the soft deadline can
        # silently truncate the entire second half of a long episode.  The
        # exact phrase and semantic head are the strongest complementary
        # prompts for collections (for example "black pellets" + "pellets").
        # Keeping those two fits all 32 frames in one bounded 128-item batch;
        # temporal coverage is more valuable than redundant wording here.
        aliases = aliases[:2]
    requests, request_meta = [], []
    for crop_index, (frame_idx, source, crop) in enumerate(crop_records):
        x1, y1, x2, y2 = crop
        cropped = frame_arrays[frame_idx][y1:y2, x1:x2]
        for alias in aliases:
            requests.append({
                "image": cropped,
                "text_prompt": build_grounding_prompt((alias,)),
                "box_threshold": float(box_threshold),
                "text_threshold": float(text_threshold),
                "max_detections": 16 if aggregate else 3,
                "group_key": f"target_recovery:{frame_idx}:{crop_index}",
            })
            request_meta.append((frame_idx, source, crop, alias))

    primary = getattr(segmentation_client, "primary", None)
    primary_batch = getattr(
        segmentation_client, "detect_and_segment_batch_primary", None,
    )
    primary_item = getattr(
        segmentation_client, "detect_and_segment_primary", None,
    )
    detection_client = (
        segmentation_client if callable(primary_batch) else primary or segmentation_client
    )
    batch_method = (
        primary_batch if callable(primary_batch)
        else getattr(detection_client, "detect_and_segment_batch", None)
    )
    results: List[Optional[Mapping[str, Any]]] = [None] * len(requests)
    chunk_size = max(1, int(batch_items))
    for start in range(0, len(requests), chunk_size):
        if time.perf_counter() - started >= max_seconds:
            break
        stop = min(start + chunk_size, len(requests))
        chunk = requests[start:stop]
        try:
            if not callable(batch_method):
                raise AttributeError("batch detection unavailable")
            chunk_results = list(batch_method(chunk))
            if len(chunk_results) != len(chunk):
                raise RuntimeError("target recovery batch result count mismatch")
            results[start:stop] = chunk_results
        except Exception as exc:
            logger.warning(
                "  target recovery SAM3.1 batch %d:%d failed: %s",
                start, stop, exc,
            )
            for offset, item in enumerate(chunk, start=start):
                if time.perf_counter() - started >= max_seconds:
                    break
                try:
                    method = (
                        primary_item if callable(primary_item)
                        else detection_client.detect_and_segment
                    )
                    results[offset] = method(
                        image=item["image"],
                        text_prompt=item["text_prompt"],
                        box_threshold=box_threshold,
                        text_threshold=text_threshold,
                        max_detections=item["max_detections"],
                    )
                except Exception as item_exc:
                    logger.warning("  target recovery item failed: %s", item_exc)
                    raise RuntimeError(
                        "SAM3.1 target-recovery item execution failed"
                    ) from item_exc

    candidates_by_frame: Dict[int, List[Dict[str, Any]]] = {}
    aggregate_parts: Dict[int, List[Dict[str, Any]]] = {}
    for result, meta in zip(results, request_meta):
        if result is None:
            continue
        frame_idx, source, crop, _alias = meta
        x1, y1, x2, y2 = crop
        detections = select_instance_detections(
            result,
            query_label=str(requested_label),
            min_mask_area=4 if aggregate else 20,
            mask_nms_iou=0.90,
        )
        for detection in detections:
            local_mask = np.asarray(detection["mask"], dtype=bool)
            if local_mask.shape != (y2 - y1, x2 - x1):
                continue
            full_mask = np.zeros((height, width), dtype=bool)
            full_mask[y1:y2, x1:x2] = local_mask
            color_score = _rgb_color_consistency(
                frame_arrays[frame_idx], full_mask, str(requested_label),
            )
            center_uv = _mask_center_uv(full_mask)
            reference_region = reference_region_sources.get(str(source))
            if reference_region is not None:
                if center_uv is None:
                    continue
                reference_bbox = np.asarray(
                    reference_region["bbox"], dtype=np.float64,
                )
                containment_pad = max(6.0, 0.03 * diagonal)
                if not (
                    reference_bbox[0] - containment_pad <= center_uv[0]
                    <= reference_bbox[2] + containment_pad
                    and reference_bbox[1] - containment_pad <= center_uv[1]
                    <= reference_bbox[3] + containment_pad
                ):
                    continue
            anchor_center = persistent_center(frame_idx)
            alias_words = _semantic_tokens(_alias)
            detector_score = float(detection.get("score", 0.0))
            tiny_release_color_unverifiable = bool(
                source == "persistent_manipulation_anchor"
                and persistent_release_semantic_contract
                and alias_words == [requested_head]
                and detector_score >= 0.45
                and center_uv is not None
                and anchor_center is not None
                and float(np.linalg.norm(center_uv - anchor_center))
                <= 0.08 * diagonal
                and _tiny_mask_color_unverifiable(
                    frame_arrays[frame_idx], full_mask,
                )
            )
            if (
                requested_tokens & _RECOVERY_COLOR_TOKENS
                and color_score < 0.08
                and not tiny_release_color_unverifiable
            ):
                continue
            candidate = {
                **detection,
                "mask": full_mask,
                "source": source,
                # This mask was produced by the current SAM3.1 request, not
                # copied from a reviewed/propagated visibility timeline.  It
                # may therefore enter the DROID GT-depth gate when that metric
                # contract already exists.
                "metric_direct_candidate": True,
                "color_score": color_score,
                "prompt_alias": str(_alias),
                "reference_label": (
                    str(reference_region["label"])
                    if reference_region is not None else None
                ),
                "tiny_release_color_unverifiable": bool(
                    tiny_release_color_unverifiable
                ),
            }
            if aggregate:
                aggregate_parts.setdefault(frame_idx, []).append(candidate)
            else:
                candidates_by_frame.setdefault(frame_idx, []).append(candidate)
    if aggregate:
        # A collection is one graph identity: union components recovered from
        # both ROIs and all controlled aliases in the same frame.  Selecting
        # one crop biased the collection centre toward a local fragment.
        for frame_idx, parts in aggregate_parts.items():
            parts = sorted(parts, key=lambda item: float(item["score"]), reverse=True)
            union = np.zeros((height, width), dtype=bool)
            retained_scores, retained_colors = [], []
            for part in parts:
                mask = np.asarray(part["mask"], dtype=bool)
                if int(mask.sum()) > int(0.10 * height * width):
                    continue
                union |= mask
                retained_scores.append(float(part["score"]))
                retained_colors.append(float(part["color_score"]))
            exclusion = np.zeros((height, width), dtype=bool)
            if robot_masks is not None and frame_idx < len(robot_masks):
                if robot_masks[frame_idx] is not None:
                    exclusion |= np.asarray(robot_masks[frame_idx], dtype=bool)
            for other in other_instances:
                if any(
                    hint in str(other.label).lower()
                    for hint in _STRUCTURAL_RECOVERY_HINTS
                ):
                    continue
                other_masks = other.raw_masks or other.masks
                if frame_idx < len(other_masks) and _valid_mask(
                    other_masks[frame_idx]
                ):
                    exclusion |= np.asarray(other_masks[frame_idx], dtype=bool)
            union &= ~exclusion
            if int(union.sum()) < 20:
                continue
            candidates_by_frame.setdefault(frame_idx, []).append({
                "mask": union,
                "score": float(np.median(retained_scores)),
                "color_score": float(np.median(retained_colors)),
                "source": "aggregate_union",
                "metric_direct_candidate": True,
                "component_count": _component_count(union, minimum_area=4),
            })

    # Recovery augments a sparse identity; it must not throw away the few
    # semantically strongest every-frame SAM3.1 observations that triggered
    # the bounded pass in the first place.
    for instance in recovery_anchor_instances:
        observed_masks = instance.raw_masks or instance.masks
        for frame_idx, mask in enumerate(observed_masks):
            if not _valid_mask(mask):
                continue
            mask_array = np.asarray(mask, dtype=bool)
            candidates_by_frame.setdefault(frame_idx, []).append({
                "mask": mask_array.copy(),
                "score": (
                    float(instance.scores[frame_idx])
                    if frame_idx < len(instance.scores) else 0.0
                ),
                "color_score": _rgb_color_consistency(
                    frame_arrays[frame_idx], mask_array,
                    str(requested_label),
                ),
                "source": "existing_sam31_observation",
                "component_count": _component_count(mask_array, 4),
            })

    def candidate_features(frame_idx: int, candidate: Dict[str, Any]) -> Dict[str, float]:
        mask = np.asarray(candidate["mask"], dtype=bool)
        center_uv = _mask_center_uv(mask)
        area_ratio = float(mask.sum() / max(height * width, 1))
        robot_overlap = 0.0
        robot_contact_score = 0.0
        if robot_masks is not None and frame_idx < len(robot_masks):
            robot = robot_masks[frame_idx]
            if robot is not None and int(mask.sum()):
                robot_array = np.asarray(robot, dtype=bool)
                robot_overlap = float(
                    np.logical_and(mask, robot_array).sum()
                    / int(mask.sum())
                )
                robot_distance = cv2.distanceTransform(
                    (~robot_array).astype(np.uint8), cv2.DIST_L2, 3,
                )[mask]
                if len(robot_distance):
                    robot_contact_score = float(np.exp(
                        -float(np.min(robot_distance)) / (0.035 * diagonal)
                    ))
        eef_score = 0.0
        center = eef_center(frame_idx)
        if center is not None and center_uv is not None:
            eef_score = float(np.exp(-np.linalg.norm(center_uv - center) / (0.12 * diagonal)))
        if (
            eef_masks is not None
            and frame_idx < len(eef_masks)
            and _valid_mask(eef_masks[frame_idx])
        ):
            # The operated object's visible handle is normally beside the
            # gripper tips, not at the EEF centroid.  Boundary proximity is a
            # stronger contact cue and does not require dilating either mask.
            eef_mask = np.asarray(eef_masks[frame_idx], dtype=bool)
            distance = cv2.distanceTransform(
                (~eef_mask).astype(np.uint8), cv2.DIST_L2, 3,
            )
            candidate_distances = distance[mask]
            if len(candidate_distances):
                minimum_distance = float(np.min(candidate_distances))
                eef_score = max(
                    eef_score,
                    float(np.exp(-minimum_distance / (0.04 * diagonal))),
                )
        if robot_overlap <= 0.75:
            # Whole-arm proximity is contact evidence only; it never makes the
            # robot pixels part of the object mask or metric geometry.  A held
            # object may be absorbed by the propagated occluder, so overlap up
            # to the candidate-retention cutoff can indicate contact; the
            # separate clean-robot-anchor gate still remains mandatory.
            eef_score = max(eef_score, robot_contact_score)
        persistent_anchor_score = 0.0
        anchor_center = persistent_center(frame_idx)
        if (
            str(candidate.get("source")) == "persistent_manipulation_anchor"
            and anchor_center is not None
            and center_uv is not None
        ):
            persistent_anchor_score = float(np.exp(
                -np.linalg.norm(center_uv - anchor_center)
                / (0.08 * diagonal)
            ))
        motion_score = 0.0
        for proposal in proposals_by_frame.get(frame_idx, ()):
            proposal_center = np.asarray(proposal.get("center_uv"), dtype=np.float64)
            if proposal_center.shape == (2,) and center_uv is not None:
                motion_score = max(
                    motion_score,
                    float(proposal.get("score", 0.0))
                    * float(np.exp(
                        -np.linalg.norm(center_uv - proposal_center) / (0.15 * diagonal)
                    )),
                )
        collision = max((
            _mask_overlap(
                mask,
                (other.raw_masks or other.masks)[frame_idx],
            )
            for other in other_instances
            if frame_idx < len(other.raw_masks or other.masks)
        ), default=0.0)
        area_score = 1.0 if 0.0002 <= area_ratio <= (0.35 if aggregate else 0.15) else 0.0
        reference_endpoint_score = float(
            str(candidate.get("source", "")).startswith(
                "instruction_reference_endpoint:"
            )
        )
        score = (
            0.30 * float(candidate.get("score", 0.0))
            + 0.20 * motion_score
            + 0.15 * max(eef_score, persistent_anchor_score)
            + 0.10 * float(candidate.get("color_score", 1.0))
            + 0.10 * (1.0 - collision)
            + 0.15 * area_score
            + 0.10 * reference_endpoint_score
        )
        return {
            "score": float(np.clip(score, 0.0, 1.0)),
            "eef": eef_score,
            "persistent_anchor": persistent_anchor_score,
            "motion": motion_score,
            "collision": collision,
            "robot_overlap": robot_overlap,
            "robot_contact": robot_contact_score,
            "instruction_reference_endpoint": reference_endpoint_score,
            "color": float(candidate.get("color_score", 1.0)),
        }

    reference_endpoint_candidates = []
    for frame_idx in sorted(candidates_by_frame):
        for candidate in candidates_by_frame[frame_idx]:
            if not str(candidate.get("source", "")).startswith(
                "instruction_reference_endpoint:"
            ):
                continue
            features = candidate_features(frame_idx, candidate)
            if features["robot_overlap"] > 0.75:
                continue
            reference_endpoint_candidates.append({
                **candidate,
                "frame_idx": int(frame_idx),
                "track_score": float(features["score"]),
                "selection_margin": 0.0,
                "features": features,
            })

    selected = []
    margins = []
    previous_center = None
    for frame_idx in sorted(candidates_by_frame):
        unique_candidates = []
        for candidate in sorted(
            candidates_by_frame[frame_idx],
            key=lambda item: float(item.get("score", 0.0)), reverse=True,
        ):
            if any(_mask_duplicate_similarity(
                candidate["mask"], other["mask"],
            ) >= 0.85
                   for other in unique_candidates):
                continue
            features = candidate_features(frame_idx, candidate)
            if features["robot_overlap"] > 0.75:
                continue
            candidate = {**candidate, "features": features}
            unique_candidates.append(candidate)
        ranked = []
        for candidate in unique_candidates:
            center_uv = _mask_center_uv(candidate["mask"])
            temporal_score = 1.0
            if previous_center is not None and center_uv is not None:
                temporal_score = float(np.exp(
                    -np.linalg.norm(center_uv - previous_center) / (0.15 * diagonal)
                ))
            final_score = 0.80 * candidate["features"]["score"] + 0.20 * temporal_score
            ranked.append((final_score, candidate))
        ranked.sort(key=lambda item: item[0], reverse=True)
        if not ranked:
            continue
        best_score, best = ranked[0]
        second_score = ranked[1][0] if len(ranked) > 1 else 0.0
        margins.append(float(best_score - second_score))
        best = {**best, "frame_idx": frame_idx, "track_score": float(best_score)}
        best["selection_margin"] = float(best_score - second_score)
        selected.append(best)
        previous_center = _mask_center_uv(best["mask"])

    (
        verified_reference_endpoint_items,
        reference_endpoint_diagnostics,
    ) = _validated_instruction_reference_endpoint_recovery(
        selected_recovery=reference_endpoint_candidates,
        target_instances=target_instances,
        quarantined_target_instances=quarantined_target_instances,
        target_validation=target_validation,
        requested_label=requested_label,
        expected_object_labels=available_recovery_labels,
        task_instruction=task_instruction,
        minimum_direct_frames=minimum_direct,
        auxiliary_semantic_frames=len(auxiliary_priority),
        n_frames=n_frames,
        image_diagonal=diagonal,
        authoritative_color_identity=authoritative_target_identity,
    )
    reference_endpoint_override = bool(verified_reference_endpoint_items)
    if reference_endpoint_override:
        # Discard unrelated EEF-centred candidates.  Only the repeated exact
        # target masks inside the named destination are allowed to bridge the
        # already verified static prefix.
        selected = verified_reference_endpoint_items
        margins = [
            float(item.get("selection_margin", 0.0)) for item in selected
        ]

    # Cross-validate and recover a detector-backed static target phase before
    # applying the minimum-direct-observation gate.  This matters when an
    # object is visible on the table, then fully hidden by the gripper or an
    # opaque destination: the old masks remain direct SAM observations and
    # can count only after a new recovery mask links the same identity by
    # overlap, projected grasp anchor, temporal continuity, or a verified
    # destination endpoint.
    static_phase_items, static_phase_diagnostics = (
        _validated_static_phase_direct_anchors(
            target_instances=target_instances,
            quarantined_target_instances=quarantined_target_instances,
            selected_recovery=selected,
            target_validation=target_validation,
            requested_label=requested_label,
            expected_object_labels=available_recovery_labels,
            persistent_target_points_2d=persistent_target_points_2d,
            robot_masks=robot_masks,
            minimum_direct_frames=minimum_direct,
            image_diagonal=diagonal,
            instruction_reference_endpoint_verified=(
                reference_endpoint_override
            ),
            authoritative_color_identity=authoritative_target_identity,
        )
    )
    published_direct = sorted(
        [*selected, *static_phase_items],
        key=lambda item: int(item["frame_idx"]),
    )

    elapsed = time.perf_counter() - started
    median_score = float(np.median([
        item["track_score"] for item in selected
    ])) if selected else 0.0
    median_margin = float(np.median(margins)) if margins else 0.0
    interaction_frames = sum(
        max(
            item["features"]["eef"], item["features"]["motion"],
            item["features"].get("persistent_anchor", 0.0),
        ) >= 0.25
        for item in selected
    )
    interaction_frame_indices = [
        int(item["frame_idx"])
        for item in selected
        if max(
            item["features"]["eef"], item["features"]["motion"],
            item["features"].get("persistent_anchor", 0.0),
        ) >= 0.25
    ]
    motion_interaction_frames = sum(
        item["features"]["motion"] >= 0.25 for item in selected
    )
    motion_interaction_frame_indices = [
        int(item["frame_idx"])
        for item in selected if item["features"]["motion"] >= 0.25
    ]
    persistent_anchor_interaction_frames = sum(
        item["features"].get("persistent_anchor", 0.0) >= 0.50
        for item in selected
    )
    persistent_anchor_interaction_frame_indices = [
        int(item["frame_idx"]) for item in selected
        if item["features"].get("persistent_anchor", 0.0) >= 0.50
    ]
    aggregate_component_frames = sum(
        int(item.get(
            "component_count", _component_count(item["mask"], 4),
        )) >= 2
        for item in selected
    )
    tool_mediated_interaction_frames = sum(
        max(
            item["features"]["eef"], item["features"]["motion"],
            item["features"].get("persistent_anchor", 0.0),
        ) >= 0.25
        and int(item.get(
            "component_count", _component_count(item["mask"], 4),
        )) >= 2
        for item in selected
    )
    clean_robot_frames = sum(
        item["features"]["robot_overlap"] <= 0.50 for item in selected
    )
    robot_contact_frames = sum(
        item["features"].get("robot_contact", 0.0) >= 0.25
        and item["features"]["robot_overlap"] <= 0.75
        for item in selected
    )
    collision_median = float(np.median([
        item["features"]["collision"] for item in selected
    ])) if selected else 0.0
    color_median = float(np.median([
        item["features"]["color"] for item in selected
    ])) if selected else 0.0
    span_ratio = (
        (selected[-1]["frame_idx"] - selected[0]["frame_idx"])
        / max(n_frames - 1, 1)
        if len(selected) >= 2 else 0.0
    )
    sparse_motion_override, selected_displacement_ratio = (
        _sparse_occlusion_displacement_override(
            selected=selected,
            direct_count_before=direct_count,
            minimum_direct_frames=minimum_direct,
            requested_label=requested_label,
            task_instruction=task_instruction,
            action_class=recovery_action_class,
            median_score=median_score,
            median_margin=median_margin,
            minimum_margin=minimum_margin,
            interaction_frames=interaction_frames,
            robot_contact_frames=robot_contact_frames,
            clean_robot_frames=clean_robot_frames,
            collision_median=collision_median,
            color_median=color_median,
            span_ratio=span_ratio,
            image_diagonal=diagonal,
        )
    )
    unique_category_motion_override = _unique_category_motion_margin_override(
        available_labels=available_recovery_labels,
        requested_label=requested_label,
        task_instruction=task_instruction,
        action_class=recovery_action_class,
        selected_count=len(selected),
        minimum_direct_frames=minimum_direct,
        median_score=median_score,
        median_margin=median_margin,
        minimum_margin=minimum_margin,
        interaction_frames=interaction_frames,
        motion_interaction_frames=motion_interaction_frames,
        robot_contact_frames=robot_contact_frames,
        clean_robot_frames=clean_robot_frames,
        collision_median=collision_median,
        color_median=color_median,
        span_ratio=span_ratio,
        displacement_ratio=selected_displacement_ratio,
    )
    anchored_direct_frames = sum(
        str(item.get("source")) in {
            "eef_contact", "eef_visible_gap_prior",
            "persistent_manipulation_anchor", "temporal_visible_gap_prior",
        }
        for item in selected
    )
    selected_center_values = [
        _mask_center_uv(item.get("mask")) for item in selected
    ]
    selected_center_values = [
        value for value in selected_center_values if value is not None
    ]
    selected_centroid_jitter_ratio = math.inf
    if selected_center_values:
        center_stack = np.stack(selected_center_values)
        center_median = np.median(center_stack, axis=0)
        selected_centroid_jitter_ratio = float(np.percentile(
            np.linalg.norm(center_stack - center_median, axis=1), 90,
        )) / max(diagonal, 1.0)
    articulated_contact_set = set(articulated_contact_priority)
    selected_contact_dwell_frames = sum(
        int(item.get("frame_idx", -1)) in articulated_contact_set
        for item in selected
    )
    sparse_articulated_control_override = (
        _sparse_articulated_control_direct_override(
            available_labels=available_recovery_labels,
            requested_label=requested_label,
            task_instruction=task_instruction,
            action_class=recovery_action_class,
            direct_count_before=direct_count,
            selected_count=len(selected),
            minimum_direct_frames=minimum_direct,
            median_score=median_score,
            median_margin=median_margin,
            minimum_margin=minimum_margin,
            interaction_frames=interaction_frames,
            robot_contact_frames=robot_contact_frames,
            clean_robot_frames=clean_robot_frames,
            anchored_direct_frames=anchored_direct_frames,
            auxiliary_semantic_frames=len(auxiliary_priority),
            collision_median=collision_median,
            color_median=color_median,
            span_ratio=span_ratio,
            contact_dwell_frames=len(articulated_contact_priority),
            selected_contact_dwell_frames=selected_contact_dwell_frames,
            centroid_jitter_ratio=selected_centroid_jitter_ratio,
        )
    )
    selected_centers = [
        (int(item["frame_idx"]), _mask_center_uv(item.get("mask")))
        for item in selected if _valid_mask(item.get("mask"))
    ]
    selected_centers = [
        (frame_idx, center) for frame_idx, center in selected_centers
        if center is not None
    ]
    selected_centers.sort(key=lambda row: row[0])
    robust_endpoint_displacement_ratio = 0.0
    if len(selected_centers) >= 4:
        endpoint_count = max(2, min(3, len(selected_centers) // 3))
        early_center = np.median(np.stack([
            row[1] for row in selected_centers[:endpoint_count]
        ]), axis=0)
        late_center = np.median(np.stack([
            row[1] for row in selected_centers[-endpoint_count:]
        ]), axis=0)
        robust_endpoint_displacement_ratio = float(
            np.linalg.norm(late_center - early_center)
            / max(diagonal, 1.0)
        )
    unique_category_contact_displacement_override = (
        _unique_category_contact_displacement_margin_override(
            available_labels=available_recovery_labels,
            requested_label=requested_label,
            task_instruction=task_instruction,
            action_class=recovery_action_class,
            direct_count_before=direct_count,
            selected_count=len(selected),
            minimum_direct_frames=minimum_direct,
            median_score=median_score,
            median_margin=median_margin,
            minimum_margin=minimum_margin,
            interaction_frames=interaction_frames,
            robot_contact_frames=robot_contact_frames,
            clean_robot_frames=clean_robot_frames,
            collision_median=collision_median,
            color_median=color_median,
            span_ratio=span_ratio,
            displacement_ratio=selected_displacement_ratio,
            robust_endpoint_displacement_ratio=(
                robust_endpoint_displacement_ratio
            ),
        )
    )
    unique_deformable_contact_override = (
        _unique_deformable_contact_margin_override(
            available_labels=available_recovery_labels,
            requested_label=requested_label,
            task_instruction=task_instruction,
            action_class=recovery_action_class,
            selected_count=len(selected),
            minimum_direct_frames=minimum_direct,
            median_score=median_score,
            median_margin=median_margin,
            minimum_margin=minimum_margin,
            interaction_frames=interaction_frames,
            robot_contact_frames=robot_contact_frames,
            clean_robot_frames=clean_robot_frames,
            auxiliary_semantic_frames=len(auxiliary_priority),
            collision_median=collision_median,
            color_median=color_median,
            span_ratio=span_ratio,
            robust_endpoint_displacement_ratio=(
                robust_endpoint_displacement_ratio
            ),
        )
    )
    long_episode_direct_override = _long_episode_one_frame_direct_override(
        available_labels=available_recovery_labels,
        requested_label=requested_label,
        task_instruction=task_instruction,
        action_class=recovery_action_class,
        published_direct_count=len(published_direct),
        minimum_direct_frames=minimum_direct,
        median_score=median_score,
        median_margin=median_margin,
        minimum_margin=minimum_margin,
        interaction_frames=interaction_frames,
        robot_contact_frames=robot_contact_frames,
        clean_robot_frames=clean_robot_frames,
        auxiliary_semantic_frames=len(auxiliary_priority),
        collision_median=collision_median,
        color_median=color_median,
        span_ratio=span_ratio,
        robust_endpoint_displacement_ratio=(
            robust_endpoint_displacement_ratio
        ),
    )
    unique_articulated_motion_override = (
        _unique_articulated_motion_margin_override(
            available_labels=available_recovery_labels,
            requested_label=requested_label,
            task_instruction=task_instruction,
            action_class=recovery_action_class,
            direct_count_before=direct_count,
            selected_count=len(selected),
            minimum_direct_frames=minimum_direct,
            median_score=median_score,
            median_margin=median_margin,
            minimum_margin=minimum_margin,
            interaction_frames=interaction_frames,
            robot_contact_frames=robot_contact_frames,
            clean_robot_frames=clean_robot_frames,
            anchored_direct_frames=anchored_direct_frames,
            collision_median=collision_median,
            color_median=color_median,
            span_ratio=span_ratio,
            displacement_ratio=selected_displacement_ratio,
            robust_endpoint_displacement_ratio=(
                robust_endpoint_displacement_ratio
            ),
        )
    )
    tiny_release_items = [
        item for item in selected
        if bool(item.get("tiny_release_color_unverifiable"))
        and str(item.get("source")) == "persistent_manipulation_anchor"
        and _semantic_tokens(item.get("prompt_alias")) == [requested_head]
    ]
    tiny_release_centers = [
        _mask_center_uv(item.get("mask")) for item in tiny_release_items
    ]
    tiny_release_centers = [
        center for center in tiny_release_centers if center is not None
    ]
    tiny_release_centroid_spread_ratio = math.inf
    if tiny_release_centers:
        center_stack = np.stack(tiny_release_centers)
        center_median = np.median(center_stack, axis=0)
        tiny_release_centroid_spread_ratio = float(
            np.max(np.linalg.norm(center_stack - center_median, axis=1))
            / max(diagonal, 1.0)
        )
    tiny_release_detector_score_median = (
        float(np.median([
            float(item.get("score", 0.0)) for item in tiny_release_items
        ]))
        if tiny_release_items else 0.0
    )
    tiny_release_area_ratio_median = (
        float(np.median([
            int(np.asarray(item["mask"], dtype=bool).sum())
            / max(height * width, 1)
            for item in tiny_release_items
        ]))
        if tiny_release_items else math.inf
    )
    tiny_release_clean_frames = sum(
        item["features"]["robot_overlap"] <= 0.50
        for item in tiny_release_items
    )
    # Colour is allowed to become *unverifiable*, never contradictory, only
    # when three independent streams agree: the upstream object list names a
    # unique category, the moving wrist view supplies semantic timing, and
    # repeated direct SAM3.1 masks stay at the GT-projected release point in a
    # fixed camera.  No pixels or metric points are copied from either robot
    # projection; it merely schedules the crop and validates identity.
    persistent_release_color_unverifiable_override = bool(
        requested_tokens & _RECOVERY_COLOR_TOKENS
        and persistent_release_semantic_contract
        and direct_count == 0
        and len(tiny_release_items) >= minimum_direct
        and len(auxiliary_priority) >= 2
        and persistent_anchor_interaction_frames >= minimum_direct
        and tiny_release_detector_score_median >= 0.65
        and median_score >= minimum_track_score
        and median_margin >= minimum_margin
        and tiny_release_clean_frames >= max(
            2, int(math.ceil(0.80 * len(tiny_release_items))),
        )
        and collision_median < 0.25
        and tiny_release_area_ratio_median <= 0.003
        and tiny_release_centroid_spread_ratio <= 0.02
    )
    # A small released object can only become separable after the gripper
    # leaves, so its valid direct masks may occupy less than 20% of a long
    # episode.  Accept that short span only under a much stronger conjunction:
    # enough independent SAM masks, direct wrist semantic timing, proximity to
    # the fixed-camera release anchor, clean robot separation, colour agreement
    # (when named), and an unambiguous candidate margin.  No mask or 3-D point
    # is synthesized by this override.
    persistent_release_override = bool(
        len(selected) >= minimum_direct
        and len(auxiliary_priority) >= 2
        and persistent_anchor_interaction_frames >= minimum_direct
        and median_score >= minimum_track_score
        and median_margin >= minimum_margin
        and clean_robot_frames >= max(2, minimum_direct // 2)
        and collision_median < 0.50
        and (
            color_median >= (
                0.10 if requested_tokens & _RECOVERY_COLOR_TOKENS else 0.0
            )
            or persistent_release_color_unverifiable_override
        )
    )
    recovered_required_visible_frames = _recovered_required_visible_frames(
        published_direct, required_visible_mask_frames,
    )
    recovered_required_metric_frames = sorted({
        int(item["frame_idx"])
        for item in selected
        if int(item["frame_idx"]) in set(required_metric_mask_frames)
        and bool(item.get("metric_direct_candidate", False))
    })
    rejection_reasons = []
    if (
        len(published_direct) < minimum_direct
        and not sparse_articulated_control_override
        and not long_episode_direct_override
        and not reference_endpoint_override
    ):
        rejection_reasons.append("insufficient_direct_anchors")
    if (
        span_ratio < 0.20
        and not persistent_release_override
        and not sparse_articulated_control_override
        and not reference_endpoint_override
    ):
        rejection_reasons.append("insufficient_temporal_span")
    if median_score < minimum_track_score and not reference_endpoint_override:
        rejection_reasons.append("track_score_low")
    margin_override = bool(
        median_margin >= max(0.10, 0.80 * minimum_margin)
        and median_score >= 0.70
        and interaction_frames >= 3
        and clean_robot_frames >= 2
        and color_median >= 0.35
        and span_ratio >= 0.50
    )
    if (
        median_margin < minimum_margin
        and not margin_override
        and not unique_category_motion_override
        and not sparse_articulated_control_override
        and not unique_category_contact_displacement_override
        and not unique_deformable_contact_override
        and not unique_articulated_motion_override
        and not reference_endpoint_override
    ):
        rejection_reasons.append("candidate_margin_ambiguous")
    if (
        interaction_frames < 2
        and not sparse_motion_override
        and not reference_endpoint_override
    ):
        rejection_reasons.append("interaction_evidence_insufficient")
    if aggregate and tool_mediated_interaction_frames < 2:
        rejection_reasons.append("tool_mediated_interaction_insufficient")
    if clean_robot_frames < 1:
        rejection_reasons.append("robot_only_candidate")
    if collision_median >= 0.80:
        rejection_reasons.append("cross_label_collision_unresolved")
    if (
        requested_tokens & _RECOVERY_COLOR_TOKENS
        and color_median < 0.10
        and not persistent_release_color_unverifiable_override
    ):
        rejection_reasons.append("color_contradiction")
    if (
        required_visible_mask_frames
        and not recovered_required_visible_frames
    ):
        rejection_reasons.append("visible_mask_gap_recovery_no_direct_anchor")
    diagnostics.update({
        "elapsed_seconds": round(elapsed, 4),
        "keyframes": [int(value) for value in keyframes],
        "auxiliary_target_visible_frames": auxiliary_priority,
        "auxiliary_evidence_role": (
            "fixed_camera_keyframe_schedule_only"
            if auxiliary_priority else "unavailable"
        ),
        "persistent_target_anchor_frames": persistent_anchor_priority,
        "persistent_target_anchor_role": (
            "fixed_camera_crop_schedule_only"
            if persistent_anchor_priority else "unavailable"
        ),
        "instruction_reference_endpoint": reference_endpoint_diagnostics,
        "instruction_reference_endpoint_keyframes": list(
            reference_endpoint_priority
        ),
        "coverage_gap_keyframes": [
            int(value) for value in gap_priority if value in keyframes
        ],
        "visible_mask_gap_keyframes": [
            int(value) for value in required_visible_priority
            if value in keyframes
        ],
        "unexplained_visible_mask_frames_recovered_direct": (
            recovered_required_visible_frames
        ),
        "metric_mask_gap_keyframes": [
            int(value) for value in required_metric_priority
            if value in keyframes
        ],
        "metric_mask_gap_frames_recovered_direct": (
            recovered_required_metric_frames
        ),
        "crop_count": int(len(crop_records)),
        "crop_source_counts": {
            source: int(sum(
                candidate_source == source
                for _, candidate_source, _ in crop_records
            ))
            for source in sorted({
                candidate_source
                for _, candidate_source, _ in crop_records
            })
        },
        "prompt_count": int(len(requests)),
        "prompts": aliases,
        "available_object_labels": available_recovery_labels,
        "aggregate": bool(aggregate),
        "direct_frames_after": int(len(selected)),
        "direct_frames_after_recovery_only": int(len(selected)),
        "direct_frames_after_with_static_phase": int(len(published_direct)),
        "static_phase_direct_merge": static_phase_diagnostics,
        "selected_source_counts": {
            source: int(sum(
                str(item.get("source")) == source for item in selected
            ))
            for source in sorted({
                str(item.get("source")) for item in selected
            })
        },
        "track_score_median": round(median_score, 4),
        "selection_margin_median": round(median_margin, 4),
        "interaction_frames": int(interaction_frames),
        "interaction_frame_indices": interaction_frame_indices,
        "motion_interaction_frames": int(motion_interaction_frames),
        "motion_interaction_frame_indices": motion_interaction_frame_indices,
        "persistent_anchor_interaction_frames": int(
            persistent_anchor_interaction_frames
        ),
        "persistent_anchor_interaction_frame_indices": (
            persistent_anchor_interaction_frame_indices
        ),
        "persistent_release_span_override": bool(
            persistent_release_override
        ),
        "persistent_release_color_unverifiable_override": bool(
            persistent_release_color_unverifiable_override
        ),
        "tiny_release_color_unverifiable_frames": int(
            len(tiny_release_items)
        ),
        "tiny_release_detector_score_median": round(
            tiny_release_detector_score_median, 4,
        ),
        "tiny_release_area_ratio_median": (
            round(tiny_release_area_ratio_median, 6)
            if math.isfinite(tiny_release_area_ratio_median) else None
        ),
        "tiny_release_centroid_spread_ratio": (
            round(tiny_release_centroid_spread_ratio, 6)
            if math.isfinite(tiny_release_centroid_spread_ratio) else None
        ),
        "aggregate_component_frames": int(aggregate_component_frames),
        "tool_mediated_interaction_frames": int(
            tool_mediated_interaction_frames
        ),
        "clean_robot_frames": int(clean_robot_frames),
        "robot_contact_frames": int(robot_contact_frames),
        "collision_iou_median": round(collision_median, 4),
        "color_consistency_median": round(color_median, 4),
        "temporal_span_ratio": round(float(span_ratio), 4),
        "selected_centroid_displacement_ratio": round(
            selected_displacement_ratio, 4,
        ),
        "selected_robust_endpoint_displacement_ratio": round(
            robust_endpoint_displacement_ratio, 4,
        ),
        "sparse_occlusion_motion_override": bool(sparse_motion_override),
        "unique_category_motion_margin_override": bool(
            unique_category_motion_override
        ),
        "sparse_articulated_control_direct_override": bool(
            sparse_articulated_control_override
        ),
        "articulated_contact_dwell_keyframes": list(
            articulated_contact_priority
        ),
        "articulated_phase_keyframes": {
            "preaction": list(articulated_preaction_priority),
            "interaction": list(articulated_interaction_priority),
            "postaction": list(articulated_postaction_priority),
            "grasp_frame": (
                int(target_grasp_frame)
                if target_grasp_frame is not None else None
            ),
            "release_frame": (
                int(target_release_frame)
                if target_release_frame is not None else None
            ),
        },
        "selected_contact_dwell_frames": int(
            selected_contact_dwell_frames
        ),
        "selected_centroid_jitter_ratio": (
            round(selected_centroid_jitter_ratio, 4)
            if math.isfinite(selected_centroid_jitter_ratio) else None
        ),
        "anchored_direct_frames": int(anchored_direct_frames),
        "unique_category_contact_displacement_margin_override": bool(
            unique_category_contact_displacement_override
        ),
        "unique_deformable_contact_margin_override": bool(
            unique_deformable_contact_override
        ),
        "long_episode_one_frame_direct_override": bool(
            long_episode_direct_override
        ),
        "unique_articulated_motion_margin_override": bool(
            unique_articulated_motion_override
        ),
        "recovery_action_class": recovery_action_class,
        "candidate_margin_override": bool(margin_override),
        # A blocking RPC may finish just after the soft deadline.  The
        # overrun is a performance diagnostic, not evidence that an otherwise
        # valid target identity is wrong.
        "deadline_exceeded": bool(elapsed > max_seconds),
        "rejection_reasons": rejection_reasons,
    })
    if rejection_reasons:
        diagnostics["failure_code"] = (
            "aggregate_recovery_failed" if aggregate
            else "target_cross_label_collision"
            if "cross_label_collision_unresolved" in rejection_reasons
            else "target_never_detected"
            if direct_count == 0 and not selected
            else "target_recovery_failed"
            if quarantine_existing_target else "target_sparse"
        )
        logger.info(
            "  Requested target recovery rejected %r: %s "
            "(direct=%d score=%.3f margin=%.3f interaction=%d "
            "motion=%d aggregate_interaction=%d span=%.3f)",
            requested_label, rejection_reasons, len(selected), median_score,
            median_margin, interaction_frames, motion_interaction_frames,
            tool_mediated_interaction_frames, span_ratio,
        )
        # Collision resolution and coverage recovery are independent state
        # transitions.  If strong pre-existing action evidence already proved
        # that an unmentioned overlapping label is a duplicate, keep that
        # removal even when optional direct-mask gap recovery remains
        # ambiguous.  Returning ``False`` here used to silently restore the
        # duplicate and make the subsequently verified target fail identity.
        return list(instances), diagnostics, bool(resolved_conflict_ids)

    diagnostics.update({
        "direct_frames_after": int(len(published_direct)),
    })

    masks: List[Optional[np.ndarray]] = [None] * n_frames
    scores = [0.0] * n_frames
    component_counts = [0] * n_frames
    for item in published_direct:
        frame_idx = int(item["frame_idx"])
        masks[frame_idx] = np.asarray(item["mask"], dtype=bool)
        scores[frame_idx] = float(item["track_score"])
        component_counts[frame_idx] = int(
            item.get("component_count", _component_count(item["mask"], 4))
        )
    previous = (
        max(
            recovery_anchor_instances,
            key=lambda instance: sum(
                _valid_mask(mask)
                for mask in (instance.raw_masks or instance.masks)
            ),
        )
        if recovery_anchor_instances
        else target_instances[0] if target_instances else None
    )
    instance_id = (
        previous.instance_id if previous is not None
        else f"{_slugify_label(str(requested_label))}_01"
    )
    flags = (
        set()
        if previous is not None and id(previous) in quarantined_object_ids
        else set(getattr(previous, "identity_flags", ()))
    )
    flags.update({"target_recovery_sam31_roi", "target_recovery_direct_anchors"})
    if any(str(item.get("source")) == "global_context" for item in selected):
        flags.add("target_recovery_global_context")
    if any(
        str(item.get("source")) == "persistent_manipulation_anchor"
        for item in selected
    ):
        flags.add("target_recovery_persistent_manipulation_anchor")
    if recovered_required_visible_frames:
        flags.add("target_recovery_visible_mask_gap_direct")
    if recovered_required_metric_frames:
        flags.add("target_recovery_metric_mask_gap_direct")
    if persistent_release_color_unverifiable_override:
        flags.add("target_recovery_tiny_release_color_unverifiable")
    if sparse_articulated_control_override:
        flags.add("target_recovery_sparse_articulated_control")
    if unique_deformable_contact_override:
        flags.add("target_recovery_unique_deformable_contact")
    if static_phase_items:
        flags.add("target_recovery_static_phase_merged")
    if reference_endpoint_override:
        flags.add("target_recovery_instruction_reference_endpoint")
    if aggregate:
        flags.update({
            "aggregate_union_mask", "tool_mediated_interaction",
            "tool_mediated_motion",
        })
    metric_masks, metric_recovery_frames = _recovered_metric_mask_timeline(
        previous, published_direct, n_frames,
    )
    diagnostics["metric_direct_recovery_frame_indices"] = (
        metric_recovery_frames
    )
    recovered = TrackedObjectInstance(
        instance_id=instance_id,
        label=str(requested_label),
        display_name=(
            previous.display_name if previous is not None
            else f"{requested_label} #1"
        ),
        masks=[None if mask is None else mask.copy() for mask in masks],
        scores=scores,
        raw_masks=[None if mask is None else mask.copy() for mask in masks],
        metric_masks=metric_masks,
        reference_frame_indices=tuple(
            int(item["frame_idx"]) for item in published_direct
        ),
        first_visible_frame=int(published_direct[0]["frame_idx"]),
        last_visible_frame=int(published_direct[-1]["frame_idx"]),
        identity_confidence=max(0.55, median_score),
        # A recovered identity must earn fresh confidence; inheriting the
        # quarantined distractor's detector score recreates the original bug.
        semantic_confidence=float(np.clip(median_score, 0.55, 0.95)),
        identity_flags=sorted(flags),
        display_index=(getattr(previous, "display_index", None)),
        instance_kind="aggregate" if aggregate else "object",
        aggregate_component_counts=component_counts if aggregate else [],
        recovery_diagnostics=dict(diagnostics),
    )
    output = [
        instance for instance in instances if instance not in target_instances
    ]
    output.append(recovered)
    output.sort(key=lambda instance: (
        int(instance.display_index or 10_000), instance.instance_id,
    ))
    diagnostics.update({"accepted": True, "reason": "accepted"})
    recovered.recovery_diagnostics = dict(diagnostics)
    logger.info(
        "  Requested target recovery accepted %r: %d direct frames, score=%.3f",
        requested_label, len(published_direct), median_score,
    )
    return output, diagnostics, True


def _apply_verified_target_recovery(
    analysis: Any,
    instances: Sequence[TrackedObjectInstance],
    requested_label: Optional[str],
    diagnostics: Mapping[str, Any],
    dataset_name: Optional[str],
    *,
    target_grasp_frame: Optional[int] = None,
    target_release_frame: Optional[int] = None,
    task_instruction: Optional[str] = None,
) -> None:
    """Promote only a fully accepted semantic recovery into motion policy."""
    if not diagnostics.get("accepted") or not requested_label:
        return
    target = next((
        instance for instance in instances
        if _requested_label_match(instance.label, requested_label)
        and "target_recovery_direct_anchors" in instance.identity_flags
    ), None)
    if target is None:
        return
    evidence = getattr(analysis, "objects", {}).get(target.instance_id)
    if evidence is None:
        return
    verified_frames = {
        int(value) for value in diagnostics.get(
            "interaction_frame_indices", (),
        )
    }
    requested_head = (
        _semantic_tokens(requested_label)[-1]
        if _semantic_tokens(requested_label) else ""
    )
    stationary_control = bool(
        str(diagnostics.get("recovery_action_class")) == "articulated"
        and requested_head in {"button", "switch", "toggle"}
    )
    for frame_idx, state in enumerate(evidence.temporal_states):
        if frame_idx not in verified_frames:
            continue
        state["interaction_state"] = "actively_manipulated"
        state["motion_state"] = (
            "static" if stationary_control else "moving"
        )
        state["target_recovery_interaction_verified"] = True
        if stationary_control:
            state["articulated_state_change_without_translation"] = True
        state["confidence"] = max(float(state.get("confidence", 0.0)), 0.55)

    reference_endpoint = dict(
        diagnostics.get("instruction_reference_endpoint") or {}
    )
    static_phase = dict(diagnostics.get("static_phase_direct_merge") or {})
    endpoint_frames = sorted(set(
        int(value) for value in reference_endpoint.get("frame_indices", ())
    ))
    static_frames = sorted(set(
        int(value) for value in static_phase.get("frame_indices", ())
    ))
    reference_label = str(
        reference_endpoint.get("reference_label") or ""
    ).strip()
    reference_instance_ids = {
        str(instance.instance_id) for instance in instances
        if reference_label
        and _requested_label_match(instance.label, reference_label)
    }
    recovery_occlusion_frames: List[int] = []
    if (
        reference_endpoint.get("accepted") is True
        and static_phase.get("accepted") is True
        and static_frames
        and endpoint_frames
        and max(static_frames) < min(endpoint_frames)
    ):
        prefix_end = max(static_frames)
        endpoint_start = min(endpoint_frames)
        grasp = (
            int(target_grasp_frame)
            if target_grasp_frame is not None else None
        )
        release = (
            int(target_release_frame)
            if target_release_frame is not None else None
        )
        maximum_pregrasp = max(
            3, int(math.ceil(0.20 * len(evidence.temporal_states))),
        )
        for frame_idx in range(prefix_end + 1, endpoint_start):
            state = evidence.temporal_states[frame_idx]
            if str(state.get("mask_source") or "none") not in {
                "none", "flow_rejected", "flow_predicted_occluded",
            }:
                continue
            if state.get("flow_collision_instance") is not None:
                continue
            closed_carry = bool(
                grasp is not None
                and release is not None
                and grasp <= frame_idx < release
            )
            named_pregrasp_occlusion = bool(
                grasp is not None
                and max(prefix_end + 1, grasp - maximum_pregrasp)
                <= frame_idx < grasp
                and float(state.get("eef_proximity", 0.0) or 0.0) >= 0.40
                and bool(
                    reference_instance_ids
                    & {str(value) for value in state.get("occluded_by", ())}
                )
            )
            if not (closed_carry or named_pregrasp_occlusion):
                continue
            state.update({
                "interaction_state": "actively_manipulated",
                "motion_state": "moving",
                "publication_visibility_state": "interaction_occluded",
                "target_recovery_occlusion_verified": True,
                "target_recovery_occlusion_reason": (
                    "closed_gripper_between_verified_endpoints"
                    if closed_carry
                    else "named_destination_pregrasp_occlusion"
                ),
                "target_recovery_occlusion_direct_anchors": [
                    int(prefix_end), int(endpoint_start),
                ],
            })
            recovery_occlusion_frames.append(frame_idx)
    evidence.motion_state = "static" if stationary_control else "moving"
    evidence.motion_evidence.update({
        "target_recovery_verified": True,
        "target_recovery_interaction_frames": sorted(verified_frames),
        "target_recovery_aggregate": bool(diagnostics.get("aggregate")),
        "target_recovery_contact_frames": int(
            diagnostics.get("robot_contact_frames", 0) or 0
        ),
        "target_recovery_static_phase_merged": bool(
            (diagnostics.get("static_phase_direct_merge") or {}).get(
                "accepted"
            )
        ),
        "target_recovery_occlusion_frames": recovery_occlusion_frames,
        "target_recovery_stationary_articulated_control": stationary_control,
    })
    evidence.activity_score = max(float(evidence.activity_score), 0.75)
    evidence.selection_score = max(float(evidence.selection_score), 0.75)
    motion_values = [
        str(state.get("motion_state", "unknown"))
        for state in evidence.temporal_states
    ]
    motion_segments = []
    if motion_values:
        segment_start = 0
        segment_state = motion_values[0]
        for frame_idx in range(1, len(motion_values) + 1):
            current = (
                motion_values[frame_idx]
                if frame_idx < len(motion_values) else None
            )
            if current == segment_state:
                continue
            motion_segments.append({
                "start_frame": int(segment_start),
                "end_frame": int(frame_idx - 1),
                "state": segment_state,
            })
            segment_start = frame_idx
            segment_state = current
    evidence.motion_segments = motion_segments
    evidence.identity_events = list(evidence.identity_events) + [{
        "type": "target_recovery_verified",
        "requested_label": requested_label,
        "frame_indices": sorted(verified_frames),
        "aggregate": bool(diagnostics.get("aggregate")),
    }]
    target.temporal_states = evidence.temporal_states
    target.motion_state = evidence.motion_state
    target.motion_evidence = evidence.motion_evidence
    target.motion_segments = evidence.motion_segments
    target.identity_events = evidence.identity_events

    existing = [
        str(value) for value in getattr(analysis, "manipulated_objects", ())
        if str(value) != target.instance_id
    ]
    from annotator.utils.instruction_objects import (
        droid_instruction_has_multiple_operated_objects,
    )

    normalized_dataset = str(dataset_name or "").lower()
    dynamic_budget = 3 if (
        "fractal" in normalized_dataset
        or (
            "droid" in normalized_dataset
            and droid_instruction_has_multiple_operated_objects(
                task_instruction
            )
        )
    ) else 1
    analysis.manipulated_objects = [target.instance_id, *existing][
        :dynamic_budget
    ]
    policy = analysis.motion_policy
    policy["selected_instances"] = list(analysis.manipulated_objects)
    policy["prior_overrides"] = sorted(set(
        list(policy.get("prior_overrides") or ()) + [target.instance_id]
    ))
    policy["requested_target_static_exclusions"] = sorted(set(
        list(policy.get("requested_target_static_exclusions") or ())
        + [target.instance_id]
    ))
    policy["target_recovery_selection_override"] = {
        "instance_id": target.instance_id,
        "requested_label": requested_label,
        "verified_interaction_frames": sorted(verified_frames),
        "motion_did_not_override_explicit_target": True,
        "verified_maskless_occlusion_frames": recovery_occlusion_frames,
        "verified_maskless_occlusion_policy": (
            "direct_static_and_named_destination_endpoints_plus_gripper_state"
            if recovery_occlusion_frames else "not_applied"
        ),
    }


def _synchronize_droid_validated_target_selection(
    analysis: Any,
    validation: Mapping[str, Any],
    dataset_name: Optional[str],
    *,
    task_instruction: Optional[str] = None,
    instances: Optional[Sequence[TrackedObjectInstance]] = None,
) -> Dict[str, Any]:
    """Make DROID's published target agree with its verified identity.

    Temporal ranking and the later target validator intentionally use
    different evidence.  With several same-label proposals the temporal rank
    can therefore retain proposal A even after the validator proves proposal
    B using direct masks plus interaction evidence.  Leaving the two choices
    inconsistent makes the formal graph reject a target that was already
    verified.  This synchronization is deliberately DROID-only, accepts only
    a ``verified`` result whose instance is present in the temporal analysis,
    and changes no masks, motion evidence, or metric geometry.
    """
    previous_ids = [
        str(value)
        for value in getattr(analysis, "manipulated_objects", ())
    ]
    selected_id = str(validation.get("selected_instance_id") or "")
    report: Dict[str, Any] = {
        "applied": False,
        "previous_instance_ids": previous_ids,
        "selected_instance_id": selected_id or None,
    }
    if "droid" not in str(dataset_name or "").lower():
        report["reason"] = "not_droid"
        return report
    if validation.get("status") != "verified" or not selected_id:
        report["reason"] = "target_not_verified"
        return report
    if selected_id not in getattr(analysis, "objects", {}):
        report["reason"] = "verified_instance_missing_from_temporal_analysis"
        return report
    from annotator.pipeline.scene_graph.temporal_object_graph import (
        classify_manipulation_action,
    )
    from annotator.utils.instruction_objects import (
        droid_instruction_has_multiple_operated_objects,
        droid_instruction_operates_label,
    )

    instance_by_id = {
        str(instance.instance_id): instance
        for instance in (instances or ())
    }
    explicit_multi_object_task = bool(
        droid_instruction_has_multiple_operated_objects(task_instruction)
    )
    retained_secondary_ids: List[str] = []
    secondary_rejections: Dict[str, str] = {}
    for instance_id in previous_ids:
        if instance_id == selected_id:
            continue
        instance = instance_by_id.get(instance_id)
        evidence = getattr(analysis, "objects", {}).get(instance_id)
        if not explicit_multi_object_task or instance is None or evidence is None:
            secondary_rejections[instance_id] = (
                "missing_explicit_multi_object_identity"
            )
            continue
        label = str(instance.label)
        label_tokens = _semantic_tokens(label)
        articulated_part_head = label_tokens[-1] if label_tokens else ""
        masks = list(instance.raw_masks or instance.masks or ())
        minimum_direct = max(5, int(math.ceil(0.08 * len(masks))))
        direct_frames = sum(_valid_mask(mask) for mask in masks)
        motion = dict(getattr(evidence, "motion_evidence", {}) or {})
        contact_frames = int(
            motion.get("eef_boundary_interaction_frames", 0) or 0
        )
        motion_verified = bool(
            motion.get("raw_moving")
            or motion.get("selection_moving")
            or motion.get("articulated_moving")
        )
        if not droid_instruction_operates_label(label, task_instruction):
            secondary_rejections[instance_id] = "not_explicitly_operated"
        elif classify_manipulation_action(
            label, task_instruction,
            instance_kind=str(getattr(instance, "instance_kind", "object")),
        ) != "articulated":
            secondary_rejections[instance_id] = "not_articulated"
        elif articulated_part_head not in {
            "button", "door", "drawer", "faucet", "handle", "knob",
            "lever", "lid", "switch", "tap",
        }:
            # A whole cabinet/appliance mask can jitter when its moving door
            # is touched. Only the named movable part may become secondary.
            secondary_rejections[instance_id] = "not_articulated_part"
        elif direct_frames < minimum_direct:
            secondary_rejections[instance_id] = "direct_support_insufficient"
        elif not motion_verified:
            secondary_rejections[instance_id] = "motion_unverified"
        elif contact_frames < 2:
            secondary_rejections[instance_id] = "eef_contact_insufficient"
        else:
            retained_secondary_ids.append(instance_id)
        if len(retained_secondary_ids) >= 2:
            break

    synchronized_ids = [selected_id, *retained_secondary_ids]
    report.update({
        "explicit_multi_object_task": explicit_multi_object_task,
        "retained_secondary_articulated_instance_ids": (
            retained_secondary_ids
        ),
        "secondary_candidate_rejections": secondary_rejections,
    })
    if previous_ids == synchronized_ids:
        report["reason"] = "already_consistent"
        return report

    # The reviewed object-list identity remains the unique primary target.
    # A previously selected secondary can survive only for an explicitly
    # multi-stage instruction and only when it is an independently observed,
    # contacted, moving articulated part (for example a drawer closed after a
    # placement). Free rigid references and weak mask tracks remain excluded.
    analysis.manipulated_objects = synchronized_ids
    policy = analysis.motion_policy
    policy["selected_instances"] = synchronized_ids
    policy["validated_target_selection_sync"] = {
        "previous_instance_ids": previous_ids,
        "selected_instance_id": selected_id,
        "retained_secondary_articulated_instance_ids": (
            retained_secondary_ids
        ),
        "reason": "independent_target_validation_verified",
    }
    report.update({
        "applied": True,
        "reason": "independent_target_validation_verified",
    })
    return report


def _task_mentions_reference_label(
    label: str,
    task_instruction: Optional[str],
) -> bool:
    """Mirror the metric graph's conservative stationary-reference rule."""
    label_words = _semantic_tokens(label)
    task_words = _semantic_tokens(task_instruction)
    if not label_words or not task_words:
        return False
    label_phrase = " ".join(label_words)
    task_phrase = " ".join(task_words)
    if label_phrase in task_phrase:
        return True
    if label_words[-1] not in task_words:
        return False
    modifiers = set(label_words[:-1])
    return not modifiers or bool(modifiers.intersection(task_words))


_ARTICULATED_REFERENCE_PARENT_HEADS = {
    "button": frozenset({
        "bin", "board", "coffeemaker", "machine", "oven", "remote",
        "stove", "toaster",
    }),
    "handle": frozenset({
        "cabinet", "clamp", "door", "drawer", "faucet", "tap",
    }),
    "knob": frozenset({
        "clamp", "faucet", "oven", "stove", "stovetop", "tap",
    }),
    "latch": frozenset({"bin", "cabinet", "door", "drawer", "lid"}),
    "lever": frozenset({"dispenser", "machine", "toaster"}),
    "switch": frozenset({
        "adapter", "cord", "lamp", "machine", "strip", "toaster",
    }),
}


def _articulated_part_parent_compatible(
    requested_manipulated_object: Optional[str],
    reference_label: str,
) -> bool:
    target_words = _semantic_tokens(requested_manipulated_object)
    reference_words = _semantic_tokens(reference_label)
    return bool(
        target_words
        and reference_words
        and reference_words[-1]
        in _ARTICULATED_REFERENCE_PARENT_HEADS.get(
            target_words[-1], frozenset(),
        )
    )


def _required_instruction_reference_labels(
    expected_labels: Sequence[str],
    requested_manipulated_object: Optional[str],
    task_instruction: Optional[str],
) -> List[str]:
    """Resolve object-list labels required by the spatial instruction."""

    expected = list(dict.fromkeys(
        str(label).strip() for label in expected_labels if str(label).strip()
    ))
    required = {
        label for label in expected
        if _task_mentions_reference_label(label, task_instruction)
    }
    requested_words = _semantic_tokens(requested_manipulated_object)
    task_words = _semantic_tokens(task_instruction)
    target_word_positions = _instruction_target_word_positions(
        task_words, requested_words,
    )
    expected_head_counts: Dict[str, int] = {}
    for label in expected:
        words = _semantic_tokens(label)
        if words:
            expected_head_counts[words[-1]] = (
                expected_head_counts.get(words[-1], 0) + 1
            )
    # The instruction often omits visual modifiers supplied by the reviewed
    # object list (``the door`` -> ``white door``, ``the bottle`` ->
    # ``dark glass bottle``).  When that head noun is unique in the episode,
    # it is an unambiguous task reference and must be recovered.  This mirrors
    # the formal metric-graph contract instead of discovering the omission only
    # after all SAM work has finished.
    for label in expected:
        words = _semantic_tokens(label)
        if (
            words
            and words[-1] in task_words
            and expected_head_counts.get(words[-1], 0) == 1
            and any(
                index not in target_word_positions
                for index, value in enumerate(task_words)
                if value == words[-1]
            )
        ):
            required.add(label)
    # DROID alternates ``pot`` and ``saucepan`` for the same cookware.  Only
    # promote the reviewed label when the entire cookware family is unique in
    # the episode; this cannot choose between two pans/pots.
    for family in ({"pot", "saucepan"},):
        task_positions = [
            index for index, value in enumerate(task_words)
            if value in family and index not in target_word_positions
        ]
        candidates = [
            label for label in expected
            if _semantic_tokens(label)
            and _semantic_tokens(label)[-1] in family
            and not _requested_label_match(
                label, requested_manipulated_object,
            )
        ]
        if task_positions and len(candidates) == 1:
            required.add(candidates[0])
    if requested_words and task_words.count(requested_words[-1]) >= 2:
        same_head = [
            label for label in expected
            if _semantic_tokens(label)
            and _semantic_tokens(label)[-1] == requested_words[-1]
            and not _requested_label_match(
                label, requested_manipulated_object,
            )
        ]
        if len(same_head) == 1:
            required.add(same_head[0])
    return sorted(
        label for label in required
        if not _requested_label_match(label, requested_manipulated_object)
    )


def _required_reference_target_duplicate_ids(
    expected_labels: Sequence[str],
    instances: Sequence[TrackedObjectInstance],
    requested_manipulated_object: Optional[str],
    task_instruction: Optional[str],
) -> List[str]:
    """Find required references whose masks are actually the target mask."""

    required = {
        " ".join(_semantic_tokens(label))
        for label in _required_instruction_reference_labels(
            expected_labels,
            requested_manipulated_object,
            task_instruction,
        )
    }
    targets = [
        instance for instance in instances
        if _requested_label_match(
            instance.label, requested_manipulated_object,
        )
    ]
    duplicate_ids = []
    for instance in instances:
        if " ".join(_semantic_tokens(instance.label)) not in required:
            continue
        # The graph consumes the publishable temporal masks. A sparse direct
        # seed can drift onto the target during propagation even when its
        # ``raw_masks`` still contains only a few innocuous keyframes.
        masks = instance.masks
        overlaps = [
            _mask_overlap(mask, target_mask)
            for target in targets
            for mask, target_mask in zip(
                masks, target.masks,
            )
            if _valid_mask(mask) and _valid_mask(target_mask)
        ]
        if len(overlaps) >= 3 and float(np.median(overlaps)) >= 0.80:
            duplicate_ids.append(str(instance.instance_id))
    return sorted(set(duplicate_ids))


def _required_reference_low_identity_ids(
    expected_labels: Sequence[str],
    instances: Sequence[TrackedObjectInstance],
    requested_manipulated_object: Optional[str],
    task_instruction: Optional[str],
    *,
    minimum_identity_confidence: float = 0.50,
) -> List[str]:
    """Find weak tracks that must not satisfy a task-reference contract.

    The metric graph requires identity confidence >= 0.50 before an instance
    can participate in a spatial relation.  Treating a weaker, often spurious
    SAM fragment as "already discovered" prevents the bounded reference
    recovery below from ever querying the real object.  Quarantine only labels
    that the instruction actually requires; unrelated weak detections and the
    operated target are deliberately left untouched.
    """

    required = {
        " ".join(_semantic_tokens(label))
        for label in _required_instruction_reference_labels(
            expected_labels,
            requested_manipulated_object,
            task_instruction,
        )
    }
    threshold = float(minimum_identity_confidence)
    return sorted(set(
        str(instance.instance_id)
        for instance in instances
        if " ".join(_semantic_tokens(instance.label)) in required
        and float(instance.identity_confidence) < threshold
    ))


def _missing_required_instruction_references(
    expected_labels: Sequence[str],
    instances: Sequence[TrackedObjectInstance],
    requested_manipulated_object: Optional[str],
    task_instruction: Optional[str],
) -> List[str]:
    """Find only missing objects that the spatial instruction depends on."""

    required = _required_instruction_reference_labels(
        expected_labels,
        requested_manipulated_object,
        task_instruction,
    )
    discovered = {
        " ".join(_semantic_tokens(instance.label)) for instance in instances
    }
    return sorted(
        label for label in required
        if " ".join(_semantic_tokens(label)) not in discovered
    )


def _instruction_reference_aliases(
    label: str,
    *,
    detector_synonyms: bool = False,
) -> List[str]:
    words = _semantic_tokens(label)
    aliases = [" ".join(words)]
    if len(words) >= 3:
        aliases.append(" ".join(words[-2:]))
    if words:
        aliases.append(words[-1])
    # Text detectors use a few common DROID object names inconsistently.
    # These are detector-only prompts: the published identity always remains
    # the exact reviewed object-list label.  They are enabled only inside a
    # verified grasp/release or RoboInter placement crop; querying them over a
    # full frame would turn generic nouns such as ``pot`` or ``machine`` into
    # unsafe identity evidence.
    detector_head_synonyms = {
        "bin": ("trash can", "waste bin"),
        "coffeemaker": ("coffee maker", "coffee machine"),
        "cooker": (
            "slow cooker", "rice cooker", "crock pot", "pressure cooker",
        ),
        # SAM3.1 does not reliably ground the small stacked DROID vessels as
        # ``cup`` or ``bottle`` at 320x180.  ``cylindrical container`` is an
        # empirically stronger visual description.  The caller may expose
        # these aliases to a full-frame query only when the reviewed object
        # list contains exactly one non-operated container-family reference;
        # otherwise they remain restricted to a calibrated crop.
        "bottle": ("cylindrical container",),
        "cup": ("mug", "cylindrical container"),
        "jar": ("cylindrical container",),
        "jug": ("pitcher",),
        "rod": ("bar", "pole"),
    }
    if detector_synonyms and words:
        for replacement in detector_head_synonyms.get(words[-1], ()):
            aliases.append(" ".join([*words[:-1], replacement]))
            aliases.append(replacement)
        # DROID instructions occasionally call a countertop dish rack a
        # ``dish dryer``.  Keep this detector-only and require the ``dish``
        # modifier so an appliance/clothes dryer can never receive the alias.
        # The published node retains the reviewed ``... dish dryer`` label.
        if words[-1] == "dryer" and "dish" in words[:-1]:
            for replacement in ("dish rack", "drying rack"):
                modifiers = [
                    word for word in words[:-1] if word != "dish"
                ]
                aliases.append(" ".join([*modifiers, replacement]))
                aliases.append(replacement)
        if words[-1] == "saucepan":
            for replacement in ("pot", "cooking pot"):
                aliases.append(" ".join([*words[:-1], replacement]))
                aliases.append(replacement)
        if words[-1] == "hamper":
            # DROID language uses ``hamper`` while text detectors usually
            # ground the same open woven vessel as a laundry/clothes basket.
            # These aliases are endpoint-crop only; ``basket`` is never sent
            # as an unconstrained full-frame identity query.
            modifiers = [
                word for word in words[:-1]
                if word not in {"clothes", "laundry"}
            ]
            for replacement in (
                "laundry basket", "clothes basket", "basket",
            ):
                aliases.append(" ".join([*modifiers, replacement]))
                aliases.append(replacement)
        if words[-1] == "adapter":
            # Small USB/power adapters are more consistently detected by
            # their functional visual name.  As above, this is enabled only
            # in the calibrated source/destination crop and the accepted node
            # retains the reviewed object-list identity.
            modifiers = [
                word for word in words[:-1]
                if word not in {"charger", "electrical", "power", "usb"}
            ]
            for replacement in (
                "power adapter", "charger plug", "electrical adapter",
            ):
                aliases.append(" ".join([*modifiers, replacement]))
                aliases.append(replacement)
    return list(dict.fromkeys(value for value in aliases if value))


_GENERIC_CONTAINER_REFERENCE_HEADS = frozenset({
    "bottle", "container", "cup", "jar", "mug",
})


def _unique_container_reference_alias_labels(
    expected_labels: Sequence[str],
    requested_manipulated_object: Optional[str],
) -> set[str]:
    """Return the sole reviewed non-target container reference, if any.

    This is deliberately object-list based.  A generic visual prompt must not
    choose between two cups/bottles or silently rename the operated object.
    The downstream recovery still requires a unique stable direct-mask track.
    """

    candidates = []
    for label in expected_labels:
        words = _semantic_tokens(label)
        if (
            words
            and words[-1] in _GENERIC_CONTAINER_REFERENCE_HEADS
            and not _requested_label_match(
                label, requested_manipulated_object,
            )
        ):
            candidates.append(str(label).strip())
    candidates = list(dict.fromkeys(value for value in candidates if value))
    return set(candidates) if len(candidates) == 1 else set()


def _instruction_target_word_positions(
    task_words: Sequence[str],
    target_words: Sequence[str],
) -> set[int]:
    """Locate target head mentions, including DROID's ``k-cup`` alias."""
    if not task_words or not target_words:
        return set()
    positions = {
        index for index, value in enumerate(task_words)
        if value == target_words[-1]
    }
    if "pod" in target_words:
        positions.update(
            index for index, value in enumerate(task_words)
            if value == "cup"
            and index > 0
            and task_words[index - 1] == "k"
        )
    controlled_head_aliases = {
        "fork": {"folk", "fork"},
        "marker": {"marker", "pen", "sharpie"},
    }
    aliases = controlled_head_aliases.get(target_words[-1], set())
    if aliases:
        positions.update(
            index for index, value in enumerate(task_words)
            if value in aliases
        )
    if "curtain" in target_words and "panel" in target_words:
        positions.update(
            index for index, value in enumerate(task_words)
            if value == "curtain"
        )
    if "elastic" in target_words and "band" in target_words:
        # DROID frequently shortens ``orange elastic band`` to ``the
        # elastic``.  This is an object-list-bound target check, so the
        # material word is unambiguous here and must not prevent a reviewed
        # destination proposal from scheduling direct SAM observations.
        positions.update(
            index for index, value in enumerate(task_words)
            if value == "elastic"
        )
    return positions


def _task_places_target_at_reference(
    reference_label: str,
    requested_manipulated_object: Optional[str],
    task_instruction: Optional[str],
) -> bool:
    """Return whether a named reference is the instruction destination."""
    words = _semantic_tokens(task_instruction)
    reference = _semantic_tokens(reference_label)
    target = _semantic_tokens(requested_manipulated_object)
    if not words or not reference or not target:
        return False
    actions = {
        "drop", "hang", "insert", "move", "place", "pour", "put", "set",
        "stack", "transfer",
    }
    markers = {
        "around", "in", "inside", "into", "on", "onto", "over", "to",
        "under",
    }
    if not set(words) & actions:
        return False
    target_positions = sorted(_instruction_target_word_positions(
        words, target,
    ))
    reference_starts = [
        start for start in range(0, len(words) - len(reference) + 1)
        if words[start:start + len(reference)] == reference
    ]
    if not reference_starts:
        # The reviewed object list commonly supplies a visual modifier that
        # language omits (``silver pot`` -> ``the pot``).  This helper
        # is called only for a reference already resolved as required, so its
        # head is unambiguous within the episode contract.
        equivalent_heads = (
            {"cup", "mug"}, {"pot", "saucepan"},
        )
        reference_family = next((
            family for family in equivalent_heads
            if reference[-1] in family
        ), {reference[-1]})
        reference_starts = [
            index for index, value in enumerate(words)
            if value in reference_family
        ]
    for start in reference_starts:
        marker_positions = [
            index for index in range(start) if words[index] in markers
        ]
        if not marker_positions:
            continue
        marker = marker_positions[-1]
        if any(index < marker for index in target_positions):
            return True
    return False


def _task_nests_target_inside_reference(
    reference_label: str,
    requested_manipulated_object: Optional[str],
    task_instruction: Optional[str],
) -> bool:
    """Return whether target/reference masks may be physically nested.

    This is deliberately narrower than the generic placement predicate. A
    target put ``on`` a reference should remain non-overlapping, while
    ``around``/``in``/``inside``/``into`` can make a thin target fully
    contained by the destination in image space. The caller additionally
    requires a reviewed placement ROI and a substantially larger,
    non-duplicate SAM mask before using this semantic exception.
    """

    if not _task_places_target_at_reference(
        reference_label,
        requested_manipulated_object,
        task_instruction,
    ):
        return False
    words = _semantic_tokens(task_instruction)
    reference = _semantic_tokens(reference_label)
    target = _semantic_tokens(requested_manipulated_object)
    if not words or not reference or not target:
        return False
    reference_starts = [
        start for start in range(0, len(words) - len(reference) + 1)
        if words[start:start + len(reference)] == reference
    ]
    if not reference_starts:
        equivalent_heads = (
            {"cup", "mug"}, {"pot", "saucepan"},
        )
        reference_family = next((
            family for family in equivalent_heads
            if reference[-1] in family
        ), {reference[-1]})
        reference_starts = [
            index for index, value in enumerate(words)
            if value in reference_family
        ]
    target_positions = sorted(_instruction_target_word_positions(
        words, target,
    ))
    for start in reference_starts:
        marker_positions = [
            index for index in range(start)
            if words[index] in {"around", "in", "inside", "into"}
        ]
        if not marker_positions:
            continue
        marker = marker_positions[-1]
        if any(index < marker for index in target_positions):
            return True
    return False


def _placement_reference_endpoint_schedule(
    *,
    label: str,
    requested_manipulated_object: Optional[str],
    task_instruction: Optional[str],
    instances: Sequence[TrackedObjectInstance],
    n_frames: int,
    width: int,
    height: int,
    projected_release_center_uv: Optional[Sequence[float]] = None,
    external_placement_proposal_boxes: Optional[
        Mapping[int, Sequence[float]]
    ] = None,
    maximum_frames: int = 4,
) -> Optional[Dict[str, Any]]:
    """Schedule pre-action crops at a verified operated-object endpoint.

    The final operated-object masks localize a placement destination in a
    fixed camera.  Earlier frames expose the stationary reference before the
    hand/target occludes it.  The endpoint is only a crop prior; the reference
    still needs repeated direct SAM masks and later GT-depth geometry.
    """
    if not _task_places_target_at_reference(
        label, requested_manipulated_object, task_instruction,
    ):
        return None
    # RoboInter's placement proposal is an identity-bound location for the
    # operated target, not a destination-object box.  In a fixed camera its
    # stable center is nevertheless a stronger crop prior than the TCP or a
    # partially occluded target tail.  It never contributes mask pixels or
    # geometry: the reference still needs repeated direct SAM observations
    # and downstream GT-depth validation.
    proposal_observations = []
    for raw_frame, raw_box in (
        external_placement_proposal_boxes or {}
    ).items():
        try:
            frame_index = int(raw_frame)
            box = np.asarray(raw_box, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            continue
        if (
            0 <= frame_index < n_frames
            and box.shape == (4,)
            and np.isfinite(box).all()
            and 0.0 <= box[0] < box[2] <= float(width)
            and 0.0 <= box[1] < box[3] <= float(height)
        ):
            proposal_observations.append((frame_index, box))
    proposal_center = None
    proposal_size = None
    proposal_jitter = None
    proposal_median_box = None
    if len(proposal_observations) >= 3:
        proposal_centers = np.stack([
            np.asarray([
                0.5 * (box[0] + box[2]),
                0.5 * (box[1] + box[3]),
            ], dtype=np.float64)
            for _, box in proposal_observations
        ])
        proposal_center = np.median(proposal_centers, axis=0)
        proposal_jitter = float(np.percentile(
            np.linalg.norm(proposal_centers - proposal_center, axis=1), 90,
        )) / max(float(np.hypot(width, height)), 1.0)
        if proposal_jitter <= 0.05:
            proposal_size = float(np.median([
                max(box[2] - box[0], box[3] - box[1])
                for _, box in proposal_observations
            ]))
            proposal_median_box = np.median(np.stack([
                box for _, box in proposal_observations
            ]), axis=0)
        else:
            proposal_center = None

    targets = [
        instance for instance in instances
        if _requested_label_match(
            instance.label, requested_manipulated_object,
        )
    ]
    if n_frames < 4:
        return None
    tail: List[Tuple[int, np.ndarray]] = []
    if targets:
        target = max(targets, key=lambda instance: sum(
            _valid_mask(mask) for mask in (instance.raw_masks or instance.masks)
        ))
        masks = target.raw_masks or target.masks
        valid = [
            (index, np.asarray(mask, dtype=bool))
            for index, mask in enumerate(masks[:n_frames])
            if _valid_mask(mask)
        ]
        if len(valid) >= 2 and valid[-1][0] >= int(0.50 * (n_frames - 1)):
            tail = valid[-min(5, len(valid)):]

    centers = [_mask_center_uv(mask) for _, mask in tail]
    boxes = [_mask_bbox_xyxy(mask) for _, mask in tail]
    centers = [value for value in centers if value is not None]
    boxes = [value for value in boxes if value is not None]
    source = "verified_operated_endpoint_crop_schedule_only"
    if proposal_center is not None and proposal_size is not None:
        center = proposal_center
        target_size = max(proposal_size, 128.0 / 3.0)
        source = (
            "robointer_primary_target_placement_proposal_"
            "crop_schedule_only"
        )
    elif len(centers) >= 2 and boxes:
        center = np.median(np.stack(centers), axis=0)
        target_size = float(np.median([
            max(box[2] - box[0], box[3] - box[1]) for box in boxes
        ]))
    else:
        release_center = np.asarray(
            projected_release_center_uv, dtype=np.float64,
        ).reshape(-1)
        if (
            release_center.size < 2
            or not np.isfinite(release_center[:2]).all()
            or not (0.0 <= release_center[0] < width)
            or not (0.0 <= release_center[1] < height)
        ):
            return None
        center = release_center[:2]
        # The calibrated TCP release projection is only a search prior.  A
        # 128 px crop leaves room for the gripper-to-object offset and an open
        # container rim while remaining much more selective than a full-frame
        # generic ``cup``/``pot`` query.  Publication still requires repeated
        # direct SAM masks below; no release pixel is copied into a mask.
        target_size = 128.0 / 3.0
        source = "calibrated_tcp_release_crop_schedule_only"
    crop = _square_recovery_crop(
        center,
        max(96.0, 3.0 * target_size),
        width,
        height,
    )
    early_stop = max(2, int(round(0.22 * (n_frames - 1))))
    budget = min(max(3, int(maximum_frames)), early_stop + 1)
    frames = list(dict.fromkeys(
        int(round(value)) for value in np.linspace(0, early_stop, budget)
    ))
    return {
        "frame_indices": frames,
        "endpoint_center_uv": [float(center[0]), float(center[1])],
        "crop_bbox": [int(value) for value in crop],
        "target_tail_frame_indices": [int(index) for index, _ in tail],
        "placement_proposal_frame_indices": [
            int(index) for index, _ in proposal_observations
        ],
        "placement_proposal_jitter_diagonal_ratio": (
            round(float(proposal_jitter), 5)
            if proposal_jitter is not None else None
        ),
        "placement_proposal_median_box_xyxy": (
            proposal_median_box.tolist()
            if proposal_median_box is not None else None
        ),
        "source": source,
        "phase": "destination",
    }


def _task_removes_target_from_reference(
    reference_label: str,
    requested_manipulated_object: Optional[str],
    task_instruction: Optional[str],
) -> bool:
    """Return whether a named reference is the target's source support."""

    words = _semantic_tokens(task_instruction)
    reference = _semantic_tokens(reference_label)
    target = _semantic_tokens(requested_manipulated_object)
    if not words or not reference or not target:
        return False
    actions = {"extract", "lift", "pick", "pull", "remove", "take"}
    if not set(words) & actions:
        return False
    target_positions = [
        index for index, value in enumerate(words) if value == target[-1]
    ]
    reference_starts = [
        start for start in range(0, len(words) - len(reference) + 1)
        if words[start:start + len(reference)] == reference
    ]
    if not reference_starts:
        # Required-reference resolution has already established that this
        # object-list head is unique, so an omitted visual modifier is safe.
        reference_starts = [
            index for index, value in enumerate(words)
            if value == reference[-1]
        ]
    material_shorthand = {
        "fabric", "paper", "plastic", "rubber",
    }
    target_materials = set(target[:-1]) & material_shorthand
    for start in reference_starts:
        marker_positions = [
            index for index in range(start)
            if words[index] in {"from", "off", "out"}
        ]
        if not marker_positions:
            continue
        marker = marker_positions[-1]
        # The source noun must immediately belong to the source relation.
        # This prevents a later destination reference from borrowing an
        # unrelated earlier ``from`` marker in a compound instruction.
        if start - marker > 4 or any(
            value in actions for value in words[marker + 1:start]
        ):
            continue
        if any(index < marker for index in target_positions):
            return True
        # DROID occasionally shortens a reviewed target such as ``clear
        # plastic bag`` to its material: ``remove the plastic from the
        # bucket``. Admit only this small material vocabulary, before the
        # source marker and after the most recent action verb.
        latest_action = max(
            (index for index in range(marker) if words[index] in actions),
            default=-1,
        )
        if target_materials and any(
            words[index] in target_materials
            for index in range(latest_action + 1, marker)
        ):
            return True
    return False


def _source_reference_grasp_schedule(
    *,
    label: str,
    requested_manipulated_object: Optional[str],
    task_instruction: Optional[str],
    instances: Sequence[TrackedObjectInstance],
    n_frames: int,
    width: int,
    height: int,
    projected_grasp_center_uv: Optional[Sequence[float]] = None,
    maximum_frames: int = 4,
) -> Optional[Dict[str, Any]]:
    """Schedule post-action direct queries around the target's source.

    The operated object or gripper can hide its source container before
    grasp.  Its early direct mask, or as a fallback the calibrated TCP grasp
    projection, supplies only a crop centre.  The source reference must still
    be independently segmented in later RGB frames and back-projected with GT
    depth.
    """

    if not _task_removes_target_from_reference(
        label, requested_manipulated_object, task_instruction,
    ) or n_frames < 4:
        return None
    targets = [
        instance for instance in instances
        if _requested_label_match(
            instance.label, requested_manipulated_object,
        )
    ]
    head: List[Tuple[int, np.ndarray]] = []
    if targets:
        target = max(targets, key=lambda instance: sum(
            _valid_mask(mask) for mask in (instance.raw_masks or instance.masks)
        ))
        masks = target.raw_masks or target.masks
        valid = [
            (index, np.asarray(mask, dtype=bool))
            for index, mask in enumerate(masks[:n_frames])
            if _valid_mask(mask)
        ]
        if len(valid) >= 2 and valid[0][0] <= int(0.50 * (n_frames - 1)):
            head = valid[:min(5, len(valid))]
    centers = [_mask_center_uv(mask) for _, mask in head]
    boxes = [_mask_bbox_xyxy(mask) for _, mask in head]
    centers = [value for value in centers if value is not None]
    boxes = [value for value in boxes if value is not None]
    source = "verified_operated_grasp_crop_schedule_only"
    if len(centers) >= 2 and boxes:
        center = np.median(np.stack(centers), axis=0)
        target_size = float(np.median([
            max(box[2] - box[0], box[3] - box[1]) for box in boxes
        ]))
    else:
        grasp_center = np.asarray(
            projected_grasp_center_uv, dtype=np.float64,
        ).reshape(-1)
        if (
            grasp_center.size < 2
            or not np.isfinite(grasp_center[:2]).all()
            or not (0.0 <= grasp_center[0] < width)
            or not (0.0 <= grasp_center[1] < height)
        ):
            return None
        center = grasp_center[:2]
        target_size = 128.0 / 3.0
        source = "calibrated_tcp_grasp_crop_schedule_only"
    crop = _square_recovery_crop(
        center,
        max(96.0, 3.0 * target_size),
        width,
        height,
    )
    late_start = min(
        n_frames - 3,
        max(1, int(round(0.72 * (n_frames - 1)))),
    )
    budget = min(max(3, int(maximum_frames)), n_frames - late_start)
    frames = list(dict.fromkeys(
        int(round(value))
        for value in np.linspace(late_start, n_frames - 1, budget)
    ))
    return {
        "frame_indices": frames,
        "endpoint_center_uv": [float(center[0]), float(center[1])],
        "crop_bbox": [int(value) for value in crop],
        "target_head_frame_indices": [int(index) for index, _ in head],
        "source": source,
        "phase": "source",
    }


def recover_required_instruction_references(
    logger,
    segmentation_client,
    images: Sequence[Any],
    instances: Sequence[TrackedObjectInstance],
    expected_labels: Sequence[str],
    requested_manipulated_object: Optional[str],
    task_instruction: Optional[str],
    *,
    robot_masks: Optional[Sequence[Any]] = None,
    projected_grasp_center_uv: Optional[Sequence[float]] = None,
    projected_release_center_uv: Optional[Sequence[float]] = None,
    placement_proposal_boxes_by_label: Optional[
        Mapping[str, Mapping[int, Sequence[float]]]
    ] = None,
    enabled: bool = True,
    max_frames: int = 8,
    box_threshold: float = 0.20,
    text_threshold: float = 0.15,
    batch_items: int = 128,
) -> Tuple[List[TrackedObjectInstance], Dict[str, Any], bool]:
    """Recover task-critical static references from sparse full-frame masks.

    Generic head prompts are allowed only after the operated identity exists.
    Existing identities and the robot act as negative masks, and the remaining
    candidate must form one stable, temporally persistent track.  This keeps
    modifier identities (for example hollow/tall cylinders) distinct.
    """
    quarantined_target_duplicate_ids = _required_reference_target_duplicate_ids(
        expected_labels,
        instances,
        requested_manipulated_object,
        task_instruction,
    )
    quarantined_low_identity_ids = _required_reference_low_identity_ids(
        expected_labels,
        instances,
        requested_manipulated_object,
        task_instruction,
    )
    quarantined_reference_ids = sorted(set([
        *quarantined_target_duplicate_ids,
        *quarantined_low_identity_ids,
    ]))
    working_instances = [
        instance for instance in instances
        if str(instance.instance_id) not in set(quarantined_reference_ids)
    ]
    missing = _missing_required_instruction_references(
        expected_labels,
        working_instances,
        requested_manipulated_object,
        task_instruction,
    )
    diagnostics: Dict[str, Any] = {
        "enabled": bool(enabled),
        "attempted": False,
        "missing_labels_before": list(missing),
        "accepted_labels": [],
        "labels": {},
        "quarantined_target_duplicate_reference_ids": sorted(
            quarantined_target_duplicate_ids
        ),
        "quarantined_low_identity_reference_ids": sorted(
            quarantined_low_identity_ids
        ),
        "quarantine_policy": (
            "required_reference_target_iou_ge_0p80_on_3_frames_or_"
            "identity_confidence_lt_0p50"
        ),
    }
    n_frames = len(images)
    if not enabled or not missing or n_frames == 0:
        diagnostics["reason"] = (
            "disabled" if not enabled else "no_required_reference_missing"
        )
        return list(working_instances), diagnostics, bool(
            quarantined_reference_ids
        )
    diagnostics["attempted"] = True
    frame_arrays = [np.asarray(image, dtype=np.uint8) for image in images]
    height, width = frame_arrays[0].shape[:2]
    diagonal = max(float(np.hypot(width, height)), 1.0)
    keyframes = list(dict.fromkeys(
        int(round(value)) for value in np.linspace(
            0, n_frames - 1, min(max(3, int(max_frames)), n_frames),
        )
    ))
    placement_schedules = {
        label: _placement_reference_endpoint_schedule(
            label=label,
            requested_manipulated_object=requested_manipulated_object,
            task_instruction=task_instruction,
            instances=working_instances,
            n_frames=n_frames,
            width=width,
            height=height,
            projected_release_center_uv=projected_release_center_uv,
            external_placement_proposal_boxes=(
                placement_proposal_boxes_by_label or {}
            ).get(label),
        )
        for label in missing
    }
    source_schedules = {
        label: _source_reference_grasp_schedule(
            label=label,
            requested_manipulated_object=requested_manipulated_object,
            task_instruction=task_instruction,
            instances=working_instances,
            n_frames=n_frames,
            width=width,
            height=height,
            projected_grasp_center_uv=projected_grasp_center_uv,
        )
        for label in missing
    }
    reference_schedules = {
        label: placement_schedules[label] or source_schedules[label]
        for label in missing
    }
    # A generic container-family prompt is useful for the tiny, visually
    # atypical vessels in DROID, but is unsafe when the reviewed object list
    # contains more than one possible cup/bottle.  Resolve this permission
    # before issuing any request; all later temporal/colour/collision gates
    # remain unchanged.
    full_frame_detector_alias_labels = (
        _unique_container_reference_alias_labels(
            expected_labels, requested_manipulated_object,
        )
    )
    diagnostics["full_frame_detector_alias_labels"] = sorted(
        full_frame_detector_alias_labels
    )
    requests: List[Dict[str, Any]] = []
    metadata: List[Dict[str, Any]] = []
    for label in missing:
        for frame_idx in keyframes:
            for alias in _instruction_reference_aliases(
                label,
                detector_synonyms=(
                    label in full_frame_detector_alias_labels
                ),
            ):
                requests.append({
                    "image": frame_arrays[frame_idx],
                    "text_prompt": build_grounding_prompt((alias,)),
                    "box_threshold": float(box_threshold),
                    "text_threshold": float(text_threshold),
                    "max_detections": 6,
                    "group_key": f"instruction_reference:{label}:{frame_idx}",
                })
                metadata.append({
                    "label": label,
                    "frame_idx": int(frame_idx),
                    "alias": alias,
                    "crop": (0, 0, width, height),
                    "source": "sparse_full_frame",
                    "schedule_source": None,
                    "endpoint_center_uv": None,
                })
        schedule = reference_schedules[label]
        if schedule is not None:
            x1, y1, x2, y2 = schedule["crop_bbox"]
            endpoint_center = schedule["endpoint_center_uv"]
            for frame_idx in schedule["frame_indices"]:
                for alias in _instruction_reference_aliases(
                    label, detector_synonyms=True,
                ):
                    requests.append({
                        "image": frame_arrays[frame_idx][y1:y2, x1:x2],
                        "text_prompt": build_grounding_prompt((alias,)),
                        "box_threshold": float(box_threshold),
                        "text_threshold": float(text_threshold),
                        "max_detections": 6,
                        "group_key": (
                            f"instruction_reference_endpoint:{label}:"
                            f"{frame_idx}"
                        ),
                    })
                    metadata.append({
                        "label": label,
                        "frame_idx": int(frame_idx),
                        "alias": alias,
                        "crop": (int(x1), int(y1), int(x2), int(y2)),
                        "source": (
                            "placement_endpoint_prior"
                            if schedule.get("phase") == "destination"
                            else "source_grasp_prior"
                        ),
                        "schedule_source": schedule.get("source"),
                        "endpoint_center_uv": list(endpoint_center),
                    })

    primary = getattr(segmentation_client, "primary", None)
    primary_batch = getattr(
        segmentation_client, "detect_and_segment_batch_primary", None,
    )
    primary_item = getattr(
        segmentation_client, "detect_and_segment_primary", None,
    )
    detection_client = (
        segmentation_client if callable(primary_batch)
        else primary or segmentation_client
    )
    batch_method = (
        primary_batch if callable(primary_batch)
        else getattr(detection_client, "detect_and_segment_batch", None)
    )
    results: List[Optional[Mapping[str, Any]]] = [None] * len(requests)
    chunk_size = max(1, int(batch_items))
    for start in range(0, len(requests), chunk_size):
        stop = min(start + chunk_size, len(requests))
        chunk = requests[start:stop]
        try:
            if not callable(batch_method):
                raise AttributeError("batch detection unavailable")
            chunk_results = list(batch_method(chunk))
            if len(chunk_results) != len(chunk):
                raise RuntimeError(
                    "instruction-reference batch result count mismatch"
                )
            results[start:stop] = chunk_results
        except Exception as exc:
            logger.warning(
                "  instruction-reference SAM3.1 batch %d:%d failed: %s",
                start, stop, exc,
            )
            for offset, item in enumerate(chunk, start=start):
                try:
                    method = (
                        primary_item if callable(primary_item)
                        else detection_client.detect_and_segment
                    )
                    results[offset] = method(
                        image=item["image"],
                        text_prompt=item["text_prompt"],
                        box_threshold=box_threshold,
                        text_threshold=text_threshold,
                        max_detections=item["max_detections"],
                    )
                except Exception as item_exc:
                    logger.warning(
                        "  instruction-reference item failed: %s", item_exc,
                    )
                    raise RuntimeError(
                        "SAM3.1 instruction-reference item execution failed"
                    ) from item_exc

    # Some DROID destinations are visually atypical for their reviewed noun
    # (a narrow handled vessel labelled ``brown cup`` is a common example),
    # so even all conditioned text aliases can return no proposal.  A Primary
    # RoboInter placement box is an audited *location*, not a mask.  Only when
    # the text path is completely empty, use the stable per-frame box as a
    # SAM3.1 visual prompt; the resulting pixels still pass all temporal,
    # colour, collision and downstream GT-depth gates below.
    raw_text_candidates = {label: 0 for label in missing}
    for result, meta in zip(results, metadata):
        if result is None:
            continue
        raw_text_candidates[str(meta["label"])] += len(
            select_instance_detections(
                result,
                query_label=str(meta["label"]),
                min_mask_area=20,
                mask_nms_iou=0.88,
            )
        )
    diagnostics["text_candidate_count_by_label"] = dict(
        raw_text_candidates
    )
    box_requests: List[Dict[str, Any]] = []
    box_metadata: List[Dict[str, Any]] = []
    for label in missing:
        schedule = placement_schedules[label]
        proposal_boxes = (placement_proposal_boxes_by_label or {}).get(
            label, {}
        )
        if (
            schedule is None
            or schedule.get("source") != (
                "robointer_primary_target_placement_proposal_"
                "crop_schedule_only"
            )
        ):
            continue
        for frame_idx in schedule["frame_indices"]:
            proposal_box = proposal_boxes.get(int(frame_idx))
            if proposal_box is None:
                # Placement annotations normally exist during the later
                # transfer primitive, while the destination is least
                # occluded in the scheduled early frames.  Fixed cameras make
                # the robust, low-jitter median ROI a valid *visual prompt*
                # for those earlier RGB frames.  The returned SAM pixels
                # still face the normal identity/collision/colour/GT-depth
                # gates below; the ROI itself is never published as a mask.
                proposal_box = schedule.get(
                    "placement_proposal_median_box_xyxy"
                )
            if proposal_box is None:
                continue
            box = np.asarray(proposal_box, dtype=np.float64).reshape(-1)
            if (
                box.shape != (4,)
                or not np.isfinite(box).all()
                or not (0 <= box[0] < box[2] <= width)
                or not (0 <= box[1] < box[3] <= height)
            ):
                continue
            box_requests.append({
                "image": frame_arrays[int(frame_idx)],
                "box_xyxy": box.astype(np.float32),
                "output_prob_thresh": 0.0,
                "max_detections": 3,
            })
            box_metadata.append({
                "label": label,
                "frame_idx": int(frame_idx),
                "alias": label,
                "crop": (0, 0, width, height),
                "source": "robointer_placement_box_prompt",
                "schedule_source": schedule.get("source"),
                "endpoint_center_uv": list(schedule["endpoint_center_uv"]),
                "formal_proposal_box_xyxy": box.tolist(),
                "semantic_text_prompt": False,
            })
    box_method = getattr(
        segmentation_client, "segment_from_box_batch_primary", None,
    )
    box_results: List[Optional[Mapping[str, Any]]] = [None] * len(box_requests)
    if box_requests and callable(box_method):
        try:
            direct_results = list(box_method(box_requests))
            if len(direct_results) != len(box_requests):
                raise RuntimeError(
                    "instruction-reference box result count mismatch"
                )
            box_results = direct_results
        except Exception as exc:
            logger.warning(
                "  instruction-reference placement-box SAM3.1 failed: %s",
                exc,
            )
            raise RuntimeError(
                "SAM3.1 instruction-reference box execution failed"
            ) from exc
    results.extend(box_results)
    metadata.extend(box_metadata)
    diagnostics["placement_box_prompt_request_count"] = len(box_requests)

    candidates: Dict[str, Dict[int, List[Dict[str, Any]]]] = {
        label: {} for label in missing
    }
    candidate_rejections: Dict[str, Dict[str, int]] = {
        label: {} for label in missing
    }
    candidate_rejection_examples: Dict[str, List[Dict[str, Any]]] = {
        label: [] for label in missing
    }
    raw_candidate_counts = {label: 0 for label in missing}

    def reject_candidate(label: str, reason: str) -> None:
        counts = candidate_rejections[label]
        counts[reason] = counts.get(reason, 0) + 1

    for result, meta in zip(results, metadata):
        if result is None:
            continue
        label = str(meta["label"])
        frame_idx = int(meta["frame_idx"])
        alias = str(meta["alias"])
        x1, y1, x2, y2 = meta["crop"]
        selected_candidates = select_instance_detections(
            result,
            query_label=label,
            min_mask_area=20,
            mask_nms_iou=0.88,
        )
        raw_candidate_counts[label] += len(selected_candidates)
        for candidate in selected_candidates:
            local_mask = np.asarray(candidate["mask"], dtype=bool)
            if local_mask.shape != (y2 - y1, x2 - x1):
                reject_candidate(label, "candidate_mask_shape_invalid")
                continue
            mask = np.zeros((height, width), dtype=bool)
            mask[y1:y2, x1:x2] = local_mask
            area = int(mask.sum())
            if area > int(0.25 * height * width):
                reject_candidate(label, "candidate_area_too_large")
                continue
            formal_proposal_box = meta.get("formal_proposal_box_xyxy")
            if formal_proposal_box is not None:
                bx1, by1, bx2, by2 = (
                    int(round(value)) for value in formal_proposal_box
                )
                bx1, by1 = max(0, bx1), max(0, by1)
                bx2, by2 = min(width, bx2), min(height, by2)
                inside = int(mask[by1:by2, bx1:bx2].sum())
                proposal_area = max((bx2 - bx1) * (by2 - by1), 1)
                mask_inside_fraction = float(inside / max(area, 1))
                proposal_coverage = float(inside / proposal_area)
                if (
                    mask_inside_fraction < 0.75
                    or proposal_coverage < 0.30
                ):
                    reject_candidate(
                        label, "placement_box_prompt_mask_misaligned"
                    )
                    continue
            else:
                mask_inside_fraction = None
                proposal_coverage = None
            collision = 0.0
            collision_instance_id = None
            collision_instance_label = None
            collision_iou = 0.0
            collision_other_area = 0
            nested_operated_part_parent = False
            nested_target_destination_parent = False
            for instance in working_instances:
                source_masks = instance.raw_masks or instance.masks
                if frame_idx >= len(source_masks):
                    continue
                other_mask = source_masks[frame_idx]
                similarity = _mask_duplicate_similarity(mask, other_mask)
                if (
                    _requested_label_match(
                        instance.label, requested_manipulated_object,
                    )
                    and _valid_mask(other_mask)
                ):
                    target_area = int(
                        np.asarray(other_mask, dtype=bool).sum()
                    )
                    nested_iou = _mask_overlap(mask, other_mask)
                    if (
                        area >= max(20, int(math.ceil(2.25 * target_area)))
                        and nested_iou <= 0.45
                    ):
                        if _articulated_part_parent_compatible(
                            requested_manipulated_object, label,
                        ):
                            # A correctly segmented toaster contains its
                            # lever; area and IoU prove that the larger parent
                            # is not a duplicate of the operated part.
                            similarity = nested_iou
                            nested_operated_part_parent = True
                        elif (
                            formal_proposal_box is not None
                            and _task_nests_target_inside_reference(
                                label,
                                requested_manipulated_object,
                                task_instruction,
                            )
                        ):
                            # A rubber band around a cup (or an object inside
                            # a container) is nested by construction. Require
                            # the reviewed target-placement ROI and a direct
                            # box-prompted SAM mask; same-size/near-identical
                            # masks retain the normal duplicate veto.
                            similarity = nested_iou
                            nested_target_destination_parent = True
                if float(similarity) > collision:
                    collision = float(similarity)
                    collision_instance_id = str(instance.instance_id)
                    collision_instance_label = str(instance.label)
                    collision_iou = float(_mask_overlap(mask, other_mask))
                    collision_other_area = int(
                        np.asarray(other_mask, dtype=bool).sum()
                    )
            if collision >= 0.35:
                reject_candidate(label, "existing_instance_collision")
                if len(candidate_rejection_examples[label]) < 8:
                    candidate_rejection_examples[label].append({
                        "reason": "existing_instance_collision",
                        "frame_idx": int(frame_idx),
                        "candidate_area_px": int(area),
                        "other_instance_id": collision_instance_id,
                        "other_label": collision_instance_label,
                        "other_area_px": int(collision_other_area),
                        "duplicate_similarity": round(collision, 4),
                        "iou": round(collision_iou, 4),
                    })
                continue
            robot_overlap = 0.0
            robot_distance = float("inf")
            if robot_masks is not None and frame_idx < len(robot_masks):
                robot = robot_masks[frame_idx]
                if _valid_mask(robot):
                    robot_array = np.asarray(robot, dtype=bool)
                    robot_overlap = float(
                        np.logical_and(mask, robot_array).sum() / max(area, 1)
                    )
                    distances = cv2.distanceTransform(
                        (~robot_array).astype(np.uint8), cv2.DIST_L2, 3,
                    )[mask]
                    if len(distances):
                        robot_distance = float(np.min(distances)) / diagonal
            if robot_overlap >= 0.55:
                reject_candidate(label, "robot_overlap")
                continue
            # A generic cylinder/tool beside the gripper is much more likely
            # to be the operated target than the missing stationary reference.
            if alias != label and robot_distance <= 0.012:
                reject_candidate(label, "generic_alias_at_robot")
                continue
            endpoint_center = meta.get("endpoint_center_uv")
            endpoint_distance = None
            center = _mask_center_uv(mask)
            if endpoint_center is not None:
                if center is None:
                    reject_candidate(label, "endpoint_center_invalid")
                    continue
                endpoint_distance = float(np.linalg.norm(
                    center - np.asarray(endpoint_center, dtype=np.float64),
                )) / diagonal
                if endpoint_distance > 0.10:
                    reject_candidate(label, "endpoint_distance_exceeded")
                    continue
            color_score = _rgb_color_consistency(
                frame_arrays[frame_idx], mask, label,
            )
            label_words = _semantic_tokens(label)
            metallic_reflection_color_unverifiable = bool(
                label_words
                and set(label_words) & {"gray", "grey", "silver"}
                and label_words[-1] in {"bowl", "kettle", "pan", "pot"}
                and meta.get("schedule_source")
                == (
                    "robointer_primary_target_placement_proposal_"
                    "crop_schedule_only"
                )
                and alias == label
                and float(candidate.get("score", 0.0)) >= 0.75
                and endpoint_distance is not None
                and endpoint_distance <= 0.06
                and color_score < 0.10
            )
            if (
                set(label_words) & _RECOVERY_COLOR_TOKENS
                and color_score < 0.10
                and not metallic_reflection_color_unverifiable
            ):
                reject_candidate(label, "reference_color_contradiction")
                continue
            enriched = {
                **candidate,
                "mask": mask,
                "frame_idx": int(frame_idx),
                "alias": alias,
                "center": center,
                "area": float(area),
                "collision": float(collision),
                "nested_operated_part_parent": bool(
                    nested_operated_part_parent
                ),
                "nested_target_destination_parent": bool(
                    nested_target_destination_parent
                ),
                "source": str(meta["source"]),
                "endpoint_distance_ratio": endpoint_distance,
                "color_consistency": float(color_score),
                "metallic_reflection_color_unverifiable": (
                    metallic_reflection_color_unverifiable
                ),
                "formal_placement_box_prompt": bool(
                    formal_proposal_box is not None
                ),
                "placement_box_mask_inside_fraction": mask_inside_fraction,
                "placement_box_coverage": proposal_coverage,
                "semantic_text_prompt": bool(
                    meta.get("semantic_text_prompt", True)
                ),
            }
            frame_candidates = candidates[label].setdefault(frame_idx, [])
            duplicate = next((
                index for index, kept in enumerate(frame_candidates)
                if _mask_duplicate_similarity(mask, kept["mask"]) >= 0.80
            ), None)
            if duplicate is None:
                frame_candidates.append(enriched)
            else:
                kept = frame_candidates[duplicate]
                winner = (
                    enriched
                    if float(enriched.get("score", 0.0)) > float(
                        kept.get("score", 0.0)
                    )
                    else kept
                )
                formal = next((
                    item for item in (enriched, kept)
                    if item.get("formal_placement_box_prompt")
                ), None)
                if formal is not None:
                    # Text and box queries often return the same mask.  Keep
                    # the stronger mask score, but do not discard the formal
                    # placement binding merely because SAM's text score is
                    # numerically larger.  Duplicate similarity >=0.80 plus
                    # the box-alignment gates above prove both observations
                    # refer to the same pixels.
                    winner = {
                        **winner,
                        "source": "robointer_placement_box_prompt",
                        "alias": label,
                        "formal_placement_box_prompt": True,
                        "placement_box_mask_inside_fraction": formal.get(
                            "placement_box_mask_inside_fraction"
                        ),
                        "placement_box_coverage": formal.get(
                            "placement_box_coverage"
                        ),
                        "semantic_text_prompt": bool(
                            winner.get("semantic_text_prompt", True)
                        ),
                    }
                frame_candidates[duplicate] = winner

    output = list(working_instances)
    existing_ids = {str(instance.instance_id) for instance in output}
    for label in missing:
        placement_schedule = placement_schedules[label]
        reference_schedule = reference_schedules[label]
        conditioned_frames = set(
            reference_schedule["frame_indices"]
            if reference_schedule is not None else ()
        )
        tracks: List[List[Dict[str, Any]]] = []
        for frame_idx in sorted(candidates[label]):
            used_tracks = set()
            for candidate in sorted(
                candidates[label][frame_idx],
                key=lambda item: float(item.get("score", 0.0)),
                reverse=True,
            ):
                best_index, best_cost = None, float("inf")
                for track_index, track in enumerate(tracks):
                    if track_index in used_tracks:
                        continue
                    centers = np.asarray([
                        item["center"] for item in track
                    ], dtype=np.float64)
                    center = np.median(centers, axis=0)
                    distance = float(np.linalg.norm(
                        candidate["center"] - center,
                    )) / diagonal
                    median_area = float(np.median([
                        item["area"] for item in track
                    ]))
                    area_ratio = min(candidate["area"], median_area) / max(
                        candidate["area"], median_area, 1.0,
                    )
                    if distance > 0.10 or area_ratio < 0.20:
                        continue
                    cost = distance + 0.04 * (1.0 - area_ratio)
                    if cost < best_cost:
                        best_index, best_cost = track_index, cost
                if best_index is None:
                    tracks.append([candidate])
                    used_tracks.add(len(tracks) - 1)
                else:
                    tracks[best_index].append(candidate)
                    used_tracks.add(best_index)

        # Three well-separated observations already meet the metric graph's
        # independent-reference floor.  This path additionally requires a
        # unique stable track after operated-object/robot exclusion, so four
        # detections are unnecessary for short or interaction-occluded clips.
        required_direct = max(3, int(math.ceil(0.375 * len(keyframes))))
        ranked = []
        for track in tracks:
            frame_ids = [int(item["frame_idx"]) for item in track]
            centers = np.asarray(
                [item["center"] for item in track], dtype=np.float64,
            )
            median_center = np.median(centers, axis=0)
            jitter = float(np.percentile(
                np.linalg.norm(centers - median_center, axis=1), 90,
            )) / diagonal
            areas = np.asarray([item["area"] for item in track])
            area_cv = float(np.std(areas) / max(float(np.mean(areas)), 1.0))
            span = (
                (max(frame_ids) - min(frame_ids)) / max(n_frames - 1, 1)
                if len(frame_ids) >= 2 else 0.0
            )
            median_score = float(np.median([
                item.get("score", 0.0) for item in track
            ]))
            exact_ratio = float(np.mean([
                item["alias"] == label for item in track
            ]))
            endpoint_items = [
                item for item in track
                if item.get("source") in {
                    "placement_endpoint_prior", "source_grasp_prior",
                    "robointer_placement_box_prompt",
                }
            ]
            endpoint_frame_ids = sorted({
                int(item["frame_idx"]) for item in endpoint_items
            })
            endpoint_coverage = (
                len(endpoint_frame_ids) / max(len(conditioned_frames), 1)
                if conditioned_frames else 0.0
            )
            endpoint_span = (
                (max(endpoint_frame_ids) - min(endpoint_frame_ids))
                / max(
                    max(conditioned_frames) - min(conditioned_frames), 1,
                )
                if len(endpoint_frame_ids) >= 2 and conditioned_frames else 0.0
            )
            endpoint_distance = (
                float(np.median([
                    item["endpoint_distance_ratio"] for item in endpoint_items
                    if item.get("endpoint_distance_ratio") is not None
                ]))
                if endpoint_items else None
            )
            color_consistency = float(np.median([
                item.get("color_consistency", 1.0) for item in track
            ]))
            nested_parent_frames = sum(
                bool(item.get("nested_operated_part_parent"))
                for item in track
            )
            nested_destination_frames = sum(
                bool(item.get("nested_target_destination_parent"))
                for item in track
            )
            metallic_reflection_frames = sum(
                bool(item.get("metallic_reflection_color_unverifiable"))
                for item in endpoint_items
            )
            metallic_reflection_verified = bool(
                len(endpoint_items) >= 3
                and metallic_reflection_frames >= max(
                    3, int(math.ceil(0.75 * len(endpoint_items))),
                )
                and exact_ratio >= 0.75
                and median_score >= 0.75
                and endpoint_distance is not None
                and endpoint_distance <= 0.06
            )
            placement_box_prompt_frames = sum(
                bool(item.get("formal_placement_box_prompt"))
                for item in endpoint_items
            )
            placement_box_prompt_verified = bool(
                len(endpoint_items) >= 3
                and placement_box_prompt_frames >= max(
                    3, int(math.ceil(0.75 * len(endpoint_items))),
                )
                # Box-prompt SAM scores are systematically lower than text
                # grounding scores and are not semantic probabilities.  A
                # 0.50 floor is used only with a Primary, identity-bound ROI,
                # >=3 temporally stable masks, strict box overlap, colour and
                # collision checks, followed by DROID GT-depth validation.
                and median_score >= 0.50
                and endpoint_distance is not None
                and endpoint_distance <= 0.06
                and float(np.median([
                    item.get("placement_box_mask_inside_fraction", 0.0)
                    for item in endpoint_items
                    if item.get("formal_placement_box_prompt")
                ])) >= 0.75
                and float(np.median([
                    item.get("placement_box_coverage", 0.0)
                    for item in endpoint_items
                    if item.get("formal_placement_box_prompt")
                ])) >= 0.30
            )
            conditioned_stable = bool(
                reference_schedule is not None
                and len(endpoint_frame_ids) >= 3
                and endpoint_coverage >= 0.75
                and endpoint_span >= 0.50
                and jitter <= 0.04
                and area_cv <= 0.60
                and median_score >= 0.50
                and endpoint_distance is not None
                and endpoint_distance <= 0.10
                and (
                    color_consistency >= 0.20
                    or metallic_reflection_verified
                )
                and (
                    placement_box_prompt_frames == 0
                    or placement_box_prompt_verified
                )
            )
            placement_stable = bool(
                conditioned_stable
                and reference_schedule.get("phase") == "destination"
            ) if reference_schedule is not None else False
            source_grasp_stable = bool(
                conditioned_stable
                and reference_schedule.get("phase") == "source"
            ) if reference_schedule is not None else False
            stable = bool(conditioned_stable or (
                len(track) >= required_direct
                and span >= 0.25
                and jitter <= 0.06
                and area_cv <= 0.75
                and median_score >= 0.35
            ))
            quality = (
                0.45 * len(track) / max(len(keyframes), 1)
                + 0.30 * median_score
                + 0.15 * max(0.0, 1.0 - jitter / 0.06)
                + 0.10 * exact_ratio
            )
            if placement_stable:
                quality += (
                    0.10 * endpoint_coverage
                    + 0.05 * max(
                        0.0,
                        1.0 - float(endpoint_distance or 0.0) / 0.10,
                    )
                )
            ranked.append((quality, stable, track, {
                "direct_frames": len(track),
                "temporal_span_ratio": round(span, 4),
                "centroid_jitter_ratio": round(jitter, 4),
                "area_cv": round(area_cv, 4),
                "median_score": round(median_score, 4),
                "exact_prompt_ratio": round(exact_ratio, 4),
                "placement_endpoint_stable": placement_stable,
                "source_grasp_stable": source_grasp_stable,
                "placement_endpoint_direct_frames": len(
                    endpoint_frame_ids
                ),
                "placement_endpoint_coverage": round(
                    endpoint_coverage, 4
                ),
                "placement_endpoint_span_ratio": round(endpoint_span, 4),
                "placement_endpoint_distance_ratio": (
                    round(float(endpoint_distance), 4)
                    if endpoint_distance is not None else None
                ),
                "color_consistency": round(color_consistency, 4),
                "metallic_reflection_color_unverifiable_frames": int(
                    metallic_reflection_frames
                ),
                "metallic_reflection_verified": (
                    metallic_reflection_verified
                ),
                "placement_box_prompt_frames": int(
                    placement_box_prompt_frames
                ),
                "placement_box_prompt_verified": bool(
                    placement_box_prompt_verified
                ),
                "placement_box_prompt_minimum_score": 0.50,
                "nested_operated_part_parent_frames": int(
                    nested_parent_frames
                ),
                "nested_target_destination_parent_frames": int(
                    nested_destination_frames
                ),
                "quality": round(float(quality), 4),
            }))
        ranked.sort(key=lambda item: item[0], reverse=True)
        valid_ranked = [item for item in ranked if item[1]]
        label_diag: Dict[str, Any] = {
            "keyframes": list(keyframes),
            "required_direct_frames": int(required_direct),
            "placement_endpoint_schedule": placement_schedule,
            "source_grasp_schedule": source_schedules[label],
            "conditioned_reference_schedule": reference_schedule,
            "candidate_tracks": [item[3] for item in ranked],
            "raw_candidate_count": int(raw_candidate_counts[label]),
            "candidate_rejection_counts": dict(
                candidate_rejections[label]
            ),
            "candidate_rejection_examples": list(
                candidate_rejection_examples[label]
            ),
            "accepted_candidate_frames": sorted(candidates[label]),
            "accepted": False,
        }
        if not valid_ranked:
            label_diag["reason"] = "no_stable_nonoverlapping_track"
            diagnostics["labels"][label] = label_diag
            continue
        ambiguity_margin = (
            valid_ranked[0][0] - valid_ranked[1][0]
            if len(valid_ranked) >= 2 else None
        )
        if ambiguity_margin is not None and ambiguity_margin < 0.10:
            label_diag.update({
                "reason": "multiple_stable_reference_candidates",
                "selection_margin": round(float(ambiguity_margin), 4),
            })
            diagnostics["labels"][label] = label_diag
            continue
        best_quality, _stable, best_track, best_stats = valid_ranked[0]
        masks: List[Optional[np.ndarray]] = [None] * n_frames
        scores = [0.0] * n_frames
        for item in best_track:
            frame_idx = int(item["frame_idx"])
            masks[frame_idx] = np.asarray(item["mask"], dtype=bool).copy()
            scores[frame_idx] = float(item.get("score", 0.0))
        stem = _slugify_label(label)
        suffix = 1
        instance_id = f"{stem}_{suffix:02d}"
        while instance_id in existing_ids:
            suffix += 1
            instance_id = f"{stem}_{suffix:02d}"
        existing_ids.add(instance_id)
        exact_supported = any(
            item["alias"] == label
            and item.get("semantic_text_prompt", True)
            for item in best_track
        )
        placement_box_supported = bool(
            best_stats.get("placement_box_prompt_verified")
        )
        recovery_diag = {
            **best_stats,
            "accepted": True,
            "reason": "stable_nonoverlapping_instruction_reference",
            "selection_margin": (
                round(float(ambiguity_margin), 4)
                if ambiguity_margin is not None else None
            ),
        }
        output.append(TrackedObjectInstance(
            instance_id=instance_id,
            label=label,
            display_name=f"{label} #1",
            masks=[None if mask is None else mask.copy() for mask in masks],
            raw_masks=[None if mask is None else mask.copy() for mask in masks],
            scores=scores,
            reference_frame_indices=tuple(sorted(
                int(item["frame_idx"]) for item in best_track
            )),
            first_visible_frame=min(
                int(item["frame_idx"]) for item in best_track
            ),
            last_visible_frame=max(
                int(item["frame_idx"]) for item in best_track
            ),
            identity_confidence=float(np.clip(best_quality, 0.55, 0.80)),
            semantic_confidence=(
                0.75 if exact_supported else 0.70
                if placement_box_supported else 0.62
            ),
            identity_flags=[
                "instruction_reference_sparse_recovery",
                *(
                    ["instruction_reference_placement_endpoint_recovery"]
                    if best_stats.get("placement_endpoint_stable") else []
                ),
                *(
                    ["instruction_reference_source_grasp_recovery"]
                    if best_stats.get("source_grasp_stable") else []
                ),
                *(
                    [] if exact_supported
                    else ["instruction_reference_generic_head_recovery"]
                ),
                *(
                    [
                        "instruction_reference_robointer_placement_"
                        "box_prompt_recovery"
                    ]
                    if placement_box_supported else []
                ),
                *(
                    ["articulated_parent_contains_operated_part"]
                    if best_stats.get(
                        "nested_operated_part_parent_frames", 0,
                    ) else []
                ),
                *(
                    ["nested_destination_contains_operated_target"]
                    if best_stats.get(
                        "nested_target_destination_parent_frames", 0,
                    ) >= 3 else []
                ),
                *(
                    [
                        "instruction_reference_metallic_reflection_"
                        "color_unverifiable"
                    ]
                    if best_stats.get("metallic_reflection_verified")
                    else []
                ),
            ],
            display_index=max((
                int(instance.display_index or 0) for instance in output
            ), default=0) + 1,
            recovery_diagnostics=recovery_diag,
        ))
        label_diag.update(recovery_diag)
        diagnostics["labels"][label] = label_diag
        diagnostics["accepted_labels"].append(label)
        logger.info(
            "  Recovered required static reference %r with %d stable frames",
            label, len(best_track),
        )
    diagnostics["reason"] = (
        "accepted" if diagnostics["accepted_labels"]
        else "required_references_unresolved"
    )
    output.sort(key=lambda instance: (
        int(instance.display_index or 10_000), instance.instance_id,
    ))
    return output, diagnostics, bool(diagnostics["accepted_labels"])


def build_temporal_analysis_with_target_recovery(
    *,
    images: Sequence,
    instances: List[TrackedObjectInstance],
    segmentation_client,
    cotracker_client=None,
    dataset_name: Optional[str] = None,
    task_instruction: Optional[str] = None,
    requested_manipulated_object: Optional[str] = None,
    expected_object_labels: Optional[Sequence[str]] = None,
    eef_points_2d: Optional[Sequence[Any]] = None,
    eef_masks: Optional[Sequence[Any]] = None,
    robot_occluder_masks: Optional[Sequence[Any]] = None,
    robot_occluder_source: Optional[str] = None,
    gripper_states: Optional[Sequence[float]] = None,
    maximum_operated_objects: Optional[int] = None,
    authoritative_target_identity: bool = False,
    auxiliary_target_visible_frames: Optional[Sequence[int]] = None,
    persistent_target_points_2d: Optional[Sequence[Any]] = None,
    persistent_target_anchor_frames: Optional[Sequence[int]] = None,
    target_grasp_frame: Optional[int] = None,
    target_release_frame: Optional[int] = None,
    projected_grasp_center_uv: Optional[Sequence[float]] = None,
    projected_release_center_uv: Optional[Sequence[float]] = None,
    reference_placement_proposals_by_label: Optional[
        Mapping[str, Mapping[int, Sequence[float]]]
    ] = None,
    logger=None,
    recovery_options: Optional[Mapping[str, Any]] = None,
):
    """Build temporal evidence, then run at most one failure-only recovery."""
    from annotator.pipeline.scene_graph.temporal_object_graph import (
        build_temporal_scene_analysis,
    )

    # ``build_temporal_scene_analysis`` deliberately mutates ``instance.masks``
    # into the publishable visible timeline (flow gap fills, robot clipping,
    # and cross-label re-identification).  A recovery/duplicate decision can
    # require a second analysis pass.  Feeding the first pass' publishable
    # masks into that pass would incorrectly promote predictions to direct
    # SAM observations and, for DROID, allow GT depth to be sampled through a
    # synthetic mask.  Preserve the detector scores as well as ``raw_masks``
    # so every rerun starts from exactly the immutable direct observations.
    original_scores_by_object = {
        id(instance): [float(value) for value in instance.scores]
        for instance in instances
    }

    def restore_direct_observations() -> None:
        for instance in instances:
            # Recovery/reference passes may have inserted a brand-new direct
            # SAM instance after the initial snapshot.  Its first appearance
            # here is still pre-analysis, so preserve that score timeline for
            # a possible later duplicate-quarantine rerun as well.
            original_scores_by_object.setdefault(
                id(instance), [float(value) for value in instance.scores],
            )
            raw_masks = list(getattr(instance, "raw_masks", ()) or ())
            if raw_masks:
                instance.masks = [
                    None if mask is None
                    else np.asarray(mask, dtype=bool).copy()
                    for mask in raw_masks
                ]
            original_scores = original_scores_by_object.get(id(instance))
            if original_scores is not None:
                instance.scores = list(original_scores)

    temporal_kwargs = {
        "images": images,
        "instances": instances,
        "cotracker_client": cotracker_client,
        "dataset_name": dataset_name,
        "task_instruction": task_instruction,
        "requested_manipulated_object": requested_manipulated_object,
        "eef_points_2d": eef_points_2d,
        "eef_masks": eef_masks,
        "robot_occluder_masks": robot_occluder_masks,
        "robot_occluder_source": robot_occluder_source,
        "gripper_states": gripper_states,
        "maximum_operated_objects": maximum_operated_objects,
        "logger": logger,
    }
    initial_temporal_started = time.perf_counter()
    analysis = build_temporal_scene_analysis(**temporal_kwargs)
    initial_temporal_seconds = time.perf_counter() - initial_temporal_started
    options = dict(recovery_options or {})
    def run_target_recovery(current_analysis):
        return recover_requested_manipulated_object(
            logger,
            segmentation_client,
            images,
            instances,
            requested_manipulated_object,
            temporal_analysis=current_analysis,
            task_instruction=task_instruction,
            eef_points_2d=eef_points_2d,
            eef_masks=eef_masks,
            robot_masks=(
                robot_occluder_masks
                if robot_occluder_masks is not None else eef_masks
            ),
            gripper_states=gripper_states,
            authoritative_target_identity=authoritative_target_identity,
            auxiliary_target_visible_frames=auxiliary_target_visible_frames,
            persistent_target_points_2d=persistent_target_points_2d,
            persistent_target_anchor_frames=persistent_target_anchor_frames,
            target_grasp_frame=target_grasp_frame,
            target_release_frame=target_release_frame,
            expected_object_labels=expected_object_labels,
            **options,
        )

    recovered_instances, diagnostics, target_changed = run_target_recovery(
        analysis,
    )
    if target_changed:
        instances[:] = recovered_instances
    target_ready_for_reference = bool(
        not requested_manipulated_object
        or diagnostics.get("accepted")
        or (diagnostics.get("pre_validation") or {}).get("status")
        == "verified"
    )
    reference_instances, reference_diagnostics, reference_changed = (
        recover_required_instruction_references(
            logger,
            segmentation_client,
            images,
            instances,
            expected_object_labels or (),
            requested_manipulated_object,
            task_instruction,
            robot_masks=(
                robot_occluder_masks
                if robot_occluder_masks is not None else eef_masks
            ),
            projected_grasp_center_uv=projected_grasp_center_uv,
            projected_release_center_uv=projected_release_center_uv,
            placement_proposal_boxes_by_label=(
                reference_placement_proposals_by_label
            ),
            enabled=bool(options.get("enabled", True))
            and target_ready_for_reference,
            max_frames=int(options.get("max_frames", 8)),
            box_threshold=float(options.get("box_threshold", 0.20)),
            text_threshold=float(options.get("text_threshold", 0.15)),
            batch_items=int(options.get("batch_items", 128)),
        )
    )
    if reference_changed:
        instances[:] = reference_instances
    changed = bool(target_changed or reference_changed)
    diagnostics["instruction_reference_recovery"] = reference_diagnostics
    diagnostics["pipeline_changed"] = changed
    if changed:
        restore_direct_observations()
        rerun_started = time.perf_counter()
        analysis = build_temporal_scene_analysis(**temporal_kwargs)
        _apply_verified_target_recovery(
            analysis,
            instances,
            requested_manipulated_object,
            diagnostics,
            dataset_name,
            target_grasp_frame=target_grasp_frame,
            target_release_frame=target_release_frame,
            task_instruction=task_instruction,
        )
        diagnostics["temporal_rerun_seconds"] = round(
            time.perf_counter() - rerun_started, 4,
        )
    else:
        diagnostics["temporal_rerun_seconds"] = 0.0
    diagnostics["initial_temporal_seconds"] = round(
        initial_temporal_seconds, 4,
    )

    # A newly recovered target has not existed during the first temporal pass.
    # Once it is rerun through flow/occlusion consistency, that pass may expose
    # a few *visible* frames whose predicted masks were correctly rejected by
    # a cross-label collision.  Reuse the verified-target coverage branch for
    # one bounded second pass over only those gaps.  The additional pixels are
    # direct SAM3.1 observations; no flow mask is promoted to an observation.
    if target_changed and diagnostics.get("accepted"):
        completion_instances, completion_diagnostics, completion_changed = (
            run_target_recovery(analysis)
        )
        diagnostics["post_recovery_metric_coverage"] = (
            completion_diagnostics
        )
        if completion_changed:
            instances[:] = completion_instances
            restore_direct_observations()
            completion_started = time.perf_counter()
            analysis = build_temporal_scene_analysis(**temporal_kwargs)
            _apply_verified_target_recovery(
                analysis,
                instances,
                requested_manipulated_object,
                completion_diagnostics,
                dataset_name,
                target_grasp_frame=target_grasp_frame,
                target_release_frame=target_release_frame,
                task_instruction=task_instruction,
            )
            diagnostics["temporal_rerun_seconds"] = round(
                float(diagnostics.get("temporal_rerun_seconds", 0.0))
                + time.perf_counter() - completion_started,
                4,
            )
            diagnostics["pipeline_changed"] = True
            diagnostics["post_recovery_metric_coverage"][
                "temporal_rerun_applied"
            ] = True
            changed = True
        else:
            diagnostics["post_recovery_metric_coverage"][
                "temporal_rerun_applied"
            ] = False
    minimum_direct_ratio = float(options.get("minimum_direct_ratio", 0.08))
    minimum_direct_frames = max(
        3, int(math.ceil(minimum_direct_ratio * len(images))),
    )
    post_validation = _validate_temporal_target_candidates(
        instances,
        requested_manipulated_object,
        task_instruction,
        analysis,
        images,
        minimum_direct_frames=minimum_direct_frames,
        minimum_margin=float(options.get("minimum_margin", 0.15)),
    )
    pre_validation = diagnostics.get("pre_validation") or {}
    dominance_validation = (
        pre_validation
        if (
            pre_validation.get("status") == "verified"
            and str(pre_validation.get("selected_instance_id") or "")
            == str(post_validation.get("selected_instance_id") or "")
        )
        else post_validation
    )
    duplicate_ids = _post_temporal_duplicate_quarantine_ids(
        instances,
        dominance_validation,
        requested_manipulated_object,
        task_instruction,
        minimum_direct_frames=minimum_direct_frames,
    )
    if duplicate_ids:
        duplicate_started = time.perf_counter()
        duplicate_set = set(duplicate_ids)
        instances[:] = [
            instance for instance in instances
            if str(instance.instance_id) not in duplicate_set
        ]
        restore_direct_observations()
        analysis = build_temporal_scene_analysis(**temporal_kwargs)
        _apply_verified_target_recovery(
            analysis,
            instances,
            requested_manipulated_object,
            diagnostics,
            dataset_name,
            target_grasp_frame=target_grasp_frame,
            target_release_frame=target_release_frame,
            task_instruction=task_instruction,
        )
        duplicate_seconds = time.perf_counter() - duplicate_started
        diagnostics["post_temporal_duplicate_quarantine"] = {
            "applied": True,
            "instance_ids": duplicate_ids,
            "reason": "weak_direct_track_propagated_onto_verified_target",
            "temporal_rerun_seconds": round(duplicate_seconds, 4),
        }
        diagnostics["temporal_rerun_seconds"] = round(
            float(diagnostics.get("temporal_rerun_seconds", 0.0))
            + duplicate_seconds,
            4,
        )
        diagnostics["pipeline_changed"] = True
        changed = True
        post_validation = _validate_temporal_target_candidates(
            instances,
            requested_manipulated_object,
            task_instruction,
            analysis,
            images,
            minimum_direct_frames=minimum_direct_frames,
            minimum_margin=float(options.get("minimum_margin", 0.15)),
        )
    authoritative_selected = str(
        post_validation.get("selected_instance_id") or ""
    )
    previous_temporal_selection = list(
        getattr(analysis, "manipulated_objects", ()) or ()
    )
    authoritative_selection_conflict = bool(
        str(dataset_name or "").strip().lower() == "droid"
        and authoritative_target_identity
        and post_validation.get("status") == "verified"
        and authoritative_selected
        # An empty selection is also inconsistent.  This occurs when the
        # generic motion budget initially sees no sufficiently dynamic object
        # but the independent DROID target validator subsequently proves one
        # from direct masks and interaction evidence.  Merely synchronizing
        # the ID after the fact leaves that target without its flow/occlusion
        # timeline, so rebuild with the verified identity reserved up front.
        and [str(value) for value in previous_temporal_selection]
        != [authoritative_selected]
    )
    if authoritative_selection_conflict:
        rerun_started = time.perf_counter()
        restore_direct_observations()
        analysis = build_temporal_scene_analysis(**{
            **temporal_kwargs,
            "preferred_manipulated_instance_ids": (
                authoritative_selected,
            ),
        })
        _apply_verified_target_recovery(
            analysis,
            instances,
            requested_manipulated_object,
            diagnostics,
            dataset_name,
            target_grasp_frame=target_grasp_frame,
            target_release_frame=target_release_frame,
            task_instruction=task_instruction,
        )
        rerun_seconds = time.perf_counter() - rerun_started
        diagnostics["temporal_rerun_seconds"] = round(
            float(diagnostics.get("temporal_rerun_seconds", 0.0))
            + rerun_seconds,
            4,
        )
        diagnostics["pipeline_changed"] = True
        diagnostics["authoritative_temporal_selection_rerun"] = {
            "applied": True,
            "previous_instance_ids": previous_temporal_selection,
            "preferred_instance_id": authoritative_selected,
            "result_instance_ids": list(
                getattr(analysis, "manipulated_objects", ()) or ()
            ),
            "temporal_rerun_seconds": round(rerun_seconds, 4),
        }
        changed = True
        post_validation = _validate_temporal_target_candidates(
            instances,
            requested_manipulated_object,
            task_instruction,
            analysis,
            images,
            minimum_direct_frames=minimum_direct_frames,
            minimum_margin=float(options.get("minimum_margin", 0.15)),
        )
    else:
        diagnostics["authoritative_temporal_selection_rerun"] = {
            "applied": False,
            "previous_instance_ids": previous_temporal_selection,
            "preferred_instance_id": (
                authoritative_selected or None
            ),
        }
    if post_validation.get("status") != "verified":
        post_validation["status"] = "rejected"
        diagnostics.setdefault("failure_code", (
            "manipulated_instance_ambiguous"
            if post_validation.get("ambiguous")
            else "target_recovery_failed"
        ))
    diagnostics["post_validation_selection_sync"] = (
        _synchronize_droid_validated_target_selection(
            analysis,
            post_validation,
            dataset_name,
            task_instruction=task_instruction,
            instances=instances,
        )
    )
    diagnostics["post_validation"] = post_validation
    analysis.motion_policy["manipulated_object_recovery"] = diagnostics
    analysis.motion_policy["manipulated_object_validation"] = post_validation
    analysis.motion_policy["target_recovery_temporal_rerun"] = bool(changed)
    return analysis, diagnostics


def discover_and_track_instances(
    logger,
    segmentation_client,
    images: Sequence,
    object_labels: Sequence[str],
    reference_frame_indices: Optional[Sequence[int]] = None,
    *,
    box_threshold: float = 0.25,
    text_threshold: float = 0.20,
    min_mask_area: int = 100,
    merge_threshold: float = 0.60,
    primary_detection_only: bool = False,
) -> Tuple[List[TrackedObjectInstance], str]:
    """Discover all same-text instances on multiple references and track them.

    One multi-object SAM propagation request is made for each reference frame.
    The resulting tracklets are associated across references, after which
    deterministic left-to-right instance IDs are assigned.
    """
    n_frames = len(images)
    if n_frames == 0:
        return [], "empty"
    labels = tuple(dict.fromkeys(
        str(label).strip() for label in object_labels if str(label).strip()
    ))
    references = [
        int(index) for index in (reference_frame_indices or ())
        if 0 <= int(index) < n_frames
    ]
    references = list(dict.fromkeys(references))
    if not references:
        references = [n_frames // 2]

    # Discover all reference candidates first.  This lets the production
    # client install every seed into one SAM2 video state; older/mock clients
    # transparently keep the per-reference fallback below.
    reference_candidates: Dict[int, List[Dict[str, Any]]] = {}
    batched_detections = {}
    batch_method = getattr(
        segmentation_client,
        (
            "detect_and_segment_batch_primary"
            if primary_detection_only else "detect_and_segment_batch"
        ),
        None,
    )
    if primary_detection_only and not callable(batch_method):
        # Lightweight clients used by local tools may expose only the normal
        # method. Production's resilient client has an explicit primary-only
        # entry point, which prevents a SAM2 fallback from masquerading as a
        # SAM3.1 arm observation.
        batch_method = getattr(
            segmentation_client, "detect_and_segment_batch", None,
        )
    if callable(batch_method):
        batch_items = [
            {
                "image": images[reference_frame_idx],
                "text_prompt": build_grounding_prompt((label,)),
                "box_threshold": box_threshold,
                "text_threshold": text_threshold,
                "group_key": reference_frame_idx,
            }
            for reference_frame_idx in references
            for label in labels
        ]
        try:
            batch_results = batch_method(batch_items)
            batched_detections = {
                (reference_frame_idx, label): result
                for (reference_frame_idx, label), result in zip(
                    (
                        (reference_frame_idx, label)
                        for reference_frame_idx in references
                        for label in labels
                    ),
                    batch_results,
                )
            }
            logger.info(
                "  Batched %d grounding queries and reused %d SAM image embeddings",
                len(batch_items),
                len(references),
            )
        except Exception as exc:
            logger.warning(
                "  batched reference detection unavailable; falling back: %s",
                exc,
            )
    for reference_frame_idx in references:
        candidates: List[Dict[str, Any]] = []
        for label in labels:
            result = batched_detections.get((reference_frame_idx, label))
            if result is None:
                try:
                    detection_method = getattr(
                        segmentation_client,
                        (
                            "detect_and_segment_primary"
                            if primary_detection_only
                            else "detect_and_segment"
                        ),
                        None,
                    )
                    if not callable(detection_method):
                        detection_method = segmentation_client.detect_and_segment
                    result = detection_method(
                        image=images[reference_frame_idx],
                        text_prompt=build_grounding_prompt((label,)),
                        box_threshold=box_threshold,
                        text_threshold=text_threshold,
                    )
                except Exception as exc:
                    logger.warning(
                        "  reference frame %d query %r failed: %s",
                        reference_frame_idx, label, exc,
                    )
                    continue
            candidates.extend(select_instance_detections(
                result,
                query_label=label,
                min_mask_area=min_mask_area,
            ))
        if not candidates:
            logger.warning(
                "  reference frame %d produced no instance candidates",
                reference_frame_idx,
            )
        reference_candidates[reference_frame_idx] = candidates

    frames_np = [np.asarray(image) for image in images]
    global_ids: Dict[Tuple[int, int], int] = {}
    multi_seed_result = None
    multi_seed_method = getattr(
        segmentation_client,
        "propagate_video_masks_multi_seed",
        None,
    )
    if callable(multi_seed_method):
        # Isolate semantic queries into small SAM2 states.  Crowded states
        # containing sink/tray/rack/spoon candidates can make ids compete and
        # converge onto the same background mask. Same-text instances remain
        # together and are therefore still discovered.
        adaptive_instances = []
        adaptive_failed = False
        for label in labels:
            candidates_for_label = {}
            for reference in references:
                candidates = [
                    candidate
                    for candidate in reference_candidates.get(reference, ())
                    if str(candidate["label"]) == label
                ]
                candidates_for_label[reference] = sorted(
                    candidates,
                    key=lambda item: float(item["score"]),
                    reverse=True,
                )[:3]
            label_instances = _adaptive_reference_propagation(
                logger,
                segmentation_client,
                frames_np,
                references,
                candidates_for_label,
                merge_threshold=merge_threshold,
                allow_expansion=False,
            )
            if label_instances is None:
                adaptive_failed = True
                break
            adaptive_instances.extend(label_instances)
        if not adaptive_failed:
            logger.info(
                "Multi-reference instance tracking: %d semantic queries -> "
                "%d instances from references %s (semantic-isolated adaptive)",
                len(labels),
                len(adaptive_instances),
                references,
            )
            return adaptive_instances, "multi_reference_sam2_semantic_isolated"
    if callable(multi_seed_method):
        init_masks_by_frame: Dict[int, Dict[int, np.ndarray]] = {}
        next_object_id = 0
        for reference_frame_idx in references:
            candidates = reference_candidates.get(reference_frame_idx, [])
            frame_masks = {}
            for local_id, candidate in enumerate(candidates):
                global_ids[(reference_frame_idx, local_id)] = next_object_id
                frame_masks[next_object_id] = candidate["mask"]
                next_object_id += 1
            if frame_masks:
                init_masks_by_frame[reference_frame_idx] = frame_masks
        if init_masks_by_frame:
            try:
                multi_seed_result = multi_seed_method(
                    frames=frames_np,
                    init_masks_by_frame=init_masks_by_frame,
                )
                if "error" in multi_seed_result:
                    raise RuntimeError(str(multi_seed_result["error"]))
                logger.info(
                    "  SAM2 multi-seed propagation reused one video state "
                    "for %d reference frames and %d candidates",
                    len(init_masks_by_frame),
                    next_object_id,
                )
            except Exception as exc:
                multi_seed_result = None
                logger.warning(
                    "  multi-seed propagation unavailable; using per-reference "
                    "fallback: %s",
                    exc,
                )

    canonical: List[_InstanceTracklet] = []
    propagation_failures = 0
    for reference_frame_idx in references:
        candidates = reference_candidates.get(reference_frame_idx, [])
        if not candidates:
            continue
        propagated = multi_seed_result
        if propagated is None:
            init_masks = {
                object_id: candidate["mask"]
                for object_id, candidate in enumerate(candidates)
            }
            try:
                propagated = segmentation_client.propagate_video_masks(
                    frames=frames_np,
                    init_masks=init_masks,
                    init_frame_idx=reference_frame_idx,
                )
                if "error" in propagated:
                    raise RuntimeError(str(propagated["error"]))
            except Exception as exc:
                propagated = None
                propagation_failures += 1
                logger.warning(
                    "  reference frame %d propagation failed: %s",
                    reference_frame_idx, exc,
                )

        reference_tracklets = []
        for object_id, candidate in enumerate(candidates):
            if propagated is None:
                masks: List[Optional[np.ndarray]] = [None] * n_frames
                scores = [0.0] * n_frames
            else:
                propagation_id = (
                    global_ids[(reference_frame_idx, object_id)]
                    if multi_seed_result is not None
                    else object_id
                )
                raw_masks = propagated.get("masks", {}).get(
                    propagation_id,
                    propagated.get("masks", {}).get(str(propagation_id), []),
                )
                raw_scores = propagated.get("scores", {}).get(
                    propagation_id,
                    propagated.get("scores", {}).get(str(propagation_id), []),
                )
                if len(raw_masks) != n_frames:
                    logger.warning(
                        "  propagated frame count mismatch for %s candidate %d: %d != %d",
                        candidate["label"], object_id, len(raw_masks), n_frames,
                    )
                    masks = [None] * n_frames
                    scores = [0.0] * n_frames
                else:
                    masks = [
                        np.asarray(mask).astype(bool) if mask is not None else None
                        for mask in raw_masks
                    ]
                    scores = [
                        float(raw_scores[index])
                        if index < len(raw_scores) else 0.0
                        for index in range(n_frames)
                    ]
            # The grounded mask is the identity anchor and must remain exact.
            masks[reference_frame_idx] = candidate["mask"]
            scores[reference_frame_idx] = float(candidate["score"])
            reference_tracklets.append(_InstanceTracklet(
                label=candidate["label"],
                reference_frame_idx=reference_frame_idx,
                reference_candidate_idx=object_id,
                masks=masks,
                scores=scores,
                reference_hits={reference_frame_idx},
                reference_scores={
                    reference_frame_idx: float(candidate["score"]),
                },
                identity_flags=(
                    ["seed_only_propagation_failed"]
                    if propagated is None else []
                ),
            ))
        canonical = _associate_reference_tracklets(
            canonical,
            reference_tracklets,
            merge_threshold=merge_threshold,
        )

    instances = _finalize_instances(canonical, references)
    source = (
        "multi_reference_sam2"
        if propagation_failures == 0
        else "multi_reference_partial"
    )
    logger.info(
        "Multi-reference instance tracking: %d semantic queries -> %d instances "
        "from references %s (%s)",
        len(labels), len(instances), references, source,
    )
    return instances, source


def _normalise_occluder_mask(mask, image_shape) -> Optional[np.ndarray]:
    """Return a shape-compatible boolean occluder mask or ``None``."""
    if mask is None:
        return None
    array = np.asarray(mask)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2 or tuple(array.shape) != tuple(image_shape):
        return None
    array = array.astype(bool)
    return array if int(array.sum()) >= 20 else None


def track_robot_occluder_masks(
    logger,
    segmentation_client,
    images: Sequence,
    *,
    dataset_name: str,
    eef_masks: Optional[Sequence] = None,
    direct_instances: Optional[Sequence[TrackedObjectInstance]] = None,
    initial_reference_count: int = 6,
    maximum_reference_count: int = 10,
    minimum_coverage: float = 0.80,
) -> RobotOccluderTrack:
    """Track the whole robot arm from direct detections or propagated masks.

    A caller may reuse direct per-frame ``robot arm`` detections that shared
    the ordinary object-query image backbone.  They are accepted by exactly
    the same coverage/EEF-containment contract as a propagated track.  If that
    evidence is insufficient, six uniformly spaced primary-backend detections
    are propagated through the episode; weak coverage or poor containment
    triggers one bounded retry with ten anchors. The final mask is unioned
    with the EEF mask when the two sources agree, but the EEF timeline itself
    is never modified and remains dedicated to CAD calibration.
    """
    n_frames = len(images)
    if n_frames == 0:
        return RobotOccluderTrack([], [], "empty", degraded=True)
    image_shape = tuple(np.asarray(images[0]).shape[:2])
    normalised_eef = [None] * n_frames
    if eef_masks is not None:
        for frame_idx in range(min(n_frames, len(eef_masks))):
            normalised_eef[frame_idx] = _normalise_occluder_mask(
                eef_masks[frame_idx], image_shape,
            )

    prompt = "robot arm"
    eef_evidence_available = sum(
        mask is not None for mask in normalised_eef
    ) >= min(3, n_frames)

    def candidate_quality(value):
        coverage, containment, median_score = value[:3]
        if eef_evidence_available:
            return (
                min(float(coverage), float(containment)),
                float(containment),
                float(coverage),
                float(median_score),
            )
        return (
            float(coverage), float(median_score), float(containment), 0.0,
        )

    def evaluate_instances(instances):
        image_area = max(int(image_shape[0] * image_shape[1]), 1)
        candidates = []
        for instance in instances:
            source_masks = instance.raw_masks or instance.masks
            masks = []
            valid = 0
            containments = []
            valid_scores = []
            for frame_idx in range(n_frames):
                mask = _normalise_occluder_mask(
                    source_masks[frame_idx]
                    if frame_idx < len(source_masks) else None,
                    image_shape,
                )
                # A whole robot can be large, but a mask swallowing nearly the
                # complete view is a propagation/detection failure.
                if mask is not None and int(mask.sum()) <= 0.70 * image_area:
                    valid += 1
                    valid_scores.append(
                        float(instance.scores[frame_idx])
                        if frame_idx < len(instance.scores) else 0.0
                    )
                else:
                    mask = None
                masks.append(mask)
                eef = normalised_eef[frame_idx]
                if mask is not None and eef is not None:
                    containments.append(float(
                        np.logical_and(mask, eef).sum()
                        / max(int(eef.sum()), 1)
                    ))
            coverage = valid / max(n_frames, 1)
            containment = (
                float(np.median(containments)) if containments else 0.0
            )
            median_score = (
                float(np.median(valid_scores)) if valid_scores else 0.0
            )
            candidates.append((
                coverage,
                containment,
                median_score,
                masks,
                instance,
            ))
        return max(candidates, default=None, key=candidate_quality)

    def strong_track(value):
        return bool(
            value is not None
            and float(value[0]) >= max(minimum_coverage, 0.90)
            and float(value[2]) >= 0.55
        )

    def acceptable_track(value):
        return bool(
            value is not None
            and float(value[0]) >= float(minimum_coverage)
            and (
                not eef_evidence_available
                or float(value[1]) >= 0.30
                or strong_track(value)
            )
        )

    def run(reference_count: int):
        references = resolve_reference_frames(
            n_frames, minimum_count=min(reference_count, n_frames),
        )
        instances, tracking_source = discover_and_track_instances(
            logger,
            segmentation_client,
            images,
            (prompt,),
            references,
            box_threshold=0.20,
            text_threshold=0.15,
            min_mask_area=80,
            merge_threshold=0.50,
            primary_detection_only=True,
        )
        return references, tracking_source, evaluate_instances(instances)

    direct_best = evaluate_instances(direct_instances or ())
    direct_fast_path = acceptable_track(direct_best)
    if direct_fast_path:
        direct_instance = direct_best[4]
        references = tuple(
            int(index) for index in direct_instance.reference_frame_indices
            if 0 <= int(index) < n_frames
        )
        if not references:
            references = tuple(resolve_reference_frames(
                n_frames,
                minimum_count=min(initial_reference_count, n_frames),
            ))
        tracking_source = "sam31_every_frame_direct"
        best = direct_best
    else:
        references, tracking_source, best = run(initial_reference_count)
        if (
            direct_best is not None
            and (
                best is None
                or candidate_quality(direct_best) > candidate_quality(best)
            )
        ):
            best = direct_best
    first_quality = best[:3] if best is not None else (0.0, 0.0, 0.0)
    first_strong_arm_track = strong_track(best)
    # Retry only when the first track cannot satisfy the final acceptance
    # contract.  The previous 90%-coverage/70%-containment trigger reran a full
    # SAM video propagation even for an already acceptable 83%-covered arm
    # whose missing frames were independently covered by the EEF CAD masks.
    # That doubled the dominant stage without changing the published mask.
    needs_retry = not direct_fast_path and (
        best is None
        or float(best[0]) < float(minimum_coverage)
        or (
            any(mask is not None for mask in normalised_eef)
            and float(best[1]) < 0.30
            and not first_strong_arm_track
        )
    )
    retried = False
    if needs_retry and maximum_reference_count > initial_reference_count:
        retried = True
        retry_references, retry_source, retry_best = run(
            maximum_reference_count,
        )
        if retry_best is not None and (
            best is None
            or candidate_quality(retry_best) > candidate_quality(best)
        ):
            references, tracking_source, best = (
                retry_references, retry_source, retry_best,
            )

    detected_arm_coverage = float(best[0]) if best is not None else 0.0
    detected_arm_containment = float(best[1]) if best is not None else 0.0
    detected_arm_score = float(best[2]) if best is not None else 0.0
    strong_arm_track = strong_track(best)
    accept_arm_track = acceptable_track(best)
    apply_eef_union = bool(
        eef_evidence_available
        and (
            not accept_arm_track
            or detected_arm_containment >= 0.30
        )
    )
    arm_masks = best[3] if accept_arm_track else [None] * n_frames
    scores = [0.0] * n_frames
    output_masks: List[Optional[np.ndarray]] = []
    arm_valid = 0
    for frame_idx, (arm, raw_eef) in enumerate(zip(
        arm_masks, normalised_eef,
    )):
        eef = raw_eef if apply_eef_union else None
        if arm is not None:
            arm_valid += 1
            if best is not None and frame_idx < len(best[4].scores):
                scores[frame_idx] = float(best[4].scores[frame_idx])
        if arm is None and eef is None:
            output_masks.append(None)
        elif arm is None:
            output_masks.append(eef.copy())
            scores[frame_idx] = max(scores[frame_idx], 0.25)
        elif eef is None:
            output_masks.append(arm.copy())
        else:
            output_masks.append(np.logical_or(arm, eef))

    arm_coverage = detected_arm_coverage
    containment = detected_arm_containment
    degraded = not accept_arm_track
    sparse_source = (
        "grounded_sam2_sparse_video_propagation"
        if getattr(segmentation_client, "backend_name", None) == "grounded_sam2"
        else "sam31_sparse_video_propagation"
    )
    if not accept_arm_track or arm_valid == 0:
        source = (
            "eef_fallback"
            if any(mask is not None for mask in normalised_eef)
            else "unavailable"
        )
    elif apply_eef_union:
        source = (
            "sam31_every_frame_direct+eef_union"
            if direct_fast_path else
            sparse_source + "+eef_union"
        )
    elif eef_evidence_available:
        source = (
            "sam31_every_frame_direct_eef_rejected"
            if direct_fast_path else
            sparse_source + "_eef_rejected"
        )
    else:
        source = (
            "sam31_every_frame_direct"
            if direct_fast_path else
            sparse_source
        )
    logger.info(
        "Robot occluder tracking: source=%s coverage=%.3f score=%.3f "
        "eef_containment=%.3f eef_union=%s references=%s",
        source, arm_coverage, detected_arm_score, containment,
        apply_eef_union, references,
    )
    return RobotOccluderTrack(
        masks=output_masks,
        scores=scores,
        source=source,
        reference_frame_indices=tuple(references),
        coverage=float(arm_coverage),
        eef_containment=containment,
        degraded=degraded,
        diagnostics={
            "dataset_name": str(dataset_name),
            "prompt": prompt,
            "tracking_source": tracking_source,
            "direct_candidate_available": bool(direct_best is not None),
            "direct_quality": (
                [round(float(value), 4) for value in direct_best[:3]]
                if direct_best is not None else [0.0, 0.0, 0.0]
            ),
            "direct_fast_path_accepted": bool(direct_fast_path),
            "initial_quality": [round(float(value), 4) for value in first_quality],
            "initial_strong_arm_track": bool(first_strong_arm_track),
            "retried_with_ten_references": retried,
            "detected_arm_score": round(detected_arm_score, 4),
            "strong_arm_track": bool(strong_arm_track),
            "eef_union_applied": bool(apply_eef_union),
            "eef_union_rejected_for_inconsistency": bool(
                accept_arm_track
                and eef_evidence_available
                and not apply_eef_union
            ),
            "retry_reference_count": (
                int(maximum_reference_count) if retried else None
            ),
            "output_coverage": round(float(np.mean([
                mask is not None for mask in output_masks
            ])), 4),
        },
    )


def choose_instance_seed_frame(
    instances: Sequence[TrackedObjectInstance],
    reference_frame_indices: Sequence[int],
    n_frames: int,
) -> int:
    """Choose the reference with the strongest aggregate instance evidence."""
    candidates = [
        int(index) for index in reference_frame_indices
        if 0 <= int(index) < n_frames
    ]
    if not candidates:
        candidates = [n_frames // 2]
    midpoint = (n_frames - 1) / 2.0

    def quality(frame_idx: int):
        visible = [
            instance.scores[frame_idx]
            for instance in instances
            if frame_idx < len(instance.masks)
            and _valid_mask(instance.masks[frame_idx])
        ]
        return (
            len(visible),
            float(np.sum(visible)) if visible else 0.0,
            -abs(frame_idx - midpoint),
        )

    return max(candidates, key=quality)


def instance_tracking_maps(
    instances: Sequence[TrackedObjectInstance],
    seed_frame_idx: int,
) -> Tuple[dict, dict, dict, dict, dict]:
    """Build instance-keyed maps consumed by scene estimation and graph code."""
    seed_objects = {}
    masks = {}
    scores = {}
    labels = {}
    display_names = {}
    for instance in instances:
        masks[instance.instance_id] = instance.masks
        scores[instance.instance_id] = instance.scores
        labels[instance.instance_id] = instance.label
        display_names[instance.instance_id] = instance.display_name
        seed = instance.seed_at(seed_frame_idx)
        if seed is None:
            continue
        seed_objects[instance.instance_id] = seed
    return seed_objects, masks, scores, labels, display_names


def instances_to_segmentation_result(
    instances: Sequence[TrackedObjectInstance],
    *,
    frame_count: int,
    camera_name: str,
    requested_labels: Optional[Sequence[str]] = None,
    reference_masks_only: bool = False,
    full_track_labels: Optional[Sequence[str]] = None,
):
    """Adapt canonical instance tracks for the legacy metric pipeline.

    The legacy result is semantic-label keyed, so one highest-quality canonical
    instance is selected per label.  V3 still receives every instance.

    Cross-label tracks that repeatedly collapse onto the same mask are
    down-ranked before semantic selection.  When ``reference_masks_only`` is
    enabled, object geometry uses only the exact Grounded-SAM reference masks;
    selected labels such as the support surface can retain their full track.
    This prevents SAM2 drift from biasing metric dimensions while preserving
    the complete tracks consumed by scene graph V3.
    """
    from annotator.pipeline.metric_3d.object_segmenter import (
        MaskTrack,
        SegmentationResult,
    )

    height = width = None
    for instance in instances:
        for mask in instance.masks:
            if mask is not None:
                height, width = np.asarray(mask).shape[:2]
                break
        if height is not None:
            break

    normalized_full_track_labels = {
        str(label).strip().lower()
        for label in (full_track_labels or ())
        if str(label).strip()
    }

    def has_cross_label_conflict(instance):
        for other in instances:
            if other is instance or other.label.strip().lower() == (
                instance.label.strip().lower()
            ):
                continue
            ious = [
                value
                for value in (
                    _mask_iou(mask_a, mask_b)
                    for mask_a, mask_b in zip(instance.masks, other.masks)
                )
                if value is not None
            ]
            if not ious:
                continue
            if max(ious) >= 0.95:
                return True
            if len(ious) >= 3 and float(np.median(ious)) >= 0.80:
                return True
        return False

    conflict_by_id = {
        id(instance): has_cross_label_conflict(instance)
        for instance in instances
    }

    def instance_quality(instance):
        valid = [
            float(score)
            for mask, score in zip(instance.masks, instance.scores)
            if _valid_mask(mask)
        ]
        coverage = len(valid) / max(frame_count, 1)
        rejected_robot_part = (
            "persistent_robot_mask_overlap" in instance.identity_flags
        )
        has_multi_reference_identity = (
            len(instance.reference_frame_indices) >= 2
        )
        return (
            not rejected_robot_part,
            has_multi_reference_identity,
            not conflict_by_id[id(instance)],
            len(instance.reference_frame_indices),
            float(instance.semantic_confidence),
            float(instance.identity_confidence),
            coverage,
            float(np.median(valid)) if valid else 0.0,
        )

    by_label: Dict[str, TrackedObjectInstance] = {}
    for instance in instances:
        key = instance.label.strip().lower()
        previous = by_label.get(key)
        if previous is None or instance_quality(instance) > instance_quality(
            previous
        ):
            by_label[key] = instance

    ordered_labels = list(dict.fromkeys(
        str(label).strip()
        for label in (requested_labels or ())
        if str(label).strip()
    ))
    if not ordered_labels:
        ordered_labels = [instance.label for instance in instances]

    tracks = []
    for label in ordered_labels:
        instance = by_label.get(label.lower())
        if instance is None:
            continue
        masks = []
        scores = []
        bboxes = []
        for frame_idx in range(frame_count):
            raw_mask = (
                instance.masks[frame_idx]
                if frame_idx < len(instance.masks) else None
            )
            if (
                reference_masks_only
                and label.lower() not in normalized_full_track_labels
                and frame_idx not in instance.reference_frame_indices
            ):
                raw_mask = None
            if raw_mask is None:
                if height is None or width is None:
                    continue
                mask = np.zeros((height, width), dtype=bool)
            else:
                mask = np.asarray(raw_mask).astype(bool)
            masks.append(mask)
            scores.append(
                float(instance.scores[frame_idx])
                if raw_mask is not None and frame_idx < len(instance.scores)
                else 0.0
            )
            rows, cols = np.where(mask)
            if len(cols):
                bbox = np.asarray(
                    [cols.min(), rows.min(), cols.max() + 1, rows.max() + 1],
                    dtype=np.float32,
                )
            else:
                bbox = np.zeros(4, dtype=np.float32)
            bboxes.append(bbox)
        if len(masks) != frame_count:
            continue
        tracks.append(MaskTrack(
            object_id=len(tracks),
            masks=masks,
            scores=scores,
            bboxes=bboxes,
            text_label=label,
        ))

    return SegmentationResult(
        tracks=tracks,
        frame_count=frame_count,
        camera_name=camera_name,
    )


def flag_robot_overlapping_instances(
    instances: Sequence[TrackedObjectInstance],
    eef_masks: Optional[Sequence],
    *,
    overlap_threshold: float = 0.50,
    min_frame_ratio: float = 0.30,
) -> List[Dict[str, Any]]:
    """Reject persistent robot-part detections while tolerating brief contact."""
    diagnostics = []
    if eef_masks is None:
        return diagnostics
    for instance in instances:
        overlaps = []
        for object_mask, eef_mask in zip(instance.masks, eef_masks):
            if not _valid_mask(object_mask) or not _valid_mask(eef_mask):
                continue
            object_array = np.asarray(object_mask).astype(bool)
            eef_array = np.asarray(eef_mask).astype(bool)
            intersection = int(np.logical_and(object_array, eef_array).sum())
            denominator = min(int(object_array.sum()), int(eef_array.sum()))
            overlaps.append(intersection / denominator if denominator else 0.0)
        if len(overlaps) < 3:
            continue
        high_ratio = float(np.mean(
            np.asarray(overlaps) >= overlap_threshold,
        ))
        median_overlap = float(np.median(overlaps))
        rejected = (
            high_ratio >= min_frame_ratio
            and median_overlap >= overlap_threshold
        )
        diagnostic = {
            "instance_id": instance.instance_id,
            "common_frames": len(overlaps),
            "median_robot_overlap": round(median_overlap, 4),
            "high_overlap_frame_ratio": round(high_ratio, 4),
            "rejected": bool(rejected),
        }
        diagnostics.append(diagnostic)
        if rejected:
            instance.identity_confidence = min(
                float(instance.identity_confidence), 0.1,
            )
            instance.identity_flags = sorted(set(
                instance.identity_flags + ["persistent_robot_mask_overlap"]
            ))
    return diagnostics


def propagate_seed_objects(
    logger,
    segmentation_client,
    images: Sequence,
    seed_idx: int,
    seed_objects: Mapping[str, Mapping],
    grounding_prompt: str,
) -> Tuple[dict, dict, str]:
    """Propagate all seed instances in one SAM2 video request.

    The numeric SAM object id is mapped back to the canonical object-list
    label, which prevents per-frame text grounding from silently swapping two
    similar instances.  Per-frame detection remains the explicit fallback.
    """
    labels = tuple(seed_objects.keys())
    empty_scores = {label: [0.0] * len(images) for label in labels}
    if not labels or len(images) == 0:
        return {label: [None] * len(images) for label in labels}, empty_scores, "empty"

    init_masks = {
        index: np.asarray(seed_objects[label]["mask"]).astype(bool)
        for index, label in enumerate(labels)
    }
    try:
        result = segmentation_client.propagate_video_masks(
            frames=[np.asarray(image) for image in images],
            init_masks=init_masks,
            init_frame_idx=int(seed_idx),
        )
        raw_masks = result.get("masks", {})
        raw_scores = result.get("scores", {})
        masks_by_label = {}
        scores_by_label = {}
        for object_id, label in enumerate(labels):
            masks = raw_masks.get(object_id, raw_masks.get(str(object_id), []))
            scores = raw_scores.get(object_id, raw_scores.get(str(object_id), []))
            if len(masks) != len(images):
                raise ValueError(
                    f"SAM2 frame count mismatch for {label}: {len(masks)} != {len(images)}"
                )
            masks_by_label[label] = [
                np.asarray(mask).astype(bool) if mask is not None else None
                for mask in masks
            ]
            scores_by_label[label] = [
                float(scores[index]) if index < len(scores) else 0.0
                for index in range(len(images))
            ]
            # Preserve the grounded seed exactly; it is the identity anchor.
            masks_by_label[label][seed_idx] = init_masks[object_id]
            scores_by_label[label][seed_idx] = float(
                seed_objects[label].get("score", 1.0)
            )
        logger.info(
            "SAM2 video propagation completed for %d canonical objects",
            len(labels),
        )
        return masks_by_label, scores_by_label, "sam2_video"
    except Exception as exc:
        logger.warning(
            "SAM2 video propagation failed; falling back to per-frame grounding: %s",
            exc,
        )

    masks_by_label = segment_objects_across_frames(
        logger,
        segmentation_client,
        images,
        seed_idx,
        seed_objects,
        grounding_prompt,
    )
    scores_by_label = {label: [0.0] * len(images) for label in labels}
    for label in labels:
        for frame_idx, mask in enumerate(masks_by_label[label]):
            if mask is not None and np.asarray(mask).any():
                scores_by_label[label][frame_idx] = (
                    float(seed_objects[label].get("score", 1.0))
                    if frame_idx == seed_idx else 0.5
                )
    return masks_by_label, scores_by_label, "per_frame_grounding"
