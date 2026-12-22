"""Everything geometric the model is shown: frames, numbering, tree, distances.

Frame choice and numbering live together because they are inseparable -- the numbering
is *defined at* the reference frame, so changing the frame can change the left-to-right
order. The scene-graph tree joins them because it is rendered in terms of those tags.

Copied down from the pre-0904 ``numbering.py`` (whole) and about a quarter of
``graph_select.py`` (the MST and its text rendering). The ~440 lines of
``authoritative_facts`` that made up the rest of ``graph_select`` fed the probe,
selfcheck and QA-planning stages, all of which this rebuild drops.

``view_alignment`` / ``lateral_hint`` are gone too, and that is a deliberate reversal.
They measured, per episode, how the camera axes map onto the robot frame, and returned
"unknown" whenever a scene's objects were too collinear to correlate -- on 7 of 15
episodes for the depth axis. Measured across the whole sample the mapping never actually
flips (corr(image_x, base_y) is negative on every measurable episode, and every positive
depth correlation is near-zero noise), so the convention is now stated once, as fact, in
the prompt's ``direction_frame`` block. What used to read as "this episode is
unmeasurable" was a property of the object layout, not of the camera.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from . import config
from .episode import Episode, MaskCache, mask_centroid

# Thresholds for trusting an ordinal ("the Nth from the left") as ground truth.
# Frames are 256 px wide, so these are in original-resolution pixels.
MIN_ORDINAL_GAP_PX = 8.0      # below this, left-to-right order is decided by noise
MIN_EDGE_MARGIN_PX = 20.0     # a blob hugging the border is usually a fragment
MIN_COUNTING_AREA_PX = 60     # and so is a handful of pixels

# contract 5.1: the aligned_* tokens describe co-planarity, not direction, and must
# never be rendered as a direction word.
FORBIDDEN_IN_RELATIONS = frozenset({"aligned_x", "aligned_y", "aligned_z"})

# An object wider than this, or acting as a surface, has no meaningful centre to
# measure to -- "how far is the cube from the table" cannot be answered sensibly when
# the table is under everything. Such instances stay in the relation tree ("on the
# table" is meaningful) but are excluded as distance endpoints.
SUPPORT_ROLES = frozenset({"support_surface", "background"})
MAX_MEASURABLE_EXTENT_M = 0.25


# --- frames, numbering, same-kind groups -------------------------------------


@dataclass
class Frames:
    """The three frames that make up the visual half of the model input."""

    reference: int
    end: int
    reference_reason: str
    end_reason: str
    motion_start: int
    motion_end: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_frame": self.reference,
            "end_frame": self.end,
            "reference_reason": self.reference_reason,
            "end_reason": self.end_reason,
            "motion_window": [self.motion_start, self.motion_end],
        }


@dataclass
class Numbering:
    """Canonical ``(1)..(n)`` tags for one episode."""

    tag_of: dict[str, int] = field(default_factory=dict)
    id_of: dict[int, str] = field(default_factory=dict)
    entries: list[dict[str, Any]] = field(default_factory=list)

    def tag(self, instance_id: str) -> int | None:
        return self.tag_of.get(instance_id)

    def label_for(self, instance_id: str) -> str:
        for entry in self.entries:
            if entry["instance_id"] == instance_id:
                return entry["label"]
        return instance_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "scheme": "left_to_right_at_reference_frame",
            "tags": self.entries,
        }


def _visible_count(
    episode: Episode, masks: MaskCache, frame_idx: int, ids: list[str]
) -> int:
    return sum(1 for iid in ids if masks.mask(iid, frame_idx) is not None)


def _last_motion_frame(episode: Episode) -> int:
    ends = [
        int(seg["end_frame"])
        for seg in episode.active_segments
        if seg.get("end_frame") is not None
    ]
    if ends:
        return max(ends)
    operated = set(episode.selected_ids) | set(episode.manipulated_ids)
    candidates: list[int] = []
    for inst_id in operated:
        inst = episode.instances.get(inst_id) or {}
        for seg in inst.get("motion_segments") or []:
            if seg.get("state") in {"moving", "deforming"}:
                candidates.append(int(seg.get("end_frame", 0)))
    return max(candidates) if candidates else 0


def _best_frame(
    episode: Episode,
    masks: MaskCache,
    ids: list[str],
    window: range,
    *,
    prefer_early: bool,
) -> tuple[int, str]:
    """Frame in ``window`` showing the most objects with the least arm in the way."""
    candidates = [f for f in window if 0 <= f < episode.n_frames]
    if not candidates:
        return (0 if prefer_early else max(episode.n_frames - 1, 0)), "window_empty"

    def score(frame_idx: int):
        # Most visible instances first; then least robot occlusion; then the
        # frame closest to the window edge we care about.
        tiebreak = frame_idx if prefer_early else -frame_idx
        return (
            -_visible_count(episode, masks, frame_idx, ids),
            masks.robot_area(frame_idx),
            tiebreak,
        )

    best = min(candidates, key=score)
    visible = _visible_count(episode, masks, best, ids)
    reason = f"visible={visible}/{len(ids)},robot_px={masks.robot_area(best)}"
    return best, reason


def select_frames(episode: Episode, masks: MaskCache) -> Frames:
    """Pick the pre-manipulation reference frame and the post-manipulation frame."""
    ids = sorted(episode.retained_ids)
    motion_start = episode.first_motion_frame()
    motion_end = _last_motion_frame(episode)

    # Pre-motion window. Bounded to frames strictly before manipulation begins,
    # so the "before" baseline really shows the untouched layout.
    #
    # Two edge cases, both real in this sample:
    #  * motion_start == 0 (eps 2, 3, 9, 20, 29, 446, 453, 455, 457): the object is
    #    already active on the first frame, so no clean pre-motion window exists.
    #    Frame 0 is then the only honest answer -- widening the search here would
    #    silently pick a late, post-manipulation frame and present it as "before".
    #  * motion_start == n_frames (eps 10, 21, 25, 26, 453 have no active segments;
    #    "reach" episodes never move the object): the whole clip is pre-motion,
    #    which is correct because the layout never changes.
    if motion_start <= 0:
        reference, ref_reason = 0, "no_pre_motion_window,forced_frame_0"
    else:
        reference, ref_reason = _best_frame(
            episode, masks, ids, range(motion_start), prefer_early=True
        )

    # Post-motion window, searched from the far end so we land on the settled
    # layout rather than the first frame after motion stops.
    post_start = max(motion_end, reference + 1)
    end, end_reason = _best_frame(
        episode, masks, ids, range(post_start, episode.n_frames), prefer_early=False
    )
    if end <= reference:
        # Never show the same frame as both "before" and "after".
        end = max(episode.n_frames - 1, reference + 1)
        end = min(end, episode.n_frames - 1)
        end_reason = "fallback_last_frame"

    return Frames(
        reference=reference,
        end=end,
        reference_reason=ref_reason,
        end_reason=end_reason,
        motion_start=motion_start,
        motion_end=motion_end,
    )


def build_numbering(
    episode: Episode, masks: MaskCache, reference_frame: int
) -> Numbering:
    """Assign ``(1)..(n)`` left-to-right at ``reference_frame``.

    Instances with no visible mask at that frame cannot be ordered by centroid, so
    they are appended after the visible ones (stable by instance_id) and flagged.
    They still get a tag: the graph may carry relations about them, and a tag the
    prompt can name is better than an object the model cannot refer to.

    The pre-0904 pipeline took an ``exclude`` set here, fed by a GPT segmentation
    reviewer, so an instance judged unusable lost its badge before the model ever saw
    it. That stage is gone. The 0904 prompt asks the model itself to read the masks
    against the clean photograph and report the numbers it distrusts, so withholding a
    badge in advance would hide the very evidence we now ask it to weigh.
    """
    ids = sorted(episode.retained_ids)
    placed: list[tuple[float, str, tuple[float, float]]] = []
    unplaced: list[str] = []

    for instance_id in ids:
        centroid = mask_centroid(masks.mask(instance_id, reference_frame))
        if centroid is None:
            # Fall back to the amodal mask before giving up: a fully occluded
            # object still has a known position.
            centroid = mask_centroid(
                masks.mask(instance_id, reference_frame, amodal=True)
            )
        if centroid is None:
            unplaced.append(instance_id)
        else:
            placed.append((centroid[0], instance_id, centroid))

    placed.sort(key=lambda item: (item[0], item[1]))

    numbering = Numbering()
    ordered = [(iid, c) for _, iid, c in placed] + [(iid, None) for iid in unplaced]
    for position, (instance_id, centroid) in enumerate(ordered, start=1):
        instance = episode.instances.get(instance_id) or {}
        numbering.tag_of[instance_id] = position
        numbering.id_of[position] = instance_id
        numbering.entries.append(
            {
                "tag": position,
                "instance_id": instance_id,
                "label": instance.get("label") or instance_id,
                "instruction_role": instance.get("instruction_role"),
                "role": instance.get("role"),
                "is_operated": instance_id in set(episode.selected_ids),
                "centroid_uv": [round(centroid[0], 1), round(centroid[1], 1)]
                if centroid
                else None,
                "visible_at_reference": centroid is not None,
                "colour": config.BADGE_PALETTE[
                    (position - 1) % len(config.BADGE_PALETTE)
                ],
            }
        )
    return numbering


def _base_label(instance_id: str) -> str:
    """``blue_cube_02`` -> ``blue_cube``; the instance id minus its index."""
    return re.sub(r"_\d+$", "", instance_id)


def counting_groups(
    episode: Episode, masks: MaskCache, reference_frame: int
) -> list[dict[str, Any]]:
    """Same-kind object groups usable for an ordinal ("the Nth from the left").

    The retained graph never contains two instances of a kind, but the **npz does**:
    on 5 of 20 episodes it carries mask rows the annotation policy discarded
    (ep1 blue_cube x2, ep2 red_plastic_object x2, ep3 beige_rectangular_block x3,
    ep446 blue_cloth x2, ep447 orange_cloth x2). ep1 is visible to the naked eye --
    two blue cubes on the table, one of them unsegmented in the formal graph. This
    is exactly the case task.md 2.2 describes.

    Contract 12.3 forbids re-admitting discarded instances to the formal spatial
    graph, so these never become relation endpoints and never enter the numbering.
    They are reported separately, as *counting evidence only*, and carry
    ``authoritative: False`` because a discarded row may equally be a SAM fragment
    (contract 12.4) rather than a real second object.
    """
    operated = set(episode.selected_ids)
    frame_width = masks.frame_shape[1]
    by_kind: dict[str, list[tuple[float, str, bool, int]]] = {}

    for label in masks.labels:
        mask = masks.mask(label, reference_frame)
        if mask is None:
            mask = masks.mask(label, reference_frame, amodal=True)
        centroid = mask_centroid(mask)
        if centroid is None:
            continue
        by_kind.setdefault(_base_label(label), []).append(
            (centroid[0], label, label in operated, int(mask.sum()))
        )

    groups: list[dict[str, Any]] = []
    for kind, members in sorted(by_kind.items()):
        if len(members) < 2:
            continue
        members.sort(key=lambda m: (m[0], m[1]))
        ordinal = next(
            (i for i, (_, _, is_op, _) in enumerate(members, start=1) if is_op), None
        )

        # Two ways this ground truth goes wrong, both real in this sample:
        #  * near-ties -- ep3's two candidates sit 0.8 px apart, so left-to-right
        #    order is decided by noise and could flip on a different frame;
        #  * edge fragments -- ep446 and ep447 each have a discarded row hugging the
        #    frame border (x=1.6 and x=16.5), which contract 12.4 warns may be a SAM
        #    artefact rather than a second object.
        # Grading the model against either would manufacture a misleading score, so
        # the group is published but marked unreliable and skipped by the probe.
        gaps = [
            members[i + 1][0] - members[i][0] for i in range(len(members) - 1)
        ]
        min_gap = min(gaps) if gaps else 0.0
        areas = [m[3] for m in members]
        # Both borders, not just the left one. The earlier version tested only
        # `x < margin`, so an identical SAM sliver on the right-hand edge sailed
        # through the gate and became graded ground truth.
        near_edge = [
            m for m in members
            if m[0] < MIN_EDGE_MARGIN_PX or m[0] > frame_width - MIN_EDGE_MARGIN_PX
        ]
        tiny = [m for m in members if m[3] < MIN_COUNTING_AREA_PX]

        unreliable: list[str] = []
        if min_gap < MIN_ORDINAL_GAP_PX:
            unreliable.append(f"near_tie_gap_{min_gap:.1f}px")
        if near_edge:
            unreliable.append(
                "edge_fragment:" + ",".join(m[1] for m in near_edge)
            )
        if tiny:
            unreliable.append("tiny_mask:" + ",".join(m[1] for m in tiny))

        groups.append(
            {
                "kind": kind,
                "count": len(members),
                "left_to_right": [
                    {
                        "instance_id": label,
                        "centroid_x": round(x, 1),
                        "mask_area_px": area,
                        "retained": label in episode.retained_ids,
                        "is_operated": is_op,
                    }
                    for x, label, is_op, area in members
                ],
                "operated_ordinal_from_left": ordinal,
                "min_gap_px": round(min_gap, 1),
                "min_area_px": min(areas),
                "reliable": not unreliable and ordinal is not None,
                "unreliable_reasons": unreliable,
                "authoritative": False,
                "note": (
                    "includes instances discarded from the formal graph; "
                    "counting evidence only, never a relation endpoint"
                ),
            }
        )
    return groups


def _finite_vec(values: Any) -> list[float] | None:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        return None
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        return None
    return [float(v) for v in values]


@dataclass
class EdgeFacts:
    """One directed relation between two instances, as published."""

    source: str
    target: str
    relations: list[str]
    abstained_axes: list[str]
    center_distance_m: float | None
    surface_gap_m: float | None
    delta_xyz_m: list[float] | None
    trusted: bool
    confidence: float | None
    origin: str

    def direction_words(self) -> list[str]:
        """Relations minus the aligned_* tokens contract 5.1 forbids as directions."""
        return [r for r in self.relations if r not in FORBIDDEN_IN_RELATIONS]


def _edge_facts(edge: dict[str, Any], origin: str, *, inverted: bool) -> EdgeFacts:
    key = "inverse_relations" if inverted else "relations"
    relations = [r for r in (edge.get(key) or []) if isinstance(r, str)]
    delta = _finite_vec(edge.get("delta_xyz_m"))
    if inverted and delta is not None:
        delta = [-v for v in delta]
    source = edge.get("target") if inverted else edge.get("source")
    target = edge.get("source") if inverted else edge.get("target")
    return EdgeFacts(
        source=str(source),
        target=str(target),
        relations=relations,
        abstained_axes=list(edge.get("abstained_axes") or []),
        center_distance_m=edge.get("center_distance_m"),
        surface_gap_m=edge.get("surface_gap_m"),
        delta_xyz_m=delta,
        trusted=bool(edge.get("trusted")),
        confidence=edge.get("confidence"),
        origin=origin,
    )


def _collect_edges(episode: Episode) -> dict[tuple[str, str], EdgeFacts]:
    """Published relations keyed by ordered pair, snapshots taking precedence.

    Snapshot edges are the primary interface (contract 6.1) and are anchored to a
    definite frame, so they outrank the episode-level static consensus when both
    describe the same pair. Dangling edges -- endpoints not in the retained set --
    are dropped here per contract 12.7; they are real on eps 3 and 457.
    """
    retained = episode.retained_ids
    found: dict[tuple[str, str], EdgeFacts] = {}

    def absorb(edges: Iterable[dict[str, Any]], origin: str, *, overwrite: bool) -> None:
        for edge in edges or []:
            source, target = edge.get("source"), edge.get("target")
            if source not in retained or target not in retained:
                continue
            if edge.get("valid") is not True:
                continue
            forward = (str(source), str(target))
            backward = (str(target), str(source))
            if overwrite or forward not in found:
                found[forward] = _edge_facts(edge, origin, inverted=False)
            if overwrite or backward not in found:
                found[backward] = _edge_facts(edge, origin, inverted=True)

    absorb(episode.graph.get("static_edges") or [], "static", overwrite=False)
    # Order matters, and an earlier version had it wrong. Absorbing initial then final
    # both with overwrite=True let `final` win every shared pair -- and all 20 episodes
    # publish the same (source, target) set in both snapshots, so `pairwise` and the MST
    # tree carried purely POST-manipulation relations. Those were then shown next to the
    # pre-manipulation photograph with no time label, which is actively misleading: the
    # tree said "the cube is right of the block" about a layout the model was not
    # looking at.
    #
    # The tree and `pairwise` describe the BEFORE state, because that is the frame the
    # reference image shows. The after state is not lost -- `relation_transitions`
    # carries initial vs final explicitly, which is the contract's own interface for
    # change (section 6.2).
    for which in ("final", "initial"):
        snapshot = episode.snapshot(which)
        if snapshot:
            absorb(snapshot.get("edges") or [], f"snapshot_{which}", overwrite=True)
    return found


def instance_centre(
    instance: dict[str, Any] | None, reference_frame: int | None
) -> tuple[list[float] | None, float | None, str]:
    """3D centre of one instance at ``reference_frame``, with its uncertainty.

    Which field is correct depends on whether the object moves, and getting this
    wrong is not cosmetic. ``instances[].center_base`` is an *episode-level
    consensus*. For the 66 static instances in this sample that is exactly right --
    their ``geometry_source`` is ``static_episode_consensus`` and they never move. For
    the 20 manipulated objects it is wrong: their source is ``dynamic_frame_geometry``
    and the consensus lands essentially on the FINAL pose. On ep1 ``blue_cube_02`` the
    consensus reads [0.3324, -0.1033, 0.1307] against an initial [0.2633, -0.1261,
    0.1051] -- 7 cm away, i.e. where the cube ended up, not where the reference
    photograph shows it.

    Only the manipulated objects carry ``frame_geometry``, so the rule is: per-frame
    geometry at the reference frame when it exists, episode consensus otherwise.

    Returns ``(centre, uncertainty_p95_m, source)``; ``centre`` is None when neither
    field yields a finite vector.
    """
    if not instance:
        return None, None, "missing"
    fallback_sigma = instance.get("geometry_uncertainty_p95_m")
    if reference_frame is not None:
        for frame in instance.get("frame_geometry") or []:
            if frame.get("frame_idx") != reference_frame or not frame.get("valid"):
                continue
            centre = _finite_vec(frame.get("center_base"))
            if centre is not None:
                sigma = frame.get("uncertainty_p95_m")
                return centre, (sigma if sigma is not None else fallback_sigma), "frame_geometry"
    centre = _finite_vec(instance.get("center_base"))
    if centre is None:
        return None, None, "unavailable"
    return centre, fallback_sigma, instance.get("geometry_source") or "center_base"


def _centres(
    episode: Episode, reference_frame: int | None = None
) -> dict[str, list[float]]:
    centres: dict[str, list[float]] = {}
    for instance_id in episode.retained_ids:
        centre, _, _ = instance_centre(
            episode.instances.get(instance_id), reference_frame
        )
        if centre is not None:
            centres[instance_id] = centre
    return centres


def build_mst(
    centres: dict[str, list[float]], root: str | None
) -> list[tuple[str, str, float]]:
    """Kruskal over 3D ``center_base`` distances.

    Every pair is a candidate, so the result always spans -- unlike the repo's
    visualization MST, which only considers pairs carrying a published relation and
    raises when those fail to span. Edges without a published relation still say
    something useful ("these two are the nearest neighbours"), and the renderer
    marks them rather than inventing a direction word.

    Ties are broken by instance id so the tree is byte-identical across runs.
    """
    nodes = sorted(centres)
    if len(nodes) < 2:
        return []

    order = {node: i for i, node in enumerate(nodes)}
    candidates: list[tuple[float, int, int, str, str]] = []
    for i, a in enumerate(nodes):
        for b in nodes[i + 1 :]:
            distance = math.dist(centres[a], centres[b])
            candidates.append((distance, order[a], order[b], a, b))
    candidates.sort()

    parent = {node: node for node in nodes}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    chosen: list[tuple[str, str, float]] = []
    for distance, _, _, a, b in candidates:
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        parent[ra] = rb
        chosen.append((a, b, distance))
        if len(chosen) == len(nodes) - 1:
            break
    return chosen


def _rooted_children(
    mst: list[tuple[str, str, float]], root: str
) -> dict[str, list[str]]:
    adjacency: dict[str, list[str]] = {}
    for a, b, _ in mst:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)

    children: dict[str, list[str]] = {}
    seen = {root}
    queue = [root]
    while queue:
        node = queue.pop(0)
        kids = sorted(n for n in adjacency.get(node, []) if n not in seen)
        children[node] = kids
        seen.update(kids)
        queue.extend(kids)
    return children

# --- the scene-graph tree ----------------------------------------------------


def _edge_phrase(facts: EdgeFacts | None, distance_m: float) -> str:
    """One edge's relation words and separation.

    Simplified from the pre-0904 renderer, which also printed a ``+-`` display
    uncertainty and a trusted/untrusted flag on every edge. The uncertainty was a fixed
    function of the distance and the flag read "untrusted" on the large majority of
    edges, so neither varied enough to inform a reader -- they were noise in a block
    the model has to read closely.
    """
    if facts is None:
        return f"(no published relation)  d~{distance_m:.2f} m"
    words = facts.direction_words()
    shown = facts.center_distance_m if facts.center_distance_m is not None else distance_m
    parts = [", ".join(words) if words else "(no direction asserted)", f"d~{shown:.2f} m"]
    if facts.abstained_axes:
        parts.append(f"abstained:{'/'.join(sorted(facts.abstained_axes))}")
    return "  ".join(parts)


def render_tree(
    episode: Episode,
    numbering: Numbering,
    mst: list[tuple[str, str, float]],
    edges: dict[tuple[str, str], EdgeFacts],
    root: str,
) -> str:
    """Indented text rendering of the rooted MST."""
    weights = {(a, b): w for a, b, w in mst}
    weights.update({(b, a): w for a, b, w in mst})
    children = _rooted_children(mst, root)

    def describe(instance_id: str, *, with_role: bool = True) -> str:
        tag = numbering.tag(instance_id)
        instance = episode.instances.get(instance_id) or {}
        label = instance.get("label") or instance_id
        role = instance.get("instruction_role") or instance.get("role") or ""
        suffix = f" [{role}]" if (with_role and role) else ""
        return f"({tag}) {label}{suffix}"

    lines: list[str] = []
    # The root already announces itself as operated, so suppress the role suffix
    # that would otherwise render "[operated] [operated, action_class=...]".
    lines.append(
        f"{describe(root, with_role=False)}"
        f"  [operated, action_class={episode.action_class or 'unknown'}]"
    )

    def walk(node: str, prefix: str) -> None:
        kids = children.get(node, [])
        for i, kid in enumerate(kids):
            last = i == len(kids) - 1
            branch = "`-- " if last else "|-- "
            facts = edges.get((kid, node))
            phrase = _edge_phrase(facts, weights.get((kid, node), 0.0))
            lines.append(f"{prefix}{branch}{describe(kid)}   {phrase}")
            walk(kid, prefix + ("    " if last else "|   "))

    walk(root, "")
    return "\n".join(lines)


def is_measurable_point(instance: dict[str, Any] | None) -> bool:
    if not instance:
        return False
    if instance.get("role") in SUPPORT_ROLES:
        return False
    extents = _finite_vec(instance.get("extents_m"))
    if extents and max(extents) > MAX_MEASURABLE_EXTENT_M:
        return False
    return True

# --- distances ---------------------------------------------------------------


def distance_table(
    episode: Episode, numbering: Numbering, reference_frame: int
) -> list[dict[str, Any]]:
    """All-pairs centre-to-centre distances between measurable instances.

    Sent only to category 1.b, which is *defined* as comparing distances to a
    reference object. The tree cannot serve that purpose: an MST carries n-1 of the
    n(n-1)/2 pairs, so the two objects a comparison names frequently have no edge
    between them, and rule B4 ("if the two smallest distances are close enough that
    someone at the surface could order them the other way, refuse the pair") would be
    unenforceable from an oblique 256x256 photograph alone.

    This is input, not output. No pair may state a distance -- rule A1 forbids writing
    a measurement into the sentence and B5 forbids stating the measured distances --
    and :func:`validate.check_pair` enforces that on the way out.
    """
    centres = _centres(episode, reference_frame)
    tags = {
        entry["instance_id"]: entry["tag"]
        for entry in numbering.entries
        if entry["instance_id"] in centres
        and is_measurable_point(episode.instances.get(entry["instance_id"]))
    }
    rows: list[dict[str, Any]] = []
    ordered = sorted(tags, key=lambda iid: tags[iid])
    for i, a in enumerate(ordered):
        others = [
            {"tag": tags[b], "distance_m": round(math.dist(centres[a], centres[b]), 2)}
            for b in ordered[i + 1 :]
        ]
        if others:
            rows.append({"tag": tags[a], "label": numbering.label_for(a), "to": others})
    return rows


# --- the assembled context ---------------------------------------------------


@dataclass
class SceneContext:
    """Everything :mod:`prompts` needs to render the data half of one call."""

    episode_idx: int
    frames: Frames
    numbering: Numbering
    root: str | None
    tree_text: str
    groups: list[dict[str, Any]]
    duplicate_tags: set[int]
    distances: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_frame": self.frames.reference,
            "end_frame": self.frames.end,
            "frames": self.frames.to_dict(),
            "operated_instance_id": self.root,
            "operated_tag": self.numbering.tag(self.root) if self.root else None,
            "tree_text": self.tree_text,
            "same_kind_groups": self.groups,
            "duplicate_tags": sorted(self.duplicate_tags),
            "instances": [
                {
                    "tag": entry["tag"],
                    "label": entry["label"],
                    "instance_id": entry["instance_id"],
                    "role": entry.get("role"),
                    "is_operated": entry["is_operated"],
                    "visible_at_reference": entry["visible_at_reference"],
                }
                for entry in self.numbering.entries
            ],
        }


def build_scene(episode: Episode, masks: MaskCache) -> SceneContext:
    """Frames, numbering, same-kind groups and the relation tree, in one pass."""
    frames = select_frames(episode, masks)
    numbering = build_numbering(episode, masks, frames.reference)
    groups = counting_groups(episode, masks, frames.reference)

    # Which numbered tags a same-kind group touches. In this sample the *second*
    # member of every group is an npz row the annotation policy discarded, so it has
    # no tag at all -- which is why the note this drives ("more than one of this kind
    # is visible") is phrased as a fact about the photograph rather than about the
    # numbering. The model can see the second cube; the object list cannot name it.
    duplicate_tags = {
        tag
        for group in groups
        for member in group["left_to_right"]
        if (tag := numbering.tag(member["instance_id"])) is not None
    }

    centres = _centres(episode, frames.reference)
    root = next(
        (iid for iid in episode.selected_ids if iid in centres),
        next(iter(sorted(centres)), None),
    )
    if root is None:
        tree_text = "(no instance has a usable 3D centre)"
    else:
        mst = build_mst(centres, root)
        tree_text = render_tree(episode, numbering, mst, _collect_edges(episode), root)

    return SceneContext(
        episode_idx=episode.idx,
        frames=frames,
        numbering=numbering,
        root=root,
        tree_text=tree_text,
        groups=groups,
        duplicate_tags=duplicate_tags,
        distances=distance_table(episode, numbering, frames.reference),
    )


def has_same_kind_group(groups: list[dict[str, Any]]) -> bool:
    """Is there a kind with two or more members visible?

    No longer a gate on anything -- see :func:`prompts.applicable_categories` for why
    1.c is now offered on every episode. Kept because it answers a question worth
    asking of a run's artefacts ("which episodes had a duplicate the npz knew about"),
    and because ``counting_groups`` still drives the ``duplicate_tags`` note.
    """
    return any(group["count"] >= 2 for group in groups)
