"""Shared loader for the precomputed per-episode object_list.json.

The object_list provides, per episode (key 'episode_NNNNNN', same index as the
LeRobot loader), the real fine-grained object names plus a free-text
surface_description and an interaction_object. This module centralizes:

  1. Reading the per-episode entry.
  2. Deciding which of the listed objects is the *named support surface*
     (table / countertop / sink / stove / cabinet / tray ...), so downstream
     code can fit a clean support plane on it instead of guessing 'tabletop'.

Designed to be cheap and safe on the cluster: it loads the (27MB) JSON lazily
once per path and caches it, and never iterates all 53k episodes.
"""

from __future__ import annotations

import json
from annotator.environment import graph_path
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_BRIDGE_OBJECT_LIST_PATH = (
    "data/bridge_anno_all_object_list_only/"
    "object_list_53192ep_20260402_133649/object_list.json"
)
DEFAULT_FRACTAL_OBJECT_LIST_PATH = (
    "data/fractal_anno_all_object_list_only/"
    "object_list_87212ep_20260403_150033/object_list.json"
)
DEFAULT_DROID_OBJECT_LIST_PATH = (
    "data/droid_object_list_8007ep_5hz_20260903/"
    "meta/object_list.json"
)
# Backward-compatible name used by Bridge-only diagnostics. Production callers
# should pass ``dataset_name`` to :func:`load_episode_objects` so a local
# Fractal run can never read a same-index Bridge entry by accident.
DEFAULT_OBJECT_LIST_PATH = graph_path(
    "OBJECT_LIST_PATH", DEFAULT_BRIDGE_OBJECT_LIST_PATH,
)
DATASET_OBJECT_LIST_PATHS = {
    "bridge": DEFAULT_BRIDGE_OBJECT_LIST_PATH,
    "fractal": DEFAULT_FRACTAL_OBJECT_LIST_PATH,
    "droid": DEFAULT_DROID_OBJECT_LIST_PATH,
}

MANIPULATOR_OBJECT_KEYWORDS = (
    "end effector",
    "end_effector",
    "gripper",
    "robot arm",
    "robot hand",
    "robotic arm",
    "robot_arm",
    "robot_hand",
)

# Keywords that identify a support / supporting surface among object names.
# Real Bridge scenes rarely use a bare "table/tabletop"; the supporting plane is
# commonly a sink / counter / stove / cabinet / tray etc. Ordered roughly by how
# strongly each token implies "a *flat* thing objects rest on" (earlier =
# stronger / flatter). Concave or non-flat surfaces (sink/basin/cabinet) come
# last so a flat countertop/table is preferred when both are listed.
SUPPORT_SURFACE_KEYWORDS = (
    "tabletop",
    "table",
    "countertop",
    "counter",
    "worktop",
    "desk",
    "cutting board",
    "chopping board",
    "board",
    "tray",
    "shelf",
    "platform",
    "placemat",
    "mat",
    "surface",
    # Non-flat / concave / vertical supports: only chosen if nothing flatter
    # matches. These are poor depth-anchor planes (basin depth, drawer fronts).
    "stovetop",
    "cooktop",
    "stove",
    "burner",
    "cabinet",
    "cupboard",
    "sink",
    "basin",
)

# Names that denote concave containers / non-flat features. A surface so named
# makes a poor flat support plane; we keep it as a last-resort fallback only.
CONCAVE_SURFACE_KEYWORDS = (
    "sink",
    "basin",
    "bowl",
    "pot",
    "pan",
    "tub",
)

# Cache: path -> loaded dict (or None if load failed).
_CACHE: Dict[str, Optional[dict]] = {}
_CACHE_LOCK = threading.Lock()


@dataclass
class EpisodeObjects:
    """Per-episode object info extracted from object_list.json."""

    episode: int
    objects: List[str] = field(default_factory=list)
    support_surface_name: Optional[str] = None
    surface_description: Optional[str] = None
    interaction_object: Optional[str] = None
    task_instruction: Optional[str] = None
    frame_indices: List[int] = field(default_factory=list)
    interaction_object_matched: Optional[str] = None
    source_episode_index: Optional[int] = None
    prompt_version: Optional[str] = None
    downsample_contract: Dict[str, Any] = field(default_factory=dict)

    @property
    def non_surface_objects(self) -> List[str]:
        """Objects excluding the detected support surface."""
        if self.support_surface_name is None:
            return list(self.objects)
        return [o for o in self.objects if o != self.support_surface_name]

    @property
    def graph_objects(self) -> List[str]:
        """Objects eligible to become scene-graph nodes.

        Upstream Fractal lists occasionally include ``white robot arm``. The
        robot is tracked separately as an occluder and is explicitly not a
        graph node, so sending that label through the object segmentation path
        wastes inference and can create a duplicate manipulator instance.
        """
        return [
            name for name in self.objects
            if not is_manipulator_object_name(name)
        ]


def _load_json(object_list_path: str) -> Optional[dict]:
    """Load and cache the object_list JSON for a given path."""
    # Six episode workers can enter here together at shard startup. Fractal's
    # object list is 63 MB, so duplicate parsing creates an avoidable CPU/IO
    # stall and hundreds of MB of transient allocations. Hold the lock through
    # the first parse; subsequent episodes read the shared immutable mapping.
    with _CACHE_LOCK:
        if object_list_path in _CACHE:
            return _CACHE[object_list_path]
        path = Path(object_list_path)
        data: Optional[dict] = None
        if path.exists():
            try:
                with open(path) as f:
                    data = json.load(f)
            except Exception:
                data = None
        _CACHE[object_list_path] = data
        return data


def resolve_object_list_path(
    dataset_name: Optional[str] = None,
    object_list_path: Optional[str] = None,
) -> str:
    """Resolve an explicit, environment, or dataset-specific object list."""
    if object_list_path:
        return str(object_list_path)
    environment_path = graph_path("OBJECT_LIST_PATH")
    if environment_path:
        return environment_path
    dataset = str(dataset_name or "bridge").strip().lower()
    return DATASET_OBJECT_LIST_PATHS.get(
        dataset, DEFAULT_BRIDGE_OBJECT_LIST_PATH,
    )


def is_manipulator_object_name(name: str) -> bool:
    """Whether an upstream object name describes the robot, not the scene."""
    normalized = (name or "").strip().lower()
    return bool(normalized) and any(
        keyword in normalized for keyword in MANIPULATOR_OBJECT_KEYWORDS
    )


def is_support_surface_name(name: str) -> bool:
    """True if an object name reads like a supporting surface."""
    n = (name or "").strip().lower()
    if not n:
        return False
    return any(kw in n for kw in SUPPORT_SURFACE_KEYWORDS)


def is_concave_surface_name(name: str) -> bool:
    """True if a name denotes a concave / non-flat feature (poor plane anchor)."""
    n = (name or "").strip().lower()
    if not n:
        return False
    return any(kw in n for kw in CONCAVE_SURFACE_KEYWORDS)


def _keyword_rank(name: str) -> int:
    """Priority of a name as a flat support surface (lower = better)."""
    n = name.lower()
    for i, kw in enumerate(SUPPORT_SURFACE_KEYWORDS):
        if kw in n:
            return i
    return len(SUPPORT_SURFACE_KEYWORDS)


def pick_support_surface(
    objects: List[str],
    surface_description: Optional[str] = None,
) -> Optional[str]:
    """Pick the named *flat* support surface for plane fitting.

    Preference order:
      1. Among listed objects matching a support keyword, prefer flat ones
         (not sink/basin) ranked by keyword priority; disambiguate via
         surface_description token overlap.
      2. If the only listed support is concave (e.g. ep5 lists 'gray plastic
         sink' but the real flat plane is the countertop described in
         surface_description), synthesize the flat surface name from
         surface_description so detection can try to find it; fall back to the
         concave object if nothing flat is available.
    Returns the chosen surface name (may come from surface_description), or None.
    """
    if not objects:
        return None

    candidates = [o for o in objects if is_support_surface_name(o)]
    flat = [c for c in candidates if not is_concave_surface_name(c)]

    # The surface_description is the most reliable cue for the *flat* plane that
    # objects rest on (Bridge scenes are mostly countertops/tables). Prefer a
    # listed flat object that the description actually names; else prefer the
    # listed flat object whose tokens overlap the description; else synthesize
    # the flat surface from the description; else fall back to keyword ranking.
    desc = (surface_description or "").lower()
    desc_surface = _surface_from_description(surface_description)

    if flat:
        # If the description names a flat surface, prefer the listed flat object
        # that shares that head noun (e.g. desc 'countertop' -> 'wooden counter').
        if desc_surface:
            head = desc_surface.split()[-1]
            named = [c for c in flat if head in c.lower() or c.lower().split()[-1] in desc]
            if named:
                return min(named, key=_keyword_rank)
        # Otherwise disambiguate flat candidates via description token overlap.
        if desc and len(flat) > 1:
            best, best_overlap = None, 0
            for cand in flat:
                toks = [t for t in cand.lower().split() if len(t) > 2]
                overlap = sum(1 for t in toks if t in desc)
                if overlap > best_overlap:
                    best, best_overlap = cand, overlap
            if best is not None and best_overlap > 0:
                return best
        # If the description clearly names a flat surface but no listed flat
        # object matches it (e.g. 'burner' matched a stove part), trust the
        # description-derived surface instead of the weak keyword match.
        if desc_surface and all(_keyword_rank(c) >= SUPPORT_SURFACE_KEYWORDS.index("board") for c in flat):
            return desc_surface
        return min(flat, key=_keyword_rank)

    # No flat support object listed. Try to recover a flat surface name from the
    # description (common in sink scenes: objects=[... sink], desc='countertop').
    if desc_surface is not None:
        return desc_surface

    # Last resort: the concave support object (better than nothing).
    if candidates:
        return min(candidates, key=_keyword_rank)
    return None


# Flat-surface nouns we are willing to synthesize from surface_description.
_DESC_FLAT_NOUNS = (
    "countertop",
    "counter",
    "tabletop",
    "table",
    "worktop",
    "desk",
    "cutting board",
    "chopping board",
    "board",
    "tray",
    "surface",
)


def _surface_from_description(surface_description: Optional[str]) -> Optional[str]:
    """Build a short flat-surface name (e.g. 'wooden countertop') from the
    free-text surface_description, for use as a GroundingDINO prompt phrase."""
    if not surface_description:
        return None
    desc = surface_description.lower()
    for noun in _DESC_FLAT_NOUNS:
        idx = desc.find(noun)
        if idx < 0:
            continue
        # Take up to two preceding adjective tokens for a richer prompt.
        prefix = desc[:idx].strip().split()
        adjs = [t for t in prefix[-2:] if t.isalpha()]
        phrase = " ".join(adjs + [noun]).strip()
        return phrase or noun
    return None


def load_episode_objects(
    episode: int,
    object_list_path: Optional[str] = None,
    *,
    dataset_name: Optional[str] = None,
) -> Optional[EpisodeObjects]:
    """Return EpisodeObjects for one episode, or None if unavailable.

    Args:
        episode: LeRobot episode index.
        object_list_path: explicit path to object_list.json. When omitted,
            ``SPAVLA_OBJECT_LIST_PATH`` or the dataset-specific production
            default is used.
        dataset_name: ``bridge``, ``fractal`` or ``droid``. This prevents same-index
            entries from the wrong dataset from being consumed.
    """
    object_list_path = resolve_object_list_path(
        dataset_name=dataset_name,
        object_list_path=object_list_path,
    )
    data = _load_json(object_list_path)
    if not data:
        return None
    entry = data.get(f"episode_{episode:06d}")
    if not entry:
        return None

    objects = [str(o).strip() for o in (entry.get("objects") or []) if str(o).strip()]
    surface_description = entry.get("surface_description")
    interaction_object = entry.get("interaction_object")
    task_instruction = entry.get("task_instruction")
    frame_indices = list(entry.get("frame_indices") or [])
    interaction_object_matched = entry.get("interaction_object_matched")
    source_episode_index = entry.get("source_episode_index")
    prompt_version = entry.get("prompt_version")
    downsample_contract = dict(entry.get("downsample_contract") or {})
    support_surface_name = pick_support_surface(objects, surface_description)

    return EpisodeObjects(
        episode=episode,
        objects=objects,
        support_surface_name=support_surface_name,
        surface_description=surface_description,
        interaction_object=interaction_object,
        task_instruction=task_instruction,
        frame_indices=frame_indices,
        interaction_object_matched=interaction_object_matched,
        source_episode_index=(
            int(source_episode_index) if source_episode_index is not None else None
        ),
        prompt_version=prompt_version,
        downsample_contract=downsample_contract,
    )


def load_objects_for_episode(
    object_list_path: str,
    episode: int,
) -> Optional[List[str]]:
    """Backward-compatible helper: just the object-name list (or None).

    Kept so existing call sites (e.g. vis_object_masks_video.py) can switch to
    this shared module without behavior change.
    """
    info = load_episode_objects(episode, object_list_path)
    if info is None or not info.objects:
        return None
    return info.objects


def match_support_surface_label(
    support_surface_name: Optional[str],
    object_labels,
) -> Optional[str]:
    """Match a descriptive support-surface name to a detected object label.

    Matching is deliberately anchored on the head noun.  This avoids mapping
    an adjective such as ``metal`` to an unrelated object while still allowing
    ``wooden tabletop`` to match a detector label such as ``tabletop``.
    ``object_labels`` may be any mapping or iterable of strings.
    """
    labels = list(object_labels)
    if not support_surface_name or not labels:
        return None
    name = support_surface_name.strip().lower()
    exact = next((label for label in labels if label.lower() == name), None)
    if exact is not None:
        return exact

    tokens = [token for token in name.split() if len(token) > 2]
    head = tokens[-1] if tokens else name
    if not head:
        return None
    candidates = [label for label in labels if head in label.lower()]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda label: sum(token in label.lower() for token in tokens),
    )
