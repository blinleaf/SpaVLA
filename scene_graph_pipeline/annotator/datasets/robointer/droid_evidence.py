"""Identity-bound RoboInter evidence for the formal DROID pipeline.

The production DROID dataset is a 5 Hz subset of the original 15 Hz corpus.
RoboInter is keyed by the original DROID episode id and frame index.  This
module deliberately joins through an offline-built index containing the exact
raw trajectory path; integer ids alone are never accepted as proof of
identity.

The annotation boxes are visual prompts, not masks, and the annotated contact
poses are timing/identity evidence, not object geometry.  Metric positions
still come from the DROID depth and camera calibration used by the main
pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Iterator, Mapping, Optional, Sequence

from annotator.datasets.robointer.reader import RoboInterLMDBReader
from annotator.datasets.robointer.segmentation import (
    RoboInterSegmentationError,
    RoboInterSegmentationStore,
)


INDEX_SCHEMA_VERSION = "droid_robointer_index_v1"
EVIDENCE_SCHEMA_VERSION = "droid_robointer_evidence_v1"
CAMERA_TO_VIEW = {
    "ext1_cam": "exterior_image_1_left",
    "ext2_cam": "exterior_image_2_left",
}


class DROIDRoboInterError(RuntimeError):
    """Raised when identity or annotation contracts cannot be proven."""


def normalize_raw_trajectory_path(value: Any) -> str:
    """Canonicalize a DROID trajectory path without weakening its identity."""

    raw = str(value or "").strip()
    marker = "r2d2-data-full/"
    if marker in raw:
        raw = raw.split(marker, 1)[1]
    if raw.endswith("/trajectory.h5"):
        raw = raw[: -len("/trajectory.h5")]
    return raw.strip("/")


def _words(value: Any) -> list[str]:
    result = []
    for token in re.findall(r"[a-z0-9]+", str(value or "").lower()):
        if token in {"plushie", "plushy"}:
            token = "plush"
        elif token == "grey":
            token = "gray"
        elif token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("s") and not token.endswith("ss") and len(token) > 3:
            token = token[:-1]
        result.append(token)
    return result


_WORD_ALIASES = (
    {"elastic", "rubber"},
    {"folk", "fork"},
    {"marker", "pen", "sharpie"},
    {"cloth", "fabric", "napkin", "rag", "shirt", "towel"},
    {"cup", "mug"},
    {"cord", "strip"},
    {"button", "lever", "switch"},
)

_ORDINAL_ALIASES = (
    frozenset({"first", "1st"}),
    frozenset({"second", "2nd"}),
    frozenset({"third", "3rd"}),
    frozenset({"fourth", "4th"}),
    frozenset({"fifth", "5th"}),
    frozenset({"sixth", "6th"}),
    frozenset({"middle", "center", "centre"}),
    frozenset({"last"}),
)

_ACTION_WORDS = {
    "close", "draw", "fold", "grab", "grasp", "hang", "insert", "lift", "move",
    "open", "pick", "place", "pour", "press", "pull", "push", "put",
    "remove", "rotate", "set", "stack", "stir", "sweep", "take", "transfer",
    "turn", "unfold", "wipe",
}
_RELATION_WORDS = {
    "against", "around", "at", "beside", "between", "containing", "from",
    "in", "inside", "into", "near", "of", "off", "on", "onto", "out",
    "over", "through", "to", "toward", "towards", "under", "using", "with",
}
_GRASP_PRIMITIVES = {"grab", "grasp", "pick"}
_PLACEMENT_PRIMITIVES = {
    "drop", "hang", "insert", "place", "pour", "put", "release",
    "set", "stack", "throw", "transfer",
}


def _expand_aliases(values: Sequence[str]) -> set[str]:
    expanded = set(values)
    for family in _WORD_ALIASES:
        if expanded & family:
            expanded.update(family)
    return expanded


def semantic_target_match(target: str, text: str) -> bool:
    """Match an object-list target to a RoboInter subtask conservatively."""

    target_words = _words(target)
    text_words = _words(text)
    if not target_words or not text_words:
        return False
    # Ordinals distinguish repeated controls on the same appliance.  Lexical
    # aliases may equate button/switch/lever, but must never turn "middle
    # switch" into "fourth button".  If only one side states an ordinal, the
    # phrase can still own the target because RoboInter often omits modifiers.
    target_ordinals = {
        index for index, family in enumerate(_ORDINAL_ALIASES)
        if set(target_words).intersection(family)
    }
    text_ordinals = {
        index for index, family in enumerate(_ORDINAL_ALIASES)
        if set(text_words).intersection(family)
    }
    if (
        target_ordinals
        and text_ordinals
        and target_ordinals.isdisjoint(text_ordinals)
    ):
        return False
    target_set = _expand_aliases(target_words)
    text_set = _expand_aliases(text_words)
    # ``panel`` alone is not an object identity: DROID contains cabinet,
    # curtain, appliance and drawer panels.  When the reviewed target names a
    # curtain panel, require the task/primitive phrase to retain ``curtain``.
    if {"curtain", "panel"}.issubset(target_set) and "curtain" not in text_set:
        return False
    colors = {
        "black", "blue", "brown", "gray", "green", "grey", "orange",
        "pink", "purple", "red", "silver", "tan", "white", "yellow",
    }
    head = target_words[-1]
    head_family = _expand_aliases([head])
    # Narrow corpus aliases whose visual object name and task-language name
    # have different head nouns.  Do not put ``pod`` into the general
    # cup/mug family: that would let an ordinary cup own a coffee-pod box.
    compound_identity_match = bool(
        (
            "glue" in target_set
            and "glue" in text_set
            and head in {"bottle", "glue", "stick", "tube"}
        )
        or (
            {"coffee", "pod"}.issubset(target_set)
            and (
                {"k", "cup"}.issubset(text_set)
                or {"coffee", "pod"}.issubset(text_set)
            )
        )
        or (
            "pack" in target_set
            and "takeaway" in target_set
            and {"packaging", "box"}.issubset(text_set)
        )
        or (
            {"wooden", "spoon"}.issubset(target_set)
            and {"cooking", "spatula"}.issubset(text_set)
        )
        or (
            {"curtain", "panel"}.issubset(target_set)
            and "curtain" in text_set
        )
        or (
            head == "cap"
            and "hat" in text_set
            and not target_set.intersection({"bottle", "jar", "lid"})
        )
        or (
            {"pear", "plush"}.issubset(target_set)
            and {"pear", "toy"}.issubset(text_set)
        )
        or (
            head == "band"
            and "elastic" in target_set
            and bool(text_set.intersection({"elastic", "rubber"}))
        )
        or (
            head == "bung"
            and "rubber" in target_set
            and {"rubber", "band"}.issubset(text_set)
        )
        or (
            head == "packet"
            and bool(text_set.intersection({"package", "packaging", "packet"}))
        )
        or (
            {"plush", "toy"}.issubset(target_set)
            and "plush" in text_set
            and bool((target_set & text_set) - {"plush", "toy"})
        )
        or (
            {"faucet", "handle"}.issubset(target_set)
            and "tap" in text_set
            and "switch" in text_set
        )
        or (
            {"garlic", "clove"}.issubset(target_set)
            and "garlic" in text_set
        )
    )
    target_colors = set(target_words) & colors
    generic_object_match = bool(
        "object" in text_set
        and target_colors
        and not target_colors.isdisjoint(set(text_words) & colors)
    )
    if not (
        head_family.intersection(text_set)
        or generic_object_match
        or compound_identity_match
    ):
        return False
    # A subtask often names both target and reference, for example
    # ``pick the marker on the blue table``.  A global color comparison would
    # incorrectly reject a ``white marker`` because ``blue`` modifies table.
    # Only colors in the local modifier phrase immediately before the target
    # head can contradict its object-list identity.
    modifier_boundaries = {
        "from", "in", "inside", "into", "near", "of", "off", "on",
        "onto", "over", "then", "to", "under", "up", "with",
    }
    identity_mention_family = set(head_family)
    if compound_identity_match and "glue" in target_set:
        identity_mention_family.add("glue")
    if compound_identity_match and "pod" in target_set:
        identity_mention_family.add("cup")
    if compound_identity_match and "takeaway" in target_set:
        identity_mention_family.add("box")
    if compound_identity_match and "wooden" in target_set:
        identity_mention_family.add("spatula")
    if compound_identity_match and "curtain" in target_set:
        identity_mention_family.add("curtain")
    if compound_identity_match and head == "cap":
        identity_mention_family.add("hat")
    if compound_identity_match and "pear" in target_set:
        identity_mention_family.update({"pear", "toy"})
    if compound_identity_match and head == "band":
        identity_mention_family.update({"elastic", "rubber"})
    if compound_identity_match and head == "bung":
        identity_mention_family.update({"band", "rubber"})
    if compound_identity_match and head == "packet":
        identity_mention_family.update({"package", "packaging", "packet"})
    if compound_identity_match and {"plush", "toy"}.issubset(target_set):
        identity_mention_family.add("plush")
    if compound_identity_match and {"faucet", "handle"}.issubset(target_set):
        identity_mention_family.update({"tap", "switch"})
    if compound_identity_match and {"garlic", "clove"}.issubset(target_set):
        identity_mention_family.add("garlic")
    head_mentions = [
        index for index, word in enumerate(text_words)
        if word in identity_mention_family
    ]
    if target_colors and head_mentions:
        compatible_mentions = []
        for index in head_mentions:
            local_colors = set()
            for previous in range(index - 1, max(-1, index - 5), -1):
                word = text_words[previous]
                # ``blue and white towel`` coordinates adjectives, whereas
                # ``red cup and blue bowl`` starts a new noun phrase.  Keep
                # walking only in the former case.
                if word == "and":
                    preceding = (
                        text_words[previous - 1] if previous > 0 else ""
                    )
                    if local_colors and preceding in colors:
                        continue
                    break
                if word in modifier_boundaries:
                    break
                if word in colors:
                    local_colors.add(word)
            compatible_mentions.append(
                not local_colors
                or not target_colors.isdisjoint(local_colors)
            )
        if not any(compatible_mentions):
            return False
    nonvisual = colors | {
        "a", "an", "the", "plastic", "metal", "wooden", "small", "large",
    }
    identity = target_set - nonvisual
    return bool(
        generic_object_match
        or compound_identity_match
        or identity.intersection(text_set)
    )


def manipulated_object_phrases(
    subtask: str,
    primitive_skill: str,
) -> tuple[str, ...]:
    """Extract phrases that can own RoboInter's manipulated-object box.

    RoboInter's official schema defines ``object_box`` as the manipulated
    object, not every noun mentioned by the subtask. This parser prevents a
    destination mention such as ``place fries in the orange cup`` from
    assigning the fries box to the cup. Tool-mediated actions additionally
    admit an explicit ``with/using`` tool; pouring admits its source vessel.
    """

    tokens = _words(subtask)
    if not tokens:
        return ()
    action_index = next((
        index for index, token in enumerate(tokens[:6])
        if token in _ACTION_WORDS
    ), None)
    if action_index is None:
        primitive = _words(primitive_skill)
        action_index = next((
            index for index, token in enumerate(tokens[:6])
            if primitive and token == primitive[0]
        ), None)
    start = 0 if action_index is None else action_index + 1
    while start < len(tokens) and tokens[start] in {
        "a", "an", "down", "the", "up",
    }:
        start += 1

    phrases: list[str] = []

    def add_slice(first: int, stop_words: set[str]) -> None:
        stop = first
        while stop < len(tokens) and tokens[stop] not in stop_words:
            stop += 1
        words = [
            token for token in tokens[first:stop]
            if token not in {"a", "an", "the"}
        ]
        if words:
            phrases.append(" ".join(words))

    add_slice(start, _RELATION_WORDS)
    primitive = " ".join(_words(primitive_skill))
    if primitive.startswith("pour") and "from" in tokens:
        add_slice(tokens.index("from") + 1, _RELATION_WORDS - {"from"})
    for marker in ("with", "using"):
        if marker in tokens:
            add_slice(tokens.index(marker) + 1, _RELATION_WORDS - {marker})
    return tuple(dict.fromkeys(phrases))


def target_owns_subtask(
    target: str,
    subtask: str,
    primitive_skill: str,
) -> bool:
    """Whether ``target`` can own the current manipulated-object annotation."""

    return any(
        semantic_target_match(target, phrase)
        for phrase in manipulated_object_phrases(subtask, primitive_skill)
    )


def _valid_box(value: Any, *, width: int = 320, height: int = 180) -> bool:
    try:
        (x0, y0), (x1, y1) = value
        coordinates = [float(x0), float(y0), float(x1), float(y1)]
    except (TypeError, ValueError):
        return False
    return bool(
        all(math.isfinite(item) for item in coordinates)
        and 0 <= coordinates[0] < coordinates[2] <= width
        and 0 <= coordinates[1] < coordinates[3] <= height
    )


def _box_xyxy(value: Any) -> list[float]:
    return [
        float(value[0][0]), float(value[0][1]),
        float(value[1][0]), float(value[1][1]),
    ]


def _quality_is_usable(value: Any) -> bool:
    return str(value or "") in {"Primary", "Secondary"}


def _event_rows(raw: Mapping[int, Mapping[str, Any]]) -> list[dict[str, Any]]:
    announced: dict[int, list[int]] = {}
    for frame_index, item in raw.items():
        value = item.get("contact_frame")
        if isinstance(value, (int, float)) and int(value) >= 0:
            announced.setdefault(int(value), []).append(int(frame_index))
    events = []
    ordered_frames = sorted(int(value) for value in raw)
    for contact_frame in sorted(announced):
        if contact_frame in raw:
            event_item = raw[contact_frame]
        else:
            nearest = min(
                ordered_frames, key=lambda value: abs(value - contact_frame)
            )
            event_item = raw[nearest]
        source_item = raw[announced[contact_frame][0]]
        state = source_item.get("state_affordance")
        state = (
            [float(value) for value in state[:6]]
            if isinstance(state, (list, tuple)) and len(state) >= 6
            else None
        )
        box = event_item.get("object_box")
        if not _valid_box(box):
            box = source_item.get("object_box")
        events.append({
            "source_frame_index": int(contact_frame),
            "announced_from_source_frame": int(min(announced[contact_frame])),
            "announced_through_source_frame": int(max(announced[contact_frame])),
            "subtask": str(event_item.get("substask") or "").strip(),
            "primitive_skill": str(
                event_item.get("primitive_skill") or ""
            ).strip(),
            "state_affordance_eef_pose6": state,
            "object_box_xyxy": _box_xyxy(box) if _valid_box(box) else None,
            "affordance_box": event_item.get("affordance_box"),
            "contact_points": event_item.get("contact_points"),
        })
    return events


def _segments(raw: Mapping[int, Mapping[str, Any]]) -> list[dict[str, Any]]:
    frames = sorted(int(value) for value in raw)
    if not frames:
        return []
    result = []
    start = frames[0]
    first = raw[start]
    signature = (
        str(first.get("substask") or "").strip(),
        str(first.get("primitive_skill") or "").strip(),
    )
    previous = start
    for frame_index in frames[1:]:
        item = raw[frame_index]
        current = (
            str(item.get("substask") or "").strip(),
            str(item.get("primitive_skill") or "").strip(),
        )
        if current != signature or frame_index != previous + 1:
            result.append({
                "source_start_frame": int(start),
                "source_end_frame_inclusive": int(previous),
                "subtask": signature[0],
                "primitive_skill": signature[1],
            })
            start = frame_index
            signature = current
        previous = frame_index
    result.append({
        "source_start_frame": int(start),
        "source_end_frame_inclusive": int(previous),
        "subtask": signature[0],
        "primitive_skill": signature[1],
    })
    return result


@dataclass(frozen=True)
class RoboInterDROIDEpisodeEvidence:
    """One identity-verified pair of fixed-view RoboInter timelines."""

    index_record: Mapping[str, Any]
    raw_by_camera: Mapping[str, Mapping[int, Mapping[str, Any]]]
    segmentation_store: Optional[RoboInterSegmentationStore] = None

    @property
    def episode_index(self) -> int:
        return int(self.index_record["episode_index"])

    @property
    def source_episode_index(self) -> int:
        return int(self.index_record["source_episode_index"])

    def _view_record(self, camera_name: str) -> Mapping[str, Any]:
        return (self.index_record.get("views") or {})[camera_name]

    def _usable_field(self, camera_name: str, field: str) -> bool:
        quality = self._view_record(camera_name).get("quality") or {}
        return _quality_is_usable(quality.get(field))

    def _unique_generic_object_owner(
        self,
        camera_name: str,
        target: str,
        task_instruction: str,
    ) -> bool:
        """Bind ``object``/``item`` only for one generic manipulation chain.

        Some reviewed DROID rows replace a visually specific task target such
        as ``k-cup`` with the literal manipulated phrase ``the object``.  It is
        safe to use that formal box only when the full task itself identifies
        ``target`` and *every* primitive segment in this view has the same
        generic owner.  A video mixing ``object`` with cup/lid/packet segments
        remains ambiguous and gets no fallback evidence.
        """

        if not target_owns_subtask(target, task_instruction, ""):
            return False
        owners = []
        for segment in _segments(self.raw_by_camera[camera_name]):
            phrases = manipulated_object_phrases(
                segment["subtask"], segment["primitive_skill"],
            )
            if not phrases:
                return False
            owners.append(tuple(_words(phrases[0])))
        generic_owners = {("item",), ("object",)}
        return bool(owners) and all(owner in generic_owners for owner in owners)

    def _unlabeled_single_task_owner(
        self,
        camera_name: str,
        target: str,
        task_instruction: str,
    ) -> bool:
        """Bind a box-only timeline only to an explicit single task target.

        A small RoboInter subset has human-reviewed object boxes and contact
        fields but no subtask or primitive strings.  The box still follows the
        schema's manipulated object.  Use it only when the complete timeline
        is one unlabeled segment and the DROID instruction itself names the
        reviewed target; partially labeled or target-mismatched episodes stay
        unavailable.
        """

        if not target_owns_subtask(target, task_instruction, ""):
            return False
        if sum(
            token in _ACTION_WORDS for token in _words(task_instruction)
        ) > 1:
            return False
        segments = _segments(self.raw_by_camera[camera_name])
        return bool(
            len(segments) == 1
            and not str(segments[0].get("subtask") or "").strip()
            and not str(segments[0].get("primitive_skill") or "").strip()
        )

    def _target_owns_row(
        self,
        camera_name: str,
        target: str,
        subtask: str,
        primitive_skill: str,
        task_instruction: str,
        *,
        generic_object_owner: Optional[bool] = None,
        unlabeled_task_owner: Optional[bool] = None,
    ) -> bool:
        if target_owns_subtask(target, subtask, primitive_skill):
            return True
        phrases = manipulated_object_phrases(subtask, primitive_skill)
        if bool(
            phrases
            and tuple(_words(phrases[0])) in {("item",), ("object",)}
            and (
                bool(generic_object_owner)
                if generic_object_owner is not None
                else self._unique_generic_object_owner(
                    camera_name, target, task_instruction,
                )
            )
        ):
            return True
        return bool(
            not str(subtask or "").strip()
            and not str(primitive_skill or "").strip()
            and (
                bool(unlabeled_task_owner)
                if unlabeled_task_owner is not None
                else self._unlabeled_single_task_owner(
                    camera_name, target, task_instruction,
                )
            )
        )

    def target_contact_events(
        self, target: str, *, task_instruction: str = "",
    ) -> dict[str, list[dict[str, Any]]]:
        """Return quality-approved contact events owned by ``target``."""

        result: dict[str, list[dict[str, Any]]] = {}
        for camera_name, raw in self.raw_by_camera.items():
            if not self._usable_field(camera_name, "contact_frame"):
                result[camera_name] = []
                continue
            events = []
            generic_object_owner = self._unique_generic_object_owner(
                camera_name, target, task_instruction,
            )
            unlabeled_task_owner = self._unlabeled_single_task_owner(
                camera_name, target, task_instruction,
            )
            for event in _event_rows(raw):
                if not self._target_owns_row(
                    camera_name,
                    target,
                    event["subtask"],
                    event["primitive_skill"],
                    task_instruction,
                    generic_object_owner=generic_object_owner,
                    unlabeled_task_owner=unlabeled_task_owner,
                ):
                    continue
                event = dict(event)
                event["quality"] = self._view_record(camera_name)["quality"].get(
                    "contact_frame"
                )
                events.append(event)
            result[camera_name] = events
        return result

    def target_grasp_contact_frames_5hz(
        self,
        target: str,
        *,
        task_instruction: str = "",
        frame_count: int,
        source_stride: int,
        source_phase: int,
    ) -> dict[str, tuple[int, ...]]:
        """Return only grasp-like contacts eligible to select a closure run."""

        result = {}
        for camera_name, events in self.target_contact_events(
            target, task_instruction=task_instruction,
        ).items():
            values = []
            for event in events:
                primitive = _words(event.get("primitive_skill"))
                if not primitive or primitive[0] not in _GRASP_PRIMITIVES:
                    continue
                raw = int(event["source_frame_index"])
                value = int(round((raw - source_phase) / source_stride))
                if 0 <= value < frame_count:
                    values.append(value)
            result[camera_name] = tuple(sorted(set(values)))
        return result

    def target_primitive_segments(
        self, target: str, *, task_instruction: str = "",
    ) -> dict[str, list[dict[str, Any]]]:
        """Return quality-approved target-owned primitive segments."""

        result = {}
        for camera_name, raw in self.raw_by_camera.items():
            if not (
                self._usable_field(camera_name, "substask")
                and self._usable_field(camera_name, "primitive_skill")
            ):
                result[camera_name] = []
                continue
            generic_object_owner = self._unique_generic_object_owner(
                camera_name, target, task_instruction,
            )
            unlabeled_task_owner = self._unlabeled_single_task_owner(
                camera_name, target, task_instruction,
            )
            result[camera_name] = [
                segment for segment in _segments(raw)
                if self._target_owns_row(
                    camera_name,
                    target,
                    segment["subtask"],
                    segment["primitive_skill"],
                    task_instruction,
                    generic_object_owner=generic_object_owner,
                    unlabeled_task_owner=unlabeled_task_owner,
                )
            ]
        return result

    def target_primitive_segments_5hz(
        self,
        target: str,
        *,
        task_instruction: str = "",
        frame_count: int,
        source_stride: int,
        source_phase: int,
    ) -> dict[str, list[dict[str, Any]]]:
        """Map exact target-owned primitive intervals onto annotation frames.

        A source segment is inclusive at both ends.  Keep only annotation
        frames whose explicit ``phase + stride * frame`` source index lies in
        that segment; rounding either boundary can otherwise admit a frame
        from the neighbouring primitive.  These intervals are timing evidence
        only and never provide masks or geometry.
        """

        if int(source_stride) <= 0:
            raise DROIDRoboInterError(
                "RoboInter primitive-segment source stride must be positive"
            )
        result: dict[str, list[dict[str, Any]]] = {}
        for camera_name, segments in self.target_primitive_segments(
            target, task_instruction=task_instruction,
        ).items():
            converted = []
            for segment in segments:
                source_start = int(segment["source_start_frame"])
                source_end = int(segment["source_end_frame_inclusive"])
                annotation_start = int(math.ceil(
                    (source_start - int(source_phase)) / int(source_stride)
                ))
                annotation_end = int(math.floor(
                    (source_end - int(source_phase)) / int(source_stride)
                ))
                annotation_start = max(0, annotation_start)
                annotation_end = min(int(frame_count) - 1, annotation_end)
                if annotation_start > annotation_end:
                    continue
                converted.append({
                    **segment,
                    "annotation_start_frame": annotation_start,
                    "annotation_end_frame_inclusive": annotation_end,
                })
            result[camera_name] = converted
        return result

    def eef_contact_alignment(
        self,
        target: str,
        eef_positions: Sequence[Sequence[float]],
        eef_quaternions_wxyz: Sequence[Sequence[float]],
        *,
        task_instruction: str = "",
        source_stride: int,
        source_phase: int,
        maximum_error_m: float = 0.06,
        flange_to_tcp_m: float = 0.15,
    ) -> dict[str, Any]:
        """Cross-check RoboInter's contact TCP against the 5 Hz robot pose."""

        import numpy as np

        positions = np.asarray(eef_positions, dtype=np.float64)
        quaternions = np.asarray(eef_quaternions_wxyz, dtype=np.float64)
        if (
            positions.ndim != 2 or positions.shape[1:] != (3,)
            or quaternions.shape != (len(positions), 4)
            or not np.isfinite(positions).all()
            or not np.isfinite(quaternions).all()
        ):
            return {
                "status": "rejected",
                "maximum_allowed_error_m": float(maximum_error_m),
                "maximum_translation_error_m": None,
                "flange_to_tcp_m": float(flange_to_tcp_m),
                "comparisons": [],
                "reason": "invalid_droid_eef_pose_timeline",
            }
        norms = np.linalg.norm(quaternions, axis=1)
        if np.any(norms <= 1e-8):
            return {
                "status": "rejected",
                "maximum_allowed_error_m": float(maximum_error_m),
                "maximum_translation_error_m": None,
                "flange_to_tcp_m": float(flange_to_tcp_m),
                "comparisons": [],
                "reason": "invalid_droid_eef_quaternion",
            }
        quaternions = quaternions / norms[:, None]
        w, x, y, z = quaternions.T
        local_z = np.stack((
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ), axis=1)
        tcp_positions = positions + float(flange_to_tcp_m) * local_z
        rows = []
        for camera_name, events in self.target_contact_events(
            target, task_instruction=task_instruction,
        ).items():
            if not self._usable_field(camera_name, "state_affordance"):
                continue
            for event in events:
                pose = event.get("state_affordance_eef_pose6")
                if not isinstance(pose, list) or len(pose) < 3:
                    continue
                frame_index = int(round(
                    (int(event["source_frame_index"]) - source_phase)
                    / source_stride
                ))
                if not (0 <= frame_index < len(positions)):
                    continue
                expected = np.asarray(pose[:3], dtype=np.float64)
                observed = tcp_positions[frame_index]
                if not (
                    expected.shape == observed.shape == (3,)
                    and np.isfinite(expected).all()
                    and np.isfinite(observed).all()
                ):
                    continue
                rows.append({
                    "camera": camera_name,
                    "source_frame_index": int(event["source_frame_index"]),
                    "annotation_frame_index": frame_index,
                    "translation_error_m": round(
                        float(np.linalg.norm(expected - observed)), 5
                    ),
                })
        maximum = max(
            (float(row["translation_error_m"]) for row in rows),
            default=None,
        )
        return {
            "status": (
                "not_available" if maximum is None else
                "passed" if maximum <= float(maximum_error_m) else "rejected"
            ),
            "maximum_allowed_error_m": float(maximum_error_m),
            "maximum_translation_error_m": maximum,
            "flange_to_tcp_m": float(flange_to_tcp_m),
            "observed_pose": "droid_franka_tcp_from_eef_wxyz",
            "expected_pose": "robointer_state_affordance_contact_tcp",
            "comparisons": rows,
        }

    def target_contact_frames_5hz(
        self,
        target: str,
        *,
        task_instruction: str = "",
        frame_count: int,
        source_stride: int,
        source_phase: int,
    ) -> dict[str, tuple[int, ...]]:
        """Quantize target contact events onto the explicit subset timeline."""

        result = {}
        for camera_name, events in self.target_contact_events(
            target, task_instruction=task_instruction,
        ).items():
            values = []
            for event in events:
                raw = int(event["source_frame_index"])
                value = int(round((raw - source_phase) / source_stride))
                if 0 <= value < frame_count:
                    values.append(value)
            result[camera_name] = tuple(sorted(set(values)))
        return result

    def target_contact_points_5hz(
        self,
        target: str,
        *,
        task_instruction: str = "",
        frame_count: int,
        source_stride: int,
        source_phase: int,
        width: int = 320,
        height: int = 180,
    ) -> dict[str, dict[int, tuple[tuple[float, float], ...]]]:
        """Map quality-approved target contact pixels to the 5 Hz RGB frames.

        RoboInter annotates the physical contact boundary, which can be one or
        two pixels outside an object mask when the gripper occludes that
        boundary.  The downstream mask gate therefore consumes these points
        with an explicit pixel-distance tolerance instead of requiring exact
        point containment.
        """

        result: dict[
            str, dict[int, tuple[tuple[float, float], ...]]
        ] = {}
        for camera_name, events in self.target_contact_events(
            target, task_instruction=task_instruction,
        ).items():
            by_frame: dict[int, list[tuple[float, float]]] = {}
            if not self._usable_field(camera_name, "contact_points"):
                result[camera_name] = {}
                continue
            for event in events:
                frame_index = int(round(
                    (
                        int(event["source_frame_index"])
                        - int(source_phase)
                    ) / int(source_stride)
                ))
                if not 0 <= frame_index < int(frame_count):
                    continue
                for raw_point in event.get("contact_points") or ():
                    try:
                        point = tuple(float(value) for value in raw_point[:2])
                    except (TypeError, ValueError):
                        continue
                    if (
                        len(point) == 2
                        and all(math.isfinite(value) for value in point)
                        and 0 <= point[0] < int(width)
                        and 0 <= point[1] < int(height)
                    ):
                        by_frame.setdefault(frame_index, []).append(point)
            result[camera_name] = {
                frame_index: tuple(dict.fromkeys(points))
                for frame_index, points in sorted(by_frame.items())
            }
        return result

    def target_boxes_5hz(
        self,
        target: str,
        *,
        task_instruction: str = "",
        frame_count: int,
        source_stride: int,
        source_phase: int,
    ) -> dict[str, dict[int, list[float]]]:
        """Return quality-approved target boxes at exact selected RGB frames."""

        result: dict[str, dict[int, list[float]]] = {}
        for camera_name, raw in self.raw_by_camera.items():
            output: dict[int, list[float]] = {}
            if not self._usable_field(camera_name, "object_box"):
                result[camera_name] = output
                continue
            generic_object_owner = self._unique_generic_object_owner(
                camera_name, target, task_instruction,
            )
            unlabeled_task_owner = self._unlabeled_single_task_owner(
                camera_name, target, task_instruction,
            )
            for frame_index in range(frame_count):
                source_index = source_phase + source_stride * frame_index
                item = raw.get(source_index)
                if not item or not self._target_owns_row(
                    camera_name,
                    target,
                    str(item.get("substask") or ""),
                    str(item.get("primitive_skill") or ""),
                    task_instruction,
                    generic_object_owner=generic_object_owner,
                    unlabeled_task_owner=unlabeled_task_owner,
                ):
                    continue
                box = item.get("object_box")
                if _valid_box(box):
                    output[frame_index] = _box_xyxy(box)
            result[camera_name] = output
        return result

    def target_destination_proposals_5hz(
        self,
        target: str,
        destination: str,
        *,
        task_instruction: str = "",
        frame_count: int,
        source_stride: int,
        source_phase: int,
    ) -> dict[str, dict[int, list[float]]]:
        """Return identity-bound placement ROIs for one named destination.

        RoboInter defines ``placement_proposal`` as a target placement
        location, not as an object mask or destination-object box.  Keep only
        proposals whose subtask owns ``target`` and explicitly names
        ``destination``.  Consumers may use the ROI to schedule a direct
        segmentation query, but must independently validate the returned mask
        and metric geometry.
        """

        result: dict[str, dict[int, list[float]]] = {}
        target_words = _words(target)
        destination_words = _words(destination)
        same_object_category = bool(
            target_words
            and destination_words
            and _expand_aliases([target_words[-1]])
            & _expand_aliases([destination_words[-1]])
        )
        for camera_name, raw in self.raw_by_camera.items():
            output: dict[int, list[float]] = {}
            if (
                same_object_category
                or not self._usable_field(camera_name, "placement_proposal")
            ):
                result[camera_name] = output
                continue
            generic_object_owner = self._unique_generic_object_owner(
                camera_name, target, task_instruction,
            )
            for frame_index in range(frame_count):
                source_index = source_phase + source_stride * frame_index
                item = raw.get(source_index)
                if not item:
                    continue
                subtask = str(item.get("substask") or "")
                primitive = str(item.get("primitive_skill") or "")
                primitive_words = _words(primitive)
                if not (
                    primitive_words
                    and primitive_words[0] in _PLACEMENT_PRIMITIVES
                    and self._target_owns_row(
                        camera_name,
                        target,
                        subtask,
                        primitive,
                        task_instruction,
                        generic_object_owner=generic_object_owner,
                    )
                    and semantic_target_match(destination, subtask)
                ):
                    continue
                proposal = item.get("placement_proposal")
                if _valid_box(proposal):
                    output[frame_index] = _box_xyxy(proposal)
            result[camera_name] = output
        return result

    def segmentation_masks_5hz(
        self,
        camera_name: str,
        annotation_frame_indices: Sequence[int],
        *,
        frame_count: int,
        source_stride: int,
        source_phase: int,
    ) -> tuple[Iterator[dict[str, Any]], dict[str, Any]]:
        """Stream human-reviewed masks at exact selected 5 Hz frames.

        The stream contains every released object track. Target selection is
        intentionally deferred to the metric recovery stage, where human
        boxes, existing semantic masks, RGB identity and two-view GT geometry
        are all available. No track-zero assumption is made here.
        """

        report: dict[str, Any] = {
            "status": "unavailable",
            "camera": str(camera_name),
            "source": "robointer_human_reviewed_sam2_mask",
            "streaming_decode": True,
        }
        if camera_name not in CAMERA_TO_VIEW:
            report["reason"] = "unsupported_fixed_camera"
            return iter(()), report
        if self.segmentation_store is None:
            report["reason"] = "segmentation_store_not_configured"
            return iter(()), report
        if not self._usable_field(camera_name, "segmentation"):
            report["reason"] = "robointer_segmentation_quality_unusable"
            return iter(()), report
        contract = self.index_record.get("downsample_contract") or {}
        if (
            int(contract.get("source_frame_stride", -1)) != int(source_stride)
            or int(contract.get("source_frame_phase", -1)) != int(source_phase)
            or int(self.index_record.get("annotation_num_frames", -1))
            != int(frame_count)
        ):
            raise DROIDRoboInterError(
                "RoboInter segmentation downsample contract mismatch"
            )
        annotation_indices = tuple(sorted(set(
            int(value) for value in annotation_frame_indices
        )))
        if any(value < 0 or value >= int(frame_count) for value in annotation_indices):
            raise DROIDRoboInterError(
                "RoboInter annotation mask frame is out of range"
            )
        source_indices = tuple(
            int(source_phase) + int(source_stride) * value
            for value in annotation_indices
        )
        view = self._view_record(camera_name)
        key = str(view.get("robointer_key") or "")
        try:
            stream = self.segmentation_store.open_selected(
                key,
                expected_source_frames=int(
                    self.index_record.get("source_num_frames", 0)
                ),
                source_frame_indices=source_indices,
            )
        except (FileNotFoundError, RoboInterSegmentationError) as exc:
            raise DROIDRoboInterError(str(exc)) from exc
        if stream is None:
            report.update({
                "reason": "official_segmentation_mapping_absent",
                "robointer_key": key,
            })
            return iter(()), report
        source_to_annotation = dict(zip(source_indices, annotation_indices))

        def observations() -> Iterator[dict[str, Any]]:
            for item in stream:
                yield {
                    "camera": camera_name,
                    "frame_idx": int(
                        source_to_annotation[item.source_frame_index]
                    ),
                    "source_frame_idx": int(item.source_frame_index),
                    "track_index": int(item.track_index),
                    "mask": item.mask,
                }

        report.update(stream.provenance())
        report["selected_annotation_frame_indices"] = list(annotation_indices)
        return observations(), report

    def provenance(
        self,
        *,
        target: Optional[str] = None,
        task_instruction: str = "",
        frame_count: Optional[int] = None,
        source_stride: Optional[int] = None,
        source_phase: Optional[int] = None,
    ) -> dict[str, Any]:
        """Return compact JSON-safe provenance; never serialize full timelines."""

        views = {}
        for camera_name, raw in self.raw_by_camera.items():
            index_view = self._view_record(camera_name)
            events = _event_rows(raw)
            views[camera_name] = {
                "robointer_key": index_view.get("robointer_key"),
                "view": index_view.get("view"),
                "quality": dict(index_view.get("quality") or {}),
                "source_frame_count": len(raw),
                "primitive_segments": _segments(raw),
                "contact_events": events,
            }
        payload: dict[str, Any] = {
            "schema_version": EVIDENCE_SCHEMA_VERSION,
            "status": "passed",
            "formal_input": True,
            "episode_index": self.episode_index,
            "source_episode_index": self.source_episode_index,
            "source_path": self.index_record.get("source_path"),
            "join_method": self.index_record.get("join_method"),
            "source_revision": self.index_record.get("source_revision"),
            "views": views,
        }
        if (
            target is not None
            and frame_count is not None
            and source_stride is not None
            and source_phase is not None
        ):
            contact = self.target_contact_frames_5hz(
                target,
                task_instruction=task_instruction,
                frame_count=frame_count,
                source_stride=source_stride,
                source_phase=source_phase,
            )
            grasp_contact = self.target_grasp_contact_frames_5hz(
                target,
                task_instruction=task_instruction,
                frame_count=frame_count,
                source_stride=source_stride,
                source_phase=source_phase,
            )
            boxes = self.target_boxes_5hz(
                target,
                task_instruction=task_instruction,
                frame_count=frame_count,
                source_stride=source_stride,
                source_phase=source_phase,
            )
            contact_points = self.target_contact_points_5hz(
                target,
                task_instruction=task_instruction,
                frame_count=frame_count,
                source_stride=source_stride,
                source_phase=source_phase,
            )
            payload["target_evidence"] = {
                "target": target,
                "contact_frames_5hz_by_camera": {
                    key: list(value) for key, value in contact.items()
                },
                "grasp_contact_frames_5hz_by_camera": {
                    key: list(value) for key, value in grasp_contact.items()
                },
                "primitive_segments_by_camera": (
                    self.target_primitive_segments(
                        target, task_instruction=task_instruction,
                    )
                ),
                "generic_object_owner_fallback_by_camera": {
                    camera_name: self._unique_generic_object_owner(
                        camera_name, target, task_instruction,
                    )
                    for camera_name in self.raw_by_camera
                },
                "unlabeled_single_task_owner_fallback_by_camera": {
                    camera_name: self._unlabeled_single_task_owner(
                        camera_name, target, task_instruction,
                    )
                    for camera_name in self.raw_by_camera
                },
                "box_frame_count_by_camera": {
                    key: len(value) for key, value in boxes.items()
                },
                "contact_points_5hz_by_camera": {
                    camera_name: {
                        str(frame_index): [list(point) for point in points]
                        for frame_index, points in frames.items()
                    }
                    for camera_name, frames in contact_points.items()
                },
            }
        return payload


class DROIDRoboInterIndex:
    """Load a compact identity index and lazily fetch two LMDB timelines."""

    def __init__(
        self,
        index_path: str | Path,
        lmdb_path: str | Path,
        segmentation_mapping_path: str | Path | None = None,
        segmentation_root: str | Path | None = None,
    ):
        self.index_path = Path(index_path)
        self.lmdb_path = Path(lmdb_path)
        if not self.index_path.is_file():
            raise FileNotFoundError(
                f"formal RoboInter index is missing: {self.index_path}"
            )
        if not (self.lmdb_path / "data.mdb").is_file():
            raise FileNotFoundError(
                f"formal RoboInter LMDB is missing: {self.lmdb_path}"
            )
        records: dict[int, dict[str, Any]] = {}
        with self.index_path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("schema_version") != INDEX_SCHEMA_VERSION:
                    raise DROIDRoboInterError(
                        f"unsupported RoboInter index schema at line {line_number}"
                    )
                episode_index = int(record["episode_index"])
                if episode_index in records:
                    raise DROIDRoboInterError(
                        f"duplicate RoboInter episode {episode_index}"
                    )
                records[episode_index] = record
        if not records:
            raise DROIDRoboInterError("formal RoboInter index is empty")
        revisions = {
            json.dumps(
                record.get("source_revision") or {},
                sort_keys=True,
                separators=(",", ":"),
            )
            for record in records.values()
        }
        if len(revisions) != 1:
            raise DROIDRoboInterError(
                "formal RoboInter index mixes multiple source revisions"
            )
        source_revision = dict(
            next(iter(records.values())).get("source_revision") or {}
        )
        expected_size = source_revision.get("annotation_lmdb_size_bytes")
        actual_size = int((self.lmdb_path / "data.mdb").stat().st_size)
        if expected_size is not None and actual_size != int(expected_size):
            raise DROIDRoboInterError(
                "formal RoboInter LMDB size does not match its indexed revision"
            )
        self._records = records
        self.source_revision = source_revision
        self.reader = RoboInterLMDBReader(
            lmdb_path=self.lmdb_path, qsheet_path=None,
        )
        if (segmentation_mapping_path is None) != (segmentation_root is None):
            raise DROIDRoboInterError(
                "RoboInter segmentation mapping and root must be configured together"
            )
        self.segmentation_store = (
            RoboInterSegmentationStore(
                segmentation_mapping_path, segmentation_root,
            )
            if segmentation_mapping_path is not None else None
        )

    def get(
        self,
        episode_index: int,
        *,
        expected_manifest: Mapping[str, Any],
    ) -> RoboInterDROIDEpisodeEvidence:
        try:
            record = self._records[int(episode_index)]
        except KeyError as exc:
            raise DROIDRoboInterError(
                f"episode {episode_index} is absent from formal RoboInter index"
            ) from exc
        expected_source = int(expected_manifest.get("source_episode_index", -1))
        if int(record["source_episode_index"]) != expected_source:
            raise DROIDRoboInterError("RoboInter source episode identity mismatch")
        expected_path = normalize_raw_trajectory_path(
            expected_manifest.get("file_path")
            or expected_manifest.get("episode_path")
        )
        if record.get("source_path") != expected_path:
            raise DROIDRoboInterError("RoboInter raw trajectory path mismatch")
        expected_frames = int(expected_manifest.get("num_frames") or 0)
        raw_by_camera = {}
        for camera_name in CAMERA_TO_VIEW:
            view = (record.get("views") or {}).get(camera_name) or {}
            key = str(view.get("robointer_key") or "")
            if not key:
                raise DROIDRoboInterError(
                    f"RoboInter key missing for {camera_name}"
                )
            raw = self.reader.get_raw(key)
            integer_raw = {int(index): item for index, item in raw.items()}
            if (
                len(integer_raw) != expected_frames
                or sorted(integer_raw) != list(range(expected_frames))
            ):
                raise DROIDRoboInterError(
                    f"RoboInter {camera_name} source-frame timeline mismatch"
                )
            raw_by_camera[camera_name] = integer_raw
        return RoboInterDROIDEpisodeEvidence(
            record, raw_by_camera, self.segmentation_store,
        )

    @property
    def episode_indices(self) -> tuple[int, ...]:
        return tuple(sorted(self._records))

    def close(self) -> None:
        self.reader.close()
