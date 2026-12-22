"""Deterministic catalog utilities for the 3D-VQA/robot co-training mix.

The raw VQA sources use several storage formats and have very different sizes.
This module deliberately keeps *row storage* separate from *training exposure*:
each usable row is catalogued once, while an exact exposure plan may draw
multiple independently shuffled passes over a small source.  That distinction
prevents repeated files (notably the historical MindCube 300k file) from being
misreported as additional data.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml


def normalize_text(value: Any) -> str:
    """Normalize Q/A text for exact-duplicate auditing, not fuzzy matching."""

    normalized = unicodedata.normalize("NFKC", str(value))
    return re.sub(r"\s+", " ", normalized).strip().casefold()


QWEN_BOX_START = "<|box_start|>"
QWEN_BOX_END = "<|box_end|>"
QWEN_BBOX_FORMAT = "qwen_relative_0_1000_xyxy_special_tokens"
_BOX_COORD = r"-?\d+(?:\.\d+)?"
_LEGACY_BOX_RE = re.compile(
    rf"<box>\s*\[\s*({_BOX_COORD})\s*,\s*({_BOX_COORD})\s*,\s*"
    rf"({_BOX_COORD})\s*,\s*({_BOX_COORD})\s*\]\s*</box>"
)
_LEGACY_OPTION_BOX_RE = re.compile(r"<box>\s*([A-D])\s*</box>", re.IGNORECASE)
_QWEN_BOX_RE = re.compile(
    rf"<\|box_start\|>\s*\(\s*({_BOX_COORD})\s*,\s*({_BOX_COORD})\s*\)\s*,\s*"
    rf"\(\s*({_BOX_COORD})\s*,\s*({_BOX_COORD})\s*\)\s*<\|box_end\|>"
)
_BOX_MARKERS = ("<box", "</box>", QWEN_BOX_START, QWEN_BOX_END)
_COMPOSITE_CHOICE_ANSWER_RE = re.compile(
    r"^([A-D])\.\s+(\S(?:[\s\S]*\S)?)$"
)


def normalize_composite_choice_answers(record: Any) -> tuple[Any, int]:
    """Replace an exact ``A. option text`` assistant target with ``A``.

    The rule is deliberately source- and prompt-agnostic. The complete
    assistant string must be an uppercase A--D, a literal dot, whitespace, and
    non-empty option text ending at EOS. The option text may contain multiple
    words. Targets containing thinking markup, embedded occurrences, and
    answers without this exact shape remain byte-for-byte unchanged.
    """

    is_list = isinstance(record, list)
    parts = record if is_list else [record]
    normalized_parts: list[dict[str, Any]] = []
    changed = 0
    for raw_part in parts:
        if not isinstance(raw_part, Mapping):
            raise TypeError(f"record part must be a mapping, got {type(raw_part)}")
        part = dict(raw_part)
        conversations = []
        for raw_turn in raw_part.get("conversations", []) or []:
            turn = dict(raw_turn)
            if str(turn.get("from", "")).casefold() in {"gpt", "assistant"}:
                value = turn.get("value")
                if isinstance(value, str):
                    folded = value.casefold()
                    match = (
                        None
                        if "<think" in folded or "</think>" in folded
                        else _COMPOSITE_CHOICE_ANSWER_RE.fullmatch(value)
                    )
                    if match is not None:
                        turn["value"] = match.group(1)
                        changed += 1
            conversations.append(turn)
        if "conversations" in raw_part:
            part["conversations"] = conversations
        normalized_parts.append(part)
    return (normalized_parts if is_list else normalized_parts[0]), changed


def _canonical_qwen_box(
    groups: Sequence[str], stats: Counter[str], *, max_clamp_delta: float
) -> str:
    values = [float(value) for value in groups]
    x1, y1, x2, y2 = values
    if x1 > x2 or y1 > y2:
        raise ValueError(f"bbox is not xyxy: {values}")
    if any(
        value < -max_clamp_delta or value > 1000 + max_clamp_delta for value in values
    ):
        raise ValueError(
            f"bbox is too far outside normalized 0-1000 coordinates: {values}"
        )

    rounded = [int(round(value)) for value in values]
    stats["coordinates_rounded"] += sum(
        value != rounded_value for value, rounded_value in zip(values, rounded)
    )
    canonical = [max(0, min(1000, value)) for value in rounded]
    clamped = sum(value != bounded for value, bounded in zip(rounded, canonical))
    if clamped:
        stats["boxes_clamped"] += 1
        stats["coordinates_clamped"] += clamped
    x1, y1, x2, y2 = canonical
    if x1 > x2 or y1 > y2:
        raise ValueError(f"bbox became invalid after normalization: {canonical}")
    return f"{QWEN_BOX_START}({x1},{y1}),({x2},{y2}){QWEN_BOX_END}"


def normalize_qwen_bbox_tokens(
    record: Any, *, max_clamp_delta: float = 10.0
) -> tuple[Any, dict[str, int]]:
    """Copy a record and canonicalize every bbox answer to Qwen3-VL tokens.

    Historical SpaVLA/SPAR rows serialized normalized boxes as ordinary text,
    ``<box>[x1,y1,x2,y2]</box>``.  Qwen3-VL registers ``<|box_start|>`` and
    ``<|box_end|>`` as atomic special tokens, so current data and replay must
    use one representation.  Coordinates remain relative 0--1000 xyxy; the
    small clamp window only repairs the audited historical rounding drift.
    Malformed, reversed, or materially out-of-range boxes fail closed.
    """

    if max_clamp_delta < 0:
        raise ValueError("max_clamp_delta must be non-negative")
    is_list = isinstance(record, list)
    parts = record if is_list else [record]
    normalized_parts: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    record_changed = False
    record_has_box = False

    for raw_part in parts:
        if not isinstance(raw_part, Mapping):
            raise TypeError(f"record part must be a mapping, got {type(raw_part)}")
        part = dict(raw_part)
        conversations = []
        for raw_turn in raw_part.get("conversations", []) or []:
            turn = dict(raw_turn)
            value = turn.get("value")
            if isinstance(value, str) and any(
                marker in value for marker in _BOX_MARKERS
            ):
                original = value

                def replace_qwen(match: re.Match[str]) -> str:
                    stats["special_boxes_canonicalized"] += 1
                    stats["boxes_total"] += 1
                    return _canonical_qwen_box(
                        match.groups(), stats, max_clamp_delta=max_clamp_delta
                    )

                value = _QWEN_BOX_RE.sub(replace_qwen, value)

                def replace_option_wrapper(match: re.Match[str]) -> str:
                    # Some historical SPAR multiple-choice rows wrapped the
                    # option letter in <box> even though no coordinates were
                    # being emitted. Preserve the semantic answer, not the
                    # misleading markup.
                    stats["legacy_option_wrappers_removed"] += 1
                    return match.group(1).upper()

                value = _LEGACY_OPTION_BOX_RE.sub(replace_option_wrapper, value)

                def replace_legacy(match: re.Match[str]) -> str:
                    stats["legacy_boxes_converted"] += 1
                    stats["boxes_total"] += 1
                    return _canonical_qwen_box(
                        match.groups(), stats, max_clamp_delta=max_clamp_delta
                    )

                value = _LEGACY_BOX_RE.sub(replace_legacy, value)
                # Remove every valid canonical box, then reject any unmatched
                # marker.  This catches half-open tags and unsupported formats.
                residual = _QWEN_BOX_RE.sub("", value)
                if any(marker in residual for marker in _BOX_MARKERS):
                    raise ValueError(
                        f"malformed or unsupported bbox markup: {original!r}"
                    )
                turn["value"] = value
                record_has_box = stats["boxes_total"] > 0
                record_changed = record_changed or value != original
            conversations.append(turn)
        if "conversations" in raw_part:
            part["conversations"] = conversations
        normalized_parts.append(part)

    if record_has_box:
        stats["records_with_boxes"] += 1
    if record_changed:
        stats["records_changed"] += 1
    return (normalized_parts if is_list else normalized_parts[0]), dict(stats)


def _record_parts(record: Any) -> list[Mapping[str, Any]]:
    if isinstance(record, list):
        return record
    if not isinstance(record, Mapping):
        raise TypeError(f"VQA record must be a mapping or list, got {type(record)}")
    return [record]


def record_media(record: Any, singular: str, plural: str) -> list[str]:
    result: list[str] = []
    for part in _record_parts(record):
        values = part.get(singular) or part.get(plural) or []
        if isinstance(values, str):
            values = [values]
        result.extend(str(value) for value in values)
    return result


def record_question_answer(record: Any) -> tuple[str, str]:
    """Return the normalized user question and assistant answer transcript."""

    questions: list[str] = []
    answers: list[str] = []
    for part in _record_parts(record):
        for turn in part.get("conversations", []) or []:
            role = str(turn.get("from", "")).casefold()
            value = str(turn.get("value", ""))
            if role in {"human", "user"}:
                # Media identity is already an ordered component of the digest;
                # placeholder spacing is merely serialization detail.
                questions.append(value.replace("<image>", "").replace("<video>", ""))
            elif role in {"gpt", "assistant"}:
                answers.append(value)
    return normalize_text("\n".join(questions)), normalize_text("\n".join(answers))


_CHOICE_HEADER_RE = re.compile(r"\b(?:choices|options)\s*:", re.IGNORECASE)
_LINE_CHOICE_RE = re.compile(r"(?m)^\s*([A-Z])(?:[.)]|:)\s*(.*?)\s*$", re.IGNORECASE)
_PAREN_CHOICE_RE = re.compile(r"(?<!\w)\(([A-Z])\)(?=\s|$)", re.IGNORECASE)
_DOT_COLON_CHOICE_RE = re.compile(
    r"(?<!\w)([A-Z])[.:](?=\s|<image>|\[|$)", re.IGNORECASE
)
_CLOSE_PAREN_CHOICE_RE = re.compile(
    r"(?<!marked )(?<!point )(?<!object )(?<!\w)([A-Z])\)"
    r"(?=\s|<image>|\[|$)",
    re.IGNORECASE,
)
_EXPLICIT_CHOICE_ANSWER_RE = re.compile(
    r"(?:<answer>\s*|\banswer\s*[:：]\s*)([A-Z])(?:\b|[.)])",
    re.IGNORECASE,
)
_DIRECT_CHOICE_ANSWER_RE = re.compile(
    r"^\s*(?:option\s+)?([A-Z])(?:[.)]\s*|\s*$)", re.IGNORECASE
)


def _inline_choices(prompt: str) -> list[tuple[str, str]]:
    headers = list(_CHOICE_HEADER_RE.finditer(prompt))
    if not headers:
        return []
    region = prompt[headers[-1].end() :]
    candidates = []
    for pattern in (
        _PAREN_CHOICE_RE,
        _DOT_COLON_CHOICE_RE,
        _CLOSE_PAREN_CHOICE_RE,
    ):
        matches = list(pattern.finditer(region))
        deduplicated = []
        for match in matches:
            if (
                deduplicated
                and match.group(1).upper() == deduplicated[-1].group(1).upper()
                and not region[deduplicated[-1].end() : match.start()].strip()
            ):
                # Some sources serialize ``A. A. text``. The second label is
                # echoed option content, not a second choice.
                continue
            deduplicated.append(match)
        matches = deduplicated
        raw_letters = [match.group(1).upper() for match in matches]
        if len(matches) < 2 or raw_letters[0] != "A":
            continue
        # Option text itself can contain ``Angle X.`` or units such as
        # ``(1.0 L)``. Keep the ordered A/B/C/... subsequence and treat those
        # intervening glyphs as content. If even A/B cannot be recovered, keep
        # the raw labels so the malformed-choice check still fails closed.
        ordered = []
        expected = "A"
        for match in matches:
            if match.group(1).upper() == expected:
                ordered.append(match)
                expected = chr(ord(expected) + 1)
        selected = ordered if len(ordered) >= 2 else matches
        letters = [match.group(1).upper() for match in selected]
        candidates.append((selected, letters))
    if not candidates:
        return []
    def score(item):
        _, letters = item
        expected = [chr(ord("A") + position) for position in range(len(letters))]
        perfect = int(letters == expected)
        prefix = 0
        for position, letter in enumerate(letters):
            if letter != chr(ord("A") + position):
                break
            prefix += 1
        return perfect, prefix, -len(letters), len(set(letters))

    matches, _ = max(
        candidates,
        key=score,
    )
    return [
        (
            match.group(1).upper(),
            region[
                match.end() : matches[position + 1].start()
                if position + 1 < len(matches)
                else len(region)
            ].strip(),
        )
        for position, match in enumerate(matches)
    ]


def choice_contract_issues(part: dict[str, Any]) -> list[tuple[str, str]]:
    """Return deterministic multiple-choice integrity violations for one row."""

    conversations = part.get("conversations", []) or []
    issues: list[tuple[str, str]] = []
    for index, turn in enumerate(conversations):
        if str(turn.get("from", "")).casefold() not in {"human", "user"}:
            continue
        prompt = str(turn.get("value", ""))
        line_choices = [
            (letter.upper(), value) for letter, value in _LINE_CHOICE_RE.findall(prompt)
        ]
        inline_choices = _inline_choices(prompt)
        # Prefer the parser scoped to the explicit Choices:/Options: region.
        # A common valid layout places ``Options: A. ...`` on the header line
        # and B/C/D on following lines; the line-only parser sees only B/C/D
        # and would incorrectly reject the row. Keep the line parser solely as
        # a fallback for prompts that list choices without an explicit header.
        if inline_choices:
            choices = inline_choices
        elif len(line_choices) >= 2 and re.search(
            r"\b(?:option|choose|candidate|choice)\b", prompt, re.IGNORECASE
        ):
            choices = line_choices
        else:
            choices = []
        if len(choices) < 2:
            continue

        letters = [letter for letter, _ in choices]
        expected = [chr(ord("A") + position) for position in range(len(letters))]
        if letters != expected:
            issues.append(("invalid_choice_letters", f"choices={letters}"))

        semantic_options = []
        for letter, value in choices:
            value = re.sub(
                rf"^\s*{re.escape(letter)}[.):]\s*", "", value, flags=re.IGNORECASE
            )
            value = re.sub(r"(?:<image>|<video>)", "", value, flags=re.IGNORECASE)
            value = re.split(
                r"\b(?:answer with|respond with|reply with|give me the answer|"
                r"select the correct|choose the correct)\b",
                value,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            semantic_options.append(re.sub(r"\s+", " ", value).strip().casefold())
        nonempty = [value for value in semantic_options if value]
        if len(nonempty) != len(set(nonempty)):
            issues.append(("duplicate_choice_text", f"choices={letters}"))

        assistant = ""
        for following in conversations[index + 1 :]:
            role = str(following.get("from", "")).casefold()
            if role in {"gpt", "assistant"}:
                assistant = str(following.get("value", ""))
                break
            if role in {"human", "user"}:
                break
        letter_answer_required = bool(
            re.search(
                r"\b(?:answer|respond|reply|return|select)\b[^\n]{0,80}"
                r"\b(?:option\s+letter|choice\s+letter|letter\s+(?:only|directly))\b|"
                r"\bone\s+of\s+(?:the\s+)?(?:options?\s+)?A\s*[/,]\s*B\b",
                prompt,
                re.IGNORECASE,
            )
        )
        explicit = list(_EXPLICIT_CHOICE_ANSWER_RE.finditer(assistant))
        answer = (
            explicit[-1]
            if explicit and letter_answer_required
            else (
                _DIRECT_CHOICE_ANSWER_RE.match(assistant)
                if letter_answer_required
                else None
            )
        )
        if answer and answer.group(1).upper() not in set(letters):
            issues.append(
                (
                    "choice_answer_not_available",
                    f"answer={answer.group(1).upper()}, choices={letters}",
                )
            )
    return issues


def exact_duplicate_digest(record: Any) -> bytes:
    """Hash ordered media identity plus normalized Q/A.

    Paths are identities for path-backed sources. Embedded-image converters
    replace them with content-addressed member names before invoking this
    helper, so the same rule also covers Parquet-embedded media.
    """

    images = [normalize_text(item) for item in record_media(record, "image", "images")]
    question, answer = record_question_answer(record)
    payload = json.dumps(
        [images, question, answer], ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).digest()


def qwen_record_eligibility(
    record: Any, *, max_images: int = 8, reject_video: bool = True
) -> tuple[bool, str, int]:
    image_count = len(record_media(record, "image", "images"))
    if image_count == 0:
        return False, "no_image", image_count
    if image_count > int(max_images):
        return False, "over_max_images", image_count
    if reject_video and record_media(record, "video", "videos"):
        return False, "video", image_count
    question, answer = record_question_answer(record)
    if not question:
        return False, "missing_question", image_count
    if not answer:
        return False, "missing_answer", image_count
    placeholder_count = sum(
        str(turn.get("value", "")).count("<image>")
        for part in _record_parts(record)
        for turn in part.get("conversations", []) or []
    )
    if placeholder_count != image_count:
        return False, "image_placeholder_mismatch", image_count
    return True, "eligible", image_count


def _contains(text: str, words: Sequence[str]) -> bool:
    return any(word in text for word in words)


def _sensenova_task_text(question: str) -> str:
    """Remove answer choices and coordinate boilerplate before task routing."""

    text = normalize_text(question)
    # Option contents frequently contain spatial words that are not part of
    # the question (and bbox templates always say top-left/bottom-right).
    text = re.split(r"\b(?:choices|options)\s*:", text, maxsplit=1)[0]
    text = re.split(r"\bconsider these candidates\s*:", text, maxsplit=1)[0]
    text = re.sub(
        r"\bhere\s*,?\s*\[\s*x1\s*,\s*y1\s*\]\s*represent.*$",
        " ",
        text,
    )
    text = re.sub(
        r"\[\s*x1\s*,\s*y1\s*\].*?\b(?:top-left|top left)\b.*?"
        r"\[\s*x2\s*,\s*y2\s*\].*?\b(?:bottom-right|bottom right)\b",
        " ",
        text,
    )
    text = re.sub(
        r"\bcoordinates?\s+\[\s*x\s*,\s*y\s*\]\s+(?:are|is).*?(?="
        r"\b(?:find|locate|identify|map|translate|where|what|which|given)\b|$)",
        " ",
        text,
    )
    return normalize_text(text)


def classify_sensenova(question: str) -> str:
    text = _sensenova_task_text(question)
    # Match/correspondence is checked before viewpoint because exo/ego matching
    # prompts contain both families of words but train BLINK-style matching.
    correspondence = re.search(
        r"\b(?:point|position|object|image|view|region|box|bbox|scene)s?\s+"
        r"correspond(?:s|ed|ing|ence|ences)?\b|"
        r"\bcorrespond(?:s|ed|ing)?\s+(?:to|with)\b|"
        r"\bcorresponding\s+(?:point|position|object|image|view|region|box|bbox)s?\b|"
        r"\bcorrespondences?\s+(?:between|across)\s+(?:the\s+)?(?:images|views)\b|"
        r"\bwhich\s+(?:point|position|object|image|view|region|box|bbox)\s+"
        r"corresponds?\b",
        text,
    )
    functional_correspondence = re.search(
        r"\b(?:same|similar|matching)\s+(?:function|purpose)\b|"
        r"\bfunctionally\s+(?:similar|equivalent)\b|"
        r"\bserves?\s+(?:the\s+)?same\s+(?:function|purpose)\b",
        text,
    )
    if correspondence or functional_correspondence or _contains(
        text,
        (
            "correctly match",
            "which image matches",
            "same object",
            "matching point",
            "matching position",
        ),
    ):
        return "correspondence_function"
    viewpoint = re.search(
        r"\b(?:egocentric|exocentric|viewpoint|perspective-taking)\b|"
        r"\bfrom\s+(?:the\s+)?(?:perspective|viewpoint|view)\s+of\b|"
        r"\b(?:standing|sitting|positioned)\s+(?:at|by|near|beside)\b.*"
        r"\b(?:facing|looking)\b|"
        r"\b(?:camera|observer)\b.*\b(?:move|moves|moved|movement|motion|"
        r"rotate|rotates|rotated|rotation|pose|position|direction|relative)\b|"
        r"\b(?:move|moves|moved|movement|motion|rotate|rotates|rotated|"
        r"rotation|pose|position|direction|relative)\b.*\bcamera\b|"
        r"\b(?:clockwise|counterclockwise|anti-clockwise|yaw|pitch|roll|"
        r"vertical turning|horizontal turning)\b|"
        r"\b(?:orientation of|object orientation|which orientation|visible side|"
        r"which face)\b|"
        r"\bfacing\s+(?:which|what|where|toward|towards|north|south|east|west)\b",
        text,
    )
    if viewpoint:
        return "viewpoint_orientation"
    # ``count`` must be a word match: a substring test silently classifies
    # every kitchen ``counter`` relation as quantitative. Nearest/farthest
    # prompts are depth/distance supervision even when they omit those nouns.
    quantitative = re.search(
        r"\b(?:how many|what number of|number of .*?(?:greater|less|more|fewer)|"
        r"count|counts|counted|counting)\b|"
        r"\b(?:distance|depth|height|width|length|size|dimensions?|measurement)\s+"
        r"(?:of|from|to|between|in|for)\b|"
        r"\b(?:what is|what's|estimate|calculate|measure|provide|tell)\b.*"
        r"\b(?:distance|depth|height|width|length|size|dimension|meters?|metres?|"
        r"centimeters?|centimetres?)\b|"
        r"\bhow\s+(?:far|close|deep|long|wide|tall|large|small)\b|"
        r"\b(?:nearer|nearest|closer|closest|farther|farthest|further|furthest|"
        r"larger|largest|smaller|smallest|greater proximity|less proximity)\b",
        text,
    )
    if quantitative:
        return "quantitative_distance_depth_size_count"
    qualitative = re.search(
        r"\b(?:where|which side|what direction|what relation|how is|is|are)\b.*"
        r"\b(?:left|right|above|below|under|behind|in front|near|far|between|"
        r"parallel|perpendicular|north|south|east|west)\b|"
        r"\b(?:relative position|relative to|with respect to|spatial relation|"
        r"positioned in relation to|located in relation to)\b|"
        r"\b(?:left|right|above|below|under|behind|in front|near|far|between|"
        r"parallel|perpendicular|north|south|east|west)\s+(?:of|from|to)\b",
        text,
    )
    if qualitative:
        return "qualitative_relation_multiview"
    return "general_maintenance"


def classify_spar(type_name: str, question: str = "") -> str:
    value = normalize_text((type_name + " " + question).replace("_", " "))
    if re.search(r"\b(?:depth|deep|deeper|shallow|shallower)\b", value):
        return "depth_prediction"
    # Physical dimensions and 2D grounding used to share one bucket. That
    # caused a measurement quota to draw mostly bbox-localization prompts.
    if re.search(
        r"\b(?:height|width|length|dimension|dimensions|centimeter|"
        r"centimeters|centimetre|centimetres|cm)\b",
        value,
    ) or _contains(value, ("what size", "size of", "measure the size")):
        return "physical_measurement"
    if re.search(
        r"\b(?:distance|meter|meters|metre|metres|far|farther|farthest|"
        r"furthest|close|closer|closest|near|nearer|nearest)\b",
        value,
    ):
        return "distance_prediction"
    if _contains(value, ("direction", "orientation", "viewpoint", "camera motion")):
        return "direction_orientation"
    if _contains(value, ("bbox", "bounding box", "<box>", "highlight its")):
        return "qualitative_bbox_maintenance"
    return "qualitative_bbox_maintenance"


SPAR_TASKS = frozenset(
    {
        "appearance_order",
        "camera_motion_infer",
        "depth_prediction_oc",
        "depth_prediction_oc_mv",
        "depth_prediction_oo",
        "depth_prediction_oo_mv",
        "distance_infer_center_oc",
        "distance_infer_center_oc_mv",
        "distance_infer_center_oo",
        "distance_infer_center_oo_mv",
        "distance_infer_center_oo_video",
        "distance_prediction_oc",
        "distance_prediction_oc_mv",
        "distance_prediction_oo",
        "distance_prediction_oo_mv",
        "distance_prediction_oo_video",
        "obj_count",
        "obj_frame_locate",
        "obj_spatial_relation_oc_mv",
        "obj_spatial_relation_oo",
        "obj_spatial_relation_oo_mv",
        "position_matching",
        "room_size",
        "spatial_imagination_map_mv",
        "spatial_imagination_oc",
        "spatial_imagination_oc_mv",
        "spatial_imagination_oc_video",
        "spatial_imagination_oo",
        "spatial_imagination_oo_mv",
        "spatial_imagination_oo_video",
        "spatial_volume_infer",
        "view_change_infer",
    }
)


def classify_spar_task(
    type_name: str, question: str = "", *, image_count: int | None = None
) -> str:
    """Classify one SPAR row into its benchmark-aligned task family.

    Historical SPAR rows retain an exact ``type`` field and take the lossless
    path below.  The current 7M export dropped that field, so the remaining
    rules identify its stable prompt templates.  They intentionally preserve
    OC/OO and single/multi-view distinctions instead of collapsing everything
    into coarse depth/distance buckets.
    """

    explicit = str(type_name).strip().casefold().replace("-", "_")
    explicit = re.sub(r"\s+", "_", explicit)
    if explicit in SPAR_TASKS:
        return explicit

    text = normalize_text(question)
    views = int(image_count or 1)
    multi_view = views > 1
    suffix = "_mv" if multi_view else ""

    if "bird’s-eye view" in text or "bird's-eye view" in text or "bev map" in text:
        return "spatial_imagination_map_mv"

    if (
        multi_view
        and "depth" in text
        and _contains(text, ("image-plane", "image plane", "(x, y)"))
    ):
        return "camera_motion_infer"

    if (
        multi_view
        and "first image" in text
        and "second image" in text
        and _contains(text, ("red bbox", "red bounding box"))
        and _contains(text, ("bbox", "bounding box"))
    ):
        return "position_matching"

    if (
        multi_view
        and not re.search(
            r"\b(?:closest|closer|farthest|furthest|farther|nearest|nearer)\b", text
        )
        and "green bbox" not in text
        and "green point" not in text
        and not ("red bbox" in text and "blue bbox" in text)
        and (
            _contains(
                text,
                (
                    "viewpoint change",
                    "camera movement and rotation",
                    "move_<right_or_left>",
                    "spatial adjustments are needed",
                    "what changes in angle or distance",
                    "rotational or positional changes",
                    "produce the second image",
                    "angle adjustment",
                    "spatial adjustment",
                    "movement or zoom",
                ),
            )
            or (
                ("second" in text or "two images" in text)
                and _contains(
                    text,
                    (
                        "viewpoint",
                        "perspective",
                        "camera",
                        "observer",
                        "point of view",
                        "orientation",
                        "focus",
                        "angle",
                        "position",
                    ),
                )
                and _contains(
                    text,
                    (
                        "change",
                        "capture",
                        "transition",
                        "tilt",
                        "shift",
                        "rotation",
                        "movement",
                        "move",
                        "adjust",
                        "replicate",
                        "recreate",
                        "produce",
                    ),
                )
            )
        )
    ):
        return "view_change_infer"

    relocation = _contains(
        text,
        (
            "observer moves",
            "observer moved",
            "observer move",
            "observer relocates",
            "observer relocated",
            "observer relocating",
            "observer shifts",
            "observer shifted",
            "observer shift",
            "observer relocation",
            "observer's movement",
            "observer’s movement",
            "after relocating",
            "after the observer travels",
            "before and after",
            "once the observer shifts",
            "upon observer relocation",
            "moves to",
            "moving to",
            "shifts to",
            "shift to",
            "they move to",
            "after moving",
        ),
    ) and _contains(text, ("green bbox", "green point", "3d center"))
    if relocation:
        object_to_object = _contains(
            text,
            (
                "yellow bbox",
                "black bbox",
                "yellow point",
                "black point",
            ),
        )
        return f"spatial_imagination_{'oo' if object_to_object else 'oc'}{suffix}"

    if (
        "length" in text
        and "width" in text
        and "height" in text
        and _contains(text, ("centimeter", "centimetre"))
    ):
        return "spatial_volume_infer"

    red_bbox = "red bbox" in text or "red bounding box" in text
    blue_bbox = "blue bbox" in text or "blue bounding box" in text
    if (
        red_bbox
        and blue_bbox
        and _contains(
            text,
            (
                "spatial",
                "relative position",
                "in relation to",
                "compared to",
                "align spatially",
                "relative location",
                "relative to",
                "with respect to",
                "left the",
                "right the",
                "only answer yes/no",
                "positional relationship",
                "directional relationship",
                "relative orientation",
                "placed concerning",
                "concerning the",
                "in comparison to",
            ),
        )
    ):
        return f"obj_spatial_relation_oo{suffix}"

    if re.search(r"\b(?:depth|deep|deeper|shallow|shallower)\b", text):
        object_to_object = _contains(
            text,
            (
                "depth difference",
                "difference in depth",
                "green point",
                "deeper or shallower",
            ),
        )
        return f"depth_prediction_{'oo' if object_to_object else 'oc'}{suffix}"

    qualitative_distance = re.search(
        r"\b(?:closest|closer|farthest|furthest|farther|farer|nearest|nearer)\b",
        text,
    )
    asks_selection = _contains(
        text,
        (
            "which object",
            "which is",
            "which one",
            "which point",
            "what object",
            "what is the object",
            "identify the object",
            "find the object",
            "decide whether",
            "determine the object",
            "is spatially closer",
            "in terms of distance, is",
        ),
    ) or ("green point" in text and "blue point" in text and " or " in text)
    if qualitative_distance and asks_selection:
        object_to_observer = _contains(
            text,
            (
                "to the observer",
                "from the observer",
                "to me",
                "in this photo",
                "in this image",
            ),
        ) and not _contains(text, ("green point", "blue point"))
        return f"distance_infer_center_{'oc' if object_to_observer else 'oo'}{suffix}"

    if multi_view and "(bbox)" in text and "observer" in text:
        return "obj_spatial_relation_oc_mv"

    numeric_distance = re.search(
        r"\b(?:distance|separation|spacing|meter|meters|metre|metres)\b", text
    )
    if numeric_distance:
        object_to_observer = _contains(
            text,
            (
                "between the observer",
                "observer and",
                "and the observer",
                "to the observer",
                "observer from",
                "from the observer",
                "is the observer from",
                "person who took",
                "person who captured",
                "person’s position",
                "person's position",
                "photographer",
                "observer’s measured",
                "observer's measured",
                "observer’s distance",
                "observer's distance",
                "observer-to-",
            ),
        )
        return f"distance_prediction_{'oc' if object_to_observer else 'oo'}{suffix}"

    raise ValueError(f"unrecognized SPAR prompt template: {question[:500]!r}")


def classify_mindcube(record_id: str) -> str:
    value = normalize_text(record_id)
    if value.startswith("among_"):
        return "among"
    if value.startswith("around"):
        return "around"
    if value.startswith("rotation") or "rotation" in value:
        return "rotation"
    raise ValueError(f"unknown MindCube family for id={record_id!r}")


def classify_referring_expression(question: str) -> str:
    text = normalize_text(question)
    if re.search(
        r"\b(left|right|above|below|under|behind|front|between|near|far|"
        r"beside|across|corner|middle|center|top|bottom)\b|next\s+to",
        text,
    ):
        return "spatial_relation"
    if _contains(
        text,
        (
            "color",
            "red",
            "blue",
            "green",
            "black",
            "white",
            "yellow",
            "wearing",
            "striped",
            "small",
            "large",
        ),
    ):
        return "appearance"
    return "identity_maintenance"


LLAVA_FILE_CAPABILITY = {
    "general_vqa": (
        "vision_flan",
        "sharegpt4v_coco",
        "sharegpt4v_llava",
        "allava",
        "magpie",
    ),
    "geometry_math": (
        "geo170k",
        "geometry3k",
        "geo3k",
        "geomverse",
        "geos_",
        "mapqa",
        "mavis_math",
    ),
    "counting_synthetic": ("clevr", "super_clevr", "tallyqa"),
    "web_document": ("visualweb", "visualmrc", "websight"),
    "grounding": ("visual7w", "vsr"),
    "knowledge": ("sharegpt4v_knowledge", "aokvqa", "scienceqa"),
}


def classify_llava_filename(path: str | Path) -> str | None:
    name = Path(path).name.casefold()
    for capability, fragments in LLAVA_FILE_CAPABILITY.items():
        if any(fragment in name for fragment in fragments):
            return capability
    return None


def allocate_largest_remainder(total: int, weights: Sequence[float]) -> list[int]:
    if int(total) < 0:
        raise ValueError("total must be non-negative")
    if not weights or any(
        not math.isfinite(float(item)) or float(item) < 0 for item in weights
    ):
        raise ValueError(
            "weights must be a non-empty sequence of finite non-negative values"
        )
    denominator = sum(float(item) for item in weights)
    if denominator <= 0:
        raise ValueError("at least one weight must be positive")
    raw = [int(total) * float(item) / denominator for item in weights]
    result = [math.floor(item) for item in raw]
    order = sorted(
        range(len(raw)), key=lambda index: (-(raw[index] - result[index]), index)
    )
    for index in order[: int(total) - sum(result)]:
        result[index] += 1
    return result


def deterministic_cycle_indices(population: int, count: int, seed: int) -> list[int]:
    """Draw exact exposures as shuffled cycles with no within-cycle repeats."""

    import torch

    if population <= 0:
        raise ValueError(f"population must be positive, got {population}")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    generator = torch.Generator().manual_seed(int(seed))
    result: list[int] = []
    while len(result) < int(count):
        take = min(population, int(count) - len(result))
        result.extend(torch.randperm(population, generator=generator)[:take].tolist())
    return result


def load_and_validate_mix(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open() as handle:
        config = yaml.safe_load(handle)
    if int(config.get("schema_version", -1)) != 1:
        raise ValueError(f"unsupported VQA mix schema in {path}")

    answer_normalization = config.get("answer_normalization")
    if answer_normalization is not None and answer_normalization != {
        "contract": "composite_choice_to_letter_v1",
        "match": r"^[A-D]\.\s+\S(?:[\s\S]*\S)?$",
        "replacement": "option_letter",
    }:
        raise ValueError(
            "answer_normalization must use the exact "
            "composite_choice_to_letter_v1 contract"
        )

    stream = config["stream"]
    requested_replay = int(stream["legacy_v4_unique_replay_samples"])
    reconciled_replay = int(
        stream.get("legacy_v4_capability_reconciled_samples", requested_replay)
    )
    if requested_replay < 0 or not 0 <= reconciled_replay <= requested_replay:
        raise ValueError(
            "legacy replay counts must satisfy 0 <= capability-reconciled "
            "samples <= requested unique replay samples"
        )
    source_total = 0
    for name, source in config["sources"].items():
        target = int(source["target_samples"])
        capabilities = source.get("capabilities", {})
        capability_total = sum(int(value) for value in capabilities.values())
        if capability_total != target:
            raise ValueError(
                f"source {name} capabilities sum to {capability_total}, expected {target}"
            )
        excluded = {str(value) for value in source.get("excluded_capabilities", [])}
        overlap = excluded.intersection(str(value) for value in capabilities)
        if overlap:
            raise ValueError(
                f"source {name} both trains and excludes capabilities: {sorted(overlap)}"
            )
        replay_only = {
            str(value) for value in source.get("replay_only_capabilities", [])
        }
        unknown_replay_only = replay_only.difference(str(value) for value in capabilities)
        if unknown_replay_only:
            raise ValueError(
                f"source {name} has undeclared replay-only capabilities: "
                f"{sorted(unknown_replay_only)}"
            )
        if replay_only and not bool(
            source.get("reconcile_legacy_replay_capabilities", False)
        ):
            raise ValueError(
                f"source {name} declares replay-only capabilities without "
                "reconcile_legacy_replay_capabilities=true"
            )
        if (
            bool(source.get("normalize_bbox_tokens", False))
            and source.get("box_format") != QWEN_BBOX_FORMAT
        ):
            raise ValueError(
                f"source {name} enables bbox normalization without "
                f"box_format={QWEN_BBOX_FORMAT}"
            )
        role_keys = {"priority_capabilities", "maintenance_capabilities"}
        if any(key in source for key in role_keys):
            if not all(key in source for key in role_keys):
                raise ValueError(
                    f"source {name} must declare both priority_capabilities and "
                    "maintenance_capabilities"
                )
            priority = {str(value) for value in source["priority_capabilities"]}
            maintenance = {str(value) for value in source["maintenance_capabilities"]}
            overlap = priority.intersection(maintenance)
            if overlap:
                raise ValueError(
                    f"source {name} capability roles overlap: {sorted(overlap)}"
                )
            declared = priority.union(maintenance)
            actual = {str(value) for value in capabilities}
            if declared != actual:
                raise ValueError(
                    f"source {name} capability roles cover {sorted(declared)}, "
                    f"expected {sorted(actual)}"
                )
        source_total += target
    for source in config.get("legacy_v4_replay", {}).get("sources", []):
        if (
            bool(source.get("normalize_bbox_tokens", False))
            and source.get("box_format") != QWEN_BBOX_FORMAT
        ):
            raise ValueError(
                f"legacy source {source.get('name')} enables bbox normalization "
                f"without box_format={QWEN_BBOX_FORMAT}"
            )
    if source_total != int(stream["vqa_samples"]):
        raise ValueError(
            f"VQA sources sum to {source_total}, expected {stream['vqa_samples']}"
        )
    if int(stream["vqa_samples"]) + int(stream["robot_samples"]) != int(
        stream["total_samples"]
    ):
        raise ValueError("VQA + robot samples do not equal total stream size")
    if sum(int(item["target_samples"]) for item in config["robot"].values()) != int(
        stream["robot_samples"]
    ):
        raise ValueError("robot source samples do not equal robot stream size")
    return config
