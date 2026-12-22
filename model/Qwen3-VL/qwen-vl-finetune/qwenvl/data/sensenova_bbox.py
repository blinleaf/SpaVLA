"""Normalize SenseNova boxes to Qwen3-VL special tokens."""

from __future__ import annotations

import re
from typing import Any

from .vqa_catalog import QWEN_BOX_END, QWEN_BOX_START


_UNIT = r"(?:0(?:\.\d+)?|1(?:\.0+)?)"
_UNIT_BOX_RE = re.compile(
    rf"\[\s*({_UNIT})\s*,\s*({_UNIT})\s*,\s*({_UNIT})\s*,\s*({_UNIT})\s*\]"
)
_BOX_CONTEXT_RE = re.compile(
    r"\b(?:bbox|bounding box|bounded by|object\s+[A-D]\s*:)|"
    r"\[\s*x1\s*,\s*y1\s*,\s*x2\s*,\s*y2\s*\]",
    re.IGNORECASE,
)


def normalize_sensenova_bbox_record(
    record: dict[str, Any],
) -> tuple[dict[str, Any], int]:
    """Convert unambiguous 0--1 boxes to relative-1000 Qwen tokens."""

    if str(record.get("_spavla_source", "")).casefold() != "sensenova":
        return record, 0
    values = [
        str(turn.get("value", ""))
        for turn in record.get("conversations", []) or []
    ]
    if not any(_UNIT_BOX_RE.search(value) for value in values):
        return record, 0
    if not any(_BOX_CONTEXT_RE.search(value) for value in values):
        raise ValueError(
            "SenseNova row contains 4D unit arrays without an "
            "explicit bbox context"
        )

    result = dict(record)
    conversations = []
    converted = 0
    for raw_turn in record.get("conversations", []) or []:
        turn = dict(raw_turn)
        value = turn.get("value")
        if isinstance(value, str):
            def replace(match: re.Match[str]) -> str:
                nonlocal converted
                x1, y1, x2, y2 = (float(item) for item in match.groups())
                if x1 > x2 or y1 > y2:
                    raise ValueError(
                        "SenseNova normalized bbox is not xyxy: "
                        f"{(x1, y1, x2, y2)!r}"
                    )
                converted += 1
                coords = [round(1000 * value) for value in (x1, y1, x2, y2)]
                return (
                    f"{QWEN_BOX_START}({coords[0]},{coords[1]}),"
                    f"({coords[2]},{coords[3]}){QWEN_BOX_END}"
                )

            turn["value"] = _UNIT_BOX_RE.sub(replace, value)
        conversations.append(turn)
    result["conversations"] = conversations
    if converted:
        result["_spavla_bbox_format"] = (
            "qwen_relative_0_1000_xyxy_special_tokens"
        )
    return result, converted
