"""Canonicalize VST's absolute-pixel ``bbox_2d`` prompt references.

VST mixes images from several resolutions and serializes some input boxes as
absolute pixel coordinates.  Qwen3-VL's grounding ABI uses coordinates
relative to the original image on a 0--1000 scale, wrapped by registered
``<|box_start|>`` / ``<|box_end|>`` tokens.  The conversion therefore needs the
decoded image size and must happen before tokenization but before any model-side
resize.
"""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Any, Sequence

from PIL import Image

from .vqa_catalog import QWEN_BOX_END, QWEN_BOX_START


_COORD = r"-?\d+(?:\.\d+)?"
_VST_BBOX_RE = re.compile(
    rf"(?P<quote>[\"']?)bbox_2d(?P=quote)\s*:\s*"
    rf"\[\s*(?P<x1>{_COORD})\s*,\s*(?P<y1>{_COORD})\s*,\s*"
    rf"(?P<x2>{_COORD})\s*,\s*(?P<y2>{_COORD})\s*\]",
    flags=re.IGNORECASE,
)
_BARE_BOX_RE = re.compile(
    rf"\[\s*({_COORD})\s*,\s*({_COORD})\s*,\s*"
    rf"({_COORD})\s*,\s*({_COORD})\s*\]"
)
_BARE_BOX_CONTEXT_RE = re.compile(
    r"(?:several|following|these)\s+2D\s+bounding boxes|"
    r"2D\s+bounding boxes\s+in the image",
    flags=re.IGNORECASE,
)


def is_vst_record(record: dict[str, Any]) -> bool:
    return str(record.get("_spavla_source", "")).casefold() == "vst"


def _image_size(value: str | Path | bytes | Image.Image) -> tuple[int, int]:
    if isinstance(value, Image.Image):
        return value.size
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(isinstance(item, int) for item in value)
    ):
        return int(value[0]), int(value[1])
    if isinstance(value, bytes):
        with Image.open(BytesIO(value)) as image:
            return image.size
    with Image.open(value) as image:
        return image.size


def _record_images(record: dict[str, Any]) -> list[str]:
    values = record.get("image") or record.get("images") or []
    if isinstance(values, str):
        values = [values]
    return [str(value) for value in values]


def _parse_image_metadata(value: Any) -> list[dict[str, int]]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list):
        raise ValueError("VST image metadata must be a list")
    parsed = []
    for raw in value:
        if not isinstance(raw, dict):
            raise ValueError("VST image metadata entries must be mappings")
        try:
            item = {
                "width": int(raw["width"]),
                "height": int(raw["height"]),
                "resized_width": int(raw["resized_width"]),
                "resized_height": int(raw["resized_height"]),
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"malformed VST image metadata: {raw!r}") from exc
        if any(dimension <= 0 for dimension in item.values()):
            raise ValueError(f"non-positive VST image metadata: {item!r}")
        parsed.append(item)
    return parsed


def parse_vst_image_metadata(value: Any, *, image_count: int) -> list[dict[str, int]]:
    """Parse VST's ``meta_info`` image canvases without guessing dimensions."""

    parsed = _parse_image_metadata(value)
    if len(parsed) != int(image_count):
        raise ValueError(
            f"VST meta_info has {len(parsed)} entries for {image_count} images"
        )
    return parsed


@lru_cache(maxsize=8)
def _load_prompt_canvas_index(path_value: str) -> dict[str, tuple[int, int, int, int]]:
    path = Path(path_value).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("contract") != "vst_prompt_canvas_by_image_sha256_v1":
        raise ValueError(f"invalid VST prompt-canvas index contract: {path}")
    raw_images = payload.get("images")
    if not isinstance(raw_images, dict):
        raise ValueError(f"VST prompt-canvas index has no image mapping: {path}")
    result = {}
    for image, raw in raw_images.items():
        if not isinstance(raw, list) or len(raw) != 4:
            raise ValueError(f"invalid VST prompt-canvas entry for {image!r}")
        dimensions = tuple(int(value) for value in raw)
        if any(value <= 0 for value in dimensions):
            raise ValueError(f"non-positive VST prompt-canvas entry for {image!r}")
        result[str(image)] = dimensions
    if int(payload.get("entries", -1)) != len(result):
        raise ValueError(f"VST prompt-canvas entry count mismatch: {path}")
    return result


def _prompt_canvas_size(
    record: dict[str, Any], *, actual_width: int, actual_height: int
) -> tuple[int, int]:
    """Return the canvas used by VST's *human* depth-sort boxes.

    VST's depth-sort rows retain prompt boxes on the pre-resize source canvas,
    while the embedded image and structured assistant boxes use the resized
    canvas.  The official Parquet ``meta_info`` records both.  Older SpaVLA
    catalogs dropped that field, so they use a content-addressed sidecar built
    from the same immutable Parquets.
    """

    metadata = _parse_image_metadata(record.get("_spavla_vst_image_metadata"))
    if metadata:
        if len(metadata) != 1:
            raise ValueError(
                "VST bare prompt boxes require exactly one image metadata entry"
            )
        item = metadata[0]
        expected = (item["resized_width"], item["resized_height"])
        if expected != (actual_width, actual_height):
            raise ValueError(
                "VST resized canvas disagrees with decoded image: "
                f"metadata={expected}, decoded={(actual_width, actual_height)}"
            )
        return item["width"], item["height"]

    index_path = record.get("_spavla_vst_bbox_canvas_index")
    images = _record_images(record)
    if not index_path or len(images) != 1:
        raise ValueError(
            "VST bare prompt boxes are missing their original-canvas metadata"
        )
    mapping = _load_prompt_canvas_index(str(index_path))
    image = images[0]
    dimensions = mapping.get(image)
    if dimensions is None:
        raise ValueError(f"VST prompt-canvas index has no entry for {image!r}")
    width, height, resized_width, resized_height = dimensions
    if (resized_width, resized_height) != (actual_width, actual_height):
        raise ValueError(
            "VST sidecar resized canvas disagrees with decoded image: "
            f"sidecar={(resized_width, resized_height)}, "
            f"decoded={(actual_width, actual_height)}"
        )
    return width, height


def _has_bare_prompt_box(turn: dict[str, Any]) -> bool:
    if str(turn.get("from", "")).casefold() not in {"human", "user"}:
        return False
    value = str(turn.get("value", ""))
    if not _BARE_BOX_CONTEXT_RE.search(value):
        return False
    # Explicit ``bbox_2d: [...]`` arrays use the resized image canvas. Remove
    # them before deciding whether the turn also contains bare source-canvas
    # arrays.
    return _BARE_BOX_RE.search(_VST_BBOX_RE.sub("", value)) is not None


def _relative_box(
    groups: Sequence[str], *, width: int, height: int, tolerance_px: float = 2.0
) -> str:
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid VST image size: {(width, height)!r}")
    x1, y1, x2, y2 = (float(value) for value in groups)
    if x1 > x2 or y1 > y2:
        raise ValueError(f"VST bbox_2d is not xyxy: {(x1, y1, x2, y2)!r}")
    if (
        x1 < -tolerance_px
        or y1 < -tolerance_px
        or x2 > width + tolerance_px
        or y2 > height + tolerance_px
    ):
        raise ValueError(
            "VST bbox_2d exceeds its source image: "
            f"box={(x1, y1, x2, y2)!r}, size={(width, height)!r}"
        )
    values = (
        round(1000 * x1 / width),
        round(1000 * y1 / height),
        round(1000 * x2 / width),
        round(1000 * y2 / height),
    )
    x1n, y1n, x2n, y2n = (
        max(0, min(1000, int(value))) for value in values
    )
    return f"{QWEN_BOX_START}({x1n},{y1n}),({x2n},{y2n}){QWEN_BOX_END}"


def normalize_vst_bbox_record(
    record: dict[str, Any],
    image_inputs: Sequence[str | Path | bytes | Image.Image],
) -> tuple[dict[str, Any], int]:
    """Return a copied VST row with every absolute prompt box canonicalized.

    VST's ``bbox_2d`` rows are single-image questions.  A raw box in a
    multi-image row has no image-index metadata and is therefore ambiguous; it
    is rejected instead of guessing which image supplied the coordinate frame.
    """

    if not is_vst_record(record):
        return record, 0
    raw_values = [
        str(turn.get("value", ""))
        for turn in record.get("conversations", []) or []
    ]
    has_explicit = any(_VST_BBOX_RE.search(value) for value in raw_values)
    has_bare_prompt = any(
        _has_bare_prompt_box(turn)
        for turn in record.get("conversations", []) or []
    )
    if not has_explicit and not has_bare_prompt:
        return record, 0
    if len(image_inputs) != 1:
        raise ValueError(
            "VST bbox_2d prompt requires exactly one source image; "
            f"received {len(image_inputs)}"
        )
    width, height = _image_size(image_inputs[0])
    prompt_width = prompt_height = None
    if has_bare_prompt:
        prompt_width, prompt_height = _prompt_canvas_size(
            record, actual_width=width, actual_height=height
        )
    result = dict(record)
    conversations = []
    converted = 0
    for raw_turn in record.get("conversations", []) or []:
        turn = dict(raw_turn)
        value = turn.get("value")
        if isinstance(value, str):
            def replace_explicit(match: re.Match[str]) -> str:
                nonlocal converted
                converted += 1
                token = _relative_box(
                    (
                        match.group("x1"),
                        match.group("y1"),
                        match.group("x2"),
                        match.group("y2"),
                    ),
                    width=width,
                    height=height,
                )
                # Preserve valid JSON for structured assistant targets.
                return f'"bbox":"{token}"' if match.group("quote") else token

            value = _VST_BBOX_RE.sub(replace_explicit, value)

            # Some VST rows list bare pixel boxes in the human prompt while
            # using bbox_2d keys only in the structured assistant response.
            # The explicit task phrase makes these arrays unambiguous.
            if _has_bare_prompt_box(raw_turn):
                def replace_bare(match: re.Match[str]) -> str:
                    nonlocal converted
                    converted += 1
                    return _relative_box(
                        match.groups(),
                        width=int(prompt_width),
                        height=int(prompt_height),
                    )

                value = _BARE_BOX_RE.sub(replace_bare, value)
            turn["value"] = value
        conversations.append(turn)
    if converted <= 0:
        raise AssertionError("VST bbox_2d detector and converter disagreed")
    result["conversations"] = conversations
    result["_spavla_bbox_format"] = "qwen_relative_0_1000_xyxy_special_tokens"
    return result, converted
