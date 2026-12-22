"""Render SPAR's normalized point/bbox metadata onto the model input images.

SPAR stores unmodified source images and 0--1000-relative marker metadata.
Its reference loader renders those markers at sample load time.  Keeping this
logic in the loader is important because the same source image can carry
different markers for different QA rows.

The task-to-marker mapping follows the official SPAR ``draw_marker.py``.  The
implementation here is PIL-only and deliberately fails closed when a task that
requires visual markers has incomplete metadata.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


_POINT_RADIUS = 20
_BBOX_STROKE = 20
_BBOX_EXTEND = _BBOX_STROKE * 7 / 8
_COLORS = {
    "red": "red",
    "green": "green",
    "blue": "blue",
    "yellow": "yellow",
}


def _single_vector(record: dict[str, Any], key: str, length: int) -> list[float]:
    value = record.get(key)
    if not isinstance(value, list) or len(value) != 1:
        raise ValueError(f"SPAR {key} must contain exactly one vector: {value!r}")
    vector = value[0]
    if not isinstance(vector, list) or len(vector) != length:
        raise ValueError(f"SPAR {key} must be shaped [1,{length}]: {value!r}")
    result = [float(item) for item in vector]
    if any(item < 0 or item > 1000 for item in result):
        raise ValueError(f"SPAR {key} is outside relative 0--1000: {result!r}")
    return result


def _indices(record: dict[str, Any], key: str, count: int, n_images: int) -> list[int]:
    raw = _single_vector(record, key, count)
    if any(not value.is_integer() for value in raw):
        raise ValueError(f"SPAR {key} contains a non-integer index: {raw!r}")
    result = [int(value) for value in raw]
    if any(value < 0 or value >= n_images for value in result):
        raise ValueError(
            f"SPAR {key} indexes {result!r} outside {n_images} ordered images"
        )
    return result


def _draw_point(image: Image.Image, record: dict[str, Any], color: str) -> None:
    x, y = _single_vector(record, f"{color}_point", 2)
    x = int(x / 1000 * image.width)
    y = int(y / 1000 * image.height)
    draw = ImageDraw.Draw(image)
    draw.ellipse(
        (x - _POINT_RADIUS, y - _POINT_RADIUS, x + _POINT_RADIUS, y + _POINT_RADIUS),
        fill=_COLORS[color],
    )


def _draw_bbox(image: Image.Image, record: dict[str, Any], color: str) -> None:
    x1, y1, x2, y2 = _single_vector(record, f"{color}_bbox", 4)
    if x1 > x2 or y1 > y2:
        raise ValueError(f"SPAR {color}_bbox is not xyxy: {(x1, y1, x2, y2)!r}")
    scaled = (
        int(x1 / 1000 * image.width - _BBOX_EXTEND),
        int(y1 / 1000 * image.height - _BBOX_EXTEND),
        int(x2 / 1000 * image.width + _BBOX_EXTEND),
        int(y2 / 1000 * image.height + _BBOX_EXTEND),
    )
    ImageDraw.Draw(image).rectangle(
        scaled, outline=_COLORS[color], width=_BBOX_STROKE
    )


def _draw_same_image(
    images: list[Image.Image],
    record: dict[str, Any],
    *,
    points: Sequence[str] = (),
    boxes: Sequence[str] = (),
) -> None:
    if len(images) != 1:
        raise ValueError(f"SPAR single-view task received {len(images)} images")
    for color in points:
        _draw_point(images[0], record, color)
    for color in boxes:
        _draw_bbox(images[0], record, color)


def _draw_indexed_points(
    images: list[Image.Image],
    record: dict[str, Any],
    colors: Sequence[str],
) -> None:
    image_indices = _indices(record, "point_img_idx", len(colors), len(images))
    for color, image_index in zip(colors, image_indices):
        _draw_point(images[image_index], record, color)


def _draw_indexed_boxes(
    images: list[Image.Image],
    record: dict[str, Any],
    colors: Sequence[str],
    *,
    index_order: Sequence[int] | None = None,
) -> None:
    image_indices = _indices(record, "bbox_img_idx", len(colors), len(images))
    if index_order is None:
        index_order = range(len(colors))
    if len(index_order) != len(colors):
        raise AssertionError("SPAR bbox index order length mismatch")
    for color, index_position in zip(colors, index_order):
        _draw_bbox(images[image_indices[index_position]], record, color)


def _draw_obj_relation_oc_mv(
    images: list[Image.Image], record: dict[str, Any]
) -> None:
    image_index = _indices(record, "bbox_img_idx", 1, len(images))[0]
    colors = [
        color for color in ("red", "blue", "green") if record.get(f"{color}_bbox")
    ]
    if not colors:
        raise ValueError("SPAR obj_spatial_relation_oc_mv has no colored bbox")
    for color in colors:
        _draw_bbox(images[image_index], record, color)


def _draw_obj_relation_oo_mv(
    images: list[Image.Image], record: dict[str, Any]
) -> None:
    present = [
        color for color in ("red", "blue", "green") if record.get(f"{color}_bbox")
    ]
    if len(present) != 2:
        raise ValueError(
            "SPAR obj_spatial_relation_oo_mv must contain exactly two colored bboxes"
        )
    _draw_indexed_boxes(images, record, present)


def _bbox_list(record: dict[str, Any]) -> list[list[float]]:
    """Return SPAR's ``[1,N,4]`` map boxes after strict validation."""

    raw = record.get("bbox_list")
    if not isinstance(raw, list) or len(raw) != 1 or not isinstance(raw[0], list):
        raise ValueError(f"SPAR bbox_list must be shaped [1,N,4]: {raw!r}")
    result: list[list[float]] = []
    for index, value in enumerate(raw[0]):
        if not isinstance(value, list) or len(value) != 4:
            raise ValueError(
                f"SPAR bbox_list[{index}] must contain xyxy coordinates: {value!r}"
            )
        vector = [float(item) for item in value]
        if any(item < 0 or item > 1000 for item in vector):
            raise ValueError(
                f"SPAR bbox_list[{index}] is outside relative 0--1000: {vector!r}"
            )
        if vector[0] > vector[2] or vector[1] > vector[3]:
            raise ValueError(f"SPAR bbox_list[{index}] is not xyxy: {vector!r}")
        result.append(vector)
    if not result:
        raise ValueError("SPAR bbox_list must contain at least one object")
    return result


def _draw_spatial_imagination_map_mv(
    images: list[Image.Image], record: dict[str, Any]
) -> None:
    """Render the official numbered-object BEV-map supervision markers.

    This one SPAR task uses OpenCV text rather than the PIL helpers used by the
    other official tasks.  Keep the import lazy so existing non-map training
    does not acquire an import-time dependency or behavior change.
    """

    import cv2
    import numpy as np

    boxes = _bbox_list(record)
    image_indices = _indices(record, "bbox_img_idx", len(boxes), len(images))
    for object_index, (box, image_index) in enumerate(zip(boxes, image_indices)):
        image = np.array(images[image_index])
        bbox = (
            np.asarray(box, dtype=np.float64)
            / 1000
            * np.asarray(
                [image.shape[1], image.shape[0], image.shape[1], image.shape[0]]
            )
        )
        bbox = bbox.astype(int)
        cv2.rectangle(
            image,
            (int(bbox[0]) - 20, int(bbox[1]) - 20),
            (int(bbox[2]) + 20, int(bbox[3]) + 20),
            color=(0, 0, 255),
            thickness=20,
        )
        label = f"object{object_index}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 2.0
        thickness = 10
        text_size, _ = cv2.getTextSize(label, font, font_scale, thickness)
        text_position = (
            int(bbox[2]) - text_size[0],
            int(bbox[3]) + text_size[1],
        )
        if text_position[1] > image.shape[0]:
            text_position = (
                int(bbox[2]) - text_size[0],
                int(bbox[3]) - text_size[1],
            )
        cv2.putText(
            image,
            label,
            text_position,
            font,
            font_scale,
            color=(0, 255, 0),
            thickness=thickness,
        )
        images[image_index] = Image.fromarray(image)


def _no_markers(images: list[Image.Image], record: dict[str, Any]) -> None:
    del images, record


def _single_points(*colors: str) -> Callable[[list[Image.Image], dict[str, Any]], None]:
    return lambda images, record: _draw_same_image(images, record, points=colors)


def _single_boxes(*colors: str) -> Callable[[list[Image.Image], dict[str, Any]], None]:
    return lambda images, record: _draw_same_image(images, record, boxes=colors)


def _multi_points(*colors: str) -> Callable[[list[Image.Image], dict[str, Any]], None]:
    return lambda images, record: _draw_indexed_points(images, record, colors)


def _multi_boxes(
    colors: Sequence[str], index_order: Sequence[int] | None = None
) -> Callable[[list[Image.Image], dict[str, Any]], None]:
    return lambda images, record: _draw_indexed_boxes(
        images, record, colors, index_order=index_order
    )


SPAR_DRAW_FUNCTIONS: dict[
    str, Callable[[list[Image.Image], dict[str, Any]], None]
] = {
    # Single-view tasks.
    "obj_spatial_relation_oo": _single_boxes("red", "blue"),
    "depth_prediction_oc": _single_points("red", "blue"),
    "depth_prediction_oo": _single_points("red", "blue", "green"),
    "distance_prediction_oc": _single_points("red"),
    "distance_prediction_oo": _single_points("red", "blue"),
    "distance_infer_center_oc": _no_markers,
    "distance_infer_center_oo": _single_points("red", "blue", "green"),
    "spatial_volume_infer": _single_boxes("red"),
    "spatial_imagination_oc": _single_boxes("red", "blue", "green"),
    "spatial_imagination_oo": _single_boxes("red", "blue", "green", "yellow"),
    # Multi-view tasks.  The non-trivial index orders are the official SPAR ABI.
    "position_matching": lambda images, record: _draw_bbox(images[0], record, "red"),
    "view_change_infer": _no_markers,
    "camera_motion_infer": _no_markers,
    "depth_prediction_oc_mv": _multi_points("red", "blue"),
    "depth_prediction_oo_mv": _multi_points("red", "blue", "green"),
    "distance_prediction_oc_mv": _multi_points("red"),
    "distance_prediction_oo_mv": _multi_points("red", "blue"),
    "obj_spatial_relation_oc_mv": _draw_obj_relation_oc_mv,
    "obj_spatial_relation_oo_mv": _draw_obj_relation_oo_mv,
    "distance_infer_center_oc_mv": _no_markers,
    "distance_infer_center_oo_mv": _multi_points("red", "green", "blue"),
    "spatial_imagination_oc_mv": _multi_boxes(
        ("red", "green", "blue"), index_order=(2, 0, 1)
    ),
    "spatial_imagination_oo_mv": _multi_boxes(
        ("red", "green", "blue", "yellow"), index_order=(2, 0, 1, 3)
    ),
    "spatial_imagination_map_mv": _draw_spatial_imagination_map_mv,
}


_NO_MARKER_TASKS = frozenset(
    task for task, draw_function in SPAR_DRAW_FUNCTIONS.items()
    if draw_function is _no_markers
)


_MARKER_FIELDS = (
    "red_point",
    "green_point",
    "blue_point",
    "red_bbox",
    "green_bbox",
    "blue_bbox",
    "yellow_bbox",
    "point_img_idx",
    "bbox_img_idx",
    "bbox_list",
)

_MARKER_COORDINATE_FIELDS = (
    "red_point",
    "green_point",
    "blue_point",
    "red_bbox",
    "green_bbox",
    "blue_bbox",
    "yellow_bbox",
)

_PROMPT_MARKER_RE = re.compile(
    r"\b(red|green|blue|yellow|black)\s+"
    r"(point|bbox|bounding\s+box)\b",
    re.IGNORECASE,
)


def normalize_spar_marker_coordinates(
    record: dict[str, Any], *, edge_projection_tolerance: float = 25.0
) -> tuple[dict[str, Any], int]:
    """Clamp only audited release-time projection drift at the image edge.

    A full scan of the 22,220,702 official QA rows found projected marker
    coordinates in ``[-11, 1021]``. The reference renderer draws these boxes
    partly outside the image; Qwen's coordinate ABI is explicitly 0--1000.
    Canonicalize that narrow, audited edge band at catalog-build time, while
    rejecting any substantially out-of-frame annotation.
    """

    result = dict(record)
    clamped = 0
    for key in _MARKER_COORDINATE_FIELDS:
        raw = record.get(key)
        if raw is None:
            continue
        if not isinstance(raw, list) or len(raw) != 1 or not isinstance(raw[0], list):
            # Shape errors remain the marker validator's responsibility.
            continue
        vector = []
        for item in raw[0]:
            value = float(item)
            if (
                value < -edge_projection_tolerance
                or value > 1000 + edge_projection_tolerance
            ):
                raise ValueError(
                    f"SPAR {key} exceeds edge-projection tolerance: {raw[0]!r}"
                )
            canonical = min(1000.0, max(0.0, value))
            if canonical != value:
                clamped += 1
            vector.append(int(canonical) if canonical.is_integer() else canonical)
        result[key] = [vector]
    return result, clamped


def spar_task_name(record: dict[str, Any]) -> str:
    """Return the exact official SPAR task name carried by one row."""

    return str(record.get("type") or record.get("_spavla_capability") or "")


def is_spar_record(record: dict[str, Any]) -> bool:
    source = str(record.get("_spavla_source", "")).casefold()
    task = spar_task_name(record)
    return (source == "spar" and task in SPAR_DRAW_FUNCTIONS) or (
        task in SPAR_DRAW_FUNCTIONS
        and any(field in record for field in _MARKER_FIELDS)
    )


def is_spar_marker_record(record: dict[str, Any]) -> bool:
    """Whether this row belongs to an official SPAR marker-aware task.

    This intentionally returns true for a typed SPAR row whose required marker
    metadata is missing.  The renderer then fails closed instead of silently
    feeding an unmarked source image to a prompt that mentions a colored point
    or box.
    """

    task = spar_task_name(record)
    return is_spar_record(record) and task not in _NO_MARKER_TASKS


def _require_vectors(
    record: dict[str, Any], *, points: Sequence[str] = (), boxes: Sequence[str] = ()
) -> None:
    for color in points:
        _single_vector(record, f"{color}_point", 2)
    for color in boxes:
        _single_vector(record, f"{color}_bbox", 4)


def validate_spar_marker_record(record: dict[str, Any], n_images: int) -> None:
    """Validate official marker metadata without decoding any image pixels."""

    task = spar_task_name(record)
    if task not in SPAR_DRAW_FUNCTIONS:
        raise ValueError(f"unsupported SPAR task: {task!r}")
    if n_images <= 0:
        raise ValueError(f"SPAR {task} has no image")

    # The May mid-training export contains a corrupted subset in which the
    # official ``yellow bbox`` reference and coordinates were replaced by a
    # textual ``black bbox`` and ``yellow_bbox=None``. Black is not part of
    # SPAR's released marker ABI or official draw_marker.py, so these rows
    # cannot be rendered faithfully and must fail closed.
    prompt = "\n".join(
        str(turn.get("value", ""))
        for turn in record.get("conversations", []) or []
        if str(turn.get("from", "")).casefold() in {"human", "user"}
    )
    for raw_color, raw_kind in _PROMPT_MARKER_RE.findall(prompt):
        color = raw_color.casefold()
        kind = "bbox" if "box" in raw_kind.casefold() else "point"
        if color == "black":
            raise ValueError(
                f"SPAR {task} prompt references unsupported black {kind}"
            )
        key = f"{color}_{kind}"
        if not record.get(key):
            raise ValueError(f"SPAR {task} prompt references missing {key}")
    if task in _NO_MARKER_TASKS:
        if n_images < 2 and task in {"view_change_infer", "camera_motion_infer"}:
            raise ValueError(f"SPAR {task} requires multiple ordered images")
        return

    single_points = {
        "depth_prediction_oc": ("red", "blue"),
        "depth_prediction_oo": ("red", "blue", "green"),
        "distance_prediction_oc": ("red",),
        "distance_prediction_oo": ("red", "blue"),
        "distance_infer_center_oo": ("red", "blue", "green"),
    }
    single_boxes = {
        "obj_spatial_relation_oo": ("red", "blue"),
        "spatial_volume_infer": ("red",),
        "spatial_imagination_oc": ("red", "blue", "green"),
        "spatial_imagination_oo": ("red", "blue", "green", "yellow"),
    }
    multi_points = {
        "depth_prediction_oc_mv": ("red", "blue"),
        "depth_prediction_oo_mv": ("red", "blue", "green"),
        "distance_prediction_oc_mv": ("red",),
        "distance_prediction_oo_mv": ("red", "blue"),
        "distance_infer_center_oo_mv": ("red", "green", "blue"),
    }
    multi_boxes = {
        "spatial_imagination_oc_mv": ("red", "green", "blue"),
        "spatial_imagination_oo_mv": ("red", "green", "blue", "yellow"),
    }
    if task in single_points:
        if n_images != 1:
            raise ValueError(f"SPAR {task} requires exactly one image")
        _require_vectors(record, points=single_points[task])
        return
    if task in single_boxes:
        if n_images != 1:
            raise ValueError(f"SPAR {task} requires exactly one image")
        _require_vectors(record, boxes=single_boxes[task])
        return
    if task in multi_points:
        colors = multi_points[task]
        _require_vectors(record, points=colors)
        _indices(record, "point_img_idx", len(colors), n_images)
        return
    if task in multi_boxes:
        colors = multi_boxes[task]
        _require_vectors(record, boxes=colors)
        _indices(record, "bbox_img_idx", len(colors), n_images)
        return
    if task == "position_matching":
        if n_images != 2:
            raise ValueError("SPAR position_matching requires exactly two images")
        _require_vectors(record, boxes=("red",))
        return
    if task == "obj_spatial_relation_oc_mv":
        colors = tuple(
            color for color in ("red", "blue", "green")
            if record.get(f"{color}_bbox")
        )
        if not colors:
            raise ValueError("SPAR obj_spatial_relation_oc_mv has no colored bbox")
        _require_vectors(record, boxes=colors)
        _indices(record, "bbox_img_idx", 1, n_images)
        return
    if task == "obj_spatial_relation_oo_mv":
        colors = tuple(
            color for color in ("red", "blue", "green")
            if record.get(f"{color}_bbox")
        )
        if len(colors) != 2:
            raise ValueError(
                "SPAR obj_spatial_relation_oo_mv requires exactly two colored bboxes"
            )
        _require_vectors(record, boxes=colors)
        _indices(record, "bbox_img_idx", 2, n_images)
        return
    if task == "spatial_imagination_map_mv":
        if n_images < 2:
            raise ValueError("SPAR spatial_imagination_map_mv requires multiple views")
        boxes = _bbox_list(record)
        _indices(record, "bbox_img_idx", len(boxes), n_images)
        return
    raise AssertionError(f"SPAR marker validator has no contract for {task!r}")


def render_spar_markers(
    record: dict[str, Any], image_inputs: Sequence[str | Path | Image.Image]
) -> list[str | Path | Image.Image]:
    """Return copied RGB images with the task-specific SPAR markers rendered."""

    task = spar_task_name(record)
    draw_function = SPAR_DRAW_FUNCTIONS.get(task)
    if draw_function is None:
        raise ValueError(f"unsupported SPAR marker task: {task!r}")

    validate_spar_marker_record(record, len(image_inputs))

    # Tasks that intentionally require no visual marker keep paths lazy and do
    # not pay an avoidable JPEG decode in the loader.
    if draw_function is _no_markers:
        return list(image_inputs)

    images: list[Image.Image] = []
    for value in image_inputs:
        if isinstance(value, Image.Image):
            images.append(value.convert("RGB").copy())
        else:
            with Image.open(value) as opened:
                images.append(opened.convert("RGB"))
    draw_function(images, record)
    return images


_OPTION_VECTOR_RE = re.compile(
    r"(?m)^(?P<label>[A-D][.)]\s*)(?P<x>[^,\n]*),(?P<y>[^,\n]*),(?P<z>[^\n]*)$"
)


def normalize_spar_prompt_record(record: dict[str, Any]) -> dict[str, Any]:
    """Make SPAR's visual references explicit without changing the answer.

    Some released templates spell a marked target as the literal ``(bbox)``
    and encode an indistinguishable relation axis as an empty CSV field.  Once
    marker metadata is present, both forms can be canonicalized losslessly.
    """

    result = dict(record)
    conversations = []
    available_bbox_colors = [
        color for color in ("red", "green", "blue", "yellow")
        if record.get(f"{color}_bbox")
    ]
    for raw_turn in record.get("conversations", []) or []:
        turn = dict(raw_turn)
        value = turn.get("value")
        if isinstance(value, str):
            if len(available_bbox_colors) == 1:
                color = available_bbox_colors[0]
                value = re.sub(
                    r"\(\s*bbox\s*\)", f"({color} bbox)", value, flags=re.IGNORECASE
                )

            def expand_empty_axis(match: re.Match[str]) -> str:
                axes = [match.group("x"), match.group("y"), match.group("z")]
                if not any(not axis.strip() for axis in axes):
                    return match.group(0)
                canonical = [
                    axis.strip() if axis.strip() else "indistinguishable"
                    for axis in axes
                ]
                return f"{match.group('label')}{', '.join(canonical)}"

            value = _OPTION_VECTOR_RE.sub(expand_empty_axis, value)
            turn["value"] = value
        conversations.append(turn)
    result["conversations"] = conversations
    return result
