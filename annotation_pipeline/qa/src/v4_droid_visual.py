"""One un-cropped mosaic: three synchronized times, three RGB views, three SAM views."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .episode import Episode
from .v4_droid_source import DroidMaskCache
from .v4_sources import SourcePaths
from . import v4_visual as visual


LAYOUT = (
    "ONE mosaic, THREE synchronized time rows: BEFORE F0, MIDPOINT AUXILIARY Ffloor(L/2), "
    "AFTER F(L-1). SIX image columns from left to right: LEFT VIEW RGB (fixed), "
    "RIGHT VIEW RGB (fixed), WRIST RGB (moving), LEFT VIEW SAM, "
    "RIGHT VIEW SAM, WRIST SAM; a tag/name legend is at the far right. Each SAM panel uses "
    "that visual stream's own published mask at the same time; RGB and SAM are reordered together. "
    "All three clean RGB columns outrank mask/name priors for identity and action. "
    "LEFT/RIGHT VIEW are verified camera locations relative to the ROBOT BASE, not camera numbers "
    "or stereo '_left' suffixes. These side labels specify layout, not camera height, tilt or viewing direction. "
    "All three synchronized RGB views may jointly establish identity, spatial relations and ordering "
    "in one ROBOT OPERATING FRAME; no image column has directional priority. "
    "A camera's robot-side label is not an object's side. Never copy a raw image direction as a robot direction. "
    "The wrist camera moves. Count a physical object once, not once per view/tag. "
    "F labels and QA frame numbers index the 5 Hz annotation; S labels index the "
    "mapped original 15 Hz videos. The AFTER row is the last ANNOTATED frame, not "
    "the original video's tail. MID is auxiliary only, never endpoint geometry."
)


def decode_mapped_frames(path: Path, source_indices: list[int], mapping: dict[str, Any]) -> dict[int, np.ndarray]:
    """Decode in display order, retain just the selected frames, verify all three streams."""
    import av

    wanted = set(source_indices)
    if not wanted or min(wanted) < 0 or max(wanted) >= mapping["source_length_frames"]:
        raise ValueError(f"invalid mapped source frame indices for {path}")
    result: dict[int, np.ndarray] = {}
    count = 0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate or 0)
        if abs(rate - mapping["source_fps"]) > 0.05:
            raise ValueError(f"{path}: expected {mapping['source_fps']} fps, got {rate}")
        first_time = None
        for index, frame in enumerate(container.decode(stream)):
            count += 1
            if first_time is None and frame.time is not None:
                first_time = frame.time
            if index in wanted:
                if frame.time is not None and first_time is not None:
                    if abs(frame.time - first_time - index / rate) > 0.5 / rate:
                        raise ValueError(f"{path}: timestamp/frame-index disagreement at source frame {index}")
                result[index] = frame.to_ndarray(format="rgb24")
    if count != mapping["source_length_frames"] or set(result) != wanted:
        raise ValueError(f"{path}: decoded {count} frames, expected {mapping['source_length_frames']}; no frame clamping")
    return result


def _panel(image: Image.Image, title: str, annotation_idx: int, source_idx: int) -> Image.Image:
    header = 54
    canvas = Image.new("RGB", (image.width, image.height + header), (20, 20, 20))
    canvas.paste(image, (0, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 3), title, font=visual._fitted_font(draw, title, image.width), fill="white")
    draw.text((8, 31), f"F{annotation_idx} (5Hz) = S{source_idx} (15Hz)",
              font=visual._font(15), fill=(255, 205, 90))
    return canvas


def _grid(rows: list[list[Image.Image]], legend: Image.Image | None = None) -> Image.Image:
    tile_w = max(tile.width for row in rows for tile in row)
    tile_h = max(tile.height for row in rows for tile in row)
    gap = visual.TILE_GAP
    width = len(rows[0]) * (tile_w + gap) - gap
    height = len(rows) * (tile_h + gap) - gap
    if legend is not None:
        width += gap + legend.width
        height = max(height, legend.height)
    image = Image.new("RGB", (width, height), (12, 12, 12))
    for y, row in enumerate(rows):
        for x, tile in enumerate(row):
            image.paste(tile, (x * (tile_w + gap), y * (tile_h + gap)))
    if legend is not None:
        image.paste(legend, (width - legend.width, 0))
    return image


def build_droid_storyboards(
    episode: Episode, masks: DroidMaskCache, paths: SourcePaths,
    keyframes: list[dict[str, Any]], out_dir: Path,
) -> dict[str, Any]:
    if not paths.multiview:
        raise ValueError("Droid storyboard requires validated multiview sources")
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping = paths.multiview["frame_mapping"]
    assignment = paths.multiview["view_assignment"]
    camera_order = assignment["camera_order"]
    primary_camera = assignment["left_view"]
    if camera_order != [primary_camera, assignment["right_view"], "wrist_cam"]:
        raise ValueError("Droid requires verified LEFT/RIGHT/WRIST camera order")
    frame_order = [int(row["frame_idx"]) for row in keyframes]
    source_order = [mapping["source_frame_indices"][f] for f in frame_order]
    entries = visual._numbering(episode, masks)
    aliases, visibility, measurements, selected_rgb = {}, {}, {}, {}
    rgb_rows: list[list[Image.Image]] = [[] for _ in keyframes]
    sam_rows: list[list[Image.Image]] = [[] for _ in keyframes]
    camera_titles = {primary_camera: "LEFT", assignment["right_view"]: "RIGHT", "wrist_cam": "WRIST"}
    stream_titles = {"ext1_cam": "E1", "ext2_cam": "E2", "wrist_cam": "W"}
    for camera in camera_order:
        view_masks = masks.view(camera)
        decoded = decode_mapped_frames(Path(paths.multiview["videos"][camera]["rgb_video"]), source_order, mapping)
        aliases[camera] = visual._possible_mask_alias_groups(entries, view_masks, frame_order)
        visibility[camera], measurements[camera], selected_rgb[camera] = {}, {}, {}
        for index, row in enumerate(keyframes):
            frame_idx, source_idx = frame_order[index], source_order[index]
            frame = decoded[source_idx]
            if tuple(frame.shape[:2]) != view_masks.frame_shape:
                raise ValueError(f"{paths.ref.key} {camera}: RGB {frame.shape[:2]} != mask {view_masks.frame_shape}")
            raw = Image.fromarray(frame)
            raw_path = out_dir / f"{camera}_frame_{frame_idx:06d}_rgb.png"
            raw.save(raw_path)
            selected_rgb[camera][frame_idx] = str(raw_path)
            numbered, visible, measured = visual._numbered_tile(frame, view_masks, entries, frame_idx)
            visibility[camera][frame_idx], measurements[camera][frame_idx] = visible, measured
            purpose = visual._PURPOSE_CAPTION[str(row["purpose"])]
            rgb_rows[index].append(_panel(raw.resize(numbered.size, Image.Resampling.LANCZOS),
                                          f"{camera_titles[camera]} RGB ({stream_titles[camera]}) | {purpose}", frame_idx, source_idx))
            sam_rows[index].append(_panel(numbered, f"{camera_titles[camera]} SAM ({stream_titles[camera]}) | {purpose}", frame_idx, source_idx))
    paired = _grid([rgb + sam for rgb, sam in zip(rgb_rows, sam_rows)], visual._legend(entries))
    images = {}
    for filename, image in (("paired_storyboard.jpg", paired),
                            ("clean_storyboard.jpg", _grid(rgb_rows)),
                            ("numbered_storyboard.jpg", _grid(sam_rows))):
        target = out_dir / filename
        image.save(target, quality=visual.JPEG_QUALITY, subsampling=0)
        images[filename] = {"path": str(target), "frames": frame_order,
                            "source_frames": source_order, "uploaded": filename == "paired_storyboard.jpg",
                            "overlay": filename != "clean_storyboard.jpg"}
    images["paired_storyboard.jpg"]["grid"] = {
        "rows": len(keyframes), "cols": 6, "extra_column": "legend",
        "row_order": [row["purpose"] for row in keyframes],
        "col_order": [f"{c}_{kind}" for kind in ("rgb", "sam") for c in camera_order],
        "view_order": ["left_view", "right_view", "wrist_view"],
    }
    roles = {}
    for row, source_idx in zip(keyframes, source_order):
        purpose = row["purpose"]
        roles[purpose] = {"frame_idx": row["frame_idx"], "source_frame_idx": source_idx,
                          "auxiliary_only": purpose == "midpoint_auxiliary"}
        roles[purpose]["authority"] = (
            "initial target identity and relations" if purpose == "pre_action" else
            "final destination/endpoint of the same object" if purpose == "final" else
            "identity/action/occlusion assistance only; never substitutes for endpoint facts")
    return {
        "schema": "spatial_qa_v4_visual_manifest_droid_v3", "frame_indexing": "zero_based",
        "keyframes": keyframes, "temporal_roles": roles, "layout": LAYOUT, "images": images,
        "numbering_scope": "canonical SAM ID union across cameras/times; NOT a complete or simultaneous physical inventory",
        "numbering": entries, "display_reference_camera": primary_camera,
        "direction_reference_frame": "robot_operating_frame",
        "view_assignment": assignment,
        "possible_duplicate_or_nested_mask_groups": aliases[primary_camera],
        "possible_mask_alias_groups_by_camera": aliases,
        "visible_tags_by_frame": visibility[primary_camera],
        "mask_measurements_by_frame": measurements[primary_camera],
        "visible_tags_by_camera_and_frame": visibility,
        "mask_measurements_by_camera_and_frame": measurements,
        "selected_rgb_by_camera_and_frame": selected_rgb,
        "source": paths.to_dict(), "full_video_or_all_frame_masks_sent": False,
    }
