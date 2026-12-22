"""Build the paired storyboard used by one V4 episode request.

One image is uploaded: a 3x2 grid of frames plus a legend panel.  The rows are F0,
floor(L/2), and F(L-1); the columns pair each clean RGB frame with the numbered-mask
rendering of that same frame, so the model never has to align separate pictures itself.
The middle row is explicitly auxiliary and never replaces either endpoint as spatial
ground truth.  The legend column names the tags.  The single-modality storyboards are
still written to disk because the review pages and PDFs link to them.

Frames are composited at their native 256 px rather than upscaled.  Upscaling never
added detail -- the source really is 256 px -- it only bought caption legibility, and
that is cheaper to buy by drawing the captions larger in the chrome around each tile.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config
from .episode import Episode, MaskCache, mask_centroid
from .v4_sources import SourcePaths


# Vision cost is charged per pixel, not per byte, so UPSCALE is the token knob and the
# file format is the bandwidth knob.  Source frames are only 256px and upscaling buys no
# detail, so the default is 1:1; raise the env var only to debug a rendering question.
UPSCALE = int(os.getenv("SPATIAL_QA_V4_STORYBOARD_UPSCALE", "1"))
JPEG_QUALITY = int(os.getenv("SPATIAL_QA_V4_STORYBOARD_JPEG_QUALITY", "90"))
CAPTION_H = 44
TILE_GAP = 10
LEGEND_W = 300
CAPTION_FONT = 24
# Captions and the legend live in the chrome around the frames, so they stay large in
# absolute pixels no matter how the frames are scaled.  Badges are drawn *inside* the
# frame, so they must scale with it or they bury the objects they point at -- but at
# 1:1 the unscaled minimum was too small to read, so the floor is raised.
BADGE_FONT = max(14, 10 * UPSCALE)
BADGE_RADIUS = max(9, 7 * UPSCALE)
MASK_ALIAS_IOU_MIN = 0.95
MASK_ALIAS_MIN_KEYFRAMES = 2
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype(FONT_BOLD_PATH if bold else FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def decode_video(path: Path) -> tuple[np.ndarray, ...]:
    import av

    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        return tuple(frame.to_ndarray(format="rgb24") for frame in container.decode(stream))
    finally:
        container.close()


def _contour(mask: np.ndarray) -> np.ndarray:
    edge = np.zeros_like(mask, dtype=bool)
    inner = mask[1:-1, 1:-1]
    edge[1:-1, 1:-1] = inner & ~(
        mask[:-2, 1:-1] & mask[2:, 1:-1]
        & mask[1:-1, :-2] & mask[1:-1, 2:]
    )
    return edge


def _thicken(edge: np.ndarray) -> np.ndarray:
    out = edge.copy()
    out[1:, :] |= edge[:-1, :]
    out[:-1, :] |= edge[1:, :]
    out[:, 1:] |= edge[:, :-1]
    out[:, :-1] |= edge[:, 1:]
    return out


_PURPOSE_CAPTION = {
    "pre_action": "BEFORE",
    "midpoint_auxiliary": "MID (AUX)",
    "final": "AFTER",
}


def _caption_text(frame_idx: int, purpose: str, kind: str, tile_w: int) -> str:
    """A caption short enough to stay legible across a 256 px tile.

    ``_fitted_font`` shrinks the type until the text fits, so a long caption does not
    overflow -- it goes unreadably small instead, which is worse.  Three rows and two
    columns need only six distinct captions, so they can afford to be terse.
    """
    del tile_w  # every tile is the same width; the caption no longer varies by size
    short = {"clean RGB": "RGB", "numbered masks": "SAM"}[kind]
    return f"F{frame_idx} {_PURPOSE_CAPTION.get(purpose, purpose.upper())} | {short}"


def _fitted_font(draw: ImageDraw.ImageDraw, text: str, width: int) -> ImageFont.ImageFont:
    """Largest bold font at or below CAPTION_FONT that still fits the tile width."""
    for size in range(CAPTION_FONT, 9, -1):
        font = _font(size, bold=True)
        if draw.textlength(text, font=font) <= width - 20:
            return font
    return _font(10, bold=True)


def _captioned(image: Image.Image, text: str) -> Image.Image:
    panel = Image.new("RGB", (image.width, image.height + CAPTION_H), (20, 20, 20))
    panel.paste(image, (0, CAPTION_H))
    draw = ImageDraw.Draw(panel)
    font = _fitted_font(draw, text, image.width)
    size = getattr(font, "size", CAPTION_FONT)
    draw.text((10, (CAPTION_H - size) // 2 - 2), text,
              fill=(245, 245, 245), font=font)
    return panel


def _fallback_label(instance_id: str) -> str:
    return re.sub(r"_\d+$", "", instance_id).replace("_", " ").strip()


def _numbering(episode: Episode, masks: MaskCache) -> list[dict[str, Any]]:
    """Number both 3D-retained instances and mask-only visual priors.

    The previous storyboard hid every SAM row rejected by the metric graph.  That
    made GPT audit an allegedly open-world scene while showing it an artificially
    closed numbered inventory.  Mask-only rows are now visible and explicitly marked;
    RGB still decides whether each one is a real object or a fragment.
    """
    entries: list[dict[str, Any]] = []
    for tag, iid in enumerate(
        sorted(
            set(masks.labels) | episode.retained_ids,
            key=lambda item: (
                str(
                    (episode.instances.get(item) or {}).get("label")
                    or _fallback_label(item)
                ).lower(),
                item,
            ),
        ),
        1,
    ):
        instance = episode.instances.get(iid) or {}
        entries.append({
            "tag": tag,
            "instance_id": iid,
            "label": str(instance.get("label") or _fallback_label(iid)),
            "role": instance.get("role") or "visual_only_mask_prior",
            "retained_3d": iid in episode.retained_ids,
            "colour": config.BADGE_PALETTE[(tag - 1) % len(config.BADGE_PALETTE)],
        })
    return entries


def _possible_mask_alias_groups(
    entries: list[dict[str, Any]],
    masks: MaskCache,
    frame_indices: list[int],
) -> list[dict[str, Any]]:
    """Flag persistent near-identical masks without deciding their semantics.

    Near-identical SAM rows often name two parts of one physical object (the blue
    handle and metal head of one spoon in Bridge 22582).  They can also describe a
    parent structure and one articulated part, so automatically merging or deleting a
    row would be unsafe.  This detector only gives the vision model a compact warning;
    clean RGB still decides whether the rows are aliases, attached/nested parts, or
    genuinely separate objects.
    """
    unique_frames = sorted(set(int(frame_idx) for frame_idx in frame_indices))
    if not unique_frames:
        return []
    required = min(MASK_ALIAS_MIN_KEYFRAMES, len(unique_frames))
    groups: list[dict[str, Any]] = []
    for left_index, left in enumerate(entries):
        for right in entries[left_index + 1:]:
            overlaps: list[tuple[int, float]] = []
            for frame_idx in unique_frames:
                left_mask = masks.mask(left["instance_id"], frame_idx)
                right_mask = masks.mask(right["instance_id"], frame_idx)
                if left_mask is None or right_mask is None:
                    continue
                union = int(np.logical_or(left_mask, right_mask).sum())
                if not union:
                    continue
                intersection = int(np.logical_and(left_mask, right_mask).sum())
                overlaps.append((frame_idx, intersection / union))
            strong = [row for row in overlaps if row[1] >= MASK_ALIAS_IOU_MIN]
            if len(strong) < required:
                continue
            groups.append({
                "tags": [left["tag"], right["tag"]],
                "instance_ids": [left["instance_id"], right["instance_id"]],
                "label_priors": [left["label"], right["label"]],
                "strong_overlap_frames": [frame_idx for frame_idx, _ in strong],
                "mean_iou": round(sum(iou for _, iou in strong) / len(strong), 4),
                "interpretation": "possible_duplicate_alias_or_nested_masks",
                "handling": (
                    "this is a tag-to-region mapping warning, not proof of one physical object; "
                    "inspect clean RGB; count once if one object is visible, but retain or recover "
                    "each distinct object once when RGB clearly shows several, including an "
                    "unnumbered object; never count an attached part independently"
                ),
            })
    return groups


def _numbered_tile(
    frame: np.ndarray,
    masks: MaskCache,
    entries: list[dict[str, Any]],
    frame_idx: int,
) -> tuple[Image.Image, list[int], list[dict[str, Any]]]:
    image = Image.fromarray(frame.astype(np.uint8)).resize(
        (frame.shape[1] * UPSCALE, frame.shape[0] * UPSCALE), Image.Resampling.NEAREST
    )
    pixels = np.array(image)
    badges: list[tuple[float, float, int, tuple[int, int, int]]] = []
    visible: list[int] = []
    measurements: list[dict[str, Any]] = []
    for entry in entries:
        mask = masks.mask(entry["instance_id"], frame_idx)
        if mask is None:
            continue
        visible.append(entry["tag"])
        edge = np.kron(_thicken(_contour(mask)), np.ones((UPSCALE, UPSCALE), dtype=bool))
        pixels[edge] = entry["colour"]
        centre = mask_centroid(mask)
        if centre:
            badges.append((centre[0] * UPSCALE, centre[1] * UPSCALE, entry["tag"], entry["colour"]))
            measurements.append({
                "tag": entry["tag"],
                "instance_id": entry["instance_id"],
                "centroid_px": [round(centre[0], 2), round(centre[1], 2)],
                "area_px": int(mask.sum()),
            })
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    for x, y, tag, colour in badges:
        radius = BADGE_RADIUS
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=colour, outline=(255, 255, 255), width=max(1, UPSCALE),
        )
        draw.text(
            (x, y), str(tag), anchor="mm", fill=(255, 255, 255),
            font=_font(BADGE_FONT, bold=True), stroke_width=max(1, UPSCALE), stroke_fill=(0, 0, 0),
        )
    return image, visible, measurements


def _column(tiles: list[Image.Image]) -> Image.Image:
    """Stack tiles vertically, one keyframe per row."""
    if not tiles:
        raise ValueError("storyboard requires at least one tile")
    width = max(tile.width for tile in tiles)
    height = max(tile.height for tile in tiles)
    canvas = Image.new(
        "RGB",
        (width, len(tiles) * height + (len(tiles) - 1) * TILE_GAP),
        (12, 12, 12),
    )
    for idx, tile in enumerate(tiles):
        canvas.paste(tile, (0, idx * (height + TILE_GAP)))
    return canvas


def _paired_grid(
    clean_tiles: list[Image.Image],
    numbered_tiles: list[Image.Image],
    legend: Image.Image,
) -> Image.Image:
    """One row per keyframe, clean RGB left and numbered masks right, legend beside."""
    if len(clean_tiles) != len(numbered_tiles):
        raise ValueError("paired storyboard needs one numbered tile per clean tile")
    tiles = clean_tiles + numbered_tiles
    width = max(tile.width for tile in tiles)
    height = max(tile.height for tile in tiles)
    rows = len(clean_tiles)
    grid_w = 2 * width + TILE_GAP
    grid_h = rows * height + (rows - 1) * TILE_GAP
    total_h = max(grid_h, legend.height)
    canvas = Image.new("RGB", (grid_w + TILE_GAP + legend.width, total_h), (12, 12, 12))
    for row, (clean, numbered) in enumerate(zip(clean_tiles, numbered_tiles)):
        y = row * (height + TILE_GAP)
        canvas.paste(clean, (0, y))
        canvas.paste(numbered, (width + TILE_GAP, y))
    # The legend keeps its own background for the whole column so the composite does
    # not end in a large unexplained black block.
    column = Image.new("RGB", (legend.width, total_h), (24, 24, 24))
    column.paste(legend, (0, 0))
    canvas.paste(column, (grid_w + TILE_GAP, 0))
    return canvas


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont,
          width: int) -> list[str]:
    """Greedy word wrap. A single word wider than ``width`` is left to overhang."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if current and draw.textlength(trial, font=font) > width:
            lines.append(current)
            current = word
        else:
            current = trial
    if current:
        lines.append(current)
    return lines or [""]


def _legend(
    entries: list[dict[str, Any]],
    possible_alias_groups: list[dict[str, Any]] | None = None,
) -> Image.Image:
    """The right-hand text column: which number is which object.

    Kept narrow and tight on purpose -- it is chrome, not evidence, and every pixel it
    occupies is a pixel of prompt the model pays for. Long labels wrap rather than
    widening the column. The entries are a temporal union, so the header explicitly
    warns that a physical object may change tags across rows. Per-frame visibility is
    still read from the badges and retained in ``visual_manifest``.
    """
    swatch, gap, pad = 16, 8, 12
    text_x = pad + swatch + gap
    text_w = LEGEND_W - text_x - pad
    font = _font(15)
    line_h = 19
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    wrapped = [
        _wrap(
            probe,
            f"({entry['tag']}) {entry['label']}"
            f" [{'3D' if entry.get('retained_3d') else 'visual-only'}]",
            font,
            text_w,
        )
        for entry in entries
    ]
    possible_alias_groups = possible_alias_groups or []
    alias_lines: list[str] = []
    if possible_alias_groups:
        pairs = ", ".join(
            "+".join(str(tag) for tag in group["tags"])
            for group in possible_alias_groups
        )
        alias_lines = _wrap(
            probe,
            f"OVERLAP ALERT ({pairs}): possible duplicate/nested masks; inspect RGB and count physical objects once.",
            _font(12, bold=True),
            LEGEND_W - 2 * pad,
        )
    head_h = 82 + (len(alias_lines) * 16 + 10 if alias_lines else 0)
    height = max(260, head_h + sum(len(rows) * line_h + 6 for rows in wrapped) + pad)
    image = Image.new("RGB", (LEGEND_W, height), (24, 24, 24))
    draw = ImageDraw.Draw(image)
    draw.text((pad, pad), "SAM tags across all rows", fill="white", font=_font(17, bold=True))
    draw.text((pad, pad + 22), "not a simultaneous object list",
              fill=(255, 196, 64), font=_font(12, bold=True))
    draw.text((pad, pad + 38), "one object may change tag; count RGB once",
              fill=(255, 196, 64), font=_font(11, bold=True))
    draw.text((pad, pad + 54), "frame indices are 0-based",
              fill=(160, 160, 160), font=_font(11))
    if alias_lines:
        for offset, line in enumerate(alias_lines):
            draw.text(
                (pad, 78 + offset * 16), line,
                fill=(255, 196, 64), font=_font(12, bold=True),
            )
    y = head_h
    for entry, rows in zip(entries, wrapped):
        draw.ellipse(
            (pad, y + 2, pad + swatch, y + 2 + swatch),
            fill=entry["colour"], outline="white", width=1,
        )
        for offset, line in enumerate(rows):
            draw.text((text_x, y + offset * line_h), line,
                      fill=(235, 235, 235), font=font)
        y += len(rows) * line_h + 6
    return image


def build_storyboards(
    episode: Episode,
    masks: MaskCache,
    paths: SourcePaths,
    keyframes: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    if paths.ref.dataset == "droid":
        from .v4_droid_visual import build_droid_storyboards

        return build_droid_storyboards(episode, masks, paths, keyframes, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = decode_video(paths.rgb_video)
    if len(frames) != episode.n_frames:
        raise ValueError(
            f"{paths.ref.key}: decoded {len(frames)} RGB frames, annotation has {episode.n_frames}"
        )
    entries = _numbering(episode, masks)
    frame_order = [int(row["frame_idx"]) for row in keyframes]
    possible_alias_groups = _possible_mask_alias_groups(entries, masks, frame_order)
    clean_tiles: list[Image.Image] = []
    numbered_tiles: list[Image.Image] = []
    visibility: dict[int, list[int]] = {}
    measurements: dict[int, list[dict[str, Any]]] = {}
    for row in keyframes:
        frame_idx = int(row["frame_idx"])
        purpose = str(row["purpose"])
        raw = Image.fromarray(frames[frame_idx]).resize(
            (frames[frame_idx].shape[1] * UPSCALE, frames[frame_idx].shape[0] * UPSCALE),
            Image.Resampling.LANCZOS,
        )
        clean_tiles.append(
            _captioned(raw, _caption_text(frame_idx, purpose, "clean RGB", raw.width))
        )
        numbered, visible, measured = _numbered_tile(
            frames[frame_idx], masks, entries, frame_idx
        )
        visibility[frame_idx] = visible
        measurements[frame_idx] = measured
        numbered_tiles.append(
            _captioned(
                numbered,
                _caption_text(frame_idx, purpose, "numbered masks", numbered.width),
            )
        )

    legend = _legend(entries, possible_alias_groups)
    paired = _paired_grid(clean_tiles, numbered_tiles, legend)
    clean = _column(clean_tiles)
    numbered = _column(numbered_tiles)
    paired_path = out_dir / "paired_storyboard.jpg"
    clean_path = out_dir / "clean_storyboard.jpg"
    numbered_path = out_dir / "numbered_storyboard.jpg"
    # JPEG rather than PNG: identical token cost (the API bills pixels) but roughly a
    # third of the bytes, which is what actually limits concurrent uploads.
    paired.save(paired_path, quality=JPEG_QUALITY, subsampling=0)
    clean.save(clean_path, quality=94)
    numbered.save(numbered_path, quality=94, subsampling=0)

    frame_by_purpose = {
        str(row["purpose"]): int(row["frame_idx"])
        for row in keyframes
    }
    return {
        "schema": "spatial_qa_v4_visual_manifest_v2",
        "frame_indexing": "zero_based",
        "numbering_scope": (
            "temporal union of published SAM rows across all attached frames, including "
            "visual-only priors; not a simultaneous object list and not a complete RGB inventory"
        ),
        "keyframes": keyframes,
        "temporal_roles": {
            "pre_action": {
                "frame_idx": frame_by_purpose["pre_action"],
                "authoritative_for": "initial object identity and pre-action spatial facts",
            },
            "midpoint_auxiliary": {
                "frame_idx": frame_by_purpose["midpoint_auxiliary"],
                "auxiliary_only": True,
                "may_support": (
                    "identity continuity, robot-occlusion disambiguation, and action understanding"
                ),
                "must_not_supply": (
                    "initial relations, final destination relations, scene-QA relations for another "
                    "frame, or metric values"
                ),
            },
            "final": {
                "frame_idx": frame_by_purpose["final"],
                "authoritative_for": "post-action endpoint and destination spatial facts",
            },
        },
        "layout": (
            "paired_storyboard.jpg is ONE image with exactly THREE timepoints and three "
            "columns. Rows are F0 PRE-ACTION, floor(L/2) MIDPOINT AUXILIARY, and "
            "F(L-1) POST-ACTION. LEFT COLUMN -- the three clean original RGB frames and "
            "the primary visual evidence. MIDDLE COLUMN -- SAM segmentations of those "
            "exact same three frames; each row is time-aligned with the RGB beside it. "
            "The midpoint row is auxiliary only: it may help track object identity "
            "through robot occlusion and understand the action, but it must never replace "
            "F0 for pre-action spatial facts or F(L-1) for destination/endpoint facts. "
            "It must not supply a relation or metric value for another frame. SAM may miss "
            "objects, merge several objects, split one object, or have inaccurate "
            "boundaries. It is an imperfect tag-to-region prior used to connect numbered "
            "objects to supplied upstream positions and distances, not unquestionable "
            "visual truth. A physical object may change or lose its SAM tag across rows; "
            "a later-only tag is not an extra object in an earlier frame. RIGHT COLUMN -- "
            "the temporal-union legend explaining numbered SAM tags, object-name priors, "
            "and 3D versus visual-only status. Supplied valid 3D "
            "centre positions and centre-to-centre distances are generally reliable, but "
            "the clean RGB decides object identity, count, full extent, containment, and "
            "visually judged relative relations. Use supplied metric values; never infer "
            "centimetres from image or mask pixels."
        ),
        "images": {
            "paired_storyboard.jpg": {
                "path": str(paired_path),
                "overlay": True,
                "purpose": (
                    "the single uploaded image: clean RGB and numbered masks paired row by row "
                    "for F0, the auxiliary midpoint, and F(L-1)"
                ),
                "frames": frame_order,
                "grid": {"rows": len(frame_order), "cols": 2,
                         "row_order": [row["purpose"] for row in keyframes],
                         "col_order": ["clean_rgb", "numbered_masks"],
                         "extra_column": "legend"},
            },
            "clean_storyboard.jpg": {
                "path": str(clean_path),
                "overlay": False,
                "purpose": "review copy: clean RGB evidence across selected keyframes",
                "frames": frame_order,
                "uploaded": False,
            },
            "numbered_storyboard.jpg": {
                "path": str(numbered_path),
                "overlay": True,
                "purpose": "review copy: hybrid masks and stable per-episode object tags",
                "frames": frame_order,
                "uploaded": False,
            },
        },
        "numbering": entries,
        "possible_duplicate_or_nested_mask_groups": possible_alias_groups,
        "visible_tags_by_frame": visibility,
        "mask_measurements_by_frame": measurements,
        "source": paths.to_dict(),
        "full_video_or_all_frame_masks_sent": False,
    }
