"""Render before and after views for spatial QA.

One view shows the original image. Other views draw contours and labels
over enlarged RGB frames using the corresponding instance masks.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config
from .episode import Episode, MaskCache, mask_centroid
from .scene import Frames, Numbering

LEGEND_ROW_PX = 26
PANEL_PAD = 10

# PIL's built-in font is a fixed ~11 px bitmap. On a 768 px tile that is close to
# unreadable, and these captions carry the frame index and the tag legend the model
# has to rely on -- so a scalable face is not cosmetic here.
_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _font(size: int) -> ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:  # matplotlib ships DejaVu and is always installed in this env
        from pathlib import Path as _Path

        import matplotlib

        bundled = (
            _Path(matplotlib.__file__).parent
            / "mpl-data" / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
        )
        return ImageFont.truetype(str(bundled), size)
    except Exception:
        return ImageFont.load_default()


FONT_CAPTION = _font(19)
FONT_BADGE = _font(20)
FONT_LEGEND = _font(17)
FONT_SCALE = _font(15)


def _contour(mask: np.ndarray) -> np.ndarray:
    """One-pixel outline of a boolean mask, pure numpy.

    A mask pixel is on the outline when any 4-neighbour is background. Written
    without OpenCV so the visual stage has no dependency the rest of the pipeline
    does not already carry.
    """
    edge = np.zeros_like(mask, dtype=bool)
    inner = mask[1:-1, 1:-1]
    edge[1:-1, 1:-1] = inner & ~(
        mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    )
    return edge


def _thicken(edge: np.ndarray, radius: int = 1) -> np.ndarray:
    out = edge.copy()
    for shift in range(1, radius + 1):
        out[shift:, :] |= edge[:-shift, :]
        out[:-shift, :] |= edge[shift:, :]
        out[:, shift:] |= edge[:, :-shift]
        out[:, :-shift] |= edge[:, shift:]
    return out


def _upscale(frame: np.ndarray, factor: int) -> Image.Image:
    image = Image.fromarray(frame.astype(np.uint8), mode="RGB")
    return image.resize(
        (image.width * factor, image.height * factor), Image.NEAREST
    )


BADGE_RADIUS_PX = 13


def _spread_badges(
    badges: list[tuple[tuple[float, float], str, tuple[int, int, int]]],
) -> list[tuple[tuple[float, float], str, tuple[int, int, int]]]:
    """Push overlapping badges apart so both numbers stay readable.

    Badges sit at mask centroids, and when one object is INSIDE another the two
    centroids nearly coincide: on ep5 the broccoli (7) sits in the pot (8) and the two
    rendered as a single illegible blob reading "78". Containment is exactly the case
    the QA pairs care most about ("take it out of the pan"), so it is the worst case
    to lose.

    Deliberately a tiny deterministic nudge rather than a layout solver: badges are
    displaced along the vector between them, smaller-tag first so the result does not
    depend on iteration order, and only far enough to clear. A centroid that has moved
    a few pixels still points at its object; two badges on top of each other point at
    nothing.
    """
    placed: list[tuple[list[float], str, tuple[int, int, int]]] = []
    minimum = 2.0 * BADGE_RADIUS_PX
    for centre, text, colour in sorted(badges, key=lambda b: int(b[1])):
        position = [float(centre[0]), float(centre[1])]
        for other, _, _ in placed:
            dx, dy = position[0] - other[0], position[1] - other[1]
            distance = math.hypot(dx, dy)
            if distance >= minimum:
                continue
            if distance < 1e-6:
                dx, dy, distance = 0.0, 1.0, 1.0   # exactly coincident: push down
            push = (minimum - distance) / distance
            position[0] += dx * push
            position[1] += dy * push
        placed.append((position, text, colour))
    return [((p[0], p[1]), text, colour) for p, text, colour in placed]


def _draw_badge(
    draw: ImageDraw.ImageDraw,
    centre: tuple[float, float],
    text: str,
    colour: tuple[int, int, int],
    radius: int = BADGE_RADIUS_PX,
) -> None:
    """Filled circle with a light rim, then the number centred inside it."""
    x, y = centre
    draw.ellipse(
        [x - radius, y - radius, x + radius, y + radius],
        fill=colour,
        outline=(255, 255, 255),
        width=2,
    )
    # stroke_fill gives the digits a dark rim so they stay readable on any badge.
    draw.text(
        (x, y),
        text,
        fill=(255, 255, 255),
        anchor="mm",
        font=FONT_BADGE,
        stroke_width=3,
        stroke_fill=(0, 0, 0),
    )




def _legend(
    width: int, numbering: Numbering, title: str, visible_tags: set[int] | None = None
) -> Image.Image:
    """Tag legend drawn under each numbered frame.

    Deliberately does NOT mark which object is the operated one. An earlier version
    stamped " *operated" here, which silently destroyed the whole point of the
    `manipulated_target` probe: that tag *is* the probe's ground truth, so the model
    could read the answer off the caption instead of comparing the before/after
    frames. It scored 1.000 on all 20 episodes and the number meant nothing.

    The generation stage loses nothing by this: it receives the operated identity
    explicitly in `facts["operated"]`. Only the probe was ever meant to have to work
    it out, and now it has to.
    """
    height = PANEL_PAD * 2 + LEGEND_ROW_PX * (len(numbering.entries) + 1)
    panel = Image.new("RGB", (width, height), (18, 18, 18))
    draw = ImageDraw.Draw(panel)
    draw.text((PANEL_PAD, PANEL_PAD), title, fill=(235, 235, 235), font=FONT_LEGEND)
    for row, entry in enumerate(numbering.entries, start=1):
        y = PANEL_PAD + LEGEND_ROW_PX * row
        colour = tuple(entry["colour"])
        draw.ellipse([PANEL_PAD, y + 4, PANEL_PAD + 15, y + 19], fill=colour)
        # Which tags THIS frame shows. Defaulting to the reference frame's flag made
        # the AFTER legend say "(7) green rectangular block (not visible here)" on ep3
        # while (7) was drawn right there -- the pick is what uncovers it.
        seen = (
            entry["tag"] in visible_tags if visible_tags is not None
            else entry["visible_at_reference"]
        )
        note = "" if seen else "  (not visible here)"
        draw.text(
            (PANEL_PAD + 24, y + 3),
            f"({entry['tag']}) {entry['label']}{note}",
            fill=(225, 225, 225),
            font=FONT_LEGEND,
        )
    return panel


def _stack(image: Image.Image, panel: Image.Image) -> Image.Image:
    out = Image.new("RGB", (image.width, image.height + panel.height), (18, 18, 18))
    out.paste(image, (0, 0))
    out.paste(panel, (0, image.height))
    return out


def render_clean(episode_idx: int, frames: tuple[np.ndarray, ...], frame_idx: int,
                 upscale: int = config.VISUAL_UPSCALE) -> Image.Image:
    """The mandatory un-overlaid baseline (task.md 2.1)."""
    image = _upscale(frames[frame_idx], upscale)
    draw = ImageDraw.Draw(image)
    draw.text(
        (6, 6),
        f"frame {frame_idx} - NO overlay (pre-manipulation baseline)",
        fill=(255, 255, 255),
        font=FONT_CAPTION,
        stroke_width=3,
        stroke_fill=(0, 0, 0),
    )
    return image


def render_numbered(
    episode: Episode,
    masks: MaskCache,
    numbering: Numbering,
    frames: tuple[np.ndarray, ...],
    frame_idx: int,
    caption: str,
    *,
    upscale: int = config.VISUAL_UPSCALE,
) -> tuple[Image.Image, list[int]]:
    """Contoured, numbered view of one frame. Returns the image and visible tags."""
    base = frames[frame_idx]
    image = _upscale(base, upscale)
    pixels = np.array(image)

    visible: list[int] = []
    badges: list[tuple[tuple[float, float], str, tuple[int, int, int]]] = []

    for entry in numbering.entries:
        instance_id = entry["instance_id"]
        colour = tuple(entry["colour"])
        mask = masks.mask(instance_id, frame_idx)
        if mask is None:
            continue
        outline = _thicken(_contour(mask), radius=1)
        # NEAREST-upscale the outline so it lands exactly on the upscaled pixels.
        big = np.kron(outline, np.ones((upscale, upscale), dtype=bool))
        pixels[big] = colour
        visible.append(entry["tag"])
        centroid = mask_centroid(mask)
        if centroid is not None:
            badges.append(
                ((centroid[0] * upscale, centroid[1] * upscale), str(entry["tag"]), colour)
            )

    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    for centre, text, colour in _spread_badges(badges):
        _draw_badge(draw, centre, text, colour)

    draw.text(
        (6, 6),
        f"frame {frame_idx} - {caption}",
        fill=(255, 255, 255),
        font=FONT_CAPTION,
        stroke_width=3,
        stroke_fill=(0, 0, 0),
    )
    return image, visible


def build_package(
    episode: Episode,
    masks: MaskCache,
    numbering: Numbering,
    frames_meta: Frames,
    rgb: tuple[np.ndarray, ...],
    out_dir: Path,
) -> dict[str, Any]:
    """Write the three images plus a manifest describing what each one is."""
    out_dir.mkdir(parents=True, exist_ok=True)

    clean = render_clean(episode.idx, rgb, frames_meta.reference)
    clean_path = out_dir / "clean_reference.jpg"
    clean.save(clean_path, quality=95)

    start_img, start_tags = render_numbered(
        episode, masks, numbering, rgb, frames_meta.reference,
        "numbered segmentation, BEFORE manipulation",
    )
    start_img = _stack(
        start_img,
        _legend(start_img.width, numbering, "object tags", set(start_tags)),
    )
    start_path = out_dir / "numbered_start.png"
    start_img.save(start_path)

    end_img, end_tags = render_numbered(
        episode, masks, numbering, rgb, frames_meta.end,
        "numbered segmentation, AFTER manipulation",
    )
    end_img = _stack(
        end_img, _legend(end_img.width, numbering, "object tags", set(end_tags))
    )
    end_path = out_dir / "numbered_end.png"
    end_img.save(end_path)

    manifest = {
        "schema": "anno0904_visual_manifest_v1",
        "episode_idx": episode.idx,
        "images": {
            "clean_reference.jpg": {
                "frame_idx": frames_meta.reference,
                "purpose": "pre_manipulation_baseline_no_overlay",
                "overlay": False,
            },
            "numbered_start.png": {
                "frame_idx": frames_meta.reference,
                "purpose": "numbered_segmentation_before",
                "overlay": True,
                "visible_tags": start_tags,
            },
            "numbered_end.png": {
                "frame_idx": frames_meta.end,
                "purpose": "numbered_segmentation_after",
                "overlay": True,
                "visible_tags": end_tags,
            },
        },
        "frames": frames_meta.to_dict(),
        "numbering": numbering.to_dict(),
        "gripper_crossbar_m": round(episode.gripper_crossbar_m, 4),
        "source": {
            "rgb_video": str(config.rgb_video_path(episode.idx)),
            "masks": str(config.mask_npz_path(episode.idx)),
            "hybrid_mask_video_used": False,
        },
    }
    return manifest
